#!/usr/bin/env python3
"""HM5 step 1: carry a box between two hands (HOMIE-style loco-manipulation, simulation only).

Three layers, as in HOMIE: the trained walker (legs and waist; HM3b fine-tuned here for loads) follows velocity and height commands; the
arms follow joint targets; and an operator gives both. HOMIE's operator is a person in an exoskeleton; here `Operator`
is a script that knows where the box is and works in hand space (inverse kinematics + squeeze force).

  python carry.py train --data D.npz --policy HM3B.npz --out DIR
  python carry.py eval  --data D.npz --policy POLICY.npz [--episodes 48] [--video FILE.mp4]
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
if __package__:
    from . import lateral_push as L, upper_body as U, height as H
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import lateral_push as L, upper_body as U, height as H

DT, ACT, LOW, ARM = L.DT, L.ACT, U.LOW, U.ARM
HANDS = ('m1_left_hand_floor', 'm1_right_hand_floor')
LEAN_BACK = 0.5   # share of the balance shift that the reference posture takes; the walker does the rest
WRIST_KP, WRIST_KD = 20., .8     # the walker's 2 / 0.2 lets a loaded wrist fold; torque limits (25 and 5 N m) are unchanged


# ---- model ------------------------------------------------------------------------------------------------------
def rebuild(m, box=None, tables=(), edit=None):
    """The training model only exists compiled, so it is written out again body by body; box and tables are added at the
    end, which leaves every robot index unchanged. box = (half sizes, mass, friction); table = (x, y, half x, half y, top, yaw).
    edit(spec, bodies, pair, world, body) may add more before compiling."""
    import mujoco as mj
    s = mj.MjSpec(); o = s.option
    for k in ('timestep', 'iterations', 'ls_iterations', 'solver', 'cone', 'impratio', 'integrator', 'disableflags', 'gravity', 'tolerance'): setattr(o, k, getattr(m.opt, k))
    if box is not None: o.iterations, o.ls_iterations, o.impratio, o.cone, o.noslip_iterations = 30, 20, 10., 1, 4   # stiff friction: a held box must not creep; 3 and 5 are enough for walking, not for a squeezed box
    s.compiler.balanceinertia = False; s.compiler.boundmass = 0; s.compiler.boundinertia = 0; s.compiler.inertiafromgeom = mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE; s.compiler.degree = False
    B = [s.worldbody]; J = mj.mjtJoint
    for i in range(1, m.nbody):
        b = B[m.body_parentid[i]].add_body(); b.name = m.body(i).name; b.pos, b.quat = m.body_pos[i], m.body_quat[i]; b.explicitinertial = True
        b.mass, b.ipos, b.iquat, b.inertia = m.body_mass[i], m.body_ipos[i], m.body_iquat[i], m.body_inertia[i]; B.append(b)
    for j in range(m.njnt):
        q = B[m.jnt_bodyid[j]].add_joint(); a = m.jnt_dofadr[j]; q.name = m.joint(j).name; q.type = J(int(m.jnt_type[j])); q.pos, q.axis = m.jnt_pos[j], m.jnt_axis[j]
        q.armature, q.damping, q.frictionloss = m.dof_armature[a], m.dof_damping[a], m.dof_frictionloss[a]
        if q.type != J.mjJNT_FREE:
            q.limited = int(m.jnt_limited[j]); q.range = m.jnt_range[j]; q.margin = m.jnt_margin[j]; q.solref_limit = m.jnt_solref[j]; q.solimp_limit = m.jnt_solimp[j]; q.ref = m.qpos0[m.jnt_qposadr[j]]
            q.solref_friction = m.dof_solref[a]; q.solimp_friction = m.dof_solimp[a]; q.actfrclimited = int(m.jnt_actfrclimited[j]); q.actfrcrange = m.jnt_actfrcrange[j]
    for i in range(m.ngeom):
        g = B[m.geom_bodyid[i]].add_geom(); g.name = m.geom(i).name; g.type = mj.mjtGeom(int(m.geom_type[i])); g.size, g.pos, g.quat = m.geom_size[i], m.geom_pos[i], m.geom_quat[i]
        g.contype, g.conaffinity, g.mass, g.rgba = 0, 0, 0., m.geom_rgba[i]
    for i in range(m.nsite): t = B[m.site_bodyid[i]].add_site(); t.name = m.site(i).name; t.pos, t.quat = m.site_pos[i], m.site_quat[i]
    for i in range(m.nu):
        a = s.add_actuator(); a.name = m.actuator(i).name; a.trntype = mj.mjtTrn.mjTRN_JOINT; a.target = m.joint(m.actuator_trnid[i, 0]).name; a.gaintype, a.biastype = mj.mjtGain(int(m.actuator_gaintype[i])), mj.mjtBias(int(m.actuator_biastype[i]))
        a.gainprm, a.biasprm, a.gear = m.actuator_gainprm[i], m.actuator_biasprm[i], m.actuator_gear[i]; a.ctrllimited = 0; a.forcelimited = int(m.actuator_forcelimited[i]); a.forcerange = m.actuator_forcerange[i]
    objn = {int(mj.mjtObj.mjOBJ_SITE): 'site', int(mj.mjtObj.mjOBJ_BODY): 'body', int(mj.mjtObj.mjOBJ_XBODY): 'body', int(mj.mjtObj.mjOBJ_GEOM): 'geom'}
    for i in range(m.nsensor):
        t = s.add_sensor(); t.name = m.sensor(i).name; t.type = mj.mjtSensor(int(m.sensor_type[i])); t.objtype = mj.mjtObj(int(m.sensor_objtype[i])); t.objname = getattr(m, objn[int(m.sensor_objtype[i])])(int(m.sensor_objid[i])).name
        if m.sensor_refid[i] >= 0 and int(m.sensor_reftype[i]) in objn: t.reftype = mj.mjtObj(int(m.sensor_reftype[i])); t.refname = getattr(m, objn[int(m.sensor_reftype[i])])(int(m.sensor_refid[i])).name

    def pair(a, b, dim, fr, solref, solimp, margin=0., gap=0.):
        p = s.add_pair(); p.geomname1, p.geomname2, p.condim, p.margin, p.gap = a, b, dim, margin, gap; p.friction, p.solref, p.solimp = fr, solref, solimp
    for i in range(m.npair): pair(m.geom(m.pair_geom1[i]).name, m.geom(m.pair_geom2[i]).name, int(m.pair_dim[i]), m.pair_friction[i], m.pair_solref[i], m.pair_solimp[i], m.pair_margin[i], m.pair_gap[i])
    si = [.9, .95, .001, .5, 2]; body = [m.geom(i).name for i in range(m.ngeom) if m.geom(i).name.startswith('m1_')]; world = ['floor']
    for i, (x, y, hx, hy, top, yaw) in enumerate(tables):
        g = s.worldbody.add_geom(); g.name = f'table{i}'; g.type = mj.mjtGeom.mjGEOM_BOX; g.size = [hx, hy, top / 2]; g.pos = [x, y, top / 2]; g.quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]; g.contype = g.conaffinity = 0; g.rgba = [.55, .42, .3, 1]; world.append(g.name)
        for b in body: pair(b, g.name, 3, [.8, .8, .005, 0, 0], [.01, 1], si)
    if box is not None:
        size, mass, mu = box; b = s.worldbody.add_body(); b.name = 'box'; b.pos = [0, 0, 5]; b.explicitinertial = True; b.ipos = [0, 0, 0]; b.iquat = [1, 0, 0, 0]; b.mass = mass; b.inertia = [mass / 3 * (size[j] ** 2 + size[k] ** 2) for j, k in ((1, 2), (0, 2), (0, 1))]
        q = b.add_joint(); q.name = 'box'; q.type = J.mjJNT_FREE; g = b.add_geom(); g.name = 'box'; g.type = mj.mjtGeom.mjGEOM_BOX; g.size = size; g.contype = g.conaffinity = 0; g.rgba = [.85, .55, .2, 1]
        for w in world: pair(w, 'box', 3, [.6, .6, .005, 0, 0], [.01, 1], si)
        # The robot's collision hand is a round capsule, which touches a flat box in one point and walks over it. The rubber hand has a flat palm:
        # a plate with the same reach takes its place for the box only.
        for side, h in zip((-1, 1), HANDS):
            i = m.geom(h).id; g = B[m.geom_bodyid[i]].add_geom(); g.name = h + '_palm'; g.type = mj.mjtGeom.mjGEOM_BOX; g.size = [.045, .01, .03]; g.pos = m.geom_pos[i] + [0, side * .025, 0]; g.contype = g.conaffinity = 0; g.mass = 0.; g.rgba = [.2, .2, .2, 1]
            pair(g.name, 'box', 4, [mu, mu, .005, 0, 0], [.01, 1], si)
        for h in body:
            if h not in HANDS: pair(h, 'box', 3, [mu, mu, .005, 0, 0], [.01, 1], si)
    k = s.add_key(); k.name = 'knees_bent'; k.qpos = np.concatenate([m.key('knees_bent').qpos, [0, 0, 5, 1, 0, 0, 0] if box is not None else []])
    if edit: edit(s, B, pair, world, body)
    return s.compile()


class World(L.Walkers):
    """Walkers whose models also hold one box and the tables. q and v show the robot only; box pose is in `box`."""

    def __init__(self, z, meta, scenes, threads):
        super().__init__(z, meta, 1, threads); mj = self.mj; base = self.m; self.n = n = len(scenes); w = [i for i, k in enumerate(self.names) if 'wrist' in k]
        base.actuator_gainprm[w, 0] = WRIST_KP; base.actuator_biasprm[w, 1] = -WRIST_KP; base.dof_damping[np.array(w) + 6] = WRIST_KD; self.kp = self.kp.copy(); self.kp[w] = WRIST_KP
        self.models = [rebuild(base, s['box'], s['tables']) for s in scenes]; self.m = self.models[0]; self.data = [mj.MjData(self.m) for _ in range(threads)]
        assert self.m.nq == 43 and self.m.sensor_adr.tolist() == base.sensor_adr.tolist()
        self.force = np.zeros((n, ACT), np.float32); self.x = np.tile(self.m.qpos0, (n, 1)); self.xv = np.zeros((n, self.m.nv)); self.s = np.zeros((n, self.m.nsensordata)); self.q, self.v = self.x[:, :36], self.xv[:, :35]; self.box = self.x[:, 36:]

    def step(self, target, nstep=L.SUBSTEPS):
        st = np.concatenate([np.zeros((self.n, 1)), self.x, self.xv], 1); nq = self.x.shape[1]
        out, sd = self.ro.rollout(self.models, self.data, st, np.asarray(target, np.float64)[:, None], nstep=nstep, skip_checks=False, persistent_pool=True)
        self.target = np.array(target); y = out[:, -1]; bad = ~np.isfinite(y).all(1) | (np.abs(y[:, 1 + nq:]).max(1) > 200); self.x[:], self.xv[:], self.s = y[:, 1:1 + nq], y[:, 1 + nq:], sd[:, -1].copy(); return bad


# ---- operator ---------------------------------------------------------------------------------------------------
yaw_of = lambda q: math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
rot2 = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


class Arms:
    """Joint targets of both arms for given hand positions, hand direction and hand forces.
    While reaching, the measured body posture enters the kinematics, so the hands find the box although the robot sways.
    While holding, the commanded posture is used instead: chasing the sway with a box in the hands makes it swing."""

    FLARE = .06                           # elbow this far outside the hand (m)

    def __init__(self, W, i):
        self.mj, self.m, self.d = W.mj, W.models[i], W.mj.MjData(W.models[i]); m = self.m; self.kp = W.kp[ARM]; self.qdef = W.qdef.copy(); self.lo, self.hi = W.lo[ARM] + .02, W.hi[ARM] - .02; self.rest = W.qdef[ARM].copy()
        self.g = [m.geom(h).id for h in HANDS]; self.b = [m.geom_bodyid[g] for g in self.g]; self.e = [m.body(k + '_elbow_link').id for k in ('left', 'right')]; self.error = np.ones(2); self.cmd = self.rest.copy(); self.out = self.rest.copy()

    def nominal(self, dq, lean, h):
        """State of a robot standing exactly in the commanded squat, at the origin and heading along x."""
        x = np.zeros(self.m.nq); x[2] = h; x[3], x[5] = math.cos(lean / 2), math.sin(lean / 2); x[7:36] = self.qdef + dq
        if len(x) > 36: x[38] = 5; x[39] = 1
        return x

    def where(self, x):
        """Hand positions for the present command in body state x."""
        self.d.qpos[:] = x; self.d.qpos[22:36] = self.cmd; self.mj.mj_kinematics(self.m, self.d); return [self.d.geom_xpos[g].copy() for g in self.g]

    def actual(self, x):
        self.d.qpos[:] = x; self.mj.mj_kinematics(self.m, self.d); return [self.d.geom_xpos[g].copy() for g in self.g]

    def solve(self, x, pos, axis, force, rate=2., out=None):
        """out: horizontal unit vector to the robot's left; when given, the spare joint of each arm keeps the elbow outside the thigh."""
       
        mj, m, d = self.mj, self.m, self.d; d.qpos[:] = x; d.qvel[:] = 0; jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); q = self.cmd.copy(); self.error = [0., 0.]
        for it in range(4):
            d.qpos[22:36] = q; mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
            for k in (0, 1):
                s = slice(7 * k, 7 * k + 7); c = slice(21 + 7 * k, 28 + 7 * k); p = d.geom_xpos[self.g[k]]; B = d.xmat[self.b[k]].reshape(3, 3); A = axis[k]
                w = .5 * sum(np.cross(B[:, j], A[:, j]) for j in range(3)) if A.ndim == 2 else np.cross(B[:, 0], A)   # a full frame also stops the hand from rolling along the box
                mj.mj_jac(m, d, jp, jr, p, self.b[k]); e = np.concatenate([pos[k] - p, .12 * w]); Jm = np.concatenate([jp[:, c], .12 * jr[:, c]]); self.error[k] = float(np.linalg.norm(e[:3]))
                e[:3] *= min(1., .08 / (np.linalg.norm(e[:3]) + 1e-9))
                if out is not None:
                    u = out if k == 0 else -out; el = d.xpos[self.e[k]]; mj.mj_jac(m, d, jp, None, el, self.e[k]); e = np.append(e, .25 * np.clip((p - el) @ u + self.FLARE, 0, .08)); Jm = np.vstack([Jm, .25 * (u @ jp[:, c])])
                inv = np.linalg.solve(Jm.T @ Jm + 1e-3 * np.eye(7), np.eye(7)); q[s] = np.clip(q[s] + inv @ (Jm.T @ e + 1e-3 * .3 * (self.rest[s] - q[s])), self.lo[s], self.hi[s])
        self.cmd += np.clip(q - self.cmd, -rate * DT, rate * DT)
        d.qpos[22:36] = self.cmd; mj.mj_forward(m, d); ff = d.qfrc_bias[21:35].copy()   # own weight, plus the force the hands must apply
        for k in (0, 1): mj.mj_jac(m, d, jp, jr, d.geom_xpos[self.g[k]], self.b[k]); ff[7 * k:7 * k + 7] += jp[:, 21 + 7 * k:28 + 7 * k].T @ force[k]
        self.out = np.clip(self.cmd + np.clip(ff / self.kp, -.6, .6), self.lo, self.hi); return self.out


def arm_shift(A, table, h):
    """How far the arms at A.cmd move the balance point forward of the arms at rest: (shift m, hand x m, balance height m, robot mass kg)."""
    m, d = A.m, A.d; dq, _, lean = H.lookup(table, [h]); x = A.nominal(dq[0], float(lean[0]), h); n = m.nbody - (m.nq > 36); M = m.body_mass[1:n]; T = M.sum(); c = []
    for q in (A.rest, A.cmd): x[22:36] = q; d.qpos[:] = x; A.mj.mj_kinematics(m, d); A.mj.mj_comPos(m, d); c.append(M @ d.xipos[1:n] / T)
    return c[1][0] - c[0][0], .5 * (d.geom_xpos[A.g[0]][0] + d.geom_xpos[A.g[1]][0]), c[1][2], T


def lean_for(shift, hx, hc, T, load): return LEAN_BACK * (shift * T + load * hx) / (T + load) / hc


class Operator:
    """approach -> align -> squat -> reach -> squeeze -> lift -> rise -> carry -> align -> lower -> release -> retreat"""
    UP = .02                              # hands this far above the box centre, so that it hangs upright instead of turning over
    HOLD = -.06                          # height of the held box centre above the pelvis (m): forearms level, wrists nearly straight
    PITCH = (.5, .28)                    # downward pitch of the hand (rad) for a box on the floor / on a table; kept until release, so the wrist only takes the difference to the forearm
    BRAKE = .3                           # s of coasting that a stop has to allow for
    BOW = .08                             # extra hip flexion in a deep squat (rad)
    FREE = .07                           # height gained by the arms before the legs take over (m)
    CLEAR = .10                          # hand height above the pelvis while getting ready (m)
    PRESS = .03                          # the hands go at most this far below a box that has stopped sinking (m)
    EDGE = .31                           # pelvis stays this far from the near face of a box on a table (toes 0.13 m, plus a step)
    LEAST = .25                          # smallest velocity command (m/s, rad/s) the walker answers reliably
    NEAR, CLOSE = .8, .06                 # first waypoint in front of the box; hand clearance before the squeeze (m)

    def __init__(self, W, i, scene):
        self.W, self.i, self.scene, self.arms = W, i, scene, Arms(W, i); self.table = H.pose_table(W.names); self.phase, self.t0, self.t = 'approach', 0, 0; self.h = H.H0; self.v = np.zeros(3); self.squeeze = 0.; self.settle = 0; self.hold = None; self.log = {}
        self.size = np.array(scene['box'][0]); self.mass = scene['box'][1] * scene.get('mass_guess', 1.); self.noise = np.random.default_rng(i); self.w = 0.; self.fail = None; self.grip = None; self.bias = np.zeros(2); self.tries = 0; self.corr = np.zeros((2, 3)); self.miss = 1.; self.over = False; self.late = 0.; self.shift = np.zeros(2); self.again = 0; self.slow = np.zeros(30); self.clear = False; self.lean = 0.; self.goal_lean = 0.; self.down_t = 0; self.vel = np.zeros(2); self.landed = False; self.hung = 0; self.lost = self.losses = 0; self.high = 1.; self.turn = 0.; self.bend = 0.; self.post = None; self.away = False; self.flip = False; self.zs = np.full(10, np.inf); self.up = self.UP
        x = self.arms.nominal(0., 0., H.H0); c, k = math.cos(.3), math.sin(.3); ax = np.array([[c, 0, k], [0, 1, 0], [-k, 0, c]])   # elbows at the sides, forearms forward, palms facing: beside the box and above any table top all the way down
        for _ in range(60): self.arms.solve(x, [np.array([.28, s_ * .31, H.H0 + self.CLEAR]) for s_ in (1, -1)], [ax, ax], [np.zeros(3)] * 2, rate=20.)
        self.ready = self.arms.cmd.copy(); self.ready_error = max(self.arms.error); self.arms.cmd = self.arms.rest.copy()

    def see(self, b):
        """Box pose as the operator knows it: exact, or with a fixed error and jitter (scene['sense'] = x, y, z error in m, yaw error in rad, jitter in m)."""
        e = self.scene.get('sense')
        if e is None: return b
        y = e[3]; c, s_ = math.cos(y / 2), math.sin(y / 2); w, x, yy, z = b[3:7]; o = b.copy(); o[:3] += np.array(e[:3]) + self.noise.normal(0, e[4], 3); o[3:7] = (c * w - s_ * z, c * x - s_ * yy, c * yy + s_ * x, c * z + s_ * w); return o

    def body(self):
        """Commanded squat, corrected by the slow part of what the trunk really does (0.6 s filter: posture yes, swaying no)."""
        dq, _, lean = H.lookup(self.table, [self.h]); return self.arms.nominal(dq[0] + self.slow[1:], float(lean[0]) - self.lean + self.slow[0], self.h)

    def balance(self, box):
        """Backward lean (rad, about the ankles) that returns the balance point which arms and box move forward."""
        if self.t % 5 == 0: self.goal_lean = lean_for(*arm_shift(self.arms, self.table, self.h), self.mass * self.squeeze) if box else 0.
        self.lean += float(np.clip(self.goal_lean - self.lean, -.15 * DT, .15 * DT))

    def follow(self):
        self.vel += .1 * (self.W.v[self.i, :2] - self.vel)   # one step cycle is about 0.7 s; the walker coasts on after a stop
        dq, _, lean = H.lookup(self.table, [self.h]); q = self.W.q[self.i]; e = np.zeros(30); e[0] = math.asin(np.clip(2 * (q[3] * q[5] - q[6] * q[4]), -1, 1)) - lean[0] + self.lean; e[13:16] = q[19:22] - self.W.qdef[12:15] - dq[0][12:15]; self.slow += DT / .6 * (np.clip(e, -.35, .35) - self.slow)

    def go(self, name): self.log[self.phase] = self.t; self.phase, self.t0 = name, self.t

    def drive(self, goal, yaw, tol=(.03, .05), vmax=(.5, .25, .6)):
        """Velocity command towards a floor position; True once there. Commands below the walker's dead zone are raised."""
        q = self.W.q[self.i]; a = yaw_of(q[3:7]); e = rot2(-a) @ (np.asarray(goal) - q[:2] - self.BRAKE * self.vel); ea = wrap(yaw - a); v = np.zeros(3); k = 1.8 if self.settle else 1.; tol = (k * tol[0], k * tol[1])   # hysteresis: the pelvis sways a few cm
        if np.linalg.norm(e) > tol[0]: v[:2] = np.clip(1.2 * e, (-.3, -vmax[1]), vmax[:2]); s = np.abs(v[:2]).max(); v[:2] *= max(1., self.LEAST / s)
        if abs(ea) > tol[1]: v[2] = np.clip(1.5 * ea, -vmax[2], vmax[2]); v[2] *= max(1., self.LEAST / abs(v[2]))
        self.v = v; return not v.any()

    @staticmethod
    def crouch_for(z):
        """Pelvis height that puts the shoulders 0.16 m (floor) to 0.26 m (high table) above the box centre: no deeper than needed, since only an upright robot can step."""
        return float(np.interp(z + np.interp(z, (.15, .5), (.16, .26)), (.50, .54, .74, 1.05), (.30, .35, .50, H.H0)))

    def stand_x(self, z):
        """Pelvis-to-box distance: the box (and the table edge in front of it) stays clear of the knees."""
        return float(np.interp(self.crouch_for(z), (.3, .5, .65, H.H0), (.34, .29, .25, .22))) + self.size[0]

    @staticmethod
    def knees(h): return float(np.interp(h, (.35, .5, .6, .7), (.40, .34, .28, .22)))   # the back of a held box stays this far from the pelvis, in front of the knees

    @staticmethod
    def back(h): return float(np.interp(h, (.3, .5, .7, H.H0), (.11, .10, .04, 0)))   # how far the pelvis moves back while squatting

    def place_x(self, z):
        """Pelvis-to-goal distance before lowering: the pelvis moves back while squatting, the feet stay clear of a table."""
        h = self.crouch_for(z); x = max(self.stand_x(z), self.size[0] + self.knees(h) - .02) - self.back(h)
        return max(x, self.size[0] + (self.EDGE if z - self.size[2] > .05 else .2))

    def hands(self, box, yaw, gap, back=.02):
        """Hand positions beside a box pose: gap > 0 outside the faces, 0 touching."""
        R = np.eye(3); R[:2, :2] = rot2(yaw); r = .035
        return [box + R @ np.array([-back, s * (self.size[1] + r + gap), self.up]) for s in (1, -1)], R

    def step(self):
        W, i, t = self.W, self.i, self.t; self.follow(); q = W.q[i]; bx = self.see(W.box[i]); box, byaw = bx[:3].copy(), yaw_of(bx[3:7]); s = self.scene; T = (t - self.t0) * DT; ph = self.phase; a = yaw_of(q[3:7]); self.v = np.zeros(3)
        if self.flip: byaw = wrap(byaw + math.pi)
        if ph in ('rise', 'carry', 'place', 'lower'):   # a box that is no longer between the hands is fetched again, from the side the robot is on
            h = self.arms.actual(W.x[i]); self.lost = self.lost + 1 if np.linalg.norm(box - .5 * (h[0] + h[1])) > .17 else 0
            if self.lost > 10:
                self.lost = 0; self.losses += 1; self.squeeze = 0.; self.grip = None; self.tries = self.again = self.settle = 0; self.turn = 0.; self.bias[:] = 0; self.shift[:] = 0; self.clear = self.over = False; self.down_t = 0
                flat = 1 - 2 * (bx[4] ** 2 + bx[5] ** 2) > .95; away = q[:2] - box[:2]
                if away @ np.array([math.cos(byaw), math.sin(byaw)]) > 0: self.flip = not self.flip; byaw = wrap(byaw + math.pi)
                self.go('retry' if flat and self.losses < 3 else 'done'); ph = self.phase; T = 0.
        fwd = lambda y: np.array([math.cos(y), math.sin(y)]); goal, gyaw = np.array(s['goal'][:3]), s['goal'][3]; force = [np.zeros(3), np.zeros(3)]; pos = None; down = getattr(self, 'down', .5); want = 1.
        if self.grip is None and ph in ('approach', 'align', 'squat'): self.pick_z = box[2]; self.pick = box.copy(); self.byaw = byaw
        y0 = self.byaw; st = self.stand_x(self.pick_z)
        if ph == 'approach':
            want = 0.
            if self.drive(self.pick[:2] - fwd(y0) * self.NEAR, y0, (.10, .12)): self.go('align')
        elif ph == 'align':
            near = self.size[0] + (self.EDGE if self.pick_z - self.size[2] > .05 else .12); off = np.array([-(st - self.back(self.crouch_for(self.pick_z))), 0.]) + self.bias; off[0] = min(off[0], -near)   # feet stay in front of the table
            if T < 1. and self.tries == 0: pass   # raise the arms where there is room
            elif self.drive(self.pick[:2] + rot2(y0) @ off, y0 + self.turn, (.025 + .003 * min(T, 8), .04 + .004 * min(T, 8))): self.settle += 1
            else: self.settle = 0
            if self.settle > 15: self.settle = 0; self.go('squat')
        elif ph in ('squat', 'reach', 'grip'):
            self.goal_h = self.crouch_for(self.pick_z)
            if ph == 'squat' and T > abs(H.H0 - self.goal_h) / H.RATE + .6: self.go('reach')
            if ph == 'reach' and T > 2.1 and self.miss < (.025 if T < 3.3 else .04) and self.high < self.size[2] - .015: self.go('grip')
            off = rot2(-y0) @ (box[:2] - fwd(y0) * st - q[:2])   # how far the pelvis is from where it should be
            if ph == 'reach' and (T > 4.5 or (T > .3 and np.abs(off).max() > .15 and max(self.arms.error) > .03)) and self.tries < 4:   # out of reach: stand up, step closer by what was missing, try again
                self.tries += 1; self.bias = np.clip(self.bias + off, -.25, .25); self.turn = float(np.clip(self.turn + wrap(y0 - a), -.25, .25)); self.go('retry')
            # down beside the box at a distance first, then inwards
            gap = self.CLOSE + .06 * float(np.interp(T, (1.2, 1.6), (1, 0))) if ph == 'reach' else max(0., self.CLOSE * (1 - T / .5)); rise = .12 * float(np.interp(T, (.6, 1.1), (1, 0))) if ph == 'reach' else 0.; c = box
            if self.h > .5 and ph == 'reach': self.drive(self.pick[:2] - fwd(y0) * st, y0, (.05, .08), (.2, .2, .3))   # corrections with the feet while reaching; the squeeze is done standing still
            if ph == 'reach' and T < 1.3: self.late = float(np.clip(off[0] - .05, 0, .035))   # a little short of the box: hold it further back
            tilt = lambda z: float(np.interp(z, (.12, .32), self.PITCH)); pitch = max(tilt(self.pick_z), .35 * tilt(self.pick_z) + .65 * tilt(goal[2]))   # follows the forearm: steep only for the floor
            self.up = float(np.interp(min(self.goal_h, self.crouch_for(goal[2])), (.35, .5), (min(.055, self.size[2] - .04), self.UP)))   # deep down the elbows meet the thighs: hold a low box nearer its top, also when it is only the goal that is low
            if ph != 'squat': pos, R = self.hands(np.array([c[0], c[1], max(c[2], .07) + rise]), byaw, gap, .02 + self.late); down = self.down = pitch
            if ph in ('reach', 'grip') and pos is not None:   # soft wrists sag: correct the measured hand position, not the commanded one
                if ph == 'reach' and T > 1.6:
                    got = self.arms.actual(W.x[i]); e = np.array(pos) - got; self.high += .1 * (max(g[2] for g in got) - box[2] - self.high); self.corr = np.clip(self.corr + 1.5 * DT * e, -.08, .08); self.ebar += .1 * (e - self.ebar); self.miss = float(np.linalg.norm(self.ebar * (1, 1, .4), axis=1).max())   # height matters less: above the centre the box still hangs
                pos = [p + c_ for p, c_ in zip(pos, self.corr)]
            else: self.corr[:] = 0; self.miss = .1; self.ebar = np.full((2, 3), .1); self.high = self.size[2]
            if ph == 'grip':
                self.squeeze = min(1., max(0., T - .5) / .5)
                if T > 1.3:
                    p = self.arms.where(self.body()); self.grip = ((p[0] + p[1]) / 2 + [.02 + self.late, 0, -self.up], math.atan2(p[1][0] - p[0][0], p[0][1] - p[1][1])); self.rel = self.grip[0].copy(); self.gy = self.grip[1]; self.go('lift')
        elif ph == 'retry':
            if T > .8: self.goal_h = H.H0
            if self.h > H.H0 - .01 and T > 1.5: self.byaw = byaw; self.pick = box.copy(); self.go('align' if self.tries else 'approach')
        elif ph in ('lift', 'rise', 'carry', 'place', 'lower'):
            z_c = lambda h: h + self.HOLD + .07 * float(np.interp(self.down, (self.PITCH[1], self.PITCH[0]), (1, 0)) * np.interp(h, (.55, .7), (0, 1)))   # box centre above the pelvis when held; higher when the hands are level, so that the forearms are too
            if ph == 'lift':
                # just clear of the support and out past the knees; then the legs do the lifting, so the arms stay long and the wrists straight
                top = self.grip[0][2] + self.FREE; self.rel[2] = min(top, self.grip[0][2] + .1 * min(T, .5) + .25 * max(0., T - .5)); self.rel[0] += np.clip(max(self.rel[0], self.size[0] + float(np.interp(self.crouch_for(self.pick_z), (.4, .55), (.40, .33)))) - self.rel[0], 0, .15 * DT)   # past the knees
                if self.rel[2] >= top and T > .8: self.go('rise')
            if ph == 'rise':
                self.goal_h = H.H0; up = (self.h - self.crouch_for(self.pick_z)) / max(1e-6, H.H0 - self.crouch_for(self.pick_z) + 1e-6); self.rel[2] += np.clip(max(self.rel[2], z_c(self.h)) - self.rel[2], -.35 * DT, .35 * DT)
                near = self.size[0] + self.knees(self.h); self.rel[0] += np.clip(near - self.rel[0], -.12 * DT, .12 * DT)   # past the knees, then to the chest
                if self.h > H.H0 - .01 and T > 1.5 and abs(self.rel[0] - .22 - self.size[0]) < .01: self.go('carry')
            if ph == 'carry' and not self.clear:   # straight back from the table before turning
                self.clear = self.pick_z - self.size[2] < .05 or self.drive(self.pick[:2] - fwd(y0) * .85, y0, (.12, .15), (.3, .2, .4)) or T > 8
            elif ph == 'carry':
                if self.drive(goal[:2] - fwd(gyaw) * self.NEAR, gyaw, (.10, .10), (.4, .2, .5)): self.go('place')
            if ph == 'place' and self.h < H.H0 - .01: self.settle = 0; self.rel[2] += np.clip(z_c(self.h) - self.rel[2], -.35 * DT, .35 * DT)   # standing up again after a lowering that missed
            elif ph == 'place':
                self.rel[2] += np.clip(max(z_c(self.h), goal[2] + .13) - self.rel[2], -.2 * DT, .2 * DT)   # over the edge of a high table
                near = self.size[0] + self.knees(self.h); self.rel[0] += np.clip(near - self.rel[0], -.12 * DT, .12 * DT)
                if self.drive(goal[:2] - fwd(gyaw) * self.place_x(goal[2]) + rot2(gyaw) @ self.shift, gyaw, (.03 + .004 * min(T, 8), .04 + .01 * min(T, 8)), (.3, .2, .4)): self.settle += 1
                else: self.settle = 0
                if self.settle > 15: self.go('lower')
            if ph == 'lower':
                self.goal_h = self.crouch_for(goal[2]); e = rot2(-a) @ (goal[:2] - box[:2]); sx = max(self.stand_x(goal[2]), self.size[0] + self.knees(self.goal_h) - .02); m = rot2(-gyaw) @ (goal[:2] - fwd(gyaw) * sx - q[:2])
                if abs(self.h - self.goal_h) < .01 and .5 < T < 7 and not self.over and self.again < 3 and np.abs(m).max() > .16: self.again += 1; self.shift = np.clip(self.shift + m, -.12, .12); self.settle = 0; self.go('place')   # the arms take up what the feet missed: steer the measured box, slowly, to its place
                self.rel[0] = np.clip(self.rel[0] + np.clip(.8 * e[0], -.08, .08) * DT, max(sx - .12, self.size[0] + self.knees(self.h)), sx + .05); self.rel[1] = np.clip(self.rel[1] + np.clip(.8 * e[1], -.08, .08) * DT, -.12, .12); self.gy = float(np.clip(self.gy + np.clip(.8 * wrap(gyaw - byaw), -.15, .15) * DT, -.35, .35))
                if self.h > .5: self.drive(goal[:2] - fwd(gyaw) * max(self.size[0] + self.knees(self.h) + .04, self.place_x(goal[2])), gyaw, (.05, .08), (.2, .2, .3))
                self.over |= np.linalg.norm(e) < (.035 if T < 3 else .07) or T > 5; low = abs(self.h - self.goal_h) < .01; self.zs = np.roll(self.zs, 1); self.zs[0] = box[2]
                zt = min(self.rel[2], max(goal[2] - .10, box[2] - (self.PRESS if box[2] < goal[2] + .04 else .12))) if self.over and low else max(goal[2] + .08, z_c(self.h)); self.rel[2] += np.clip(zt - self.rel[2], -.2 * DT, .35 * DT)
                # The box is down when it no longer follows the hands. Pressing on would push the robot backwards and drag the box off the edge.
                self.down_t = self.down_t + 1 if self.over and low and box[2] < goal[2] + .05 and self.zs[-1] - box[2] < .004 and self.rel[2] < box[2] - .6 * self.PRESS else 0
                hung = self.over and low and abs(self.zs[-1] - box[2]) < .004 and self.rel[2] < box[2] - .02; self.hung = self.hung + 1 if hung and self.down_t == 0 else max(0, self.hung - 1)   # stuck a little above the floor, elbows on the thighs: bow a bit more, in the end let it drop
                if self.down_t > 5: self.landed = True; self.go('release')
                elif self.hung > 125 and box[2] < goal[2] + .07: self.go('release')
                elif T > 14: self.go('release')
            self.squeeze = 1.
            if self.phase not in ('lower', 'release'): self.rel[1] += np.clip(-self.rel[1], -.05 * DT, .05 * DT); self.gy += float(np.clip(-self.gy, -.1 * DT, .1 * DT))
            pos, R = self.hands(self.rel, self.gy, 0., .02 + self.late); down = self.down   # the box keeps the pitch it was gripped with
        if ph in ('release', 'retreat'):
            self.squeeze = max(0., 1 - T / .2) if ph == 'release' else 0.; pos, R = self.hands(box, byaw, min(.09, .15 * max(0., T - .2)) if ph == 'release' else .09)
            if ph == 'release' and T > 1.2: self.go('retreat')
            if ph == 'retreat':
                pos = None; want = 0. if T > 2.5 else 1.; self.goal_h = H.H0 if T > 1. else self.h
                if T > 1.: self.v = np.array([-.25, 0, 0]) if T < 4 else np.zeros(3)
                if T > 5.5: self.go('done')
        if ph == 'done':   # stand by; at zero command the walker drifts about 2 cm/s, so the spot is held like every other position
            want = 0.; self.goal_h = H.H0
            if self.post is None: self.post = (q[:2].copy(), a)
            if self.h > H.H0 - .01: self.away = self.drive(*self.post, (.05, .1) if self.away else (.15, .25), (.3, .2, .3)) is False
        if self.phase in ('approach', 'align', 'carry', 'place', 'done'): self.goal_h = H.H0
        r = H.RATE * (.4 if ph in ('rise', 'lower', 'place') else 1.) * DT; self.h += float(np.clip(self.goal_h - self.h, -r, r)); self.w = float(np.clip(self.w + (U.BLEND if want else -U.BLEND), 0, 1))
        if pos is None:   # arms not in use: elbows bent, hands wide of the box
            tgt = self.arms.rest.copy(); ready = ph in ('align', 'squat', 'retreat', 'retry')
            if ready: tgt = self.ready
            self.arms.cmd += np.clip(tgt - self.arms.cmd, -1.5 * DT, 1.5 * DT); self.arms.out = self.arms.cmd.copy()
        else:
            f = self.squeeze * s.get('force', 45.); load = self.mass * 9.81 / 2 * (self.phase in ('lift', 'rise', 'carry', 'place', 'lower')) ; n = R[:, 1]
            force = [-n * f + [0, 0, load], n * f + [0, 0, load]]; ax = R @ np.array([[math.cos(down), 0, math.sin(down)], [0, 1, 0], [-math.sin(down), 0, math.cos(down)]]); self.arms.solve(self.body() if self.phase in ('lift', 'rise', 'carry', 'place', 'lower') else W.x[i], pos, [ax, ax], force, out=R[:, 1] if self.h < .5 else None)
        deep = (self.phase in ('squat', 'reach', 'grip') or self.phase == 'lower') and self.goal_h < .4   # the walker squats with the trunk about 12 deg too upright, which leaves the hands short of the floor
        self.bend += float(np.clip((self.BOW + .08 * min(1., self.hung / 75)) * np.clip((.55 - self.h) / .15, 0, 1) * deep - self.bend, -.25 * DT, .25 * DT)); self.balance(self.phase in ('lift', 'rise', 'carry', 'place', 'lower')); self.t += 1; return self.arms.out


# ---- simulation -------------------------------------------------------------------------------------------------
class Task:
    STILL = False   # stop the gait clock while no motion is wanted

    def __init__(self, z, meta, params, norm, scenes, threads=1):
        self.W = W = World(z, meta, scenes, threads); self.E = L.PushEnv(W, 1); self.pol = L.np_policy(params, norm); self.mean = norm['mean_state']; self.scenes = scenes; self.table = H.pose_table(W.names); self.ankle = [i for i, k in enumerate(W.names) if 'ankle_pitch' in k]; self.hip = [i for i, k in enumerate(W.names) if 'hip_pitch' in k]; n = W.n; E = self.E
        W.x[:, :36] = W.m.qpos0[:36] if W.m.nkey == 0 else W.m.key_qpos[0][:36]; W.x[:, 7:36] = W.qdef; W.x[:, 2] = .765; W.xv[:] = 0
        for i, s in enumerate(scenes): W.x[i, :2] = s['start'][:2]; W.x[i, 3:7] = (math.cos(s['start'][2] / 2), 0, 0, math.sin(s['start'][2] / 2)); b = s['box_pose']; W.box[i] = (*b[:3], math.cos(b[3] / 2), 0, 0, math.sin(b[3] / 2))
        E.last[:] = 0; E.ph[:] = (0, np.pi); E.dph[:] = meta['phase_dt']; E.next[:] = 10 ** 9; self.op = [Operator(W, i, s) for i, s in enumerate(scenes)]; self.dead = np.zeros(n, bool); W.step(np.tile(W.qdef, (n, 1)), 1)

    def step(self):
        W, E = self.W, self.E; arm = np.stack([o.step() for o in self.op]); h = np.array([o.h for o in self.op]); w = np.array([o.w for o in self.op]); E.cmd[:] = np.stack([o.v for o in self.op]) * np.clip((h - .45) / .1, 0, 1)[:, None]
        dq, tgt, lean = H.lookup(self.table, h); back = np.array([o.lean for o in self.op], np.float32); bend = np.array([o.bend for o in self.op], np.float32)
        for x in (dq, tgt): x[:, self.ankle] += back[:, None]; x[:, self.hip] -= bend[:, None]
        lean = lean - back + bend; a = self.pol(H.view(E.observe(0.)[0], dq, lean, w, self.mean, h)); a[:, ARM] = w[:, None] * (arm - W.qdef[ARM]) / .5 + (1 - w[:, None]) * a[:, ARM]
        bad = W.step(np.clip(W.qdef + tgt + .5 * a, W.lo, W.hi)); E.last = a.astype(np.float32); self.clock(); E.ph = np.fmod(E.ph + E.dph + np.pi, L.TWO_PI) - np.pi
        for i, (o, s) in enumerate(zip(self.op, self.scenes)):
            if 'push' in s and o.phase == 'carry' and o.t - o.t0 == 60: W.xv[i, :2] += s['push']
        self.dead |= bad | (W.rot()[:, 2, 2] < .45) | (W.q[:, 2] < np.minimum(.42, h - .12)); return self.dead


    def clock(self):
        """The walker steps in time with a clock and marches on the spot at zero command, drifting a few cm/s. With the clock held where one foot
        would be at the top of its swing it stands on both feet instead. A command, a shove or a stumble starts the clock again."""
        if not self.STILL: return
        W, E = self.W, self.E; rate = self.rate = getattr(self, 'rate', E.dph.copy()); move = np.abs(E.cmd).max(1) > 1e-6; speed = np.linalg.norm(W.v[:, :2], axis=1); turn = np.linalg.norm(W.v[:, 3:5], axis=1)
        self.calm = np.where(move | (speed > .4) | (turn > 2.5), 0, getattr(self, 'calm', np.zeros(W.n, int)) + 1); top = np.abs(np.sin(E.ph[:, 0])) < .13
        hold = (E.dph[:, 0] == 0) | (top & (self.calm > 15) & (speed < .25)); E.dph[:, 0] = np.where(hold & (self.calm > 0), 0., rate[:, 0])


def scene(pick_top, place_top, size=(.10, .13, .10), mass=1., mu=.8, start=(0., 0., 0.), box_xy=(2., 0.), box_yaw=0., goal_xy=(2., 2.5), goal_yaw=0., force=45.):
    """A box near the front edge of a table (or on the floor when top = 0) and a second place to put it."""
    t = []
    for (x, y), a, top in ((box_xy, box_yaw, pick_top), (goal_xy, goal_yaw, place_top)):
        k = .15 - size[0] - .01; t.append((x + k * math.cos(a), y + k * math.sin(a), .15, .25, top, a) if top > 0 else (60. + len(t), 0., .1, .1, .1, 0.))
    return dict(box=(size, mass, mu), tables=t, start=start, box_pose=(*box_xy, pick_top + size[2] + .001, box_yaw), goal=(*goal_xy, place_top + size[2], goal_yaw), force=force)


# ---- fine-tuning the walker for the loads of this task ------------------------------------------------------------
def arm_bank(W, table, n=1500, seed=0):
    """Arm joint targets that hold or approach a box, for random squat heights: (pelvis height, 14 targets, arm_shift)."""
    r = np.random.default_rng(seed); A = Arms(W, 0); hs, qs, sh = [], [], []
    while len(hs) < n:
        h = r.choice([H.H0, r.uniform(.3, H.H0)]); dq, _, lean = H.lookup(table, [h]); x = A.nominal(dq[0], float(lean[0]), h); A.cmd = A.rest.copy()
        c = np.array([r.uniform(.24, .50), r.uniform(-.04, .04), r.uniform(max(.08, h - .35), min(h + .25, 1.))]); w = r.uniform(.12, .26); down = r.uniform(.1, .9); ax = np.array([math.cos(down), 0, -math.sin(down)])
        for _ in range(12): A.solve(x, [c + [0, w, 0], c - [0, w, 0]], [ax, ax], [np.zeros(3)] * 2, rate=20.)
        if max(A.error) < .03: hs.append(h); qs.append(A.cmd.copy()); sh.append(arm_shift(A, table, h))
    return np.array(hs), np.array(qs), np.array(sh)


class BoxArms(U.ArmCommand):
    """HM2's random arm commands, but 60% of the poses are box poses that fit the present pelvis height."""
    env = None
    def reset(self, m):
        super().reset(m)
        if not hasattr(self, 'lean'): self.lean = np.zeros(len(m)); self.goal_lean = np.zeros(len(m))
        self.lean[m] = 0.; self.goal_lean[m] = 0.

    def step(self):
        new = np.flatnonzero((self.move <= 0) & (self.hold <= 0)); r = self.r; k = len(new)
        if k:
            t = self.sample(k); box = np.flatnonzero(r.random(k) < .6); hs, qs, sh = self.bank; self.env.reload(new[r.random(k) < .5]); self.goal_lean[new] = 0.
            for j in box:
                b = r.choice(np.argsort(np.abs(hs - self.env.goal_h[new[j]]) + .05 * r.random(len(hs)))[:60]); t[j] = qs[b] + r.normal(0, .04, 14); w = self.env.extra(new[j])
                if w > 0: self.goal_lean[new[j]] = lean_for(*sh[b], w * r.uniform(.8, 1.2))   # the operator knows the weight only roughly
            T = r.integers(40, 90, k); self.inc[new] = (np.clip(t, self.lo, self.hi) - self.cur[new]) / T[:, None]; self.move[new] = T; self.hold[new] = np.where(r.random(k) < .5, r.integers(100, 300, k), 0)
        self.lean += np.clip(self.goal_lean - self.lean, -.15 * DT, .15 * DT); go = self.move > 0; self.cur[go] += self.inc[go]; self.move[go] -= 1; self.hold[~go] -= 1; return self.cur


class LoadEnv(H.HeightEnv):
    """HM3b plus: box poses, up to 1.25 kg in each hand that appears and disappears, and both feet planted when no motion is commanded."""

    def __init__(self, W, norm, seed=0, payload=1.25):
        import mujoco as mj
        r = np.random.default_rng(seed + 5); w = [i for i, k in enumerate(W.names) if 'wrist' in k]; W.kp = W.kp.copy(); W.kp[w] = WRIST_KP; self.pool = list({id(m): m for m in W.models}.values()); hand = [W.m.body(k + '_wrist_yaw_link').id for k in ('left', 'right')]
        self.anchor = np.zeros((W.n, 2)); self.rest = np.zeros(W.n, bool)
        super().__init__(W, norm, seed, precise=True); self.depth = 1.   # adds HM2's 0-0.5 kg per hand
        nominal = W.m.body_mass[hand[0]]; self.load = {}
        for i, m in enumerate(self.pool):
            m.actuator_gainprm[w, 0] = WRIST_KP; m.actuator_biasprm[w, 1] = -WRIST_KP; m.dof_damping[np.array(w) + 6] = WRIST_KD
            if m is not W.m and i % 4: m.body_mass[hand] += r.uniform(.2, payload) * r.uniform(.9, 1.1, 2); mj.mj_setConst(m, mj.MjData(m)); self.load[id(m)] = float(m.body_mass[hand].sum() - 2 * nominal)
            else: self.load[id(m)] = 0.
        a = BoxArms(W, W.n, seed + 1); a.ratio = 1.; a.env = self; a.bank = arm_bank(W, self.table, seed=seed); a.reset(np.ones(W.n, bool)); self.arms = a

    def extra(self, i): return self.load[id(self.W.models[i])]

    def follow(self):
        super().follow(); a = getattr(self.arms, 'lean', None)
        if a is None: return
        i = [k for k, n in enumerate(self.W.names) if 'ankle_pitch' in n]; self.dq[:, i] += a[:, None]; self.lean = (self.lean - a).astype(np.float32); self.base[:, i] += a[:, None]; self.ref = self.W.qdef + self.dq; self.torso_up = H.torso_up(self.dq, self.lean, self.W.names)

    def reload(self, who):
        for i in who: self.W.models[i] = self.pool[self.rng.integers(len(self.pool))]

    def extra_reward(self, z):
        r = super().extra_reward(z); W = self.W; f = .5 * (W.sensor('accelerometer_torso')[:, :2] + W.sensor('gyro_torso')[:, :2])   # foot positions, see lateral_push
        rest = (np.linalg.norm(self.cmd, axis=1) < .01) & (np.linalg.norm(self.goal_cmd, axis=1) < .01) & (self.since >= self.window) & (self.cmd_t > 20)   # also while squatting: that is when the feet creep; new = rest & ~self.rest; self.anchor[new] = f[new]; self.rest = rest
        # The parent rewards stepping whenever the pelvis moves, so it marches on the spot; hands need a body that stands still.
        quiet = np.linalg.norm(W.v[:, :2], axis=1) + .3 * np.abs(W.v[:, 5])
        return r - rest * (6. * np.minimum(np.linalg.norm(f - self.anchor, axis=1), .25) + 1.5 * (~self.con).any(1) + 1. * np.minimum(quiet, 1.))


# ---- fixed evaluation -------------------------------------------------------------------------------------------
def scenes(n, seed=31):
    """Boxes of 20-24 x 20-30 x 16-24 cm and 0.3-2 kg on the floor or on 0.2-0.6 m tables, carried 2-3 m to another place."""
    r = np.random.default_rng(seed); out = []
    for i in range(n):
        size = (r.uniform(.10, .12), r.uniform(.10, .15), r.uniform(.08, .12)); top = [0., r.uniform(.2, .6)][i % 2]; place = [r.uniform(.2, .6), 0.][(i // 2) % 2]; m = float(np.interp(i % 8, (0, 7), (.3, 2.)))
        a = r.uniform(-.5, .5); d = r.uniform(1.4, 2.2); ga = a + r.uniform(1.2, 2.6) * r.choice([-1, 1]); g = r.uniform(2., 3.); bx = np.array([d * math.cos(a), d * math.sin(a)]); gx = bx + g * np.array([math.cos(ga), math.sin(ga)])
        out.append(scene(top, place, size, m, r.uniform(.6, 1.), (0., 0., float(r.uniform(-.3, .3))), tuple(bx), a + r.uniform(-.2, .2), tuple(gx), ga + r.uniform(-.3, .3)))
    return out


STRESS = ('none', 'sense', 'mass', 'slippery', 'push')


def stressed(S, kind, seed=5):
    """The same tasks with one assumption broken: box pose seen wrongly (1.5 cm, 3 deg, 3 mm jitter), weight guessed 35% wrong, friction 0.35-0.5, or a 0.5 m/s shove while carrying."""
    r = np.random.default_rng(seed); out = []
    for s in S:
        s = dict(s); a = r.uniform(-math.pi, math.pi)
        if kind == 'sense': s['sense'] = (.015 * math.cos(a), .015 * math.sin(a), r.uniform(-.01, .01), r.choice([-1, 1]) * .052, .003)
        if kind == 'mass': s['mass_guess'] = r.choice([.65, 1.35])
        if kind == 'slippery': s['box'] = (*s['box'][:2], r.uniform(.35, .5))
        if kind == 'push': s['push'] = (.5 * math.cos(a), .5 * math.sin(a))
        out.append(s)
    return out


def evaluate(z, meta, params, norm, threads, n=24, ticks=3500, seed=31, scene_list=None, watch=None):
    """Success = box within 12 cm of its place, upright on its support and let go, robot stepped back and never fell."""
    S = scene_list or scenes(n, seed); T = Task(z, meta, params, norm, S, threads); n = len(S); lifted = np.zeros(n, bool); dropped = np.zeros(n, bool)
    for t in range(ticks):
        T.step(); held = np.array([o.phase in ('rise', 'carry', 'place') for o in T.op]); z0 = np.array([s['box_pose'][2] for s in S]); up = T.W.box[:, 2] > z0 + .04; lifted |= held & (up | np.array([o.phase == 'carry' and o.lost == 0 and o.t - o.t0 > 25 for o in T.op]))
        gone = held & lifted & (np.linalg.norm(T.W.box[:, :2] - T.W.q[:, :2], axis=1) > .75); dropped |= gone | np.array([o.losses > 0 for o in T.op])
        if watch: watch(t, T)
        for i, o in enumerate(T.op):
            if o.t - o.t0 > 900 and o.phase not in ('done', 'failed'): o.go('done')   # stuck: give up
        if all(o.phase == 'done' for o in T.op): break
    G = np.array([s['goal'] for s in S]); e = np.linalg.norm(T.W.box[:, :2] - G[:, :2], axis=1); ok = (e < .12) & (np.abs(T.W.box[:, 2] - G[:, 2]) < .03) & ~T.dead & lifted; flat = 1 - 2 * (T.W.box[:, 4] ** 2 + T.W.box[:, 5] ** 2) > .95; loose = ok; ok = ok & flat & np.array([o.phase == 'done' and o.log.get('retreat') is not None for o in T.op])
    return dict(episodes=n, success=int(ok.sum()), success_any_side_up=int(loose.sum()), lifted=int(lifted.sum()), dropped=int(dropped.sum()), falls=int(T.dead.sum()), place_error=round(float(np.median(e[ok])), 3) if ok.any() else None,
                rows=[dict(mass=round(S[i]['box'][1], 2), pick=round(S[i]['box_pose'][2] - S[i]['box'][0][2], 2), place=round(G[i, 2] - S[i]['box'][0][2], 2), ok=bool(ok[i]), lifted=bool(lifted[i]), dropped=bool(dropped[i]), upright=bool(flat[i]), fell=bool(T.dead[i]), error=round(float(min(e[i], 9.99)), 2), phase=max(T.op[i].log, key=T.op[i].log.get, default=T.op[i].phase)) for i in range(n)])


class LoadTask(H.HeightTask):
    name = 'CARRY'
    def env(self, W, norm, a): return LoadEnv(W, norm, a.seed)
    def evaluate(self, z, meta, p, norm, threads):
        ev, (bad, s) = super().evaluate(z, meta, p, norm, threads); c = evaluate(z, meta, p, norm, threads); n = c['episodes']
        return dict(carry=c, **ev), (bad, round(s + 2 * (1 - c['success'] / n) + .5 * (1 - c['lifted'] / n), 4))


def video(path, z, meta, params, norm, threads, seed=31, pick=(0, 1), mjb=None, ticks=2600, S=None, size=(960, 540), fast=False):
    """Offscreen replay of whole tasks (MUJOCO_GL=egl). mjb: optional compiled G1 model whose meshes are drawn instead of the collision shapes."""
    import mujoco as mj, subprocess
    S = S or [scenes(48, seed)[i] for i in pick]; q = [[] for _ in S]; ph = [[] for _ in S]
    def watch(t, T):
        if t % 2 == 0:
            for i, o in enumerate(T.op): q[i].append(T.W.x[i].copy()); ph[i].append(o.phase)
    r = evaluate(z, meta, params, norm, threads, ticks=ticks, scene_list=S, watch=watch); w, h = size; gl = mj.GLContext(w, h); gl.make_current()
    base = mj.MjModel.from_binary_path(mjb) if mjb else None
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '25', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
    for i, s in enumerate(S):
        plain = rebuild(L.Walkers(z, meta, 1, 1).m, s['box'], s['tables']); m = base or plain; m.vis.global_.offwidth, m.vis.global_.offheight = w, h; m.vis.quality.offsamples, m.vis.quality.shadowsize = (0, 512) if fast else (4, 2048); m.vis.headlight.ambient[:] = .45; m.vis.headlight.diffuse[:] = .6; d = mj.MjData(m); ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100); mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
        scn = mj.MjvScene(m, 3000); scn.flags[mj.mjtRndFlag.mjRND_SHADOW] = scn.flags[mj.mjtRndFlag.mjRND_REFLECTION] = not fast; opt = mj.MjvOption(); opt.geomgroup[3] = 0; cam = mj.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 3.4, 60, -14; img = np.empty((h, w, 3), np.uint8); view = mj.MjrRect(0, 0, w, h)
        last = next((k for k, p in enumerate(ph[i]) if p == 'done'), len(ph[i])) + 25
        def solid(size, pos, mat, rgba): g = scn.geoms[scn.ngeom]; mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_BOX, np.array(size, float), np.array(pos, float), np.array(mat, float).ravel(), np.array(rgba, np.float32)); scn.ngeom += 1
        for x, p in list(zip(q[i], ph[i]))[:last]:
            d.qpos[:] = x[:m.nq]; mj.mj_kinematics(m, d); mj.mj_comPos(m, d); mj.mj_camlight(m, d); look = .5 * (x[:3] + x[36:39]) if np.linalg.norm(x[:2] - x[36:38]) < 3 else x[:3]; cam.lookat[:] += (np.array([look[0], look[1], .55]) - cam.lookat) * (1 if not cam.lookat.any() else .06)
            mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scn)
            if base is not None:
                R = np.zeros(9); mj.mju_quat2Mat(R, x[39:43]); solid(s['box'][0], x[36:39], R, (.85, .55, .2, 1))
                for a, b, hx, hy, top, yaw in s['tables']: c, n = math.cos(yaw), math.sin(yaw); solid((hx, hy, top / 2), (a, b, top / 2), (c, -n, 0, n, c, 0, 0, 0, 1), (.55, .42, .3, 1))
            mj.mjr_render(view, scn, ctx); mj.mjr_overlay(mj.mjtFont.mjFONT_BIG, mj.mjtGridPos.mjGRID_TOPLEFT, view, p, '', ctx)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, view, f"box {s['box'][1]:.1f} kg   from {s['box_pose'][2] - s['box'][0][2]:.2f} m to {s['goal'][2] - s['box'][0][2]:.2f} m", '', ctx); mj.mjr_readPixels(img, None, view, ctx); ff.stdin.write(img[::-1].tobytes())
        ctx.free()
    ff.stdin.close(); ff.wait(); gl.free(); return r


def main():
    p = U.parser(); p.description = __doc__; p.add_argument('--precise', action='store_true'); p.add_argument('--episodes', type=int, default=48); p.add_argument('--stress', default='none', help='comma list of ' + ', '.join(STRESS) + ', or all'); p.add_argument('--mjb'); p.add_argument('--video', help='also write this mp4 of the first four eval scenes'); p.set_defaults(explore=0., keep=0., start_ratio=1., start_push=1.2, fall_rate=.04, eval_every=10e6); a = p.parse_args()
    if a.command == 'train':
        if not a.out: p.error('train needs --out')
        U.train(a, LoadTask())
    else:
        z, meta = L.load_data(a.data); params, norm = L.load_policy(a.policy); kinds = STRESS if a.stress == 'all' else a.stress.split(',')
        for k in kinds: print('CARRY_EVAL' if k == 'none' else 'CARRY_STRESS_' + k.upper(), json.dumps(evaluate(z, meta, params, norm, a.threads, scene_list=stressed(scenes(a.episodes, 2026), k))), flush=True)
        if a.video:
            try: video(a.video, z, meta, params, norm, a.threads, 2026, range(4), a.mjb); print('CARRY_VIDEO', a.video, flush=True)
            except Exception as e: print('CARRY_VIDEO_FAILED', repr(e), flush=True)   # no graphics here; the numbers above stand


if __name__ == '__main__': main()
