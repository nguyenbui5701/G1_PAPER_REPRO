#!/usr/bin/env python3
"""G1 with Dex3 hands: watch the tasks, drive the robot yourself, or record videos (CPU MuJoCo, no GPU).

  dex.sh list                             names of the tasks
  dex.sh watch  [--case floor_table]      window, the robot works through the tasks by itself
  dex.sh manual [--case table_basket]     window, you are the operator: walking, height, hand and fingers
  dex.sh record [--case all]              mp4 files, no window needed (works over SSH)

Every command takes --video (window modes: also save an mp4), --speed 0.5, --mass 0.4, --mu 0.5, --kind can|bottle|box, --hand left|right,
--pick 0.4, --place 0 (heights in m; pick 0 = floor, place 0 = basket on the floor). --case evalN / floorN is task N of dex.sh eval / eval --floor.

Manual keys: TAB switches between WALK and HAND.
  WALK  W/S vx, A/D vy, J/L yaw, I/K stand up / crouch, X stop
  HAND  W/S hand forward / back, A/D left / right, I/K up / down, J/L tilt down / up, X hand back to the ready position
  O closes and opens the fingers at any time.
  Helpers: G picks the thing up by itself, T puts it down here (basket or table in front and near), H does the whole task, F lets go.
  M next weight, N/B next / previous task, R restart, arrows push, 1/2/3 push strength, Space pause, C camera, Q quit. Mouse: left orbit, right move, wheel zoom.
"""
from __future__ import annotations
import argparse, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lateral_push as L, height as H, carry as C, dex as X, carry_viewer as V

DT = C.DT
SIZE = dict(can=(.033, .033, .06), bottle=(.032, .032, .10), box=(.028, .028, .075))
CASES = {   # name: (pick-up height, put-down height, kind, weight kg, friction, hand, test)
    'floor_table': (0., .5, 'can', .4, .8, 'right', None), 'shelf_table': (.25, .6, 'bottle', .5, .8, 'left', None), 'table_table': (.5, .5, 'box', .4, .8, 'left', None), 'table_basket': (.5, 0., 'can', .35, .8, 'right', None),
    'floor_basket': (0., 0., 'box', .3, .8, 'left', None), 'high_table': (.64, .64, 'bottle', .3, .8, 'right', None), 'heavy': (.5, .55, 'bottle', .8, .8, 'left', None), 'slippery': (.45, .5, 'can', .4, .4, 'right', None),
    'push': (.5, .5, 'can', .4, .8, 'left', 'push'), 'wrong_position': (.5, .5, 'can', .4, .8, 'right', 'sense'), 'late_commands': (0., .5, 'bottle', .4, .8, 'left', 'delay')}
WEIGHTS = (.1, .2, .4, .6, .8)
V.TEXT.update(close='CLOSE FINGERS', open='OPEN FINGERS', leave='STEP BACK', again='TRY AGAIN', back='STEP BACK', squat='CROUCH', done='OPERATOR')
V.PLOTS = [('forward speed m/s', (('vx', 'real'), ('cvx', 'command')), (-.6, .8)), ('pelvis height m', (('h', 'real'), ('ch', 'command')), (.2, .85)), ('object height m', (('bz', 'centre'),), (0., 1.)), ('object tilt deg', (('tilt', 'tilt'),), (0., 90.)),
           ('finger angle rad', (('f1', 'thumb'), ('f2', 'middle'), ('f3', 'index')), (0., 1.8)), ('finger torque N m', (('g1', 'thumb'), ('g2', 'middle'), ('g3', 'index')), (0., 1.5)), ('trunk pitch deg', (('pitch', 'pelvis'),), (-20., 60.)), ('hand-to-object m', (('gap', 'distance'),), (0., .6))]


def make_scene(name, a):
    kind = None
    if name[:4] == 'eval' or name[:5] == 'floor' and name[5:].isdigit(): fl = name[:5] == 'floor'; s = X.scenes(48, 2026, fl)[int(name[5 if fl else 4:] or 0) % 48]
    else:
        if name not in CASES: sys.exit(f'Unknown case {name}. Known: {", ".join(CASES)}, eval0 ... eval47, floor0 ... floor47')
        pick, put, what, mass, mu, hand, kind = CASES[name]; pick = pick if a.pick is None else a.pick; put = put if a.place is None else a.place; what = a.kind or what; hand = a.hand or hand
        for v in (pick, put):
            if v and not .15 <= v <= .65: sys.exit('Table heights between 0.15 and 0.65 m, or 0.')
        s = X.scene(pick, put, what, SIZE[what], mass, mu, X.SIDES.index(hand), goal_xy=(.5, 2.1), goal_yaw=1.9)
    k, size, mass, mu = s['thing']; s['thing'] = (k, size, a.mass if a.mass is not None else mass, a.mu if a.mu is not None else mu)
    if kind: s = X.stressed([s], kind)[0]
    s['box'] = (size, *s['thing'][2:]); return s


class Pilot(X.Picker):
    """The scripted operator with a person in charge. Phase 'done' means that the person has the robot."""
    auto = whole = True

    def __init__(self, W, i, scene): super().__init__(W, i, scene); self.cmd = np.zeros(3); self.uh = H.H0; self.note = ''; self.home = tuple(scene['goal']); self.tables = scene['tables']; self.hand_mode = False; self.hrel = None; self.shut = False; self.tip = .12

    def manual(self): b = self.W.box[self.i]; self.pick, self.pz, self.py = b[:3].copy(), b[2], C.yaw_of(b[3:7]); self.auto = self.whole = False; self.phase = 'done'; self.t0 = self.t

    @property
    def free(self): return not self.auto

    @property
    def putting(self): return self.auto and self.phase in ('place', 'lower')

    @property
    def holding(self): return bool(self.close > .5 and np.linalg.norm(self.W.box[self.i, :3] - self.at()[0]) < self.half + .03)

    def go(self, name):
        if not self.whole and self.auto and name in ('carry', 'done'):   # the person takes over with the hand as it is
            self.log[self.phase] = self.t; held = name == 'carry'; self.auto = False; self.phase = 'done'; self.t0 = self.t; self.cmd[:] = 0; self.shut = held; self.uh = H.H0
            if held: self.hrel = np.array([self.rel[0], self.rel[1], self.rel[2] - self.h]); self.tip = self.pitch; self.note = 'you have it: T puts it down'
            else: self.hrel = None
            return
        super().go(name)

    def step(self):
        if self.auto: return super().step()
        W, i, A = self.W, self.i, self.arms; self.follow(); self.v = self.cmd.copy(); r = H.RATE * DT; self.h += float(np.clip(self.uh - self.h, -r, r)); self.w = float(np.clip(self.w + (C.U.BLEND if self.hrel is not None else -C.U.BLEND), 0, 1)); hold = self.holding
        self.close = float(np.clip(self.close + (DT / .7 if self.shut else -DT / .25), 0, 1))
        if self.hrel is None: A.cmd = A.cmd + np.clip(A.rest - A.cmd, -1.5 * DT, 1.5 * DT); A.out = A.cmd.copy()
        else: self.pitch += float(np.clip(self.tip - self.pitch, -.4 * DT, .4 * DT)); want = np.array([*self.hrel[:2], self.h + self.hrel[2]]); self.rel = want if self.rel is None else self.rel + np.clip(want - self.rel, -.4 * DT, .4 * DT); self._solve(self.body(), self.rel, self.frame(0.), self.mass * 9.81 * hold)
        self._fingers(); self._balance(hold, self.h < .5); return A.out

    # ---- what the person can ask for
    def nudge(self, dx, dy, dz, dtip):
        if self.hrel is None: self.hrel = np.array([.24, .24 * self.sg, .10]); self.rel = None; self.tip = .12; self.note = 'hand raised'; return
        self.hrel = np.clip(self.hrel + [dx, dy, dz], [.12, min(-.05 * self.sg, .45 * self.sg), -.35], [.52, max(-.05 * self.sg, .45 * self.sg), .30]); self.tip = float(np.clip(self.tip + dtip, -.2, .9)); self.note = ''

    def pick_up(self, whole=False):
        b = self.W.box[self.i]
        if self.auto or self.holding: self.note = 'the hand is not free'; return False
        if 1 - 2 * (b[4] ** 2 + b[5] ** 2) < .9: self.note = 'it lies on its side: use the HAND keys, or R'; return False
        yaw = self.scene['box_pose'][3] if np.linalg.norm(b[:2] - self.scene['box_pose'][:2]) < .1 else C.yaw_of(self.W.q[self.i, 3:7]); self.scene['box_pose'] = (*b[:3], yaw); self.scene['goal'] = self.home; self.basket = bool(self.scene['basket'])
        self.tries = self.again = self.settle = self.losses = self.gone = self.fell_out = 0; self.bias[:] = 0; self.shift[:] = 0; self.corr[:] = 0; self.seed = None; self.shut = False; self.close = 0.; self.cmd[:] = 0; self.uh = H.H0; self.note = ''; self.auto = True; self.whole = whole; self.phase = 'approach'; self.t0 = self.t; return True

    def put_down(self):
        if self.auto or not self.holding: self.note = 'nothing in the hand'; return False
        q = self.W.q[self.i]; a = C.yaw_of(q[3:7]); best = None; ahead = lambda p: (np.linalg.norm(p - q[:2]) < 1.6 and abs(C.wrap(math.atan2(p[1] - q[1], p[0] - q[0]) - a)) < 1.)
        if self.scene['basket'] and ahead(np.array(self.home[:2])): best = (0., self.home, True)
        for x, y, hx, hy, top, yaw in self.tables:
            if hx < .1 or x > 40: continue
            for turn in (0., math.pi):
                g = C.wrap(yaw + turn); f = np.array([math.cos(g), math.sin(g)]); p = np.array([x, y]) - f * (hx - self.size[0] - .03); d = np.linalg.norm(p - q[:2])
                if ahead(p) and (p - q[:2]) @ f > .2 and (best is None or d < best[0]): best = (d, (*p, top + self.size[2], g), False)
        if best is None: self.note = 'no table or basket in front (O drops it)'; return False
        self.scene['goal'] = tuple(float(v) for v in best[1]); self.basket = best[2]; self.rel = np.array([self.hrel[0], self.hrel[1], self.h + self.hrel[2]]); self.level = self.pitch; self.again = self.settle = 0; self.shift[:] = 0; self.pw = None; self.seed = None; self.cmd[:] = 0; self.auto = True; self.phase = 'place'; self.t0 = self.t; self.note = 'into the basket' if best[2] else 'onto the table'; return True

    def let_go(self):
        if self.auto: self.close = 0.; self.whole = False; self.log.setdefault('leave', self.t); self.auto = True; X.Picker.go(self, 'leave'); self.note = 'stopped'
        else: self.shut = False
        return True


class Sim(V.Sim):
    """One robot with Dex3 hands, one thing, tables or a basket."""
    bodies = None

    def __init__(self, a, name, person): self.hands = X.load_hands(a.hands); self.base = None; super().__init__(a, name, person)

    def reset(self):
        if self.base is None: self.base = L.Walkers(self.z, self.meta, 1, 1).m
        self.scene = make_scene(self.name, self.a); X.Task.PILOT = Pilot; self.T = X.Task(self.z, self.meta, self.params, self.norm, [self.scene], self.hands, 1); X.Task.PILOT = None; self.W = self.T.W; self.op = self.T.op[0]; self.scene = self.op.scene; self.t = 0; self.fell = self.lifted = False; self.last_push = -99; self.last = self.op.phase
        self.m = X.picture(self.base, self.scene, self.hands, Sim.bodies); self.iq = X.order(self.m, self.base, self.hands)
        if self.person: self.op.manual()

    def pose(self): return np.concatenate([self.W.x[0], self.W.f[0]])[np.argsort(self.iq)]

    def step(self):
        o, W = self.op, self.W; fell = bool(self.T.step()[0]); self.t += 1; event = None
        if fell and not self.fell: self.fell = True; o.note = 'FELL - R restarts'; event = 'fell'
        if self.fell: o.cmd[:] = 0
        if o.phase != self.last: event = event or V.TEXT.get(o.phase, o.phase).lower(); self.last = o.phase
        self.lifted |= o.holding and o.phase in ('carry', 'back', 'done'); q, v, b = W.q[0], W.v[0], W.box[0]; a = C.yaw_of(q[3:7]); c = slice(7 * o.k, 7 * o.k + 7); f, g = np.abs(W.f[0, c]), np.abs(W.grip(0, o.k))
        self.row = dict(t=self.t * DT, phase=o.phase, vx=float((C.rot2(-a) @ v[:2])[0]), cvx=float(o.v[0]), h=float(q[2]), ch=float(o.h), bz=float(b[2]), tilt=float(np.degrees(np.arccos(np.clip(1 - 2 * (b[4] ** 2 + b[5] ** 2), -1, 1)))), f1=float(f[2]), f2=float(f[4]), f3=float(f[6]), g1=float(g[1]), g2=float(g[3]), g3=float(g[5]),
                        pitch=float(np.degrees(np.arcsin(np.clip(2 * (q[3] * q[5] - q[6] * q[4]), -1, 1)))), gap=float(np.linalg.norm(b[:3] - o.at()[0])), x=float(q[0]), y=float(q[1]), bx=float(b[0]), by=float(b[1]), hand_x=float(o.at()[0][0]), hand_y=float(o.at()[0][1]), hand_z=float(o.at()[0][2]))
        return event

    def result(self):
        g = self.scene['goal']; b = self.W.box[0]; e = float(np.hypot(b[0] - g[0], b[1] - g[1])); d = C.rot2(-g[3]) @ (b[:2] - np.array(g[:2])); ok = (abs(d[0]) < .13 and abs(d[1]) < .16 and b[2] < .13) if self.op.basket else (e < .06 and abs(b[2] - g[2]) < .02 and self.row['tilt'] < 18); return bool(ok and self.lifted and not self.fell), e


class App(V.App):
    HELP = __doc__.split('Manual keys: ')[1]

    def load(self, step): super().load(step); self.tell()

    def tell(self): m = 'HAND' if self.sim.op.hand_mode else 'WALK'; self.FOOT = None if not self.person else (f'[{m}]  TAB walk / hand   ' + ('W/S A/D I/K move hand  J/L tilt  X ready' if m == 'HAND' else 'W/S A/D J/L walk  I/K height  X stop') + '   O fingers\nG pick up  T put down  H all  F let go | M N/B R  arrows ({:.1f})  Space C Q')

    def run(self, max_wall=None):
        app = self

        class Foot(str):   # the hint line follows the mode
            def format(self, *a): return (app.FOOT_ or '').format(*a)
        if self.person: self.FOOT_ = self.FOOT; tell = self.tell; self.tell = lambda: (tell(), setattr(app, 'FOOT_', app.FOOT)); self.FOOT = Foot('x')
        super().run(max_wall)

    def key(self, k, again=False):
        g, o = self.g, self.sim.op
        if again:
            if self.person and not self.sim.fell and (o.hand_mode and k in (g.KEY_W, g.KEY_S, g.KEY_A, g.KEY_D, g.KEY_I, g.KEY_K, g.KEY_J, g.KEY_L) or k in (g.KEY_I, g.KEY_K)): self.command(k)
            return
        if k == g.KEY_M: now = self.sim.scene['box'][1]; self.a.mass = next((m for m in WEIGHTS if m > now + .01), WEIGHTS[0]); self.load(0); self.say(f'weight {self.a.mass} kg'); return
        super().key(k)

    def command(self, k):
        g, o = self.g, self.sim.op
        if k == g.KEY_TAB: o.hand_mode = not o.hand_mode; self.tell(); self.say('keys move the ' + ('hand' if o.hand_mode else 'robot')); return
        if k == g.KEY_G: self.say('pick up' if o.pick_up() else o.note)
        elif k == g.KEY_H: self.say('whole task' if o.pick_up(True) else o.note)
        elif k == g.KEY_T: self.say('put down ' + o.note if o.put_down() else o.note)
        elif k == g.KEY_F: o.let_go(); self.say('let go')
        elif o.auto: o.note = 'busy: wait, or F stops'
        elif k == g.KEY_O:
            if o.hrel is None: o.nudge(0, 0, 0, 0)
            o.shut = not o.shut; self.say('fingers ' + ('close' if o.shut else 'open'))
        elif 65 <= k <= 90 and chr(k) in 'WSADJLXIK':
            c = chr(k); hold = o.holding
            if o.hand_mode:
                if c == 'X': o.hrel = None; o.nudge(0, 0, 0, 0)
                else: o.nudge(*{'W': (.02, 0, 0, 0), 'S': (-.02, 0, 0, 0), 'A': (0, .02, 0, 0), 'D': (0, -.02, 0, 0), 'I': (0, 0, .02, 0), 'K': (0, 0, -.02, 0), 'J': (0, 0, 0, .06), 'L': (0, 0, 0, -.06)}[c])
            elif c in 'IK': o.uh = float(np.clip(o.uh + (.04 if c == 'I' else -.04), .30, H.H0))
            elif c == 'X': o.cmd[:] = 0
            else:
                top = (.4, .2, .5) if hold else (.6, .3, .8); i, d = {'W': (0, .1), 'S': (0, -.1), 'A': (1, .1), 'D': (1, -.1), 'J': (2, .2), 'L': (2, -.2)}[c]; o.cmd[i] = np.clip(round(o.cmd[i] + d, 3), -top[i], top[i]); self.say('command vx={:+.1f} vy={:+.1f} yaw={:+.1f}'.format(*o.cmd))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('list', 'watch', 'manual', 'record')); p.add_argument('--data'); p.add_argument('--policy'); p.add_argument('--hands'); p.add_argument('--case', default='all'); p.add_argument('--bundle', help='recovery_viewer_data.npz with the robot meshes, or none')
    p.add_argument('--mass', type=float); p.add_argument('--mu', type=float); p.add_argument('--pick', type=float); p.add_argument('--place', type=float); p.add_argument('--kind', choices=tuple(SIZE)); p.add_argument('--hand', choices=X.SIDES); p.add_argument('--out', default=str(Path.home() / 'g1_dex_videos')); p.add_argument('--video', action='store_true'); p.add_argument('--speed', type=float, default=1.); p.add_argument('--width', type=int, default=1600); p.add_argument('--height', type=int, default=900); a = p.parse_args()
    if a.command == 'list':
        for k, (x, y, w, m, mu, h, t) in CASES.items(): print(f'{k:16s} {w}, from {x:.2f} m to ' + ('the basket' if y == 0 else f'{y:.2f} m') + f', {m} kg, friction {mu}, {h} hand' + (f', test: {t}' if t else ''))
        print('eval0 ... eval47, floor0 ... floor47   the evaluation tasks'); return
    if not (a.data and a.policy and a.hands): p.error('--data, --policy and --hands are needed (dex.sh fills them in)')
    names = list(CASES) if a.case == 'all' else a.case.split(',')
    for n in names: make_scene(n, a)
    if a.command == 'manual' and a.case != 'all': names += [n for n in CASES if n not in names]
    if a.command == 'record': os.environ.setdefault('MUJOCO_GL', 'egl')
    else: os.environ.pop('MUJOCO_GL', None)
    Sim.bodies = V.mesh_model(a.bundle, None); V.Sim = Sim; V.record(a, names, None) if a.command == 'record' else App(a, names, None).run()


if __name__ == '__main__': main()
