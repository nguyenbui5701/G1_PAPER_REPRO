#!/usr/bin/env python3
"""G1 box carrying: watch the test tasks in a window, drive the robot yourself, or record videos (CPU MuJoCo, no GPU).

  carry.sh list                              names of the tasks
  carry.sh watch  [--case floor_table]       window, the robot works through the tasks by itself
  carry.sh manual [--case table_table]       window, you walk the robot and tell it when to pick up and put down
  carry.sh record [--case all]               mp4 files, no window needed (works over SSH)

Every command takes --video (window modes: also save an mp4), --speed 0.5, --mass 1.5, --mu 0.5, --pick 0.4, --place 0 (heights in m, 0 = floor).
--case evalN is task N of the 48-task evaluation.

Manual keys: W/S vx, A/D vy, J/L yaw, X stop, I/K stand up / crouch (hands free only),
G pick up the box (walks to it by itself), T put it down here (on a table that is in front and near, otherwise on the floor),
H do the whole task alone, F open the hands, M next box weight, N/B next / previous task, R restart the task,
arrows push the robot, 1/2/3 push strength, Space pause, C free / tracking camera, Q quit. Mouse: left orbit, right move, wheel zoom.
"""
from __future__ import annotations
import argparse, csv, json, math, os, shutil, subprocess, sys, time
from collections import deque
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lateral_push as L, height as H, carry as C

DT = C.DT
CASES = {   # name: (pick-up height, put-down height, weight kg, friction, test)
    'floor_floor': (0., 0., 1., .8, None), 'floor_table': (0., .4, 1., .8, None), 'table_floor': (.4, 0., 1., .8, None), 'table_table': (.5, .3, 1., .8, None),
    'high_table': (.6, .55, .8, .8, None), 'low_table': (.22, .22, .8, .8, None), 'heavy': (0., .4, 2., .9, None), 'light': (.3, 0., .3, .8, None),
    'slippery': (0., .4, 1., .4, None), 'push': (0., .4, 1., .8, 'push'), 'wrong_weight': (.4, 0., 1.5, .8, 'mass'), 'wrong_position': (0., .3, 1., .8, 'sense')}
WEIGHTS = (.3, .5, 1., 1.5, 2.)
TEXT = dict(approach='WALK TO BOX', align='LINE UP', squat='CROUCH', reach='REACH', grip='SQUEEZE', lift='LIFT', rise='STAND UP', carry='CARRY', place='LINE UP TO PUT DOWN',
            lower='LOWER', release='LET GO', retreat='STEP BACK', retry='TRY AGAIN', done='HANDS FREE')
RGB = [(.35, .75, 1.), (1., .62, .25), (.55, .9, .45)]
PLOTS = [('forward speed m/s', (('vx', 'real'), ('cvx', 'command')), (-.6, .8)), ('pelvis height m', (('h', 'real'), ('ch', 'command')), (.2, .85)),
         ('box height m', (('bz', 'centre'),), (0., 1.)), ('box tilt deg', (('tilt', 'tilt'),), (0., 90.)),
         ('wrist bend deg', (('wl', 'left'), ('wr', 'right')), (-60., 90.)), ('trunk pitch deg', (('pitch', 'pelvis'),), (-20., 60.)),
         ('wrist yaw torque % of limit', (('tl', 'left'), ('tr', 'right')), (0., 110.)), ('hand-to-box m', (('gap', 'distance'),), (0., .6))]


def make_scene(name, a):
    if name.startswith('eval'): s = C.scenes(48, 2026)[int(name[4:] or 0) % 48]; kind = None
    else:
        if name not in CASES: sys.exit(f'Unknown case {name}. Known: {", ".join(CASES)}, eval0 ... eval47')
        pick, put, mass, mu, kind = CASES[name]; pick = a.pick if a.pick is not None else pick; put = a.place if a.place is not None else put
        for v in (pick, put):
            if v and not .15 <= v <= .65: sys.exit('Table heights between 0.15 and 0.65 m, or 0 for the floor.')
        s = C.scene(pick, put, mass=mass, mu=mu, box_xy=(1.9, 0.), goal_xy=(.6, 2.4), goal_yaw=1.9)
    size, mass, mu = s['box']; s['box'] = (size, a.mass if a.mass is not None else mass, a.mu if a.mu is not None else mu)
    if kind: mu = s['box'][2]; s = C.stressed([s], kind)[0]
    return s


class Pilot(C.Operator):
    """The task operator with a person in charge: it walks only on command, except while it fetches or puts down the box."""
    auto = True

    def __init__(self, W, i, scene): super().__init__(W, i, scene); self.cmd = np.zeros(3); self.uh = H.H0; self.note = ''; self.home = tuple(scene['goal'])

    def manual(self): b = self.W.box[self.i]; self.pick, self.pick_z, self.byaw = b[:3].copy(), b[2], C.yaw_of(b[3:7]); self.auto = False; self.phase = 'done'; self.t0 = self.t

    @property
    def free(self): return not self.auto and self.phase == 'done'

    @property
    def holding(self): return self.phase == 'carry'

    def drive(self, goal, yaw, tol=(.03, .05), vmax=(.5, .25, .6)):
        if not self.auto and (self.phase == 'done' or self.phase == 'carry' and self.clear): self.v = self.cmd.copy(); return False
        return super().drive(goal, yaw, tol, vmax)

    def go(self, name):
        held = self.phase in ('rise', 'carry', 'place', 'lower')
        if name == 'retry' and held and not self.whole: name = 'done'; self.note = 'box lost: G fetches it again'
        super().go(name)
        if name == 'done':
            self.post = None; self.uh = H.H0
            if not self.whole: self.auto = False; self.cmd[:] = 0
    whole = True

    def step(self):
        h = self.h; out = super().step()
        if self.free: self.h = h + float(np.clip(self.uh - h, -H.RATE * DT, H.RATE * DT)); self.v = self.cmd.copy()
        elif self.phase not in ('done', 'failed') and (self.t - self.t0) > 900 and not (self.holding and not self.auto): self.note = 'gave up: ' + TEXT[self.phase].lower(); self.squeeze = 0.; self.go('done')
        return out

    def pick_up(self, whole=False):
        b = self.W.box[self.i]
        if not self.free: self.note = 'the hands are not free'; return False
        if 1 - 2 * (b[4] ** 2 + b[5] ** 2) < .95: self.note = 'the box lies on its side: R restarts'; return False
        y = C.yaw_of(b[3:7]); away = self.W.q[self.i, :2] - b[:2]; self.flip = bool(away @ (math.cos(y), math.sin(y)) > 0)   # from the side the robot is on
        self.grip = None; self.tries = self.again = self.settle = self.lost = self.losses = self.down_t = self.hung = 0; self.turn = self.late = 0.; self.bias[:] = 0; self.shift[:] = 0; self.corr[:] = 0
        self.clear = self.over = self.landed = False; self.squeeze = 0.; self.zs[:] = np.inf; self.high = 1.; self.miss = 1.; self.cmd[:] = 0; self.uh = H.H0; self.auto = True; self.whole = whole; self.note = ''
        self.scene['goal'] = self.home if whole else (*b[:2], float(b[2]), y)   # not known yet: a grip that also suits the floor
        self.go('approach'); return True

    def carried(self):
        """Called every tick: hand the walking back to the person once the box is up."""
        if self.phase == 'carry' and self.clear and self.auto and not self.whole and not self.putting: self.auto = False; self.cmd[:] = 0; self.note = 'you walk: T puts the box down'
    putting = False

    def put_down(self):
        if not (self.phase == 'carry' and self.clear) or self.auto: self.note = 'no box in the hands'; return False
        q = self.W.q[self.i]; a = C.yaw_of(q[3:7]); best = None
        for x, y, hx, hy, top, yaw in self.scene['tables']:
            for turn in (0., math.pi):   # front and back edge of each table
                g = C.wrap(yaw + turn); f = np.array([math.cos(g), math.sin(g)]); p = np.array([x, y]) - f * (hx - self.size[0] - .01); d = p - q[:2]; dist = np.linalg.norm(d)
                if dist < 1.5 and d @ f > .25 and abs(C.wrap(math.atan2(d[1], d[0]) - a)) < 1. and (best is None or dist < best[0]): best = (dist, (*p, top + self.size[2], g))
        if best: self.scene['goal'] = tuple(float(v) for v in best[1]); self.note = 'onto the table'
        else: self.scene['goal'] = (float(q[0] + .8 * math.cos(a)), float(q[1] + .8 * math.sin(a)), self.size[2], a); self.note = 'onto the floor'
        self.over = self.landed = False; self.again = self.settle = self.down_t = self.hung = 0; self.shift[:] = 0; self.zs[:] = np.inf; self.auto = self.putting = True; self.cmd[:] = 0; self.t0 = self.t; return True

    def let_go(self):
        if self.phase in ('done', 'retreat', 'release'): return False
        self.note = 'hands opened'; self.squeeze = 0.; self.go('retreat'); return True


class Sim:
    """One robot, one box, two tables."""

    def __init__(self, a, name, person):
        self.a, self.name, self.person = a, name, person; self.z, self.meta = L.load_data(a.data); self.params, self.norm = L.load_policy(a.policy); self.reset()

    def reset(self):
        import mujoco as mj
        keep = C.Operator; C.Operator = Pilot
        try: self.scene = make_scene(self.name, self.a); self.T = C.Task(self.z, self.meta, self.params, self.norm, [self.scene], 1)
        finally: C.Operator = keep
        self.W = self.T.W; self.op = self.T.op[0]; self.t = 0; self.fell = False; self.last_push = -99; self.m = self.W.models[0]; self.d = mj.MjData(self.m); self.last = self.op.phase; self.lifted = False
        self.lim = np.abs(self.m.actuator_forcerange[:29]).max(1); self.lim = np.where(self.lim > 0, self.lim, np.abs(self.m.jnt_actfrcrange[1:30]).max(1))
        if self.person: self.op.manual(); self.op.whole = False

    def push(self, dx, dy):
        a = C.yaw_of(self.W.q[0, 3:7]); self.W.xv[0, :2] += C.rot2(a) @ np.array([dx, dy]); self.last_push = self.t

    def step(self):
        o, W = self.op, self.W
        if o.phase in ('done', 'retreat'): o.putting = False
        o.carried(); fell = bool(self.T.step()[0]); self.t += 1; event = None
        if fell and not self.fell: self.fell = True; o.note = 'FELL - R restarts'; event = 'fell'
        if self.fell: o.cmd[:] = 0
        if o.phase != self.last: event = event or TEXT.get(o.phase, o.phase).lower(); self.last = o.phase
        self.lifted |= o.phase == 'carry'; q, v, b = W.q[0], W.v[0], W.box[0]; a = C.yaw_of(q[3:7]); hands = o.arms.actual(W.x[0]); share = 100 * np.abs(W.kp * (W.target[0] - q[7:36])).clip(0, self.lim) / self.lim
        self.row = dict(t=self.t * DT, phase=o.phase, vx=float((C.rot2(-a) @ v[:2])[0]), cvx=float(o.v[0]), h=float(q[2]), ch=float(o.h), bz=float(b[2]), tilt=float(np.degrees(np.arccos(np.clip(1 - 2 * (b[4] ** 2 + b[5] ** 2), -1, 1)))),
                        wl=float(np.degrees(q[27])), wr=float(np.degrees(q[34])), pitch=float(np.degrees(np.arcsin(np.clip(2 * (q[3] * q[5] - q[6] * q[4]), -1, 1)))), tl=float(share[21]), tr=float(share[28]),
                        gap=float(np.linalg.norm(b[:3] - .5 * (hands[0] + hands[1]))), x=float(q[0]), y=float(q[1]), bx=float(b[0]), by=float(b[1]))
        return event

    def result(self):
        g = self.scene['goal']; b = self.W.box[0]; e = float(np.hypot(b[0] - g[0], b[1] - g[1])); ok = self.lifted and not self.fell and e < .12 and abs(b[2] - g[2]) < .03 and self.row['tilt'] < 18
        return ok, e


def mesh_model(path, meta_version):
    """The full G1 with its meshes comes with the recovery viewer's data file; without it the collision shapes are drawn."""
    import mujoco as mj
    if path == 'none': return None
    home = Path.home(); found = [Path(path).expanduser()] if path else [d / 'recovery_viewer_data.npz' for d in (HERE, Path.cwd())]
    if not path:
        for root in (home / 'nguyenbui', home / 'Downloads', home / 'Desktop', Path('/data/nguyenbui'), home):
            for depth in ('', '*/', '*/*/', '*/*/*/'):
                try: found += sorted(root.glob(depth + 'recovery_viewer_data.npz'))
                except OSError: pass
            if any(f.is_file() for f in found): break
    for f in found:
        if not f.is_file(): continue
        tmp = None
        try:
            import tempfile
            z = np.load(f, allow_pickle=False)
            with tempfile.NamedTemporaryFile(suffix='.mjb', delete=False) as t: t.write(z['mjb'].tobytes()); tmp = t.name
            m = mj.MjModel.from_binary_path(tmp)
            if m.nq == 36: print('ROBOT_MESHES', f, flush=True); return m
        except Exception as e: print('MESHES_NOT_USED', f, repr(e), flush=True)
        finally:
            if tmp: os.unlink(tmp)
    print('ROBOT_MESHES none found (recovery_viewer_data.npz); drawing simple shapes. Use --bundle PATH to give the file.', flush=True); return None


class Screen:
    """3D view on the left, live plots on the right; a window or an offscreen buffer."""

    def __init__(self, base, width, height, window, seconds=12.):
        import mujoco as mj
        self.mj, self.base, self.W, self.H, self.win = mj, base, width, height, None
        if window:
            try: import glfw
            except ImportError: sys.exit('The window needs glfw: pip install glfw')
            self.glfw = glfw
            if not glfw.init(): sys.exit('Cannot open a window. Run this on the lab desktop, not over plain SSH (record works there).')
            glfw.window_hint(glfw.SAMPLES, 4); self.win = glfw.create_window(width, height, 'G1 box carrying', None, None)
            if not self.win: sys.exit('Cannot create the window (check DISPLAY).')
            glfw.make_context_current(self.win); glfw.swap_interval(0)
        else: self.gl = mj.GLContext(width, height); self.gl.make_current()
        self.ctx = self.sim = None; self.cam = mj.MjvCamera(); self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.4, 60, -14; self.tracking = True; self.n = min(950, int(seconds / DT)); self.buf = deque(maxlen=self.n); self.figs = [self._fig(*p) for p in PLOTS]

    def attach(self, sim):
        mj = self.mj; self.sim = sim; self.buf.clear(); m = self.m = self.base or sim.m; self.d = mj.MjData(m); m.vis.global_.offwidth, m.vis.global_.offheight = max(self.W, m.vis.global_.offwidth), max(self.H, m.vis.global_.offheight)
        m.vis.headlight.ambient[:] = .45; m.vis.headlight.diffuse[:] = .6
        if self.ctx is None or self.base is None:
            if self.ctx: self.ctx.free()
            self.ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100); mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW if self.win else mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        self.scn = mj.MjvScene(m, 3000); self.opt = mj.MjvOption(); self.opt.geomgroup[3] = 0; self.cam.lookat[:] = (*sim.W.q[0, :2], .55)

    def _fig(self, title, lines, yr):
        f = self.mj.MjvFigure(); self.mj.mjv_defaultFigure(f); f.title = title; f.flg_legend = int(len(lines) > 1); f.flg_extend = 0; f.flg_ticklabel[:] = 1; f.gridsize[:] = (3, 5)
        f.figurergba[:] = (.10, .11, .13, 1.); f.panergba[:] = (.15, .16, .19, 1.); f.legendrgba[:] = (.1, .11, .13, .6); f.gridrgb[:] = (.32, .33, .36); f.range[1][:] = yr; f.linewidth = 2.; f.xformat = '%.0f'; f.yformat = '%.0f' if yr[1] - yr[0] > 10 else '%.1f'
        for i, (_, name) in enumerate(lines): f.linename[i] = name; f.linergb[i] = RGB[i]
        return f

    def size(self): return self.glfw.get_framebuffer_size(self.win) if self.win else (self.W, self.H)

    def _solid(self, size, pos, mat, rgba):
        g = self.scn.geoms[self.scn.ngeom]; self.mj.mjv_initGeom(g, self.mj.mjtGeom.mjGEOM_BOX, np.array(size, float), np.array(pos, float), np.array(mat, float).ravel(), np.array(rgba, np.float32)); self.scn.ngeom += 1

    def draw(self, title, table, footer):
        mj, s = self.mj, self.sim; W, H_ = self.size()
        if W < 50 or H_ < 50: return
        x = s.W.x[0]; self.d.qpos[:] = s.pose() if hasattr(s, 'pose') else x[:self.m.nq]; mj.mj_kinematics(self.m, self.d); mj.mj_comPos(self.m, self.d); mj.mj_camlight(self.m, self.d)
        if self.tracking: near = np.linalg.norm(x[:2] - x[36:38]) < 2.5; look = .5 * (x[:2] + x[36:38]) if near else x[:2]; self.cam.lookat[:] += (np.array([*look, .55]) - self.cam.lookat) * .08
        left = int(W * .62); view = mj.MjrRect(0, 0, left, H_); mj.mjv_updateScene(self.m, self.d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scn)
        if self.base is not None:
            R = np.zeros(9); mj.mju_quat2Mat(R, x[39:43]); self._solid(s.scene['box'][0], x[36:39], R, (.85, .55, .2, 1))
            for a, b, hx, hy, top, yaw in s.scene['tables']: c, n = math.cos(yaw), math.sin(yaw); self._solid((hx, hy, top / 2), (a, b, top / 2), (c, -n, 0, n, c, 0, 0, 0, 1), (.55, .42, .3, 1))
        g = s.scene['goal']; sz = s.scene['box'][0]
        if s.op.auto and s.op.phase not in ('done', 'release', 'retreat') and (s.op.whole or s.op.putting): c, n = math.cos(g[3]), math.sin(g[3]); self._solid((sz[0], sz[1], .003), (g[0], g[1], g[2] - sz[2] + .004), (c, -n, 0, n, c, 0, 0, 0, 1), (.2, .8, .35, .6))   # where the box will go
        mj.mjr_rectangle(mj.MjrRect(0, 0, W, H_), .10, .11, .13, 1.); mj.mjr_render(view, self.scn, self.ctx); rows = list(self.buf); cw, ch = (W - left) // 2, H_ // 4
        for i, (f, (_, lines, _)) in enumerate(zip(self.figs, PLOTS)):
            t1 = rows[-1]['t'] if rows else 0.; f.range[0][:] = (max(0., t1 - self.n * DT), max(self.n * DT, t1))
            for j, (key, _) in enumerate(lines):
                k = len(rows); f.linepnt[j] = k
                if k: f.linedata[j][0:2 * k:2] = [r['t'] for r in rows]; f.linedata[j][1:2 * k:2] = [min(max(r[key], f.range[1][0]), f.range[1][1]) for r in rows]
            mj.mjr_figure(mj.MjrRect(left + (i % 2) * cw, H_ - (i // 2 + 1) * ch, cw, ch), f, self.ctx)
        font, pos = mj.mjtFont, mj.mjtGridPos; mj.mjr_overlay(font.mjFONT_BIG, pos.mjGRID_TOPLEFT, view, title, '', self.ctx); mj.mjr_overlay(font.mjFONT_NORMAL, pos.mjGRID_TOPRIGHT, view, *table, self.ctx); mj.mjr_overlay(font.mjFONT_NORMAL, pos.mjGRID_BOTTOMLEFT, view, footer, '', self.ctx)

    def pixels(self): W, H_ = self.size(); a = np.empty((H_, W, 3), np.uint8); self.mj.mjr_readPixels(a, None, self.mj.MjrRect(0, 0, W, H_), self.ctx); return a[::-1]

    def close(self):
        if self.ctx: self.ctx.free()
        if self.win: self.glfw.terminate()
        else: self.gl.free()


class Video:
    def __init__(self, path, w, h, fps=25):
        exe = shutil.which('ffmpeg')
        if not exe:
            try: import imageio_ffmpeg; exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception: sys.exit('No video encoder. Install one: sudo apt install ffmpeg')
        w, h = w // 2 * 2, h // 2 * 2; self.path, self.shape = path, (h, w); enc = subprocess.run([exe, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout; codec = ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21'] if 'libx264' in enc else ['-c:v', 'mpeg4', '-q:v', '3']
        self.p = subprocess.Popen([exe, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', *codec, '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)

    def add(self, a):
        h, w = self.shape
        if a.shape[0] >= h and a.shape[1] >= w: self.p.stdin.write(np.ascontiguousarray(a[:h, :w]).tobytes())

    def close(self): self.p.stdin.close(); print('VIDEO_ERROR' if self.p.wait() else 'VIDEO', self.path, flush=True)


def labels(s, extra=()):
    o = s.op; size, mass, mu = s.scene['box']; b, g = (abs(round(s.scene[k][2] - size[2], 2)) for k in ('box_pose', 'goal')); title = ('FELL' if s.fell else TEXT.get(o.phase, o.phase)) + ('   PUSH' if s.t - s.last_push < 25 else '')
    rows = [('task', s.name), ('box', f'{mass:.1f} kg, friction {mu:.2f}'), ('time', f'{s.t * DT:.1f} s'), ('command', '{:+.2f} {:+.2f} {:+.2f}'.format(*(o.cmd if not o.auto else o.v))), ('from / to height', f'{b:.2f} / {g:.2f} m'), *extra]
    if o.note: rows.append(('note', o.note))
    return title, ('\n'.join(a for a, _ in rows), '\n'.join(b for _, b in rows))


def save(out, rows, events, name):
    if rows:
        with open(out / f'{name}.csv', 'w', newline='') as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    (out / f'{name}_events.json').write_text(json.dumps(events, indent=1))


def record(a, names, base):
    out = Path(a.out).expanduser() / f'record_{datetime.now():%Y%m%d_%H%M%S}'; out.mkdir(parents=True); scr = Screen(base, a.width, a.height, False); done = []
    for name in names:
        s = Sim(a, name, False); scr.attach(s); vid = Video(out / f'{name}.mp4', a.width, a.height); rows, events, end = [], [], None
        while s.t < 3500 and (end is None or s.t < end):
            for _ in range(2):
                e = s.step(); rows.append(s.row); scr.buf.append(s.row)
                if e: events.append(dict(t=s.t * DT, event=e))
            if end is None and (s.fell or s.op.phase == 'done'): end = s.t + 75
            scr.draw(*labels(s), 'automatic'); vid.add(scr.pixels())
        vid.close(); ok, e = s.result(); done.append(ok); save(out, rows, events, name); print(f'{name:16s} {"OK    " if ok else "FAILED"} box {100 * e:.0f} cm from its place, {s.t * DT:.0f} s', flush=True)
    scr.close(); print(f'DONE {sum(done)}/{len(done)}  files in {out}', flush=True)


class App:
    def __init__(self, a, names, base):
        self.a, self.names, self.i = a, names, 0; self.person = a.command == 'manual'; self.scr = Screen(base, a.width, a.height, True); self.g = g = self.scr.glfw; self.paused = self.quit = False; self.mag = .5; self.mouse = None; self.rows, self.events, self.score = [], [], []; self.load(0); w = self.scr.win; mj = self.scr.mj
        g.set_key_callback(w, lambda _, k, sc, act, mods: act in (g.PRESS, g.REPEAT) and self.key(k, act == g.REPEAT)); g.set_scroll_callback(w, lambda _, dx, dy: mj.mjv_moveCamera(self.scr.m, mj.mjtMouse.mjMOUSE_ZOOM, 0, -.05 * dy, self.scr.scn, self.scr.cam)); g.set_cursor_pos_callback(w, self.move)

    def load(self, step):
        self.i = (self.i + step) % len(self.names); self.sim = Sim(self.a, self.names[self.i], self.person); self.scr.attach(self.sim); self.end = None; self.say('task ' + self.sim.name)

    def say(self, text): t = self.sim.t * DT; self.events.append(dict(task=self.sim.name, t=t, event=text)); print(f'[{t:7.2f}s] {text}', flush=True)

    def move(self, w, x, y):
        g, mj = self.g, self.scr.mj; old, self.mouse = self.mouse, (x, y); left, right = (g.get_mouse_button(w, b) == g.PRESS for b in (g.MOUSE_BUTTON_LEFT, g.MOUSE_BUTTON_RIGHT))
        if old is None or not (left or right): return
        h = max(1, g.get_window_size(w)[1])
        if right: self.scr.tracking = False
        mj.mjv_moveCamera(self.scr.m, mj.mjtMouse.mjMOUSE_ROTATE_V if left else mj.mjtMouse.mjMOUSE_MOVE_H, (x - old[0]) / h, (y - old[1]) / h, self.scr.scn, self.scr.cam)

    def key(self, k, again=False):
        g, s = self.g, self.sim; o = s.op; push = {g.KEY_UP: (1, 0), g.KEY_DOWN: (-1, 0), g.KEY_LEFT: (0, 1), g.KEY_RIGHT: (0, -1)}
        if again and k not in (g.KEY_I, g.KEY_K): return
        if k in push: dx, dy = (self.mag * v for v in push[k]); s.push(dx, dy); self.say(f'push {dx:+.1f} {dy:+.1f} m/s')
        elif k == g.KEY_SPACE: self.paused = not self.paused
        elif k in (g.KEY_1, g.KEY_2, g.KEY_3): self.mag = {g.KEY_1: .5, g.KEY_2: 1., g.KEY_3: 1.5}[k]
        elif k == g.KEY_Q: self.quit = True
        elif k == g.KEY_C: self.scr.tracking = not self.scr.tracking
        elif k == g.KEY_R: self.load(0)
        elif k == g.KEY_N: self.load(1)
        elif k == g.KEY_B: self.load(-1)
        elif k == g.KEY_M: now = s.scene['box'][1]; self.a.mass = next((m for m in WEIGHTS if m > now + .01), WEIGHTS[0]); self.load(0); self.say(f'box {self.a.mass} kg')
        elif self.person and not s.fell: self.command(k)

    def command(self, k):
        g, o = self.g, self.sim.op
        if k == g.KEY_G: self.say('pick up' if o.pick_up() else o.note)
        elif k == g.KEY_H: self.say('whole task' if o.pick_up(True) else o.note)
        elif k == g.KEY_T: self.say('put down ' + o.note if o.put_down() else o.note)
        elif k == g.KEY_F:
            if o.let_go(): self.say('hands opened')
        elif k in (g.KEY_I, g.KEY_K):
            if o.free: o.uh = float(np.clip(o.uh + (.04 if k == g.KEY_I else -.04), .30, H.H0))
            else: o.note = 'height only with free hands'
        elif 65 <= k <= 90 and chr(k) in 'WSADJLX':
            if o.auto: o.note = 'busy: wait, or F opens the hands'; return
            c = chr(k); top = (.4, .2, .5) if o.holding else (.6, .3, .8); i, d = {'W': (0, .1), 'S': (0, -.1), 'A': (1, .1), 'D': (1, -.1), 'J': (2, .2), 'L': (2, -.2), 'X': (0, 0)}[c]
            if c == 'X': o.cmd[:] = 0
            else: o.cmd[i] = np.clip(round(o.cmd[i] + d, 3), -top[i], top[i])
            o.note = ''; self.say('command vx={:+.1f} vy={:+.1f} yaw={:+.1f}'.format(*o.cmd))

    def run(self, max_wall=None):
        a, scr, g = self.a, self.scr, self.g; out = Path(a.out).expanduser() / f'{a.command}_{datetime.now():%Y%m%d_%H%M%S}'; out.mkdir(parents=True); vid = Video(out / f'{a.command}.mp4', *scr.size()) if a.video else None; print((getattr(self, 'HELP', None) or __doc__.split('Manual keys: ')[1]) if self.person else 'N/B next / previous task, R restart, M weight, arrows push, Space pause, C camera, Q quit', flush=True)
        foot = getattr(self, 'FOOT', None) or 'W/S A/D J/L walk  X stop  I/K height | G pick up  T put down  H all  F let go\nM weight  N/B task  R restart | arrows push ({:.1f})  Space  C  Q' if self.person else 'automatic | N/B task  R restart  M weight  arrows push ({:.1f})  Space pause  C camera  Q quit'
        t0 = due = time.perf_counter(); n = slow = 0
        while not self.quit and not g.window_should_close(scr.win):
            g.poll_events(); s = self.sim
            if not self.paused:
                for _ in range(2):
                    e = s.step(); self.rows.append(dict(task=s.name, **s.row)); scr.buf.append(s.row)
                    if e: self.say(e)
                if not self.person:
                    if self.end is None and (s.fell or s.op.phase == 'done' or s.t > 3500): self.end = s.t + 100; ok, e = s.result(); self.score.append(ok); self.say(f'{"OK" if ok else "FAILED"}: box {100 * e:.0f} cm from its place'); s.op.note = 'OK' if ok else 'FAILED'
                    elif self.end and s.t > self.end: self.load(1)
            scr.draw(*labels(self.sim, () if self.person else (('tasks done', f'{sum(self.score)}/{len(self.score)}'),)), ('PAUSED  ' if self.paused else '') + foot.format(self.mag))
            if vid and not self.paused: vid.add(scr.pixels())
            g.swap_buffers(scr.win); n += 1; due += 2 * DT / a.speed; wait = due - time.perf_counter()
            if wait > 0: time.sleep(wait)
            else: slow += 1; due = time.perf_counter()
            if max_wall and time.perf_counter() - t0 > max_wall: break
        if vid: vid.close()
        save(out, self.rows, self.events, a.command); scr.close(); print(f'SAVED {out} ({n} frames, {100 * slow / max(1, n):.0f}% late)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('command', choices=('list', 'watch', 'manual', 'record')); p.add_argument('--data'); p.add_argument('--policy'); p.add_argument('--case', default='all'); p.add_argument('--bundle', help='recovery_viewer_data.npz with the robot meshes, or none')
    p.add_argument('--mass', type=float); p.add_argument('--mu', type=float); p.add_argument('--pick', type=float); p.add_argument('--place', type=float); p.add_argument('--out', default=str(Path.home() / 'g1_carry_videos')); p.add_argument('--video', action='store_true'); p.add_argument('--speed', type=float, default=1.); p.add_argument('--width', type=int, default=1600); p.add_argument('--height', type=int, default=900); a = p.parse_args()
    if a.command == 'list':
        for k, (x, y, m, mu, t) in CASES.items(): print(f'{k:16s} from {x:.2f} m to {y:.2f} m, {m} kg, friction {mu}' + (f', test: {t}' if t else ''))
        print('eval0 ... eval47   the evaluation tasks'); return
    if not a.data or not a.policy: p.error('--data and --policy are needed (carry.sh fills them in)')
    names = list(CASES) if a.case == 'all' else a.case.split(',')
    for n in names: make_scene(n, a)
    if a.command == 'manual' and a.case != 'all': names += [n for n in CASES if n not in names]
    if a.command == 'record': os.environ.setdefault('MUJOCO_GL', 'egl')
    else: os.environ.pop('MUJOCO_GL', None)
    base = mesh_model(a.bundle, None); record(a, names, base) if a.command == 'record' else App(a, names, base).run()


if __name__ == '__main__': main()
