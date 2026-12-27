#!/usr/bin/env python3
"""Lateral-push fine-tuning of the V1_TERRAIN walking policy.

Physics runs on CPU MuJoCo threads with the P2-v8 robot model (leg-leg contact, G1 rev 1.0 torque limits); the
networks run on JAX (GPU if present). Observation, action, network sizes and gait clock are those of the parent, so
the result replaces V1_TERRAIN in the recovery benchmark without any other change.

  python lateral_push.py eval  --data D.npz [--policy P.npz]          fixed push grid + nominal walking
  python lateral_push.py train --data D.npz --out DIR --steps 30e6    PPO warm-started from the parent
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, os, sys, tempfile, time
from pathlib import Path
import numpy as np

DT, SUBSTEPS = .02, 10
OBS, PRIV, ACT = 103, 216, 29
TWO_PI = 2 * np.pi


# ---- data file --------------------------------------------------------------------------------------------------
def load_data(path):
    import mujoco as mj
    z = np.load(path, allow_pickle=False); meta = json.loads(str(z['meta']))
    if mj.__version__ != meta['mujoco']: sys.exit(f"MuJoCo {meta['mujoco']} is required, found {mj.__version__}.")
    return z, meta


def parent_params(z):
    out = {}
    for net in ('policy', 'value'):
        n = 1 + max(int(k.split('__')[1][7:]) for k in z.files if k.startswith(net + '__'))
        out[net] = [(z[f'{net}__hidden_{i}__kernel'].astype(np.float32), z[f'{net}__hidden_{i}__bias'].astype(np.float32)) for i in range(n)]
    norm = {k: z[k].astype(np.float32) for k in ('mean_state', 'std_state', 'mean_privileged_state', 'std_privileged_state')}
    return out, norm


def save_policy(path, params, norm):
    d = {f'{net}__hidden_{i}__{a}': np.asarray(v) for net, ls in params.items() for i, l in enumerate(ls) for a, v in zip(('kernel', 'bias'), l)}
    with open(path, 'xb') as f: np.savez_compressed(f, **d, **norm)


def load_policy(path):
    z = np.load(path, allow_pickle=False); return parent_params(z)


# HM0 host-only admission, pinned to the inherited P2-v9 LP1 policy and training data.
HOMIE_LP1_SHA = "878ffc141e800ecf4f7591ba3bcaf752ffd605a94c34e8e0b87274e210a45ad6"
HOMIE_DATA_SHA = "d3189f26ca166411a2992fa5d8e6c3ed5393cfc2aeac898e0274b38819cb197a"
HOMIE_LP1_BYTES = 1706192


def homie_require(ok, label):
    if not ok:
        raise RuntimeError("HM0_" + label)


def homie_network_admission(parent, candidate):
    """Read-only NPZ schema/normalizer parity before using the existing LP1 inference."""
    expected = {}
    reference, _ = parent_params(parent)
    for net, start, end in (('policy', OBS, 2 * ACT), ('value', PRIV, 1)):
        layers = reference[net]
        for i, (k, b) in enumerate(layers):
            homie_require(k.ndim == 2 and b.ndim == 1 and k.shape == (start, b.size),
                           'LAYER_CHAIN_' + net)
            expected[f'{net}__hidden_{i}__kernel'] = k.shape
            expected[f'{net}__hidden_{i}__bias'] = b.shape
            start = b.size
        homie_require(start == end, 'OUTPUT_DIM_' + net)
    for key, size in (('mean_state', OBS), ('std_state', OBS),
                      ('mean_privileged_state', PRIV), ('std_privileged_state', PRIV)):
        expected[key] = (size,)
    homie_require(set(candidate.files) == set(expected), 'POLICY_INVENTORY')
    for key, shape in expected.items():
        a, b = parent[key], candidate[key]
        homie_require(a.dtype.kind == 'f' and a.shape == shape and np.isfinite(a).all() and
                       np.isfinite(a.astype(np.float32)).all(), 'REFERENCE_ARRAY_' + key)
        homie_require(b.dtype == np.float32 and b.shape == shape and np.isfinite(b).all(), 'ARRAY_' + key)
        if key.startswith(('mean_', 'std_')):
            homie_require(np.array_equal(a.astype(np.float32), b), 'NORMALIZER_' + key)
        if key.startswith('std_'):
            homie_require(np.all(candidate[key] > 0), 'NORMALIZER_POSITIVE_' + key)
    params, norm = parent_params(candidate)
    # A synthetic actor-input check only: not an authentic robot observation.
    obs = norm['mean_state'][None, :] + np.asarray([0., .1, -.1], np.float32)[:, None] * norm['std_state'][None, :]
    actions = np_policy(params, norm)(obs)
    homie_require(actions.shape == (3, ACT) and np.isfinite(actions).all() and
                   np.max(np.abs(actions)) <= 1., 'ACTOR_OUTPUT')
    homie_require(np.array_equal(actions, np_policy(params, norm)(obs)), 'ACTOR_DETERMINISM')
    return dict(actor_input=OBS, critic_input=PRIV, action_dim=ACT,
                layer_shapes={k: list(v) for k, v in expected.items()},
                normalizers_equal=True, synthetic_actor_finite=True, synthetic_actor_deterministic=True)


def homie_host_plan(data_path, policy_path):
    """No simulation steps, no GPU/JAX import, no optimizer, no deployment parity claim."""
    def pin(path, sha, n=None):
        raw = Path(path).read_bytes()
        homie_require((n is None or len(raw) == n) and hashlib.sha256(raw).hexdigest() == sha,
                       'PIN_' + Path(path).name)
        return raw

    data = pin(data_path, HOMIE_DATA_SHA)
    policy = pin(policy_path, HOMIE_LP1_SHA, HOMIE_LP1_BYTES)
    with np.load(io.BytesIO(data), allow_pickle=False) as z, np.load(io.BytesIO(policy), allow_pickle=False) as cp:
        network = homie_network_admission(z, cp)
        meta = json.loads(str(z['meta']))
        import mujoco as mj
        homie_require(mj.__version__ == meta['mujoco'], 'MUJOCO_VERSION')
        # Parse the *training* model without constructing Walkers or calling mj_step.
        # The deployed P2 MJX model has a separate validation gate.
        with tempfile.TemporaryDirectory(prefix='homie-static-') as directory:
            model_path = Path(directory) / 'model.mjb'
            model_path.write_bytes(z['mjb'].tobytes())
            model = mj.MjModel.from_binary_path(str(model_path))
        names = list(meta['joint_names'])
        homie_require(len(names) == ACT and len(set(names)) == ACT, 'JOINT_NAMES')
        homie_require((model.nq, model.nv, model.nu, model.njnt) == (36, 35, ACT, 30),
                       'MODEL_DIMENSIONS')
        homie_require([model.joint(i).name for i in range(1, model.njnt)] == names, 'MODEL_JOINT_ORDER')
        homie_require(np.array_equal(model.jnt_qposadr[1:], np.arange(7, 36)) and
                       np.array_equal(model.jnt_dofadr[1:], np.arange(6, 35)), 'MODEL_JOINT_ADDRESS')
        homie_require(np.all(model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT) and
                       np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 30)), 'MODEL_ACTUATOR_ORDER')
        fields = {}
        for name, shape in (('default_pose', (ACT,)), ('kp', (ACT,)), ('peak_torque', (ACT,)),
                            ('joint_range', (ACT, 2)), ('ctrl_range', (ACT, 2))):
            a = np.asarray(meta[name], np.float64)
            homie_require(a.shape == shape and np.isfinite(a).all(), 'META_' + name)
            fields[name] = a
        jr, cr = fields['joint_range'], fields['ctrl_range']
        lo, hi = np.maximum(jr[:, 0], cr[:, 0]), np.minimum(jr[:, 1], cr[:, 1])
        homie_require(np.all(hi > lo) and np.all(fields['kp'] > 0) and
                       np.all(fields['peak_torque'] > 0), 'MODEL_LIMITS')
        homie_require(np.allclose(model.jnt_range[1:], jr, rtol=0., atol=1e-6), 'MODEL_JOINT_RANGE')
        homie_require(np.all(fields['default_pose'] >= lo) and np.all(fields['default_pose'] <= hi),
                       'DEFAULT_POSE_RANGE')
        return dict(status='HM0_TRAINING_ARTIFACT_ADMISSION_PASS', policy_sha256=HOMIE_LP1_SHA,
                    data_sha256=HOMIE_DATA_SHA, network=network, mujoco_version=mj.__version__,
                    joint_names=names, model_dimensions=[model.nq, model.nv, model.nu],
                    training_ctrl_range=cr.tolist(), model_ctrl_range=model.actuator_ctrlrange.tolist(),
                    effective_target_range=np.stack((lo, hi), axis=1).tolist(),
                    control_dt=DT, substeps=SUBSTEPS, action_scale_rad=.5,
                    native_controls=0, optimizer_updates=0, training_transitions=0,
                    deployment_abi_verified=False, deployment_neutral_bypass_verified=False,
                    runtime_authorized=False, training_authorized=False)


# ---- vectorised robot -------------------------------------------------------------------------------------------
class Walkers:
    """N robots stepped by mujoco.rollout threads, with the peak torque of the G1 rev 1.0 enforced at every substep."""

    def __init__(self, z, meta, n, threads, variants=1, seed=0):
        import mujoco as mj
        from mujoco import rollout
        self.mj, self.ro, self.n = mj, rollout, n
        with tempfile.NamedTemporaryFile(suffix='.mjb', delete=False) as f: f.write(z['mjb'].tobytes())
        rng = np.random.default_rng(seed); models = []
        f32 = lambda k: np.asarray(meta[k], np.float32)
        kp, peak = f32('kp'), f32('peak_torque')
        for v in range(variants):
            m = mj.MjModel.from_binary_path(f.name); m.opt.timestep = DT / SUBSTEPS
            # Position actuators reproduce the 1 ms PD of the benchmark; joint damping is part of the model.
            m.actuator_biastype[:] = mj.mjtBias.mjBIAS_AFFINE; m.actuator_gainprm[:, 0] = kp; m.actuator_biasprm[:, 1] = -kp
            m.actuator_ctrllimited[:] = 0
            m.actuator_forcerange[:] = np.stack([-peak, peak], 1); m.jnt_actfrcrange[1:] = m.actuator_forcerange
            for name, foot in (('accelerometer_torso', 'left_foot'), ('gyro_torso', 'right_foot')):   # unused -> foot position
                s = m.sensor(name).id; m.sensor_type[s] = mj.mjtSensor.mjSENS_FRAMEPOS
                m.sensor_objtype[s] = mj.mjtObj.mjOBJ_SITE; m.sensor_objid[s] = m.site(foot).id; m.sensor_needstage[s] = mj.mjtStage.mjSTAGE_POS
            if v:   # randomised ground friction, body masses and position gains
                fl = m.geom('floor').id; p = (m.pair_geom1 == fl) | (m.pair_geom2 == fl)
                m.pair_friction[p, :2] *= rng.uniform(.5, 1.2)
                s = rng.uniform(.9, 1.1, m.nbody); m.body_mass[:] *= s; m.body_inertia[:] *= s[:, None]
                g = rng.uniform(.9, 1.1, ACT); m.actuator_gainprm[:, 0] *= g; m.actuator_biasprm[:, 1] *= g
                mj.mj_setConst(m, mj.MjData(m))
            models.append(m)
        os.unlink(f.name)
        self.models = [models[i % variants] for i in range(n)]; self.m = m0 = models[0]
        self.data = [mj.MjData(m0) for _ in range(threads)]
        self.adr = {m0.sensor(i).name: int(m0.sensor(i).adr[0]) for i in range(m0.nsensor)}
        self.kp, self.peak, self.qdef = kp, peak, f32('default_pose')
        jr, cr = f32('joint_range'), f32('ctrl_range')
        self.lo, self.hi, self.jr = np.maximum(jr[:, 0], cr[:, 0]), np.minimum(jr[:, 1], cr[:, 1]), jr
        names = meta['joint_names']; self.names = names
        self.weight = float(m0.body_subtreemass[1] * 9.81)
        self.q = np.tile(m0.qpos0, (n, 1)); self.v = np.zeros((n, m0.nv)); self.s = np.zeros((n, m0.nsensordata))
        self.ws = np.zeros((n, m0.nv)); self.force = np.zeros((n, ACT), np.float32)

    def sensor(self, k, d=3): return self.s[:, self.adr[k]:self.adr[k] + d]

    def step(self, target, nstep=SUBSTEPS):
        n = self.n; st = np.concatenate([np.zeros((n, 1)), self.q, self.v], 1); nq = self.q.shape[1]
        out, sd = self.ro.rollout(self.models, self.data, st, np.asarray(target, np.float64)[:, None], nstep=nstep,
                                  skip_checks=False, persistent_pool=True)
        x = out[:, -1]; bad = ~np.isfinite(x).all(1) | (np.abs(x[:, 1 + nq:]).max(1) > 200)
        self.q, self.v, self.s = x[:, 1:1 + nq].copy(), x[:, 1 + nq:].copy(), sd[:, -1].copy()
        self.force = np.clip(self.kp * (target - self.q[:, 7:]), -self.peak, self.peak).astype(np.float32)
        return bad

    def rot(self):
        w, x, y, z = self.q[:, 3:7].T
        return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                         2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def mirror_maps(names):
    """Left/right mirror of the 29 joints: index and sign."""
    idx = [names.index(n.replace('left', '#').replace('right', 'left').replace('#', 'right')) for n in names]
    sign = [-1. if ('roll' in n or 'yaw' in n) else 1. for n in names]
    return np.array(idx), np.array(sign, np.float32)


def mirror_obs(o, idx, sign, xp=np):
    """Mirror the 103-number actor observation about the sagittal plane (gait phase swaps feet)."""
    f = xp.asarray([1., -1., 1., -1., 1., -1., 1., -1., 1., 1., -1., -1.], xp.float32)
    j = [o[..., k:k + 29][..., idx] * sign for k in (12, 41, 70)]
    return xp.concatenate([o[..., :12] * f, *j, o[..., [100, 99, 102, 101]]], -1)


NOISE = np.concatenate([np.full(3, .1), np.full(3, .2), np.full(3, .05), np.zeros(3), np.full(29, .03), np.full(29, 1.5), np.zeros(33)]).astype(np.float32)


class PushEnv:
    """G1 joystick task of the parent with dense pushes. Differences from the parent task:
      - a push every 1.4-3 s, 70% lateral and mostly toward the standing leg, size drawn up to a curriculum limit (parent: every 5-10 s, any direction);
      - for `window` controls after a push the terms that prescribe the gait (foot-height clock, hip and pose deviation,
        foot slip) are switched off, so a quick or crossing step is not punished;
      - the hip-deviation term is relaxed for both lateral directions (the parent relaxes it only for walking left);
      - falling ends the episode by the benchmark definition; leg-leg contact is simulated instead of ending it."""

    def __init__(self, W, seed=0, window=60, ankle_limit=0.):
        self.W, self.n = W, W.n; self.rng = np.random.default_rng(seed); self.window = window; n = self.n
        c, r = W.jr.mean(1), W.jr[:, 1] - W.jr[:, 0]; self.slo, self.shi = c - .475 * r, c + .475 * r
        self.hip = [W.names.index(s + j) for s in ('left_', 'right_') for j in ('hip_roll_joint', 'hip_yaw_joint')]
        self.ankle = [i for i, x in enumerate(W.names) if 'ankle' in x]; self.ankle_limit = ankle_limit
        self.knee = [W.names.index(s + 'knee_joint') for s in ('left_', 'right_')]
        self.cmd = np.zeros((n, 3), np.float32); self.last = np.zeros((n, ACT), np.float32); self.ph = np.zeros((n, 2))
        self.dph = np.zeros((n, 1)); self.air = np.zeros((n, 2), np.float32); self.con = np.zeros((n, 2), bool)
        self.t = np.zeros(n, int); self.cmd_t = np.zeros(n, int); self.since = np.full(n, 10 ** 6); self.next = np.zeros(n, int)
        self.mag = np.zeros(n); self.limit = .8; self.stats = []
        self.reset(np.ones(n, bool)); self.t[:] = self.rng.integers(0, 900, n)

    def sample_cmd(self, k):
        u = self.rng.uniform(-1, 1, (k, 3)) * (1., .5, 1.); u[self.rng.random(k) < .1] = 0.
        slow = self.rng.random(k) < .35; u[slow] = np.array([.4, 0., 0.])   # the command used by the recovery benchmark
        return u.astype(np.float32)

    def reset(self, m):
        k = int(m.sum())
        if not k: return
        W, r = self.W, self.rng; q = np.zeros((k, 36)); q[:, 2] = W.m.key('knees_bent').qpos[2]
        yaw = r.uniform(-np.pi, np.pi, k); q[:, 3], q[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
        q[:, 7:] = W.qdef * r.uniform(.5, 1.5, (k, ACT)); v = np.zeros((k, 35)); v[:, :6] = r.uniform(-.5, .5, (k, 6))
        W.q[m], W.v[m] = q, v
        self.cmd[m] = self.sample_cmd(k); self.last[m] = 0; self.ph[m] = (0., np.pi); self.dph[m] = TWO_PI * DT * r.uniform(1.25, 1.5, (k, 1))
        self.air[m] = 0; self.con[m] = False; self.t[m] = 0; self.cmd_t[m] = 0; self.since[m] = 10 ** 6; self.next[m] = r.integers(25, 100, k)

    def push(self):
        m = self.t == self.next; k = int(m.sum())
        if not k: return
        r = self.rng; yaw = np.arctan2(*self.W.rot()[m][:, [1, 0], 0].T)
        pl = self.ph[m, 0]   # left-foot phase, 0 = top of its swing
        # A push toward the leg that is standing or about to land is the one the parent fails: aim 75% of the lateral ones there.
        hard = np.where((pl > -1.9) & (pl < .6), -1, np.where((pl > 1.24) | (pl < -2.54), 1, 0)); rnd = np.where(r.random(k) < .5, 1, -1)
        side = np.where((hard != 0) & (r.random(k) < .75), hard, rnd) * np.pi / 2 + r.uniform(-.45, .45, k)
        th = yaw + np.where(r.random(k) < .7, side, r.uniform(-np.pi, np.pi, k)); a = self.limit * np.where(r.random(k) < .7, r.uniform(.6, 1., k), r.uniform(.2, .6, k))
        self.W.v[m, :2] += np.stack([a * np.cos(th), a * np.sin(th)], 1)
        self.since[m] = 0; self.mag[m] = a; self.next[m] = self.t[m] + r.integers(70, 150, k)

    def observe(self, noise=1.):
        W = self.W; R = W.rot(); lin = W.sensor('local_linvel_pelvis'); gy = W.sensor('gyro_pelvis'); g = -R[:, 2]
        q, qd = W.q[:, 7:] - W.qdef, W.v[:, 6:]
        o = np.concatenate([lin, gy, g, self.cmd, q, qd, self.last, np.cos(self.ph), np.sin(self.ph)], 1).astype(np.float32)
        if noise: o = o + noise * NOISE * self.rng.uniform(-1, 1, o.shape).astype(np.float32)
        fv = np.concatenate([W.sensor('left_foot_global_linvel'), W.sensor('right_foot_global_linvel')], 1)
        p = np.concatenate([o, gy, W.sensor('accelerometer_pelvis'), g, lin, W.sensor('global_angvel_pelvis'), q, qd, W.q[:, 2:3],
                            W.force, self.con, fv, self.air], 1).astype(np.float32)
        return o, p

    def step(self, act):
        W = self.W; self.push(); target = np.clip(W.qdef + .5 * act, W.lo, W.hi); bad = W.step(target)
        z, up = W.q[:, 2], W.rot()[:, 2, 2]; fall = bad | (up < .45) | (z < .42)
        load = np.linalg.norm(np.stack([W.sensor('left_foot_force'), W.sensor('right_foot_force')], 1), axis=2); con = load > .04 * W.weight
        first = (self.air > 0) & (con | self.con); self.air += DT; free = self.since < self.window
        lin, gy = W.sensor('local_linvel_pelvis'), W.sensor('gyro_pelvis'); tz = W.sensor('upvector_torso'); wt = W.sensor('global_angvel_torso')
        q = W.q[:, 7:]; e = np.abs(q - W.qdef); c = self.cmd; still = np.linalg.norm(c, axis=1) < .01
        hw = np.ones((self.n, 4)); hw[np.abs(c[:, 1]) > .1] = (0., 1., 0., 1.)
        x = np.clip((np.fmod(self.ph + np.pi, TWO_PI)) / TWO_PI, 0, 1); bez = lambda s: s ** 3 + 3 * s * s * (1 - s)
        rz = .15 * np.where(x <= .5, bez(2 * x), 1 - bez(2 * x - 1))
        fz = np.stack([W.sensor('accelerometer_torso')[:, 2], W.sensor('gyro_torso')[:, 2]], 1)
        moving = (np.linalg.norm(W.sensor('global_linvel_pelvis')[:, :2], axis=1) > .1) | (np.abs(W.sensor('global_angvel_pelvis')[:, 2]) > .1) | ~still
        lost = np.exp(-((c[:, :2] - lin[:, :2]) ** 2).sum(1) / .25)
        r = (lost + .75 * np.exp(-(c[:, 2] - gy[:, 2]) ** 2 / .25) - .15 * (wt[:, :2] ** 2).sum(1)
             - 2. * ((tz - (.073, 0., 1.)) ** 2).sum(1) + 2. * (np.minimum(self.air - .2, .3) * first).sum(1)
             - .01 * np.maximum(load - 500, 0).sum(1) - 1. * (np.maximum(self.slo - q, 0) + np.maximum(q - self.shi, 0)).sum(1)
             - .1 * e[:, self.knee].sum(1) * ~free - 1. * e.sum(1) * still * ~free
             + ~free * (np.exp(-((fz - rz) ** 2).sum(1) / .01) * moving - .1 * (e ** 2).sum(1) - .25 * (e[:, self.hip] * hw).sum(1)
                        - .25 * (np.linalg.norm(W.sensor('global_linvel_pelvis')[:, :2], axis=1)[:, None] * con).sum(1)))
        # During the window the masked terms are replaced by a constant so a push is neither a gain nor a loss by itself.
        if self.ankle_limit:   # ankles within 0.10 rad of the stop, also while recovering from a push
            qa, lim = q[:, self.ankle], W.jr[self.ankle]
            r = r - self.ankle_limit * (np.maximum(lim[:, 0] + .1 - qa, 0) + np.maximum(qa - lim[:, 1] + .1, 0)).sum(1)
        r = r + free * .35 - .02 * ((act - self.last) ** 2).sum(1) * .5
        r = np.clip(r, -8, 8) * DT - 4. * fall
        self.air *= ~con; self.con = con; self.last = act.astype(np.float32)
        self.ph = np.fmod(self.ph + self.dph + np.pi, TWO_PI) - np.pi; self.t += 1; self.cmd_t += 1; self.since += 1
        end = (self.since == 100) | (fall & (self.since < 100))
        self.stats += list(zip(self.mag[end], fall[end]))
        timeout = (self.t >= 1000) & ~fall
        m = self.cmd_t > 500; self.cmd[m] = self.sample_cmd(int(m.sum())); self.cmd_t[m] = 0
        return r.astype(np.float32), fall, timeout, free


# ---- networks ---------------------------------------------------------------------------------------------------
def mlp(xp, act, layers, x):
    for i, (k, b) in enumerate(layers):
        x = x @ k + b
        if i < len(layers) - 1: x = act(x)
    return x


def np_policy(params, norm):
    s = lambda x: x / (1 + np.exp(-np.clip(x, -60, 60)))
    return lambda o: np.tanh(mlp(np, s, params['policy'], (o - norm['mean_state']) / norm['std_state'])[:, :ACT])


# ---- fixed evaluation -------------------------------------------------------------------------------------------
def evaluate(z, meta, params, norm, threads, mags=(.6, .9, 1.2, 1.5), phases=16, seeds=2, T=170):
    """Deterministic, noise-free: 8 push directions x sizes x gait phases, then unpushed command tracking."""
    pol = np_policy(params, norm); dirs = ('front', 'front_left', 'left', 'back_left', 'back', 'back_right', 'right', 'front_right')
    J = [(d, m, 60 + int(round(k * 34 / phases)), s) for d in range(8) for m in mags for k in range(phases) for s in range(seeds)]
    cmds = [(.4, 0, 0), (1., 0, 0), (-.6, 0, 0), (0, .4, 0), (0, -.4, 0), (0, 0, .8), (0, 0, -.8), (0, 0, 0)]
    n = len(J) + 8 * len(cmds); W = Walkers(z, meta, n, threads); E = PushEnv(W, 1); r = np.random.default_rng(7)
    q = np.zeros((n, 36)); key = W.m.key('knees_bent').qpos; q[:] = key; q[:, 7:] += r.uniform(-.03, .03, (n, ACT))
    W.q[:], W.v[:] = q, 0; E.last[:] = 0; E.ph[:] = (0., np.pi); E.dph[:] = meta['phase_dt']; E.next[:] = 10 ** 9; E.t[:] = 0; E.air[:] = 0
    E.cmd[:] = (.4, 0, 0); E.cmd[len(J):] = np.repeat(cmds, 8, 0); dead = np.zeros(n, bool); err = []; path = []; width = np.full(n, 9.)
    tp = np.array([j[2] for j in J] + [10 ** 9] * (n - len(J))); ang = np.array([j[0] for j in J]) * np.pi / 4; mag = np.array([j[1] for j in J])
    W.step(np.tile(W.qdef, (n, 1)), 1)
    for t in range(60 + 34 + T):
        m = np.flatnonzero(tp == t)
        if len(m):
            yaw = np.arctan2(*W.rot()[m][:, [1, 0], 0].T); W.v[m, 0] += mag[m] * np.cos(yaw + ang[m]); W.v[m, 1] += mag[m] * np.sin(yaw + ang[m])
        _, fall, _, _ = E.step(pol(E.observe(0.)[0])); E.cmd_t[:] = 0
        dead |= fall
        if fall.any():   # park fallen robots so they cannot disturb the numerics
            W.q[dead], W.v[dead] = key, 0
        if t >= 60: err.append(np.concatenate([W.sensor('local_linvel_pelvis')[len(J):, :2], W.sensor('gyro_pelvis')[len(J):, 2:]], 1))
    f = dead[:len(J)].reshape(8, len(mags), -1); e = np.mean(err, 0).reshape(len(cmds), 8, 3).mean(1)
    push = {d: [int(x) for x in f[i].sum(1)] for i, d in enumerate(dirs)}
    lat = f[[2, 6]].sum((0, 2)); nominal = dict(falls=int(dead[len(J):].sum()), command=cmds, measured=e.round(2).tolist(),
        rms_error=round(float(np.sqrt(((e - np.array(cmds)) ** 2).mean())), 4))
    return dict(sizes_mps=list(mags), trials_per_cell=f.shape[2], falls=push, lateral_falls=[int(x) for x in lat], total_falls=int(f.sum()),
                total_trials=int(f.size), nominal=nominal)


# ---- PPO --------------------------------------------------------------------------------------------------------
def import_jax():
    """The lab JAX build needs its pinned nvcc shim applied before the first import."""
    shim = Path(os.environ.get('IARL_NVCC_COMPAT', Path.home() / 'nguyenbui/humanoid/G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1'))
    if (shim / 'nvcc_compat.py').is_file() and 'jax' not in sys.modules:
        sys.path.insert(0, str(shim)); import nvcc_compat; print('NVCC_COMPAT', nvcc_compat.apply(), flush=True)
    import jax; print('LATERAL_DEVICE', jax.default_backend(), jax.devices(), flush=True); return jax


def train(a):
    import_jax()
    import jax, jax.numpy as jp, optax
    z, meta = load_data(a.data); params, norm = parent_params(z)
    if a.policy: params, norm = load_policy(a.policy)
    out = Path(a.out); out.mkdir(parents=True); log = open(out / 'train.jsonl', 'x')
    b = params['policy'][-1][1].copy(); b[ACT:] += a.explore; params['policy'][-1] = (params['policy'][-1][0], b)   # wider action noise
    parent = jax.tree_util.tree_map(jp.asarray, parent_params(z)[0]['policy']); params = jax.tree_util.tree_map(jp.asarray, params)
    W = Walkers(z, meta, a.envs, a.threads, variants=16, seed=a.seed); E = PushEnv(W, a.seed, ankle_limit=a.ankle_limit); W.step(np.tile(W.qdef, (a.envs, 1)), 1)
    E.limit = a.start_push; idx, sign = mirror_maps(meta['joint_names'])
    nm = {k: jp.asarray(v) for k, v in norm.items()}; sw = jax.nn.swish
    lr = optax.inject_hyperparams(optax.adam)(learning_rate=a.lr); opt = optax.chain(optax.clip_by_global_norm(1.), lr); state = opt.init(params)

    def dist(p, o):
        x = mlp(jp, sw, p, (o - nm['mean_state']) / nm['std_state']); return x[..., :ACT], jax.nn.softplus(x[..., ACT:]) + .001
    def value(p, o): return mlp(jp, sw, p, (o - nm['mean_privileged_state']) / nm['std_privileged_state'])[..., 0]
    def logp(mu, sd, u): return (-.5 * ((u - mu) / sd) ** 2 - jp.log(sd) - .5 * math.log(TWO_PI) - 2 * (math.log(2) - u - jax.nn.softplus(-2 * u))).sum(-1)

    @jax.jit
    def act(p, o, pr, k):
        mu, sd = dist(p['policy'], o); u = mu + sd * jax.random.normal(k, mu.shape); return u, jp.tanh(u), logp(mu, sd, u), value(p['value'], pr), mu, sd
    value_j = jax.jit(lambda p, o: value(p['value'], o))

    def loss(p, b, freeze):
        mu, sd = dist(p['policy'], b['o']); lp = logp(mu, sd, b['u']); ratio = jp.exp(lp - b['lp'])
        pg = -jp.minimum(ratio * b['adv'], jp.clip(ratio, .8, 1.2) * b['adv']).mean()
        v = value(p['value'], b['pr']); vl = .5 * ((v - b['ret']) ** 2).mean() / b['rv']
        mm, _ = dist(p['policy'], mirror_obs(b['o'], idx, sign, jp)); sym = ((jp.tanh(mm)[..., idx] * sign - jp.tanh(mu)) ** 2).sum(-1).mean()
        pm, _ = dist(parent, b['o']); keep = (((jp.tanh(pm) - jp.tanh(mu)) ** 2).sum(-1) * b['calm']).mean()
        kl = (jp.log(sd / b['sd']) + (b['sd'] ** 2 + (b['mu'] - mu) ** 2) / (2 * sd ** 2) - .5).sum(-1).mean()
        ent = jp.log(sd).sum(-1).mean()
        return jp.where(freeze, 0., pg + a.mirror * sym + a.keep * keep - a.entropy * ent) + vl, dict(kl=kl, vl=vl, sym=sym, keep=keep, sd=sd.mean())

    @jax.jit
    def update(p, s, b, freeze):
        (_, i), g = jax.value_and_grad(loss, has_aux=True)(p, b, freeze); u, s = opt.update(g, s, p); return optax.apply_updates(p, u), s, i

    key = jax.random.PRNGKey(a.seed); rng = np.random.default_rng(a.seed); o, pr = E.observe(); steps = it = 0; t0 = time.time(); best = None; rate = a.lr
    mb = a.envs * a.unroll // a.minibatches; next_eval = a.eval_every
    while steps < a.steps and time.time() - t0 < 3600 * a.max_hours:
        B = {k: [] for k in ('o', 'pr', 'u', 'lp', 'v', 'mu', 'sd', 'r', 'd', 'calm')}
        for _ in range(a.unroll):
            key, k = jax.random.split(key); u, ac, lp, v, mu, sd = (np.asarray(x) for x in act(params, o, pr, k))
            r, fall, tout, free = E.step(ac)
            done = fall | tout
            if tout.any(): r = r + a.gamma * tout * np.asarray(value_j(params, E.observe()[1]))
            for n_, x in zip(B, (o, pr, u, lp, v, mu, sd, r, done, ~free)): B[n_].append(x)
            E.reset(done); o, pr = E.observe()
        B = {k: np.stack(v) for k, v in B.items()}; last = np.asarray(value_j(params, pr)); adv = np.zeros_like(B['r']); g = 0.
        for t in reversed(range(a.unroll)):
            nv = last if t == a.unroll - 1 else B['v'][t + 1]; nd = 1. - B['d'][t]
            g = B['r'][t] + a.gamma * nv * nd - B['v'][t] + a.gamma * a.lam * nd * g; adv[t] = g
        ret = adv + B['v']; steps += a.envs * a.unroll; it += 1
        F = {k: jp.asarray(B[k].reshape((-1,) + B[k].shape[2:]).astype(np.float32)) for k in ('o', 'pr', 'u', 'lp', 'mu', 'sd', 'calm')}
        F['adv'] = jp.asarray(((adv - adv.mean()) / (adv.std() + 1e-6)).ravel()); F['ret'] = jp.asarray(ret.ravel()); rv = jp.asarray(max(float(ret.var()), 1e-3))
        kls = []
        for _ in range(a.epochs):
            perm = rng.permutation(a.envs * a.unroll)
            for j in range(a.minibatches):
                ii = jp.asarray(perm[j * mb:(j + 1) * mb]); params, state, info = update(params, state, dict({k: v[ii] for k, v in F.items()}, rv=rv), it <= a.critic_warmup)
                if it > a.critic_warmup: kls.append(float(info['kl']))
        if kls:   # adaptive learning rate keeps the policy step near the target size
            k = np.mean(kls); rate = float(np.clip(rate * (.7 if k > 2 * a.kl else 1.2 if k < .5 * a.kl else 1.), 1e-5, 1e-3)); state[1].hyperparams['learning_rate'] = jp.asarray(rate)
        if len(E.stats) > 1500:   # raise the push limit while pushes in the top quarter of the range are survived
            s = np.array(E.stats[-3000:]); top = s[s[:, 0] > .75 * E.limit]; fr = top[:, 1].mean() if len(top) else 1.
            if fr < .25: E.limit = min(a.max_push, E.limit + .05)
            E.stats = E.stats[-500:] if fr < .25 else E.stats[-3000:]
        else: fr = float('nan')
        if it % 5 == 0 or steps >= a.steps:
            row = dict(steps=steps, sps=round(steps / (time.time() - t0)), limit=round(E.limit, 2), top_fall=round(float(fr), 3), reward=round(float(B['r'].mean() / DT), 3),
                       lr=rate, **{k: round(float(v), 4) for k, v in info.items()}); log.write(json.dumps(row) + '\n'); log.flush(); print('LATERAL_TRAIN', json.dumps(row), flush=True)
        if steps >= next_eval or steps >= a.steps or time.time() - t0 >= 3600 * a.max_hours:
            next_eval += a.eval_every; pn = jax.tree_util.tree_map(np.asarray, params); ev = evaluate(z, meta, pn, norm, a.threads); f = out / f'policy_{steps:010d}.npz'
            save_policy(f, pn, norm); score = (ev['nominal']['falls'] > 0 or ev['nominal']['rms_error'] > a.max_track_error, ev['total_falls'])   # ordinary walking comes first
            log.write(json.dumps(dict(eval=ev, policy=f.name)) + '\n'); log.flush(); print('LATERAL_EVAL', f.name, json.dumps(ev), flush=True)
            if best is None or score < best[0]: best = (score, f.name, ev)
            (out / 'result.json').write_text(json.dumps(dict(best=best[1], eval=best[2], steps=steps, wall_s=round(time.time() - t0),
                args={k: str(v) for k, v in vars(a).items()}), indent=2))   # kept current, so an interrupted run is still usable
    print('LATERAL_BEST', best[1], json.dumps(best[2]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('train', 'eval', 'homie-plan')); p.add_argument('--data', required=True); p.add_argument('--policy'); p.add_argument('--out')
    p.add_argument('--threads', type=int, default=os.cpu_count()); p.add_argument('--seed', type=int, default=0)
    f = lambda n, t, d: p.add_argument('--' + n, type=t, default=d)
    f('steps', float, 60e6); f('envs', int, 4096); f('unroll', int, 24); f('epochs', int, 3); f('minibatches', int, 8); f('lr', float, 3e-4); f('kl', float, .02)
    f('gamma', float, .99); f('lam', float, .95); f('entropy', float, 1e-3); f('mirror', float, 0.); f('keep', float, .05); f('critic-warmup', int, 10)
    f('explore', float, .6); f('start-push', float, .6); f('max-push', float, 1.8); f('eval-every', float, 2e6); f('ankle-limit', float, 0.); f('max-hours', float, 5.); f('max-track-error', float, .14)
    a = p.parse_args()
    if a.command == 'homie-plan':
        if not a.policy: p.error('homie-plan needs --policy')
        print(json.dumps(homie_host_plan(a.data, a.policy), sort_keys=True), flush=True)
    elif a.command == 'train':
        if not a.out: p.error('train needs --out')
        train(a)
    else:
        z, meta = load_data(a.data); params, norm = load_policy(a.policy) if a.policy else parent_params(z)
        print('LATERAL_EVAL', json.dumps(evaluate(z, meta, params, norm, a.threads)), flush=True)


if __name__ == '__main__': main()
