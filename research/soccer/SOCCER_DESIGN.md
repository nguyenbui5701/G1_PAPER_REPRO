# Option A (MoCap-Faithful) Reproduction: Locomotion-Grounded Multi-Directional Humanoid Soccer Kicking

- **Reference Paper:** *"Locomotion-Grounded Humanoid Soccer: Task-Gated Reinforcement Learning of a Multi-Directional Kicking Library"* (`arXiv:2609.38852v1`, KAIST, 2026)
- **Git Branch:** `experiment/iarl-v1-soccer-kick` (branched cleanly from frozen `experiment/iarl-v1-cm-ul-native` at `b9d9af962764931cae84b29d29064aa766fd35ab`; zero edits to `research/cmul/*`)
- **Frozen Locomotion Backbone:** `LP1` (`policy_0058097664.npz`, SHA256 `878ffc141e800ecf4f7591ba3bcaf752ffd605a94c34e8e0b87274e210a45ad6`, `58.1M` steps)
- **Contract Phase / Token / SHA (`soccer-s1`):** `soccer-s1` / `SOCCER_S1_9M_3584SGD` / `f3f4a1d8a7d10ac35eab8d5ee1f98d72f9f81ab838439cc44c2d0bc0bfbc8b7d` (`COMPLETE_EVALUATION`, `HOLD_SOCCER_S1`, `KICK_L_FWD_0 = 4.64 m/s, 372 N, 0.69 m`)
- **Contract Phase / Token / SHA (`soccer-s2`):** `soccer-s2` / `SOCCER_S2_10M_4096SGD` / `90eca12f1a1d3cb61c8f9d4283ba076d56db5b3b5bf407acc4064f0e32d9258a` (warm-start from `policy_SOCCER_S1_FINAL.npz` `0258b4a6...`; `runtime_authorized = False`)

---

## 1. Architecture & Paper Mapping

| Paper Component (`arXiv:2609.38852v1`) | Implementation in `research/soccer/` |
|---|---|
| **Hard-Zero Task-Mode Gating (Eq. 2)** | `g_act == 0.0` in `LOCO` → `delta_q == 0.000000 rad` (`0.00 MAE` to frozen `LP1`). Smooth 8-step cosine ramp-out at `KICK → LOCO` handoff (6-step on `MID_SWING_ABORT`). Actor PPO gradients & `approx_kl` masked by `(g_act > 1e-3)` while critic trains across all steps. |
| **Observation Masking (Sec. III-A) & Sensor Realism (Sec. IV-F)** | `182D` actor obs (`103D` normalized `LP1` + `79D` kick block). All kick fields masked to `0.0` during `LOCO`; `mode_onehot` (2D) is never masked. `ball_pos_h` adds `±1.5 cm` Gaussian XY noise during training; asymmetric `196D` critic sees ground-truth ball/root state. |
| **6-Skill Multi-Directional Library + Azimuth Aim (Eq. 3–4)** | Exact 30-body XML 3D FK (`kick_motions.py`, `XML_PARITY_ERR = 0.0`) generating 6 symmetric 50 Hz clips (`T = 72`, `1.44 s`) at `0°, ±35°, ±60°`. Combined with continuous target aim $\theta \in [-15^\circ, +15^\circ]$ at $D = 5.0\text{ m}$ → continuous `[-75°, +75°]` (`150°`) azimuth coverage with `10°` overlap. Supports drop-in external holosoma `.npz` MoCap files via `--motion-npz-dir`. |
| **Capture-Point Potential-Based Shaping (Eq. 5)** | Exact `balance_potential.py` formula: $\xi = p_{\text{pelvis},xy} + v_{\text{pelvis},xy}\sqrt{\max(z, 10^{-3})/9.81}$, $\Phi = \exp(-d/r_{\text{sup}})\cdot\mathrm{clip}((z - 0.45)/(0.755 - 0.45), 0, 1)$, $F(s,s') = \gamma \Phi(s') - \Phi(s)$ with $\gamma = 0.99$ matching PPO GAE; $\Phi(s') = 0$ **only** on true falls (never on horizon truncations or mode switches). |
| **Full-Body MoCap Tracking (`wbt_rewards.py`)** | `MotionStrikeDofPosErrorExp` (`mean_j exp(-e_j^2/0.45^2)`), joint velocity, root pos/height, 3D feet pos/vel (`motion_global_feet_lin_vel`), and linear deadband `StrikeDofDivergencePenalty` (`relu(|q - q_ref| - 0.35)`). Attenuated smoothly to `0.35×` only inside `|clip_t - 27| <= 6` so the foot adapts freely to `±6 cm` ball jitter and `±15°` aim commands. |
| **Shooting Suite + Authors' Fixes (`shooting.py`)** | Direct physical MJX/MuJoCo `ball ↔ kick_foot` normal-force detection (`>= 1.5 N`); `~has_kicked`-gated `ball_proximity` & `contact_orientation`; `foot_strike_pitch`; dense `ball_contact_hit`; latched peak `max_ball_speed` with `v_ref = 2.5 m/s` over full post-trigger window; `error_ball_to_target`; `has_kicked`-gated `predicted_error_ball_to_target` & `ball_over_line`; one-shot 10-step `goal_success_burst`; `10×` pre-contact `alive` attenuation; weak-foot & self-feet penalties. |
| **Kick Safety & Recovery (`kick_safety.py`, `unified_reward_cfg.py`)** | Clamped squared `excess_foot_contact_force` (`> 3 BW`), `hard_foot_landing` (`> 2.0 m/s`), `excess_base_lin_vel` (`> 1.0 m/s`), `stance_slip`, `no_fly`, `action_rate`, second-order `KickActionSmoothness`, plus ramped post-strike recovery posture (`height`, `tilt`, `feet_width`, `yaw_rate`). |

---

## 2. Verified 6-Skill 3D FK Reference Library (`kick_motions.py`)

All 6 clips are verified against `cm2_robot.xml` (`XML_PARITY_ERR = 0.0`, `limit_excess = 0.000000` after mirroring):

| Skill | Foot | Target Bearing | FK Impact Bearing | Impact Speed | `instep_z` | Min Sole / Toe Clearance | Min Feet Dist | CoM XY Err | Ball Nom XY |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `RIGHT_FWD` | Right | `0.0°` | `+0.7°` | `3.94 m/s` | `0.091 m` | `+6.1 / +4.3 cm` | `0.223 m` | `0.049 m` | `[0.343, -0.039]` |
| `LEFT_FWD` | Left | `0.0°` | `-0.7°` | `3.94 m/s` | `0.091 m` | `+6.1 / +4.3 cm` | `0.223 m` | `0.049 m` | `[0.343, +0.039]` |
| `RIGHT_DIAG` | Right | `+35.0°` | `+34.3°` | `3.74 m/s` | `0.082 m` | `+6.2 / +4.3 cm` | `0.230 m` | `0.047 m` | `[0.333, -0.020]` |
| `LEFT_DIAG` | Left | `-35.0°` | `-34.3°` | `3.74 m/s` | `0.082 m` | `+6.2 / +4.3 cm` | `0.230 m` | `0.047 m` | `[0.333, +0.020]` |
| `RIGHT_LAT` | Right | `+60.0°` | `+57.8°` | `3.69 m/s` | `0.080 m` | `+6.1 / +4.1 cm` | `0.237 m` | `0.058 m` | `[0.308, -0.023]` |
| `LEFT_LAT` | Left | `-60.0°` | `-57.8°` | `3.69 m/s` | `0.080 m` | `+6.1 / +4.1 cm` | `0.237 m` | `0.058 m` | `[0.308, +0.023]` |

---

## 3. Physics, Parity Gate, Training Budget, & Independent CPU Evaluation

- **Scene Physics:** Untouched `LP1` Unitree G1 (`29 DoF`, identical masses/inertias/PD gains/5 base contact pairs) + free 6-DOF FIFA soccer ball (`radius = 0.11 m`, `mass = 0.43 kg`, `nq = 43, nv = 41, nu = 29`). Adds massless (`density="0"`, `group="3"`, `contype="0" conaffinity="0"`) boot-instep boxes (`left/right_foot_instep` on `*_ankle_roll_link`) and anatomical shin capsules (`left/right_shin_ball`, `r = 4.0 cm` on `*_knee_link`) paired exclusively with `soccer_ball` — zero change to `LP1` floor/self physics or body masses (`< 1e-6 kg` invariance verified at `plan`). Explicit `<contact><pair>` for `ball ↔ floor` (`solref="0.018 0.70"`), `ball ↔ {left,right}_foot{,_instep}` (`solref="0.015 0.55"`, `solimp="0.95 0.99 0.001 0.5 2"`), and `ball ↔ {left,right}_shin_ball/thighs/torso`.
- **Mandatory Live Solver Parity Gate (before Adam step 1):**
  1. `LP1` JAX vs NumPy max diff `< 1e-5`; zero-init residual `== 0.000000`.
  2. Probe A: `RIGHT_FWD` strike against live free FIFA ball on BOTH CPU MuJoCo (`iter=50/20`) and MJX (`iter=12/10`) verifying physical foot↔ball contact (`>= 5 N`), launch speed (`>= 1.2 m/s`), and cross-solver parity (`|v_cpu - v_mjx| <= 1.5 m/s`).
  3. Probe B: 40-control free-base `LP1` walking (`vx = 0.25 m/s`, `g_act = 0.0`) on BOTH CPU and MJX (`rz_min >= 0.60 m`, `tilt_max <= 20°`).
- **Training Budget (`soccer-s1`):** `N_ENVS = 1024`, `HORIZON = 160` (`3.20 s`), `56` rollouts (`9,175,040` transitions, `<= 3,584` Adam updates, `4` critic warmups + `[0.30, 0.65]` 2-rollout cold-start ramp, adaptive KL `[0.020, 0.036]`, `6,000 s` watchdog). Mode mix: `55% KICK_STANCE`, `20% KICK_FROM_WALK`, `10% KICK_ABORT`, `15% LOCO_PURE`.
- **Training Budget (`soccer-s2`):** Warm-start from `policy_SOCCER_S1_FINAL.npz` (`0258b4a6...`), `N_ENVS = 1024`, `HORIZON = 160`, `64` rollouts (`10,485,760` transitions, `<= 4,096` Adam updates): R1–R2 one-way `LEFT (frozen teacher) → RIGHT` mirror distillation + critic warmup (`lr_clone = [1.5e-3, 8e-4]`, followed by `log_std` symmetrization & fresh actor Adam state), R3–R6 critic warmup on bilateral kicking, R7–R64 full PPO with gentle soft symmetry regularizer (`w_sym = 0.08`), randomized initial `LP1` gait phase, directional target-projected speed (`0.20 raw + 0.80 projected`), multi-scale target/ray kernels (`1.8 m` exp + `0.75 m` Gaussian), `4.0×` Capture-Point shaping, `0.55×` impact tracking mod, and `0.35 * pre_vx` braking lead on `KICK_FROM_WALK`.
- **12-Episode Symmetric CPU MuJoCo (`iter=50/20`) Eval (`soccer-s2`):** `LOCO_WALK_FWD`, `LOCO_WALK_TURN`, `KICK_R_FWD_{0,P10,M10}`, `KICK_L_FWD_0`, `KICK_{R,L}_DIAG_0`, `KICK_{R,L}_LAT_0`, `HANDOFF_IN_MOTION`, `HANDOFF_MID_SWING_ABORT`.
- **External MoCap `.npz` Override:** Place real Holosoma/BeyondMimic `.npz` clips named `right_fwd.npz`, `left_fwd.npz`, `right_diag.npz`, `left_diag.npz`, `right_lat.npz`, `left_lat.npz` in a directory and export `SOCCER_MOTION_NPZ_DIR=/path/to/clips` (or pass `--motion-npz-dir`).
