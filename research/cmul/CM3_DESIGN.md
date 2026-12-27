# CM3 — ContactMimic Whole-Body Contact-Conditioned PPO Design (HELD)

Status: **CM3-S0 HOST IMPLEMENTATION & STATIC VERIFICATION COMPLETE / NATIVE GPU PREFLIGHT (`CM3-S1`) & PPO PILOT (`CM3-S2`) HELD** (`runtime_authorized = false`, `optimizer_updates = 0`).
Branch: `experiment/iarl-v1-cm-ul-native`. Implemented in `research/cmul/cm3.py`, `research/cmul/test_cm3.py`, and `research/cmul/launch.sh`; native GPU execution requires explicit owner `plan` + one-use run tokens (`CM3S1_65536_0SGD`, `CM3S2_4M_512SGD`).

---

## 1. Scientific Motivation & Empirical Evidence from `CM2-R1..R11`

Across 11 deterministic MuJoCo 3.2.7 CPU diagnostic rounds (`CM2-R1..R11`, all `0` SGD, exact archive replays verified), we established both the verified evaluation infrastructure and the exact physical ceiling of frozen-locomotion heuristics:

1. **Evaluation Solver Fix Proven (`CM2-R11`):** Increasing MuJoCo CPU solver budget post-compile from the MJX-inherited `iterations=3, ls_iterations=5` to `iterations=50, ls_iterations=20` reduced active penetrating Part A `F == 0.0 N` phantom-contact substeps from **21–46% (`R3..R10`) down to `0 / 172` (`0.0%`)**, achieving `hold_mean_gap = 0.02 mm` (`max_pair_A = 8.66 N << 20 N`, `0` unwanted/self force, `0` false positives in `CONTACT_OFF`, byte-identical `CONTACT_ON / WRONG_PART`).
2. **Physical Ceiling of Frozen Locomotion Proven:** Neither legacy `R38` (`R1..R5`) nor pinned `LP1` (`policy_0058097664.npz`, `R6..R11`) can sustain `>= 10` consecutive full-10-substep `>= 1 N` contact controls on a floating-base G1 using a bounded `.28 rad` 2-joint arm residual alone:
   - Applying `3–8 N` against a fixed surface pushes the floating base backward `-45..-63 mm` (`-2 mm / 20 ms`), causing soft-wrist yield (`kp = 2 Nm/rad`) and brief `sub=7..9` separation.
   - Pushing `cmd_vx` higher (`0.36 m/s`, R10) activates LP1's `1.375 Hz` walking gait (`waist_yaw` twist `-14.8 mm` X, `shoulder_roll/yaw` lateral slide `-38.1 mm` Y), while locking `waist_yaw` (R11) disrupts angular-momentum balance (`tilt 3.86 -> 7.30 deg`, `rx -> -62.9 mm`).
3. **Alignment with ContactMimic (`arXiv:2607.08742`):** This directly confirms ContactMimic's core thesis — reliable contact-rich whole-body interaction requires a **whole-body policy trained with explicit part-level binary contact commands, contact-following rewards, and trajectory augmentation that decouples contact intent from pure kinematics**, so legs, waist, and arms jointly brace against reaction forces without drifting backward.

---

## 2. Architecture & Formulation (Faithful to ContactMimic on Unitree G1 + LP1 Parent)

### 2.1 Policy Structure & Parent Initialization
- **Frozen Locomotion Base + Learned Whole-Body Residual (or Warm-Started Fine-Tune):**
  - **Parent Policy:** Pinned `LP1` lateral-push walker (`iarl_lateral_push_train_cd9XRY9Q/run/policy_0058097664.npz`, `1,706,192 B`, SHA256 `878ffc141e800ecf4f7591ba3bcaf752ffd605a94c34e8e0b87274e210a45ad6`, `103D` proprioception, `29D` tanh action at `50 Hz`, `default_pose + 0.5 * a`).
  - **Option 1 (Recommended — Whole-Body Residual PPO on Frozen LP1):** Keep `LP1` actor frozen as an immutable prior `a_base(o_103)`, and train a separate contact-conditioned residual actor `Δa = π_θ(o_cm3)` over **all 29 DOFs** (legs + waist + arms, following the proven `LM2-A V4.2-COORD` zero-initialized latent residual pattern with bounded per-group action caps: legs `±0.12 rad`, waist `±0.15 rad`, arms `±0.35 rad`, always clipped to native `jnt_range`).
  - **Why Whole-Body 29D Residual over Arm-Only:** Lower-body ankles/hips/knees and waist pitch/roll MUST learn to lean forward slightly and stiffen stance impedance against the `3–10 N` hand reaction force, eliminating the `-50 mm` floating-base pushback while preserving `LP1`'s recovery stability from step 0.

### 2.2 Observation Space (`o_cm3`, Proprioception + Explicit Contact Command, No Privileged Force in Actor)
Following ContactMimic's finding that **proprioception alone** suffices at deployment to encode runtime contact state (while critic uses privileged state during PPO training):
- **Actor Observation (`117D`):**
  1. `o_lp1` (`103D`): exact `LP1` proprioception (`linvel`, `gyro`, projected gravity, `cmd`, `q - default`, `qd`, `last_effective_action`, gait `cos/sin` phase) — with `cmd = [0, 0, 0]` (pure standing/bracing, no artificial walking velocity command!).
  2. **Explicit Part-Level Binary Contact Command** $\bar{c}_t \in \{0, 1\}^2$ (`2D`): `[cmd_contact_part_A, cmd_contact_part_B]` (for the CM2 two-sphere fixture, extensible to `K` body-part/object-part slots).
  3. **Target Contact Anchor in Pelvis Frame** (`6D`): local 3D vector from pelvis to commanded target surface (`p_target_local`) + local 3D vector from left hand to target (`p_hand_to_target_local`, zeroed when `NO_OBJECT` or `cmd = [0, 0]` per ContactMimic masking).
  4. **Reference Phase / Schedule Cue** (`3D`): smooth normalized reach-hold-release envelope `(alpha_t, is_hold_t, cmd_active_t)`.
  5. **Root-Anchor Drift Error** (`3D`): pelvis-frame `(dx, dy, dyaw)` relative to episode start so the policy can brace in place without needing an external walking velocity hack.
- **Privileged Critic Observation (`actor + privileged`, training only):** adds exact MuJoCo/MJX `pair_A_N`, `pair_B_N`, `unwanted_N`, `self_force_N`, `gap_A_m`, `gap_B_m`, and foot normal forces.

### 2.3 Contact-Following Rewards (ContactMimic Sec. III — No Task-Specific Heuristics)
All terms are computed strictly per control step (`dt = 0.02 s`, `10 × 2 ms` physics substeps) using actual pair normal forces:
1. **Contact Label Matching Reward ($r_{\text{match}}$):**
   - Let $c_t^{\text{A}} = \mathbb{1}[\min_{j=1..10} F_A^{(j)} \ge 1.0\text{ N}]$ (strict all-substep contact indicator matching `CM2` eval gate) and $c_t^{\text{any}} = \mathbb{1}[\max_{j} F_A^{(j)} > 0.2\text{ N}]$.
   - When $\bar{c}_t^{\text{A}} = 1$: reward `+2.0 * (n_substeps_ge_1N / 10.0) + 1.0 * c_t^A` PLUS smooth force-band bonus `exp(-((F_mean - 5.5) / 3.0)^2)` (encouraging steady `3–8 N`, safely below the `20 N` hard cap).
   - When $\bar{c}_t^{\text{A}} = 0$ (`CONTACT_OFF` / `NO_OBJECT`): strong false-positive penalty `-4.0 * c_t^{any}` + positive clearance bonus `exp(-((gap_A - 0.025) / 0.015)^2)`.
2. **Contact Distance Guidance ($r_{\text{dist}}$):**
   - When $\bar{c}_t^{\text{A}} = 1$: `1.0 * exp(-max(0, gap_A) / 0.04)` (guides hand to surface before touch, saturates at `gap <= 0` so it never incentivizes slamming past `20 N`).
   - When $\bar{c}_t^{\text{A}} = 0$: `0.5 * clip(gap_A / 0.015, 0, 1)` (cleanly separates `CONTACT_OFF` from `CONTACT_ON`).
3. **Whole-Body Stability & Bracing Preservation ($r_{\text{stab}}$):**
   - Root anchor retention: `exp(-(|dx|^2 + |dy|^2) / 0.02^2)` + upright tilt penalty + dual-support foot-slip penalty (`-2.0 * slip_rmse`) + action smoothness (`-0.05 * ||Δa_t - Δa_{t-1}||^2`) + residual L2 regularization (`-0.02 * ||Δa_t||^2`) + hard penalty on `unwanted_N > 0.5`, `self_force > 0.5`, `total_part_force > 15 N`, or `joint/torque` near limits.

### 2.4 Trajectory & Scene Augmentation (Decoupling Contact Commands from Kinematics)
Directly implementing ContactMimic's core augmentation scheme to prevent the policy from ignoring $\bar{c}_t$:
- **4 Balanced Command Modes in Every Rollout Batch:**
  1. `CONTACT_ON` ($\bar{c}_t = [1, 0]$ during `[64, 96)`, object present) — 35% of envs.
  2. `CONTACT_OFF` ($\bar{c}_t = [0, 0]$ throughout, **same object present at identical pose!**) — 30% of envs.
  3. `NO_OBJECT` ($\bar{c}_t = [0, 0]$, reach pose without fixture) — 15% of envs.
  4. `PERTURBED_FIXTURE_ON` ($\bar{c}_t = [1, 0]$, fixture `center_A` randomized `±3 cm` in X/Y/Z and timing shifted `±8` controls) — 20% of envs.
- **Why this breaks correlation:** Modes (1) and (2) share the **exact same initial pose, fixture geometry, and reference schedule** — ONLY the binary contact command $\bar{c}_t$ flips `1 <-> 0`, forcing the actor to truly obey $\bar{c}_t$ rather than memorizing an open-loop arm trajectory.

---

## 3. Sim-to-Sim Solver Parity & Staged Execution Plan (Zero Waste, Fail-Closed)

### 3.1 Mandatory Solver Parity Gate
- **Training (MJX GPU):** Use MJX contact solver with `iterations >= 8` (verify in preflight that active hand-sphere contacts at `3–8 N` have `< 1%` zero-force artifacts vs CPU `iterations = 50`).
- **Evaluation (Native MuJoCo 3.2.7 CPU):** Mandatory independent evaluation using the exact `CM2-R11` verified CPU harness (`model.opt.iterations = 50, ls_iterations = 20`, `GUARDS["cm2"]` unchanged: `20 N` fixture, `1 N` unwanted/self, `.001 rad` joint, `.05 Nm` torque, `.10 s` foot support).

### 3.2 Staged Authorization & Budget (Pending Explicit Owner GO)
| Stage | Scope | Budget | SGD Updates | Pass Gate |
|---|---|---|---:|---|
| **CM3-S0** | Host static contract, obs/reward/augmentation unit tests, zero-init residual identity vs `LP1` | `0` native | `0` | All host tests PASS, `Δa = 0` bit-identical to `LP1` (**DONE**) |
| **CM3-S1** | Native MJX preflight (GPU VRAM `< 11,673 MiB`, contact solver parity vs CPU `iter=50`, 1-step GAE/grad finite) | `65,536` controls (`1024×64`) | `0` | Finite grads, `0` NaN, VRAM PASS, MJX (`iter=10`) vs CPU (`iter=50`) contact parity PASS (`CM3S1_65536_0SGD`) |
| **CM3-S2** | Bounded ContactMimic PPO pilot (fresh Adam cosine `5e-4 -> 1e-4`, frozen `LP1` prior, `1024` MJX envs × `128` steps × `32` rollouts) | `4,194,304` transitions | `<= 512` Adam | Independent CPU MuJoCo eval (`iter=50`, `5×128` matched CM2 + `2×128` `±2 cm` OOD perturbations): `CONTACT_ON dwell >= 10` (`>= 1 N` all 10 substeps), `CONTACT_OFF fp == 0`, `WRONG_PART` rejected, `0` guard violations (`CM3S2_4M_512SGD`) |

### 3.3 Immutable Guardrails & Falsifiers
- **Immutable:** `GUARDS["cm2"]` (`20 N`, `1 N`, `.001 rad`, `.05 Nm`, `.10 s`), `LP1` weights (`policy_0058097664.npz`), `host_plan.json`, `cm2_robot.xml` robot inertias/PD/limits, and all historical `CM2`/`UL2-B`/`LM`/`Recovery` slots and code.
- **Falsifier:** If `CM3-S2` fails `CONTACT_ON dwell >= 10` OR causes any `CONTACT_OFF` false positive OR violates `GUARDS["cm2"]` on independent CPU MuJoCo `iterations=50` evaluation, disposition is `HOLD_CM3_CONTACT_PPO` with zero automatic retry or promotion.
