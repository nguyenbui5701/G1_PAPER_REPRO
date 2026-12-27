# CM3 — ContactMimic Whole-Body Contact-Conditioned PPO Design (HELD)

Status: **CM3-S4 COMPLETE_EVALUATION — `CM3_S4_CONTACT_PASS_REVIEW` (SINGLE-PART WHOLE-BODY CONTACTMIMIC PPO CLOSED / PASSED ON BOTH `BEST` & `FINAL`, ALL 7 MODES INCLUDING OOD `±2 cm`)**.
Branch: `experiment/iarl-v1-cm-ul-native`. Archive `iarl_cm3-s4_native_OJl7KL.tar.gz` (`8da71fe6...`) verified on independent native CPU MuJoCo 3.2.7 (`iterations=50, ls_iterations=20`, unchanged `GUARDS["cm2"]`). Single-part `CM3` milestone is formally closed; next stage advances to **`CM4`** (multi-part bimanual ContactMimic + dynamic push on frozen `LP1`).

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
- **Immutable:** `GUARDS["cm2"]` (`20 N`, `1 N`, `.001 rad`, `.05 Nm`, `.10 s`), `LP1` weights (`policy_0058097664.npz`), `host_plan.json`, `cm2_robot.xml` robot inertias/PD/limits, and all historical `CM2`/`UL2-B`/`LM`/`Recovery`/`CM3-S1`/`CM3-S2` slots and contracts.
- **Falsifier:** If `CM3-S3` fails `CONTACT_ON dwell >= 10` OR causes any `CONTACT_OFF` false positive OR violates `GUARDS["cm2"]` on independent CPU MuJoCo `iterations=50` evaluation, disposition is `HOLD_CM3_CONTACT_PPO` with zero automatic retry or promotion.

---

## 4. `CM3-S2` Empirical Audit (`40d95883...`) & `CM3-S3` Complete Root-Cause Redesign (`1cf0db62...`)

### 4.1 Verified `CM3-S2` Results (`iarl_cm3-s2_native_l1QQuq.tar.gz`, `HEAD f66c27b`)
- **End-to-End GPU Stack & Solver Parity 100% Proven:** Completed `4,194,304` transitions (`512` Adam updates) in `1,591.44 s`, `peak GPU = 2,942 MiB << 11,673 MiB`, `0` NaNs, `52.15 MiB` uncompressed slot (`<< 128 MiB`), `14/14` independent CPU eval episodes (`7` modes × `BEST/FINAL`) survived `128/128` HORIZON with `0` guard violations and `0` false positives. Live MJX-vs-CPU solver parity passed with **`0 / 122` (`0.0%`) zero-force substeps** on both CPU (`iter=50`) and MJX (`iter=10`), `same_state_force_diff_mean = 0.0382 N`, `mocap_part_a_pos_err = 1.64e-8 m`.
- **Scientific Outcome (`HOLD_CM3_CONTACT_PPO`):** `pair_A_peak = 0.0 N` across `ON` / `PERTURBED` (`hold_mean_gap`: `OFF = 63.4 mm` vs `ON = 54.9 mm` on `FINAL`). Deep checkpoint/trajectory forensics isolated **6 exact root causes & latent flaws**:
  1. **Unscaled returns (`R_t ~ 100–140`) + zero-init critic + shared global norm clip + missing clock:** `value_loss` climbed `135.0 -> 195.9` and `grad_norm` climbed `26.6 -> 106.6`, starving actor updates (`w_2` RMS `0.00813`, `std` `0.300 -> 0.291`) and giving negative GAE advantage to the entire `[64, 96)` hold phase.
  2. **Contradictory constant `c_bar = [1, 0]` + `1:103` input dilution:** `c_bar = [1, 0]` stayed active even at `t = 0..15` and `96..127` (when contact was penalized `-1.5`), while `57.7%` of Rollout 1 `OFF` envs grazed Part A (`-16/step`), driving `b_2[left_shoulder_pitch] = +0.0119` & `b_2[left_elbow] = +0.0120` (retreating away from Part A).
  3. **Zero contact discovery in `ON`:** Resting `rx -> -30 mm` left `gap_c64 = 76 mm`, where `exp(-gap/0.04)` had flat slope `0.0036/mm` unreachable by `50 Hz` i.i.d. noise (`~7 mm` RMS displacement).
  4. **Too few Adam updates (`16/rollout`, `mb_size = 32,768`, `KL = 0.002`):** Policy moved `~5×` too slowly for 32 rollouts.
  5. **Runtime watchdog margin (`1,591 s / 1,800 s`) & finite-horizon bootstrap:** Calling `reset_single` (`mjx.forward`) inside `step_single` wasted `131,072` calls/rollout and decoded contacts twice; finite-horizon `t = 128` must not bootstrap OOD `V(s_128)`.
  6. **Selection & eval semantics:** `BEST` picked Rollout 27 over Rollout 32 purely on noisy `off_fp`, missing per-rollout gap/EV/grad telemetry; `CM3_REACH_NO_OBJECT` had `c_bar = [0, 0]`.

### 4.2 `CM3-S3` Held Contract (`1cf0db621ee7f5cb7e59a41d1135bc9519312dc3dacf848c9d543beb21b5e65b`, Token `CM3S3_5M_2560SGD`)
| Component | `CM3-S2` (Consumed) | `CM3-S3` (Held Fix) |
|---|---|---|
| **Actor Obs & Arch** | `117D` constant `c_bar`, plain `117→128→64→29` | `120D` time-varying `c_bar_t` (`[1,0]` ONLY in `[64,96)`) + `mode_intent` + `[t/128, 1-t/128]` clock; **17D command-skip** `120→128`, `145→64`, `81→29` (zero-init head) |
| **Critic & GAE** | `125D`, unscaled returns, shared clip `1.0`, `V(s_128)` bootstrap | `128D`, `reward_scale = 0.02`, **separate actor (`clip 0.5`, KL-adaptive `8e-4 ∈ [1.5e-4, 2e-3]`) & critic (`clip 1.0`, `LR = 3e-3`)**, finite-horizon GAE (zero OOD `V(s_128)`) + `explained_variance` logged |
| **Reward & Discovery** | Flat `exp(-gap/0.04)`, `OFF -16`, symmetric `±3 cm` | Two-scale linear+exp approach tracking `g_ref(t): 40→3 mm` + dense hold + `0.20*min(dwell,15)` bonus + `OFF -8` + `1.5*exp(-drift^2/0.025^2)` bracing; **asymmetric `X ∈ [-4.5, +2.5] cm`, `YZ ∈ [-2.5, +2.5] cm`** (`25%` envs); `S3_RES_CAP_RAD = 0.15/0.18/0.40 rad` |
| **Budget & Speed** | `32` rollouts (`4.19M`), `512` Adam (`4×4`), `iter=10/10`, `1800 s` | `40` rollouts (`5,242,880`), `<= 2,560` Adam (`4×16`, `mb=8192`), **cached `init_st` autoreset (0 `mjx.forward`/step)** + single contact decode + `iter=8/8` (live parity-gated), `3,600 s` deadline |
| **CPU Eval & Gate** | `7×128` CPU `iter=50/20`, `CM3_REACH_NO_OBJECT c_bar=0` | Same `7×128` CPU `iter=50/20` (`GUARDS["cm2"]` unchanged), `CM3_REACH_NO_OBJECT mode_intent=True`; pass label `CM3_S3_CONTACT_PASS_REVIEW` |

---

## 5. `CM3-S3` Empirical Audit (`1cf0db62...`) & `CM3-S4` Contact-Closing Design (`6ae03036...`)

### 5.1 Verified `CM3-S3` Results (`iarl_cm3-s3_native_bEMmdp.tar.gz`, `HEAD 1075778`)
- **All 6 `CM3-S3` Fixes Verified Empirically:** Completed `5,242,880` transitions (`2,560` Adam) in `1,669.5 s` (`34.9 s/rollout`, `peak GPU = 2,917 MiB`, `0` NaN, `0` KL soft-stops, MJX `iter=8/8` parity **`0/122` zero-force**). Critic `explained_var = 0.989` (`value_loss = 0.02`), return climbed monotonically `404.2 → 593.3`, `root_drift` dropped `19.3 → 6.1 mm` (`rx = -4.3 mm`, `tilt = 2.08°`, `slip = 0.0032 m/s`), `off_fp_rate` hit `0.0%` (`OFF min_gap = 34.5 mm`), and 3D closed-loop tracking converged to **`21.4 ± 0.8 mm`** across `ON` (`21.4 mm`), `OOD+` (`23.1 mm`), and `OOD-` (`21.8 mm`) with whole-body root shift (`rx = -0.6 / -6.6 / -13.9 mm`).
- **Exact Root Causes of the `21.4 mm` Standoff Wall (`HOLD_CM3_CONTACT_PPO`):**
  1. **Lethal contact-spike termination (`hard_fail` on `tot_max > 25 N`):** Max tilt across all 5.24M steps was only `13.36° << 35°` (zero falls), yet `hard_fail_rate` was `83.5%` at R1 and spiked `3.4% → 6.2%` at R36–R38 as `onGap` crossed `23 → 21.3 mm` (`onFx = 97–108 N`), destroying `-315` future reward on exploratory contact spikes and making `21.5 mm` hover mathematically optimal.
  2. **Unfiltered 50 Hz arm white noise (`std_arms = 0.349 → 0.333`, `ENTROPY_COEF = 0.002`):** `±15–20 mm / 20 ms` jumps caused `50–155 N` 1-substep rigid impact spikes and could not hold the `~1.8 mm` `1–20 N` contact band.
  3. **Initial interpenetration in `PERTURBED_ON`:** `X_min = -4.5 cm` exceeded the `37.6 mm` resting hand gap (`~11%` envs spawned penetrating at `t=0`, spiking `155 N`).
  4. **Approach delay until `k=64`:** `cmd_skip` lacked an `ON`-only approach envelope (`on_approach_alpha = mode_intent * alpha_t`), leaving `gap = 33.4 mm` at `k=63`.

### 5.2 `CM3-S4` Held Contract (`6ae03036c3449e676e102d1a8fa7040d5dd4824abd48d5c502c15da30135a05b`, Token `CM3S4_7M_3840SGD`)
- **Fall-only training termination (`~all_fin | rz < 0.55 | tilt > 35°`):** Contact force > `20 N` / unwanted / B / self incur bounded non-lethal graded penalties (`-2.5*(tot-14)/6 - 6*(tot>20) - 4*clip((tot-20)/20, 0, 2)`) plus continuous `0 → 1.5 → 5.5 N` force bridge (`+1.0*clip(f_a_mean/1.5, 0, 1)`) and 4-control release grace (`t=96..99`). Independent CPU eval keeps `GUARDS["cm2"]` (`20 N / 1 N`) 100% immutable.
- **Causal EMA residual smoothing (`beta = 0.40`, identical in MJX training & CPU eval) + gentle annealing `std`:** `S4_INIT_LOG_STD = log([0.10]*12 + [0.12]*3 + [0.18]*7 + [0.12]*7)`, `LOG_STD_MIN = log(0.02)`, `ENTROPY_COEF = 0.0005` (`6.9×` smaller 50 Hz velocity spikes; preserves exact zero-init identity).
- **Non-penetrating `PERTURBED_ON` (`X ∈ [-2.8, +2.5] cm`, `gap_0 >= 9.6 mm`) + `18D` `cmd_skip` (`121D` actor / `129D` critic) with `on_approach_alpha`:** Smooth ramp `0 → 1` over `t=16..55`, plateau `1` over `t=56..95` matching `g_ref(t): 35 → 3 mm` by `t=54`.
- **Budget & Observability:** `60` rollouts (`7,864,320` transitions, `<= 3,840` Adam, `~40 min << 4,500 s` deadline), factorized per-rollout telemetry (`on_touch_frac`, `on_over20_frac`, `unw_rate`, `self_rate`, `fall_rate`, `std_larm_mean`), and `-3.0 * on_over20_frac` in `BEST` selection. Pass label: `CM3_S4_CONTACT_PASS_REVIEW`.

### 5.3 Verified `CM3-S4` Results (`iarl_cm3-s4_native_OJl7KL.tar.gz`, `HEAD 8e705e6`) — **MILESTONE PASS**
- **Training & Parity:** Completed `7,864,320` transitions (`3,777` Adam updates; R1 single harmless KL soft-stop decayed `lr_actor 8e-4 → 6e-4`, R2..R60 zero soft-stops) in `2,300.2 s` (`peak GPU = 2,936 MiB`, `52.61 MiB` unpacked slot, `0` NaNs). Live MJX `iter=8/8` vs CPU `iter=50/20` solver parity `0 / 122` (`0.0%`, `mean_diff = 0.0382 N`). `EV = 0.999`, `vLoss = 0.00`, `fall_rate = 0.00`, `unw_rate = 0.00`, `self_rate = 0.00`, `on_touch_frac = 100%` (R33..R60), `on_hold_force_mean = 5.24 N`, `on_over20_frac` dropped `0.676 → 0.165`.
- **Independent CPU MuJoCo Eval (`iter=50/20`, `14/14` episodes `128/128` HORIZON, `0` violations, `0` unwanted/Part B/self, `100%` dual-foot support):**
  - **BOTH `BEST` (`414fe4f6...`, R60 pre-SGD) AND `FINAL` (`5fbaea0c...`, R60 post-SGD) PASSED `CM3_S4_CONTACT_PASS_REVIEW`:**
  - `CM3_CONTACT_ON` (`FINAL`): **`hold_dwell = 15 >= 10` (`gate=True`, `23/32` full `10/10` controls, `k=81..95` consecutive)**, `pair_A_peak = 8.51 N << 20 N`, `gap = -0.09 mm`, `tilt = 2.92°`, `slip = 0.0056 m/s`, whole-body forward bracing `hold_dx = [-3.7, +24.0] mm`, instant clean release `0.0 N` at `k=96`.
  - `CM3_CONTACT_OFF`: `gap = 44.45 mm` (`min = 36.93 mm`), `pair_A_peak = 0.00 N`, **`fp = 0`**.
  - `CM3_WRONG_PART`: byte-identical `trace_sha256` (`6078ee26563573ef`), `pair_B = 0.00 N`, `gate = False`.
  - `CM3_OOD_PERTURB_PLUS (+2, -1, +1 cm)`: **`hold_dwell = 14 >= 10` (`gate=True`)**, `pair_A_peak = 16.15 N <= 20 N`, `tilt = 3.11°`.
  - `CM3_OOD_PERTURB_MINUS (-2, +1, -1 cm)`: **`hold_dwell = 14 >= 10` (`gate=True`)**, `pair_A_peak = 16.82 N <= 20 N`, `tilt = 2.84°`.
  - `CM3_STANCE` (`58.94 mm`, `tilt = 1.63°`) & `CM3_REACH_NO_OBJECT` (`-38.03 mm`, `tilt = 2.92°`): both `128/128` HORIZON, `0` violations.
- **Documented Residual Limits (Honest Scope):** Single-part fixed-sphere task (`left_hand ↔ Part A`), `3.2–3.8 N` peak margin below `20 N` on `OOD ±2 cm` first touch, brief `5–8/10` mid-hold sway dip at `k=74..80` (still improving at R60). Single-part `CM3` is formally **CLOSED / PASSED**; multi-part bimanual contact switching + dynamic object pushing proceed in `CM4`.
