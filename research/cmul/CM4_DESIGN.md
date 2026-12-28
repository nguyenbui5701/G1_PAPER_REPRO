# CM4 — Multi-Part Bimanual ContactMimic + Dynamic Object Push PPO (HELD)

Status: **CM4-S1 HELD IMPLEMENTATION READY (`runtime_authorized = false`, `0` native runs / `0` SGD executed locally)**.
Parent milestone: **`CM3-S4 PASS_REVIEW`** (`6ae03036...`, archive `8da71fe6...`, `HEAD 16fde86`).
Branch: `experiment/iarl-v1-cm-ul-native`. Implemented in `research/cmul/cm4.py`, `research/cmul/test_cm4.py`, and `research/cmul/launch.sh` (leaving `cm3.py`, `native_eval.py`, `ul2b.py`, `host_audit.py`, `host_plan.json`, `LM`, and `Recovery` untouched).

---

## 1. Scientific Scope & Extension Beyond `CM3-S4`

`CM3-S4` proved whole-body contact-conditioned residual PPO on frozen `LP1` for a single fixed target (`left_hand ↔ Part A`, `dwell = 15 >= 10`, `8.51 N`, `0` OFF fp, OOD `±2 cm` PASS). `CM4-S1` advances directly toward full ContactMimic manipulation by introducing **two coupled capabilities in one clean policy**:

1. **True Multi-Part Bimanual Contact-Command Switching ($\bar{c}_t \in \{[0,0], [1,0], [0,1], [1,1]\}$):**
   - `left_hand_collision ↔ cm2_part_A` (left handle `[0.2586, +0.2173, 0.6848] m`)
   - `right_hand_collision ↔ cm2_part_B` (mirror-symmetric right handle `[0.2586, -0.2173, 0.6848] m`)
   - Any cross-hand contact (`left_hand ↔ Part B`, `right_hand ↔ Part A`), uncommanded-hand contact, torso/arm/leg contact, or robot self-collision is strictly rejected as `UNINTENDED_CONTACT`.
2. **Real Dynamic Object Pushing (Passive 1-DOF Sliding Bimanual Push-Bar `cm4_cart`):**
   - Both handles (`cm2_part_A`, `cm2_part_B`) are mounted rigidly on a passive dynamic MuJoCo body `cm4_cart` (`mass = 2.0 kg`, unactuated X-axis slide joint `damping = 60.0 N·s/m`, `nq = 37`, `nv = 36`, `nu = 29` unchanged).
   - Pressing with one hand at `5–6 N` moves the cart at `~9 cm/s` (`~5–6 cm` over the 32-step hold); pressing with both hands at `~11 N` moves the cart at `~18 cm/s` (`~9–12 cm`). Because the object physically slides away under applied force, the robot MUST coordinate both arms AND whole-body forward lean to maintain sustained `10/10` substep contact across the hold window.

---

## 2. Architecture, Observation Space & Proven `CM3-S4` Optimization Stack

- **Frozen Locomotion Parent:** `LP1` (`policy_0058097664.npz`, `103D → 29D tanh`, slicing `qpos[7:36]` and `qvel[6:35]` strictly).
- **Proprioception-Only Bimanual Actor (`131D = 103D LP1 + 28D cmd_skip`, zero privileged forces):**
  - `28D` command/target skip vector: time-varying `c_bar_t` (`2D`, active ONLY in `[64, 96)`), `mode_intent` (`2D`), per-hand `on_approach_alpha` (`2D`, ramps `0 → 1` over `t=16..55` strictly on commanded hand(s)), live dynamic pelvis-frame `Part A` & `left_hand→A` (`6D`), live dynamic `Part B` & `right_hand→B` (`6D`), cart `(x, vx)` (`2D`), `cue` (`3D`), root `drift` (`3D`), and `clock` (`2D`).
  - `cm4_cmd_skip` MLP: `131 → 192`, `192+28 → 96`, `96+28 → 29` (zero-initialized output head = exact `LP1` identity at step 0).
  - Symmetric bimanual residual caps `CM4_RES_CAP_RAD = [0.15]*12 + [0.20]*3 + [0.45]*7 + [0.45]*7` with causal EMA filter `β = 0.40` (identical in MJX training & CPU eval).
- **Privileged Critic (`141D = 131D + 10D`, training only):** adds `pair_LA, pair_RB, unwanted, self_f, gap_LA, gap_RB, foot_L, foot_R, cart_x, cart_vx` (`141 → 192 → 96 → 1`).
- **6 Balanced Training Modes (`N_ENVS = 1024`):** `CONTACT_OFF` (`18%`), `LEFT_ONLY` (`20%`), `RIGHT_ONLY` (`20%`), `BOTH_PUSH` (`20%`), `PERTURBED_MULTI` (`12%`, `x_0 ∈ [-2.5, +2.0] cm`, split `1/3 L / 1/3 R / 1/3 B`), `NO_OBJECT` (`10%`, cart at `x = +10 m`).
- **Optimization (`CM3-S4` proven stack):** `reward_scale = 0.02`, finite-horizon GAE, separate Actor (`clip 0.5`, KL-adaptive `6e-4 ∈ [1.5e-4, 2e-3]`) & Critic (`clip 1.0`, `3e-3`), gentle symmetric `std` (`0.10 / 0.12 / 0.16 / 0.16`, `min 0.02`, `entropy = 5e-4`), fall-only training termination (`~all_fin | rz < 0.55 | tilt > 35°`), `64` rollouts = `8,388,608` transitions, `<= 4,096` Adam updates (`4 × 16`), `5,400 s` deadline.

---

## 3. Mandatory Live Solver Parity & Independent CPU MuJoCo Pass Gate

1. **Live Bimanual Dynamic Solver Parity Gate (0 Adam updates):** Before Rollout 1, runs a scripted symmetric bimanual push on CPU (`iter=50/20`) vs MJX (`iter=8/8`), verifying `Part A/B` position error `< 1e-5 m`, `0` CPU zero-force substeps, `<= 10%` MJX zero-force rate on BOTH hands, mean force parity `<= 2.5 N` on BOTH hands, cart displacement parity `<= 1 mm`, and `cpu_cart_disp >= 1.0 cm`.
2. **Independent Native CPU MuJoCo 3.2.7 Eval (`iter=50/20`, 7 modes × 128 controls on `BEST` & `FINAL`):**
   - Robot safety guards identical to `GUARDS["cm2"]` (`root_z >= 0.55 m`, `tilt <= 35°`, `jnt_ex <= 0.001 rad`, `frc_ex <= 0.05 Nm`, `unsupported < 0.10 s`, `unwanted <= 1 N`, `self <= 1 N`), per-part cap `<= 20 N`, bimanual total cap `<= 25 N`.
   - **`CM4_S1_BIMANUAL_PUSH_PASS_REVIEW` requires ALL 5 core modes surviving `128/128` with `0` violations AND:**
     - `CM4_CONTACT_OFF`: `fp_L == 0`, `fp_R == 0`, `|cart_disp| < 2 mm`
     - `CM4_LEFT_PUSH`: `hold_dwell_L >= 10`, `fp_R == 0`, `pair_RB_peak < 1 N`, `cart_disp >= 2.5 cm`
     - `CM4_RIGHT_PUSH`: `hold_dwell_R >= 10`, `fp_L == 0`, `pair_LA_peak < 1 N`, `cart_disp >= 2.5 cm`
     - `CM4_BOTH_PUSH`: `hold_dwell_both >= 10` (simultaneous 10/10 on BOTH hands), `cart_disp >= 5.0 cm`
   - Plus 2 OOD bimanual dynamic push modes (`CM4_OOD_BOTH_PLUS` `+2 cm`, `CM4_OOD_BOTH_MINUS` `-2 cm`) logged & verified.


## CM4-S1 Verified Results & CM4-S2 Warm-Start Bilateral Lock Design (2026-12-28)
- **`CM4-S1` (`d630b277...`, `iarl_cm4-s1_native_zVKtat.tar.gz`, SHA256 `2c8dde18...`):** `COMPLETE_EVALUATION` (`8,388,608` transitions, `4,033` Adam, `2,463.9 s`, peak GPU `2,931 MiB`, `EV=1.000`, `fall=0`, `unw=0`, `offFP=0`, `xFP=0`). Independent CPU `iter=50/20` eval (`14/14` survived `128/128`, `0` violations):
  - `FINAL` (`policy_CM4_S1_FINAL.npz`, SHA256 `577bba1d7af2102c241ebcb1066d9a703149a528d639a12c7a3fc84f09c25769`) **PASSED 4/5 core modes** (`STANCE`, `OFF fp=0/0 & 0.00cm`, `LEFT_PUSH dw_L=14 & +6.18cm & fp_R=0`, `RIGHT_PUSH dw_R=31/32 & +7.47cm & fp_L=0`) and pushed dynamically in `BOTH_PUSH` (`+8.27 cm`, `24/32` consecutive `mean>=1N` simultaneous controls, `tot_peak=12.79 N`) plus `OOD±2cm` (`+7.42/+9.14 cm`).
  - Substep forensics pinpointed why `BOTH_PUSH` had `dw_both(10/10)=0`: (1) `<5.5 N` left-hand force (`2.35–4.10 N`) suffered 1–2 substep `0.0` anti-phase micro-chatter against the 1-DOF rigid bar (whereas `6.5–8.5 N` locked `31/32` `RIGHT` and `14/14` `LEFT` cleanly); (2) `any_touch` let right hand alone collect full push credit while `+4.1°` `waist_yaw` twist peeled left hand off at `k=88..95`; (3) `both_all` had a discrete `10/10` dead zone, and `R64` stopped while left hand was still climbing.
- **`CM4-S2` (`bd947e9a...`, token `CM4S2_WARM_5M_2560SGD`, `runtime_authorized=false`):**
  - Warm-starts actor from pinned `policy_CM4_S1_FINAL.npz` (`577bba1d...`, verified in `plan` and `worker` with exact NumPy-vs-JAX parity), with **3-rollout critic-only warmup** (`R1..R3` critic Adam only -> `EV~0.99`, `0` actor SGD) followed by 37 actor+critic rollouts (`40` rollouts = `5,242,880` transitions, `<=2,560` Adam, `lr_actor=3e-4`, `~25 min`).
  - Fixes all 4 reward/safety details: (1) `min(n_L, n_R)/10` gates `cart_vx`, `cart_disp`, and continuous bilateral bridge `+2.5*min_sub`; (2) `6.5 N` target force (`sigma=2.5 N`) + tight `8 N` approach / `13 N` per-part / `19 N` total soft caps protecting OOD peaks `<20/25 N`; (3) L/R force balance `+1.2*exp(-((f_L-f_R)/2.5)^2)` and `-1.5*waist_yaw^2`; (4) `28% BOTH_PUSH` + `14% PERTURBED_MULTI` (`2/4` BOTH = `35%` bimanual share). All strict `10/10` CPU eval pass gates remain unchanged (`CM4_S2_BIMANUAL_PUSH_PASS_REVIEW`).


## CM4-S2 Verified Results & CM4-S3 Upright Post-Hold Lock Design (2026-12-28)
- **`CM4-S2` (`bd947e9a...`, `iarl_cm4-s2_native_JwIsCx.tar.gz`, SHA256 `83e181b6...`):** `COMPLETE_EVALUATION` (`5,242,880` transitions, `2,497` Adam, `1,646.9 s`, peak GPU `2,937 MiB`, `EV=1.000`, `fall=0`, `unw=0`, `offFP=0`, `xFP=0`). Independent CPU `iter=50/20` eval on `FINAL` (`policy_CM4_S2_FINAL.npz`, SHA256 `04e970cfdd0da09687f455f61b8af1f19727d5cb8ca25e71a71a989d47ef2b94`):
  - **100% solved the S1 bimanual dwell & unilateral lock targets:** `STANCE` (`tilt 2.56°`), `OFF` (`fp 0/0, +0.00 cm`), `LEFT_PUSH` (`dw_L = 31/32, +7.45 cm, fp_R = 0`), `RIGHT_PUSH` (`dw_R = 32/32, +8.16 cm, fp_L = 0`), and during `BOTH_PUSH` HOLD (`k=64..95`): **`dw_L/R/B = 23/31/23`, `+10.61 cm`, `LA=7.20 N, RB=8.48 N, tot=14.56 N << 25 N`**, clean release (`k=96..106` to `gL=+95.8 mm, gR=+51.2 mm`).
  - **Sole remaining failure (`k=125/128`, 3 steps before horizon):** `BOTH_PUSH` and `OOD_BOTH_PLUS (+2 cm)` tripped `CONTACT_FORCE_CAP` (`LA = 25.70 / 25.92 N`) because `BOTH_PUSH` reward capped push at `12.0 cm / 0.216 m/s` with weak tilt penalty, inducing a `9.14°` forward pelvis pitch during HOLD (`waist_pitch = 0.00 rad`). After release (`k >= 96`), with no push reaction force, `LP1` drifted forward `rx = +4.0 -> +15.4 cm` (`tilt -> 15.5°`), carrying the retracted left hand back into the parked bar at `k = 125`.
- **`CM4-S3` (`aba28332...`, token `CM4S3_UPRIGHT_3M_1792SGD`, `runtime_authorized=false`):**
  - Warm-starts from pinned `policy_CM4_S2_FINAL.npz` (`04e970cf...`) with **4-rollout critic-only warmup** (`R1..R4`, eliminating S2's R4 soft-stop) + `24` fine-tuning rollouts (`28` rollouts = `3,670,016` transitions, `<= 1,792` Adam, `lr_actor = 2.0e-4 ∈ [8e-5, 6e-4]`, `~18 min` GPU).
  - Surgical 3-part fix preserving all S2 bilateral locks: (1) cap `BOTH_PUSH` push reward at `0.085 m` and `0.15 m/s` (`1.5 * clip(vx/0.15, 0, 1) + 2.0 * clip(disp/0.085, 0, 1)`) with `6.0 N` per-hand target; (2) add upright soft braking `-2.0 * max(0, tilt - 4.5)/4.5 - 2.5 * max(0, drift - 0.045)/0.05` (zero penalty on `STANCE/OFF/LEFT/RIGHT`); (3) strengthen post-hold (`k >= 100`) clearance/zero-recontact (`1.2 * clip(gap/0.040, 0, 1) - 8.0 * (f_max >= 0.5)`) + `-4.0 * post_recontact_rate - 2.0 * tilt_over8_rate` in `BEST` selection. All strict `10/10` CPU eval pass gates (`CM4_S3_BIMANUAL_PUSH_PASS_REVIEW`) remain unchanged.


## CM4-S3 Formal Closure — **PASS_REVIEW (`CM4_S3_BIMANUAL_PUSH_PASS_REVIEW`)** (2026-12-28)
- **Archive:** `iarl_cm4-s3_native_RyzVHn.tar.gz` (`20,739,477 B`, SHA256 `74625fea2618ea9d68ef4fe70b2c01da7219076c10a7c6ac4ff01d446708fa4e`, `107` members, `53.97 MiB` unpacked << `128 MiB` cap), slot `iarl_cm4-s3_native_once_aba28332c6a318b92322e36a5174ae0b3fdfdb6e043f6134f71e2b4cc5c1d389`, source HEAD `aa626afcc40bc03f46eff9d5e0ceabeb937a9364`.
- **Training:** `3,670,016` transitions (`28` rollouts = `4` critic warmup + `24` PPO), `1,729` Adam updates, `1,232.69 s`, peak GPU `2,941 MiB`, `EV=1.000`, `vLoss=0.005`, `fall=0`, `unw=0`, `offFP=0`, `xFP=0`, `post_recontact_rate: 13.4% -> 0.0%` (R14..R28), `tilt>8°: 99.3% -> 25.8%`.
- **Independent CPU MuJoCo 3.2.7 (`iter=50/20`) Eval — BOTH `BEST` (`5043e44d...`) AND `FINAL` (`d4ad5286...`) PASSED ALL 7/7 MODES (`14/14` `128/128 HORIZON`, `0` violations, `0.00 N` unwanted/self/post-hold, `0/0` fp):**
  - `BEST` (`R26`): `STANCE` `2.95°`; `OFF` `fp 0/0, +0.00 cm`; `LEFT` **`dw_L=32/32, +7.84 cm, 10.86 N`**; `RIGHT` **`dw_R=32/32, +8.01 cm, 9.39 N`**; `BOTH` **`dw_B=26/32, +10.00 cm, LA 10.65 / RB 12.14 / tot 13.74 N`** (`k=127 gL/R=+51/+30 mm`); `OOD+` **`dw_B=22, +8.95 cm, tot 13.99 N`**; `OOD-` **`dw_B=11, +10.71 cm, tot 13.30 N`**.
  - `FINAL` (`R28`): `STANCE` `2.97°`; `OFF` `fp 0/0, +0.00 cm`; `LEFT` **`dw_L=31/32, +7.93 cm, 10.93 N`**; `RIGHT` **`dw_R=32/32, +7.96 cm, 9.24 N`**; `BOTH` **`dw_B=24/32, +10.11 cm, LA 6.65 / RB 11.87 / tot 13.61 N`** (`k=127 gL/R=+52/+32 mm`); `OOD+` **`dw_B=23, +9.09 cm, tot 15.16 N`**; `OOD-` **`dw_B=12, +10.85 cm, tot 13.39 N`**.
- **Closure Decision:** **`CM4` bimanual multi-part dynamic push milestone is formally CLOSED / PASSED** (`research/cmul/cm4.py` frozen alongside `cm3.py`, `ul2b.py`, `native_eval.py`). Next: ContactMimic Paper Verification Suite (§4.2 Fig. 4, §4.4 BeyondMimic baseline, §4.5 No-Aug ablation, §4.6 Linear Probe) and `CM5` Diverse Table 1 Behaviors (`Wipe Whiteboard`, `Sit & Squat`, `Pick Up 6-DOF Box`).
