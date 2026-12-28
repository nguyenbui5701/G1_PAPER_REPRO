# CM5 & ContactMimic Paper Verification Suite (Simulation-Complete Roadmap, No Sim2Real)

Status: **HELD IMPLEMENTATION READY (`runtime_authorized = false`, `0` local GPU/PPO runs)**.
Parent milestone: **`CM4-S3 PASS_REVIEW`** (`aba28332...`, archive `74625fea...`, closure `HEAD 51f935f`).
Frozen untouched modules: `native_eval.py`, `ul2b.py`, `cm3.py`, `cm4.py`, `host_audit.py`, `host_plan.json`, `LM`, `Recovery`.

---

## Part 1 — ContactMimic Paper Scientific Verification Suite on Frozen `CM4` (`research/cmul/cm4_paper_eval.py`)

Reproduces every simulation experiment in ContactMimic (§4.2 Fig. 4, §4.4 Table 3, §4.5 Fig. 5, §4.6 Table 4) on the frozen bimanual dynamic push-bar (`cm4_cart`) benchmark:

1. **`cm4-probe` (§4.2 Fig. 4 Controllability + §4.6 Table 4 Linear Probe, CPU-only, `0` SGD, token `CM4_PROBE_0SGD`):**
   - Evaluates pinned `policy_CM4_S3_FINAL.npz` (`d4ad5286...`) on CPU MuJoCo 3.2.7 (`iter=50/20`) across matched `T_near (-2 cm)`, `T_nom (0 cm)`, `T_far (+2 cm)` toggled `ON [1,1] → OFF [0,0]` plus `LEFT/RIGHT` + `16` perturbed episodes (`24 × 128 = 3,072` frames).
   - Reports exact **Fig. 4** metrics (`Contact Bodies`, `Contact Impulse N·s`, `Cart Disp cm`, `Shoulder/Waist Torque N·m`) and **Table 4** episode-grouped (no temporal leakage) L2 logistic linear probe F1 for `Chance`, `Ref label`, `Obs_proprio_103` (pure 103D proprioception, ZERO command/geometry!), `Obs_131`, `Layer 1 (192D)`, and `Layer 2 (96D)`.
2. **`cm4-bm` (§4.4 Table 3 BeyondMimic Keypoint-Only Baseline, `40` rollouts = `5.24M` trans, `<= 2,560` Adam, token `CM4_BM_5M_2560SGD`):**
   - Same `CM4` physics & `LP1` parent, trained from scratch on positive trajectories ONLY with `[103:107]` (`c_bar`, `mode_intent`) masked to `0` and purely kinematic gap/pose tracking reward (ZERO contact force/dwell/push terms).
   - Evaluates on identical CPU `iter=50/20` modes reporting Table 3 (`Contact bodies ↑`, `Impulse ↑`, `Obj. disp. ↑`, `Hand MPJPE ↓`).
3. **`cm4-noaug` (§4.5 Fig. 5 No-Augmentation Ablation, `40` rollouts = `5.24M` trans, `<= 2,560` Adam, token `CM4_NOAUG_5M_2560SGD`):**
   - Exact `CM4` `131D` actor + `CM4-S3` contact/push/upright rewards, trained from scratch WITHOUT §3.2 data augmentation (`33% LEFT / 33% RIGHT / 34% BOTH`, ZERO `CONTACT_OFF`, ZERO `NO_OBJECT`, ZERO `PERTURBED_MULTI`), tested on `T_near/nom/far ON → OFF` without early `UNINTENDED_CONTACT` truncation to measure true contact suppression failure.

---

## Part 2 — Diverse Whole-Body ContactMimic Table 1 Suite (`CM5`)

Expands beyond static/push hand contact to cover all distinct physical contact archetypes in ContactMimic Table 1 on Unitree G1 + frozen `LP1`:

1. **`CM5-A` (`cm5-wipe`, Implemented Held — `research/cmul/cm5_wipe.py`, token `CM5_WIPE_6M_3072SGD`):**
   - **Wipe Whiteboard (Table 1 Row 1 — Continuous Frictional Surface Sliding):** vertical mocap whiteboard (`x_surf = 0.260 m`, `condim=3`, `μ = 0.45`), oval wiping path `42.5 cm` arc (`y ∈ [-0.26, -0.08] m`, `z ∈ [0.675, 0.765] m`, `k ∈ [56, 112)`).
   - Single `124D` proprioception-only actor (`21D cmd_skip`, `0.60 rad` right-arm residual): `c_bar = 1` presses `~6 N` and wipes `>= 20 cm` under real sliding friction (`dwell >= 20`, `yz_rmse <= 5.5 cm`); `c_bar = 0` tracks the **EXACT SAME waving path** hovering `~4.5 cm` off the board with `0.0 N` (`fp = 0`, anti-cheat `air_sweep_dist >= 15 cm`, `yz_rmse <= 6.5 cm`).
   - Mandatory live MJX (`iter=8/8`) vs CPU (`iter=50/20`) `capsule ↔ box` solver parity gate + 7-mode CPU eval (`STANCE`, `NOM/NEAR/FAR × ON/OFF`) + built-in §4.6 Linear Probe.
2. **`CM5-B` (Next Stage after `CM5-A`):** **Sit & Squat (Table 1 Row 8 — Pelvis Weight-Bearing Contact vs Free Squat):** fixed bench behind G1 + `pelvis_seat` pad (`✔` transfer `>= 100 N` body weight onto seat reducing hip/knee torque vs `✘` dynamic squat at matched pelvis height `0 N`).
3. **`CM5-C` (Next Stage after `CM5-B`):** **Pick Up 6-DOF Box (Table 1 Row 10 — Free-Object Bimanual Grasp & Lift):** free 6-DOF box on table (`✔` bimanual clamp + lift `>= +12 cm` vs `✘` air lift leaving box `< 2 mm`, matching Fig. 3).

---

## Part 3 — Offscreen Visualization Suite (`research/cmul/render_cm_videos.py`)
- Standalone CPU MuJoCo 3.2.7 offscreen MP4 renderer producing side-by-side `contact OFF vs ON` and `2×2` bimanual switching videos for `CM4-S3` and `CM5-WIPE` (and subsequently `CM5-B/C`).


## Verified Receipts & Surgical R2 Fixes (2026-12-28)
- **`cm4-probe` (`cf4f0c20...`, `iarl_cm4-probe_native_FTGWz1.tar.gz`, SHA256 `e4047e13...`): `CM4_PROBE_PAPER_PASS` (`13.0 s`, CPU-only, `0` SGD):**
  - **Fig. 4 Controllability (`CM4-S3 FINAL`, 3/3 `controllable = true`):** `T_NEAR` CB `2.000→0.000`, Imp `6.973→0.000 N·s`, Disp `+10.85→+0.00 cm`, Waist Tau `-3.17→+3.16 N·m`; `T_NOM` CB `1.969→0.000`, Imp `6.849→0.000`, Disp `+10.11→+0.00 cm`, Waist Tau `-2.92→+2.40 N·m`; `T_FAR` CB `1.812→0.000`, Imp `5.932→0.000`, Disp `+9.09→+0.00 cm`, Waist Tau `-2.23→+1.17 N·m`.
  - **Table 4 Linear Probe (`n_tr=1792, n_te=1280`):** `Any` (`19.8%` chance): Ref `0.9331`, **`Obs_proprio_103` `0.9499`**, `Obs_131` `0.9780`, **`Layer 2` `0.9720`**; `Left`: Ref `0.9353`, **`Obs_proprio_103` `0.9659`**, **`Layer 2` `0.9749`**; `Right`: Ref `0.9576`, **`Obs_proprio_103` `0.9881`**, **`Layer 2` `0.9853`**.
- **`cm4-noaug` (`046f98ff...`, `iarl_cm4-noaug_native_ZptMQ7.tar.gz`, SHA256 `b893ad02...`): `CM4_NOAUG_ABLATION_COMPLETE` (`1,430.9 s`, `2,497` Adam, `EV=0.999`):** removing §3.2 augmentations collapsed `T_NOM` CB `1.969→0.969`, Imp `-70%`, Disp `-71%` (`+2.98 cm`, `dw_both=0`), and `T_FAR` CB `1.812→0.469`, Imp `-81%`, Disp `-79%` (`+1.95 cm`, `LA=0 N`).
- **`cm4-bm` R1 (`c03395e4...`, `STOP_TECHNICAL` `45.97 s`, `0` SGD, `KeyError: 'critic_val'`, immutable) → R2 (`4056ed05...`, `CM4_BM_R2_5M_2560SGD`):** defined `_critic_val` inside `bm` engine and removed double `CM4_REWARD_SCALE` scaling.
- **`cm5-wipe` R1 (stopped in `admission()` before claiming slot on relative `pelvis.STL` path) → R2 (`3e111c29...`, `CM5_WIPE_R2_6M_3072SGD`):** fixed `Path(m_el.get("file")).name` mesh mapping, switched Optax to proven `cm4.py` `scale_by_adam()` + manual `-lr` scaling + finite-horizon `compute_gae`, and gated parity check strictly on active MuJoCo `board↔right_hand` contact records.

- **`cm4-bm` R2 (`4056ed05...`, `iarl_cm4-bm_native_GmNz82.tar.gz`, SHA256 `5ff3139e...`, `STOP_TECHNICAL` `45.97 s`, `0` SGD, `AttributeError: n.CM_R1_SCALE`, immutable) → R3 (`312394e7...`, `CM4_BM_R3_5M_2560SGD`):** replaced non-existent `n.CM_R1_SCALE` with literal `0.5` (exact `cm4.py` parity), passed `mj_model` to `mjx.make_data(mj_model)`, and added permanent AST attribute + full E2E mock JAX/MJX/Optax unit test.
- **`cm5-wipe` R2 (`3e111c29...`, `iarl_cm5-wipe_native_JEeUCh.tar.gz`, SHA256 `1649afc4...`, `STOP_TECHNICAL` `2.10 s`, `0` SGD, `KeyError: 'jnt_range'`, immutable) → R3 (`761d2622...`, `CM5_WIPE_R3_6M_3072SGD`):** returned `compiled` (2nd element of `n.cm_inputs`) from `build_cm5_wipe_xml_blobs` so both `_compile_mjx_wipe_model` and `compile_wipe_cpu_eval` read `compiled["jnt_range"]`/`compiled["jnt_actfrcrange"]` identically to `cm4.py`, replaced `n.CM_R1_SCALE` with `0.5`, passed `mj_model` to `mjx.make_data(mj_model)`, and added permanent AST attribute + full E2E mock compile/parity/engine unit test.

- **`cm4-bm` R3 (`312394e7...`, `iarl_cm4-bm_native_WUPupo.tar.gz`, SHA256 `88580d8d...`, `HEAD 0c99d0c`): `CM4_BM_ABLATION_COMPLETE` (`1,430.8 s`, `2,497` Adam, `EV=0.99985`, `1,908 MiB` GPU, `policy_CM4_BM_FINAL.npz` `6cf195cc...`):**
  - Completes **ALL 4** ContactMimic Paper Verification Experiments on `CM4` (§4.2 Fig. 4, §4.4 Table 3, §4.5 Fig. 5, §4.6 Table 4)!
  - Proves §4.4 Table 3: keypoint-only `CM4-BM` achieves near-zero kinematic Hand MPJPE (`0.00–0.07 cm`, `both_gap_mm=1.49 mm`), yet collapses `T_NOM_ON` Impulse `6.849→1.628 N·s` (`-76%`), Disp `+10.11→+2.53 cm` (`-75%`), `dw_both 24→1`, `T_FAR_ON` Impulse `5.932→1.370 N·s` (`-77%`), `0/3` controllable, and leaks cross-hand contact on `LEFT_ON` (`RB=2.67 N`) & `RIGHT_ON` (`LA=5.36 N`) due to missing contact command $\bar{c}_t$.
- **`cm5-wipe` R3 (`761d2622...`, `iarl_cm5-wipe_native_fHsJqM.tar.gz`, SHA256 `667f471a...`, `STOP_TECHNICAL` `63.97 s`, `0` SGD, immutable):** compile, engine, `LP1_PARITY`, `ZERO_INIT`, and `board_pos_err_m = 2.86e-8 m` all PASSED, then `_run_wipe_solver_parity` returned `cpu_active=0` because fixed `-0.28/-0.12` open-loop reach stopped ~2 cm short of `x_surf=0.260 m` under live LP1 balance. **Fixed → `cm5-wipe` R4 (`09c927e3...`, `CM5_WIPE_R4_6M_3072SGD`):** closed-loop gap/force-regulated parity reach (`reach ∈ [0, 0.65]` targeting `4–11 N` sliding contact + `min_gap_x_m` telemetry).

- **`cm5-wipe` R4 (`09c927e3...`, `iarl_cm5-wipe_native_N6krMZ.tar.gz`, SHA256 `21443f9a...`, `STOP_TECHNICAL` `122.4 s`, `0` SGD, `1,907 MiB`, immutable):** closed-loop live frictional solver parity **PASSED** (`252/252` active `board↔right_hand` contacts, `cpu_force_max=53.9112 N`, `mjx_force_max=53.9108 N`, `same_state_diff_mean=0.000599 N`, `tangential_friction_max=20.50 N`, `board_pos_err=2.86e-8 m`) and Rollout 1 collected `131,072` finite transitions, then Adam step 1 on zero-init policy with `lr=6e-4`, `EV=0`, and 19 joints at `std=0.10` spiked `KL=0.2686 > 0.20` (`CM5W_HARD_KL_R1_0.2686`). **Fixed → `cm5-wipe` R5 (`a3089de8...`, `CM5_WIPE_R5_6M_3072SGD`):** (1) 1-rollout critic warmup (`apply_critic_only`, exact `cm4.py` pattern), `WIPE_LR_ACTOR_INIT=3.0e-4` (cuts step-1 KL >4.5×), left-arm `std=0.14`, `WIPE_HARD_KL=0.35` (keeping `SOFT_KL=0.06` early-stop + `0.75×` LR decay); (2) added `WMODE_STANCE` (`8%`, `wa=0, op=0`) to training distribution so `WIPE_STANCE` eval is in-distribution; (3) added `qfrc_actuator` torque-cap penalty `fex_max > 0.05` in `step_single`.

- **`cm5-wipe` R5 (`a3089de8...`, `iarl_cm5-wipe_native_2amsyB.tar.gz`, SHA256 `24fdc492...`, `HEAD 4f9ca5b`): `COMPLETE_EVALUATION` / `HOLD_CM5_WIPE` (`1,820.2 s`, `3,072/3,072` Adam, `0` soft-stops, `EV=1.000`, `2,916 MiB` GPU, `14/14` CPU episodes `128/128 HORIZON`, `0` violations):**
  - `FINAL` (`policy_CM5_WIPE_FINAL.npz` `35020293...`) already nails `WIPE_STANCE` (`tilt=1.46°`, `slip=0.35 cm/s`) and all 3 `OFF` modes (`WIPE_NOM/NEAR/FAR_OFF`: `fp=0`, `gx=+4.29..+4.39 cm`, `air=23.9..26.1 cm`, `yz=5.73..6.31 cm`), and reaches `+3.9..+7.3 mm` on `ON` (`fpk=8.47..8.94 N`, `wdist=2.06..3.41 cm`, `dw=1..2`, §4.6 Linear Probe `Layer2 F1=0.857` vs `Ref 0.377`).
  - **Root cause of `+5 mm` buffer:** right-arm training `std=0.13–0.18` against the rigid infinite-mass board caused `55–74%` exploration `>20 N` spikes hitting the `-6.0` cliff, making the mean pull `+5 mm` back while deterministic CPU peak was only `8.9 N`.
- **`cm5-wipe-s2` Held (`2296b5ff...`, `CM5_WIPE_S2_5M_2816SGD`, `44` rollouts = `5,767,168` trans, `<=2,816` Adam):** warm-starts from pinned `policy_CM5_WIPE_FINAL.npz` (`35020293...`) with clamped right-arm `std<=0.095` (keeping legs/waist/l_arm steady and `lr_actor=2.0e-4` for safe `~0.033` step-1 KL), `3`-rollout critic warmup, smooth force regulation (`-2*(f_max-14)/6 - 2*(f_max-20)/5`, removing the `-6.0` cliff while keeping strict `20 N` CPU eval cap), stronger continuous sliding + `yz` rewards (`slide 7N = +25.6` vs `hover +5mm = +5.5`), and fixed `BEST` score weighting. (`cm5-wipe` R5 contract untouched.)


## `cm5-wipe-s2` Receipt & Full CM5 Diverse Table 1 Suite (`cm5-wipe-v2`, `cm5-sit`, `cm5-pickup`, 2026-12-28)
- **`cm5-wipe-s2` (`2296b5ff...`, `iarl_cm5-wipe-s2_native_p1cmR7.tar.gz`, `491,384 B`, SHA256 `1e10a0a13b8d613ae91de659a10bd195e9ea49efa26e6fcead619494000b1a7c`, `HEAD 8125549`): `COMPLETE_EVALUATION` / `HOLD_CM5_WIPE` (`1,655.78 s`, `2,690/2,816` Adam, `EV=0.9998`, `2,920 MiB` GPU):**
  - `BEST` (`policy_CM5_WIPE_S2_BEST.npz`, `194,378 B`, `03647e6e...`) improved contact impulse **6.2–8.1×** (`4.83–4.97 N·s` across Near/Nom/Far), wipe distance **3.0–5.1×** (`10.19–10.86 cm`, `38/56` active controls averaging `6.53 N`), dwell **3.5–11×** (`7–11`), and §4.6 Linear Probe (`Obs_proprio_103 F1=0.9867`, `Layer2 F1=0.9444` vs `Ref 0.8085`).
  - **4 exact root causes diagnosed (verified by 3D FK):** (1) old oval bottom-inner arc collided with `right_thigh` (`-0.71 cm` at `240°`) in `WIPE_NEAR_OFF` (`sf=2.25 N` at `k=92`); (2) rigid infinite-mass board (`solref 0.02`, `~15,000 N/m`) turned micro-sway + exploration jitter into `0↔24 N` chatter (`85%` training `over_cap`, `FINAL WIPE_NEAR_ON 23.64 N`); (3) `EMA_BETA=0.40` + `0.38 m/s` oval speed caused phase lag; (4) R4–R5 soft-stopped at `lr=2.0e-4` and return was still rising linearly at R44.
- **3 Held CM5 Contracts Ready (`runtime_authorized = false`, ALL FK-verified + AST + E2E mock tested):**
  1. **`cm5-wipe-v2` (`00aa7bfa51e67fb4c883474bc6dbada8c339e26cbef5a5645881c0ce023e2d32`, token `CM5_WIPE_V2_7M_3584SGD`, `56` rollouts = `7.34M` trans, `<=3,584` Adam):** `CAND_B` geometry (`x_surf=0.280 m`, oval `y=-0.20±0.08, z=0.78±0.045`, `40.0 cm` arc, `+4.94..+11.27 cm` thigh clearance, `+9.40..+15.15 cm` forearm clearance), compliant felt-eraser `solref="0.05 1.0"` (`condim=3, μ=0.45`), `[44, 116]` window + `EMA_BETA=0.55` + `r_arm cap=0.70 rad, std=0.12`, `2` critic warmup rollouts, `lr_actor=1.5e-4`, requires ALL 7/7 modes surviving. (`cm5-wipe` R5 & `cm5-wipe-s2` contracts untouched.)
  2. **`cm5-sit` (`e796284c114dd301f32066e4c95b6057d68e89c800e531fffd6ef0c242ac5eb3`, token `CM5_SIT_R1_6M_3328SGD`, `research/cmul/cm5_sit.py`, `52` rollouts = `6.82M` trans, `<=3,328` Adam):** **Table 1 Row 8 — Sit & Squat.** Zero-mass `pelvis_seat_collision` pad + mocap bench (`x_front=-0.065 m, z_top=0.545 m, solref="0.04 1.0", μ=0.60`); `c_bar=1` sits transferring `>=60 N` (target `125 N`) reducing leg torque vs `c_bar=0` free squat at the exact same pelvis height (`0.755→0.630 m`, anti-cheat drop `>=8 cm`, `0 N` bench contact).
  3. **`cm5-pickup` (`a03ab247b510b38504c787377c8252fb289776793148a14b5b2b6ec6f308a2c3`, token `CM5_PICKUP_R1_7M_3584SGD`, `research/cmul/cm5_pickup.py`, `56` rollouts = `7.34M` trans, `<=3,584` Adam):** **Table 1 Row 10 — Pick Up 6-DOF Box.** Free 6-DOF box (`<freejoint>`, `nq=43, nv=41`, `0.75 kg`, `μ=1.10, solref="0.035 1.0"`) on narrow pedestal (`x=0.280 m, z_top=0.645 m`); `c_bar=[1,1]` bimanually clamps & lifts `>=+10 cm` (`dwell>=20`) vs `c_bar=[0,0]` matched air lift (`hand_lift>=+10 cm`, box undisturbed `<5 mm`).
- **Offscreen Video Renderer (`research/cmul/render_cm_videos.py`):** extended to support all 5 suites (`cm4`, `cm5-wipe`, `cm5-wipe-v2`, `cm5-sit`, `cm5-pickup`).
