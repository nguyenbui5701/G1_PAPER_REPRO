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
