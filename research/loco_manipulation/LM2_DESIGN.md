# LM2 — Upper-body pose and empty-tray base, flat first
Owner direction 2026-12-21 ICT. LM2 engineering/host preparation only. R38 is a
**conditional design parent**, not a scientific promotion of LM1.
No native runtime, SGD, PPO, hardware, LM3, slope, crouch, recovery or new
checkpoint authority is granted by this file or the launcher.

## Evidence and source mapping

- LM1 native: 96/96 survived, 32/32 parent tracking retention, strict zero
  comparison 0/32. LM1-DIAG: 128/128 short rollouts, A1/A2 as well as A1/B1
  differ first after the first physics control although actor inputs and action
  targets match. LM1-CONFIRM (249c9ce3dfd620cb42e84e5d555eee94daba084a):
  96/96 survival, 48000 exact raw/effective boundaries, no technical faults,
  0 SGD. All 10 groups pass the absolute-distance/excess criterion, 7/10 pass
  signed equivalence. The 4 shoulder-pitch/elbow coordinate CIs and torso
  acceleration P95 CI exceed a predeclared boundary. Preserve
  HOLD_REPEATABILITY_AWARE_EQUIVALENCE, scientific_acceptance=false,
  parent_selected=null. Do not repeat LM1 by default.
- Confirmation archive SHA256
  acb47f77c7df8f6e2f8171281c0355b2d2fa9a56c37a6656d5ed0a53fdf49287.
  Source receipt and all 12 traces verified independently; NumPy 2.3.5
  default float32 quantile differs around 1e-5 from saved scalar percentiles.
  Explicit float64 quantiles reproduce all 96 rows and the full inference
  receipt exactly. No changes to old arithmetic or receipt files. Historical
  reset qpos/qvel exact; occasional observation differences <=2.98e-8,
  within-confirmation matched resets exact.
- Confirm force changes for left/right shoulder pitch and elbow are
  +0.05422/+0.04699/+0.03778/+0.04138 Nm mean P95 respectively (all <0.7%
  descriptive point differences). Lowest B1 P95 torque reserve 37.23%,
  right shoulder roll. This is object-free and not a load capacity claim.
- Uploaded SteadyTray paper SHA256
  e5a03e69c05ab69334a73fd07eaf9718a5508977476613825d55ba67ca163949:
  Sec. III-B, IV-A, Appendix/Table IV: locomotion warm-start then tray
  holding fine-tune, then residual object stabilization. No rigid attachment
  of tray to holders. Upstream snapshot b0db061a548e2e44730970d5c37c0ef6bbe9ae36
  (LM0 pin; local source reviewed, not a new upstream runtime). In
  source/steadytray/steadytray/tasks/envs/steady_tray_env_cfg.py the
  TraySceneCfg uses a 0.254 x 0.352 x 0.018 m cuboid, TrayEventCfg randomizes
  mass 0.3–0.7 kg and friction, and TrayRewardsCfg measures upright,
  linear/ angular velocity, holder contact force and orientation.
  Those IsaacLab force terms and robot geometry cannot simply be copied
  into MJX: task semantics, contact sensors, gain/actuator parameters differ.
- Original Playground exact commit 9bcbe736177472ba35d60773e3030a36e37962b7,
  XML blobs 99b32be5b1a951d4ae148addcbe4ad0f4501fa25 and
  4a7c00cdc92e245914d39b86b69b9329a26c35f5; joystick.py
  561a18948e3467ab924468eaf362150dadb9d4a6, base.py
  fd59950822eb11c4d17d970cbca8fda9de7d2a6d, mjx_env.py
  916c2f412a7a12568283f68eeb755e5d94ad9c83. Actual source has robot
  hands as palm sites on wrist-yaw links and active hand-thigh explicit
  contact pairs. Robot qpos/qvel 36/35, 29 position actuators, target
  default+0.5*a normalized, original 103/216 observations and normalizer.
  All wrist Kp=2; wrist pitch/yaw applied limits +/-5 Nm. Do not unlock
  joints, increase gains/caps or change lower-body/waist targets.

## Physical hypothesis and implemented host foundation

Frozen R38 remains a full-body walking actor. First find a deliberate tray
pose without adding a learner or new observation. The analytic pose candidate
is a **deterministic arm-only blend**, not the LM3 learned residual and not
evidence of a qualified base. Disable blend => original action bytes; when
enabled, only indices 15..28 move toward the IK action target, no
add/clip/cast of leg/waist indices 0..14. A smoothstep ramp 50 controls
(1 s) is implemented as an oracle for a future unloaded transition;
it is NOT used at the loaded task reset.
Original target map and joint limits remain. Native comparison must prove
whether the pose is maintained and locomotion survives; the arms affect
closed-loop locomotion even with unchanged leg action *mapping*.

Separate generated LM2 MJCF: preserve all original actuator, joint,
inertial, and explicit original contact entries; add massless simplified
holder box on each wrist-yaw link (70 x 50 x 12 mm) and coarse massless
tray-only collision guards. Add independent tray free joint, no weld,
no kinematic following and no external assist. Tray 0.254 x 0.352 x
0.018 m, 0.30 kg, initial center [0.31,0,0.13] m relative to pelvis in
upright reset, pair friction 0.8 (proposed, not identified material);
holder centers [0.30,+/-0.115,0.120] m at their top. Initial gap 1 mm
to tray bottom. 0.23 m support span; idealized pad geometry only, not
a physical holder CAD or mesh clearance guarantee. Existing robot collision
model is sparse. Explicit tray pairs with two holders, floor and named
non-holder body guards; forbidden body/floor contact is failure in
supported task. Actual compiler, mesh interference, contact normals,
force transfer, dynamic gravity/load and stability are untested.

Exact XML host FK and constrained damped least-squares solve evaluated
on pinned G1: holder default top z about -0.0524 m (relative pelvis), and
orientation tilted ~51.14 deg; nominal default pose not tray-ready.
Candidate target errors ~4.92 micrometers and ~0.0129 deg mathematically,
max normalized arm action ~0.6665. This does not imply tracking accuracy
in dynamics. Minimum ideal pad-corner distance to tray edge ~36 mm and
fore/aft support margin ~25 mm. Symmetric incremental tray gravity load
~1.4715 N per holder; estimate J^T F only, excludes robot arm weight and
impact, no torque qualification. Tray inertia from cuboid geometry
(0.0031057, 0.0016210, 0.0047105) kg m^2. No geometry in upstream repository
is overwritten. Generate two separate XML files in a unique host slot.

## Native integration design (HOLD, not yet implemented or dispatched)

Do NOT inject these XML strings into the old terrain runtime directly.
Adding one free rigid body changes qpos 36 -> 43, qvel 35 -> 41, nq/nv
respectively, nu=29. Robot qpos[0:36], qvel[0:35], tray qpos[36:43],
qvel[35:41]; preserve exact robot-only action/obs dimensions. The tray has
no actuator and never enters the base actor observation or normalizer.
The old model/keys remain byte/semantic pins. The generated home and
knees_bent keyframes append a parked tray tail; keep the robot prefixes
and 29 ctrl values. The separate lm2_supported/unsupported keyframes
are *initialization only*, never reposition tray during an episode.

Actual source blockers:
- Playground G1Env.__init__ (base.py) compiles XML and sets all jnt_range[1:]
  when restricted; Joystick._post_init (joystick.py 126–132) consumes
  full keyframe tail as default pose/ranges. Project to [7:36], joints
  [1:30], one isolated constructor and verify compiled joint/address/
  gear/gain/limits/caps/default/timebase against original inventory.
- Joystick.reset (234–260) writes qpos[7:] using 29 random samples and
  ctrl=qpos[7:]. Project *only* 29 robot joints, initialize tray tail
  once, 41 qvel; no tray noise until qualified. For the paired pose/tray
  pilot choose deliberately narrow pose-seeded robot resets: exact
  knees_bent legs/waist, IK arms, zero initial qvel, original seeded
  root xy/yaw and observation RNG. Both unloaded modes and loaded pose
  use identical robot seed/prefix; do not consume additional robot RNG
  or use a different starting pose for loaded comparison. Place tray
  relative to pelvis yaw once at reset, zero initial velocity, then
  no reset or weld. Unsupported tray must be out of reach and free to
  fall. Retain robot RNG splitting; record restriction and verify exact
  matched state/observation input. This is not the old randomized LM1 reset
  distribution. Add name-resolved sites/sensors for
  new holders/tray, verify old observation order and noise RNG.
- Joystick._get_obs (441,450), _get_reward (543,563–572),
  m463_coverage_env.py (462,651,1484), terrain_recovery.py (183,262,468–469)
  and evaluation.py (32,43) assume robot-only tails. Source-exact isolated
  projections must use robot joint prefix qpos[7:36], qvel[6:35],
  qfrc_actuator[6:35], model joint rows[1:30]; leave full extended MJX
  model/data in actual step and contact solver. Do not pass truncated
  physics data into MJX or modify these historical files.
- Keep original V1 flat torque/cap, clock, finite, command, termination,
  reward, R11/R12 and no-push/no-auto-reset semantics. Verify sensor IDs and
  contact pairs by names, not old integer indices. Report original reward
  separately from provisional task diagnostics.
- Compile with in-memory asset map including generated lm2_robot.xml and
  pinned mesh assets; verify freejoint and actuator addresses and absence
  of equality, external applied force, mocap or reset cheat. Compile CPU
  and MJX only in separate GO. Native integration must map *actual*
  contact normal/force from pinned MJX contact solver, not just
  dist/includemargin; verify sign, frame and gravity on negative/positive
  controls before evaluation. Clip-free force measurement and body/floor
  contact classification; support force must oppose gravity.
- A separate reviewed LM2 native worker must reauthenticate host plan,
  original LM1 receipt and compiled inventory before import/dispatch,
  independent one-use slot/watchdog, VRAM cap <11673 MiB, no process/idle
  checks, no automatic retry. Current launcher run intentionally fails;
  do not reuse LM1 worker with altered model.
- Metrics in lm2.py are pure host oracles for pose and task, not native
  measurements. Distinguish technical STOP, robot fall, tray loss,
  complete horizon. Task reward proposal follows upright (signed up),
  vertical velocity, roll/pitch velocity, holder alignment/contact and
  existing nominal reward; no PPO weights are authorized yet.
  For future learning use fresh optimizer for altered objective, freeze
  original R38 checkpoint, preserve proprioceptive input; if fixed pose
  fails, first diagnose IK tracking vs wrist authority/geometry before
  choosing minimal arm-trainable candidate or whole-body fine-tune.
  No automatic large reward/gain changes, no residual-on-payload yet.

## One proposed sequential native pilot (separate Owner GO)

Proposal, not runtime authorization, max 25,000 charged controls, 0 SGD.
Use command-stratified seed 2602103 with four pose-seeded states/command
(only root xy/yaw and observation RNG varied, not full randomization):
1. 4 x 100 unsupported negative-control + 4 x 150 supported static
   sanity = 1,000. Verify unsupported free tray falls in gravity and contacts
   floor (no reward success), supported state uses actual bilateral contacts
   that supply gravity without forbidden contacts or penetration runaway.
   Static robot survival/finite/force/clock necessary; failure stops the
   rest. Use fixed known 29 position targets only for these physics sanity
   witnesses, not as a locomotion success or learned policy.
2. On original flat robot no tray, matched four commands x four new seeds
   x two modes frozen R38 / R38 arm-pose blend x 500 = 16,000. Same reset,
   actor/normalizer and 29 action mapping. Both start from the same pose-seeded
   robot state; the pose adapter starts alpha=1, arm targets already match
   reset. Unloaded ramp functionality is separate and not proven in
   this pilot. Record position RMSE (<=5 cm) and holder tilt P95
   (<=10 deg) over controls 51–500; compare tracking per matched command
   (old LM1 parent noninferiority max(0.02 m/s, 10% reference), yaw
   max(0.03 rad/s,10%)). All robot survival 16/16 each, no invalid/cap
   fault, no automatic promotion; if pose fails, stop tray evaluation.
3. Only if pose and supported gravity checks pass: empty tray 4 commands
   x 4 matched seeds x 500 = 8,000. Exact same robot prefix and alpha=1
   at reset as no-tray candidate; tray only added at reset. 50-control initial
   settle then 450
   measure. Report 16/16 required for pilot pass proposal, max tilt 20
   deg all controls, P95 <=10 deg, bilateral normal/load witness >=0.1 N
   each >=90% measured controls, unsupported streak <=10 measured controls,
   planar center error <=4 cm and height error <=5 cm, no robot fall,
   forbidden body/floor contact at *any* control, no technical fault.
   Same tracking bound compared to matched no-tray qualified pose base.
   A candidate pass requires Owner review; longer independent held-out
   confirmation before qualification for LM3. Do not claim payload,
   hardware, terrain or final LM2 qualification from this pilot.
Thresholds and simple geometry are prospective engineering proposals
requiring Owner approval, not values inferred from successful carrying.
No native compile, runtime, or optimizer until separately authorized.

## Host usage and rollback

On exact clean LM branch, launcher `plan <approved-full-HEAD>` locates original
host receipt, rechecks upstream pins/mechanics and checkpoint receipts, pins
LM1-CONFIRM status and 12 traces, emits only host_plan.json and derived XML
into a fresh iarl_lm2_host_* directory. No device probe or native import.
Use `status` to inspect HOLD; `run` deliberately refuses. Host check relies on
Lab paths and original files; local tests are not evidence that Lab admission
or native compile has passed. No old runtime or evidence altered. Rollback
by reviewed fast-forward revert on LM branch only.

## 2026-12-21 ICT — Owner GO: bounded native pilot implementation

The preceding HOLD is historical host authorization. Owner supplied the LM2
host ZIP (9,818 bytes, SHA256 b51bb5bb380aa6fc6b383a80e2503f0c2e1177f59d44cd5cd810d7b1c438f70b),
then explicitly said GO for the above 25,000-control, zero-SGD pilot. Source
parent 56366110d128232a4ea67835d763a22b653a73ff/tree
bef206479d3b91fd3dc4930ea6910e26e5b98ccd; host_plan.json 8,316 bytes SHA256
d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731;
lm2_robot.xml 33,769 bytes SHA256
9d379a9044f591c64ef5fc17e1f4c722691e9be8792fb1222e117e1f3e63995a;
lm2_scene.xml 2,940 bytes SHA256
12a3d477eebe756b40e28cf8a1f7b6edfeceb2dbf38a08a5b7eca2ae4dfa04b5.
Both XML files independently regenerated byte-exact from pinned upstream
XML. Floating host FK/IK report maximum absolute difference 5.663e-11
across local BLAS; allow <=1e-9 numeric-only recompute drift, exact schema,
exact XML and host receipt bytes; run using the pinned host values.

Implementation: new isolated lm2_binding.py projects the exact
terrain constructor, Joystick reset/post-init/obs/reward, CoverageJoystick
step/reward, R11/R12 range and terrain metrics. Preserve original 29 robot
actuators, gains/caps, 103/216 obs, full solver data, reward scales, clock,
termination, no push, no AutoReset. Robot-only R11 COM excludes the free
tray but consumes actual foot loads from full solver. Native compilation
checks joint/body/actuator/options, original contact pairs and sensors,
tray addresses, inertia and added contact names before dispatch. The
original robot-only model serves unloaded pose comparisons, while full
tray model is used for sanity/loaded evaluation. No new learned policy.
Four pose-seeded resets per command reuse the exact same unloaded init;
loaded reset uses same qpos/qvel robot prefix and RNG, actual actor obs
within 1e-6 absolute across physics models, critic drift recorded separately
rather than overwriting real sensor readings. Gait frequency fixed at
midpoint 1.375 Hz (original range 1.25–1.5), original reset RNG split count
preserved. Sanity seed 2602104 disjoint from matched seed 2602103.

Force decoder follows pinned MJX 3.2.7 pyramidal contact solver and original
R11 four-edge condim=3 force sum; orient normal from contact geom order to
tray, sum positive world-up normal component per pad. Negative control
requires >=0.5 m descent, floor contact, <0.1 N pad support and no forbidden
contact; supported fixed pose requires settled mean normal load/weight
0.8–1.2, bilateral >=0.1 N at least 90% of final 100 controls, peak tilt
<=20 deg and no prohibited contact. These numerical witness definitions
operationalize the approved gravity sanity before any pose evaluation,
not learned locomotion thresholds. Geometry is still simplified and
friction uncalibrated. Physical force/contact telemetry is sampled at
control boundaries (last forward/solve epoch); not substep-peak evidence.

lm2_native.py authenticates receipt, parent dependencies/typed policy,
retained LM1 confirmation, source lineage and exact geometry before claim.
Sequential budget: 2 sanity batches/1,000 controls; 8 pose batches/16,000;
4 empty tray batches/8,000. Charge full dispatched batch even if worker
fails; no training transitions, SGD, reset/retry or parent promotion.
All scientific stage failures retain receipts and prevent next stage;
STOP_TECHNICAL if any numeric/force/clock/command/target/contact/external
wrench/penetration gate fails. The evaluation and compact per-control
trace receipt are replayed by independent NumPy supervisor before marking
terminal outcome. Candidate PASS requires Owner review; LM1 scientific
HOLD unchanged, LM3/hardware/slope/crouch/terrain/train HOLD.

Launcher updated in place: run <exact new full HEAD>; status, bundle.
One-use slot iarl_lm2_native_once_<LM2 host SHA>, sampled GPU cap strictly
<11673 MiB, 600 s watchdog, 2 GiB free reserve, 64/16 MiB output/log
caps. Owner manually schedules GPU; no idle or compute-process probes,
only worker group stopped on fault. No automatic retry. The source
commit is a direct child of the host source and rollback only reviewed
revert on this branch; cannot reopen consumed slot. Local host regression
49/49 PASS including exact pinned legacy source/XML, contact-sign fixtures,
stage and budget gates, replay tamper rejection and slot/VRAM mocks;
py_compile and bash -n PASS. No JAX/MuJoCo installed in SA environment,
no actual native model compile, Lab reset, GPU dispatch or physics
qualification performed here. The first Lab pilot may STOP during
compilation or fail static support; do not interpret such a stop as
locomotion success or automatically rerun.

## 2026-12-21 ICT — LM2-R1 unloaded matched diagnostic (Owner GO)

**Source-fidelity correction and rationale.** The original SteadyTray paper
(arXiv:2603.10306, Appendix B/E and Table IV) and official commit
`b0db061a548e2e44730970d5c37c0ef6bbe9ae36` release the upper-body curriculum
restriction for tray holding fine-tuning (see
`source/steadytray/steadytray/tasks/envs/__init__.py`,
`steady_tray_env_cfg.py:98-178`, and
`assets/robots/g1_delay.py:129-202`). Wrist pitch/yaw stiffness is 16.78
vs 2 Nm/rad in our pinned model; actuator caps, observation history,
action scaling and custom holder geometry differ. Do not copy gains,
checkpoints, weights or assume payload capacity. Fixed arms and IK are
diagnostic engineering probes, not paper Stage 2. Future whole-body
tray-holding PPO on a trainable copy of R38 is HOLD pending evidence and
separate numerical authority. Preserve immutable R38 and LM1 scientific HOLD.

**Retained native evidence.** Owner archive
`iarl_lm2_native_jjIN51.tar.gz`, SHA256
`3e4a6c769032aee61e6d52960a6021305f3a2f8dce1c8b197d9b745e7c4ceeac`.
Prior source `6497fb59c13f4cdd39242096a124d68220b74804`, tree
`bd97f6070cb52a3db0ca19352c55e2b201c194fa`. STOP_TECHNICAL, 1000 charged
controls, 0/8 completed horizon, 0 optimizer/training transitions, 913 MiB
sampled peak. Unsupported group: four noninvalid falls at control 62;
supported group: four penetration failures at controls 62–63. Both were
static full-pose controls, not dynamic R38. This does not establish R38
incompatibility or deficient actuator torque. The 25k pilot is consumed;
no retry. R1 reauthenticates prior plan/terminal/evaluation, both result
receipts and trace hashes, original host plan and retained LM1 confirmation.

**Exact scope.** Direct child of prior source, only LM branch. Native
`lm2_native.py`: revision-specific source/slot pins, new schedule,
unloaded-only environment (36/35/29, no tray/constraint), fixed 1.375 Hz
pose-seeded reset with zero velocity, both modes using one materialized
state per command and one jitted callable with dynamic scalar mode. Four
lanes for each of two commands, (0,0,0) and (0.2,0,0); A frozen R38 all
29 outputs, B R38 first 15 (legs/waist), 14 frozen arm targets from pinned
host geometry. Four batches x 4 x 500 = 8000 charged controls, 16 episodes,
8 unique common reset lanes, 50 Hz, 10 s horizon. Seed 2602103, no SGD,
optimizer or training transitions. First raw actor action exact bytes
across A/B; leg/waist preservation vs each mode's own closed-loop raw
output on every valid control (not equality of later A/B raw actions).
Same reset is pose-seeded for both modes: this is not a fresh nominal
natural-reset R38 performance claim. Gate all 16 survival, 8/8 original
tracking retention pairs (max(0.02,0.02,0.03, 10% per axis) interpreted
componentwise); B holder RMSE <=5 cm and tilt P95 <=10 deg. Initial 50
controls excluded only from settled metrics, not survival/physics gates.
Technical issue stops dispatch immediately; scientific failure completes
matched set then HOLD_REFERENCE or HOLD_POSE_COMPATIBILITY. Pass returns
CANDIDATE_PASS_REVIEW only, no tray qualification, scientific acceptance,
parent promotion, LM3, terrain, crouch, hardware or SGD. Host replay checks
receipts, action targets, reset witness, common first raw actor action,
fault masks and the no-autoreset lane lifecycle, partial fall witnesses.
Unloaded binding, model, gain, reward/termination, R11/R12, ABI, original
checkpoint and host JSON unchanged. No new host plan needed: existing
receipt is geometry provenance only; R1 plan/schedule are the authority.
Prior LM2 slot is immutable and cannot be reused.

**Runtime.** Reuse launch.sh, PHASE=LM2-R1, RUN_STATE=GO, same host digest
`d7ba7d6bec0f1a57f219acb45028fed31e7c6cd9a4d445dcea34d4e3d5a10731`,
distinct slot prefix `iarl_lm2-r1_native_once_`. Owner runs exact approved
HEAD (one use). Manual GPU scheduling; no busy/process query. Original
11673 MiB aggregate cap (strict), device pin, 600s watchdog, 2 GiB free disk,
64/16 MiB output/log limits remain. Only worker process group stopped on
fault; no automatic retry. `status` / `bundle` read retained output.
Rollback: reviewed Git revert on LM branch only; never reopen either slot.
Local 50/50 host-only tests PASS (exact original XML/joystick, actual
prior receipts, revised budget/order/gates, synthetic trace/lifecycle/tamper,
pinned source projections and slot/GPU mocks). Python compile and bash -n PASS.
Native CUDA/MJX compile/actual reset/physics execution untested in SA; no
new scientific claim. Next review actual terminal and trace archive.
