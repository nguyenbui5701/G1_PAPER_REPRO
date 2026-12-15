# G1 Research Governance v2.0 — entrypoint

Governance v2.0.0 — 2026-11-27 — documentation only. Historical research state pinned to a2a1056075f4a41e9f05115b30e2a50144b34154.

**Mandatory per conversation:** read [CORE_RULES.md](CORE_RULES.md), [CURRENT_STATE.md](CURRENT_STATE.md), [ACTIVE_EXPERIMENT.md](ACTIVE_EXPERIMENT.md), then only applicable exact gates, runtime protocol and evidence ranges. Declare governance version, current Git HEAD, active state and exact evidence consulted. Do not load the 2.34 MB historical monolith by default. If uncertainty or a conflict remains, retrieve original evidence or HOLD.

| Module | Read when |
|---|---|
| [Core](CORE_RULES.md) | Always |
| [Current State](CURRENT_STATE.md) | Always |
| [Active Experiment](ACTIVE_EXPERIMENT.md) | Always |
| [Scientific Gates](SCIENTIFIC_GATES.md) | Scientific review/design |
| [Runtime Protocol](RUNTIME_PROTOCOL.md) | Static/runtime/authorization |
| [Evidence Index](EVIDENCE_INDEX.md) | Retrieve exact original evidence by task/version |
| [Lessons Learned](LESSONS_LEARNED.md) | Planning and avoiding prior failures |
| [Task Ledger](TASK_LEDGER.md) | Task completion |
| [Changelog](CHANGELOG.md) | Governance changes |
| [Immutable archive](archive/v1.2.294/G1_RESEARCH_RULES.md) | Exact historical retrieval only |

## Compatibility and migration invariants
Root G1_RESEARCH_RULES.md is deliberately retained at original path and bytes; it is the legacy parser/launcher ABI, not mandatory human reading. Original historical Rule 0 full-read instruction is superseded by v2.0, along with old AGENTS reading/maintenance routing only. Exact original blob 7d5961158420ad2053ed00cc1342aa2a54a12ce9; archived copy references the same Git blob, not a re-render. Root stays available for future separately authorized marker lifecycle; archived copy never changes. No active GO at base; historical approvals are not active authorization. All original sections remain accessible via EVIDENCE_INDEX, including every historical detail and embedded launcher. Preserve existing frozen source and SHA contracts; no runtime dispatch/retry/promotion. Historical launcher HEAD/diff pins are not reissued by migration. Future authorization is a distinct Owner action using exact new base, with root-only changes where required.

## Review and rollback
Base a2a1056075f4a41e9f05115b30e2a50144b34154; original tree 7b76eaf95337b792226462bd32e2374b8fd95e90. Migration changes AGENTS.md routing and adds only Markdown modules plus exact archive. Validate pre/post tree: all non-documentation and legacy-root blobs unchanged; archive same blob; no active marker added and five launcher pairs unchanged by identity. No GPU, local fixtures, external checkpoints or artifact rehash performed. Local dependencies not independently verified. If compatibility is ever uncertain, HOLD and inspect exact reader/launcher contract. Rollback via reviewed revert of migration commit, never force/reset. No robot workflow advanced.

## Next conversation template
```
Read AGENTS.md and docs/research_rules/{CORE_RULES,CURRENT_STATE,ACTIVE_EXPERIMENT}.md at exact experiment branch HEAD.
Declare governance version, HEAD, current authorization and task scope.
Retrieve only applicable exact evidence via EVIDENCE_INDEX; read SCIENTIFIC_GATES and RUNTIME_PROTOCOL when relevant.
Follow EDIT-FIRST; report evidence, limits, GO/NO-GO and exact next step. No runtime without distinct Owner GO. Branch A ACTIVE, B HOLD.
```


**Latest governance revision: v2.0.1 (2026-11-28).** Runtime Protocol now requires complete exclusive outer terminal capture with tee and separate pipeline exit receipts; no change to scientific thresholds, root ABI or executable source. Historical v2.0.0 headings remain provenance. Current R16 disposition is recorded at the end of CURRENT_STATE and ACTIVE_EXPERIMENT.


**Latest revision v2.1.0 (2026-11-29):** [North Star](RESEARCH_NORTH_STAR.md), [Research Memory](RESEARCH_MEMORY.md), [M37 design](M37_IARL_DESIGN.md). Read newest CURRENT_STATE/ACTIVE_EXPERIMENT entries, retrieve relevant history on demand. Integrated hypothesis and modular source exception in CORE_RULES; no gate/runtime/root ABI change.

**Latest active revision v2.2.0 (2026-12-05):** [IARL MASTER DIRECTIVE](CORE_RULES.md) establishes V1-preserving reward-only learning on `experiment/iarl-v1-recovery`. Prior CAP1 direction superseded; [v2.1.8](https://github.com/nguyenbui5701/G1_PAPER_REPRO/blob/61c1ac12916274d65b0cac5b4f74b1f8e592aa07/docs/research_rules/CORE_RULES.md) remains historical evidence. C01–C12/A01–A07 mandatory, no runtime authority. Read latest CURRENT_STATE and ACTIVE_EXPERIMENT. Discussion only.


**Latest active revision v2.2.1 (2026-12-06):** [IARL MASTER DIRECTIVE — V1-UH](CORE_RULES.md) supersedes the additive-only intervention scope of v2.2.0. Preserve M30/S/P/T, original V1 control and C01–C12/A01–A07. Complete Q1 then matched PPO/evaluation, only U/H candidate changes subject to separate numerical/runtime approval. No new native or marker authority.

**Latest active revision v2.2.2 (2026-12-06):** [CORE_RULES](CORE_RULES.md) clarifies Owner-directed candidate-only PPO with retained M37 historical control; no fresh CTRL, no new runtime authority. All other v2.2.1 requirements preserved.


**Latest active revision v2.3.0 (2026-12-06):** Owner-approved V1-Hard30M uses M37 original V1 typed fullstate parent, unchanged V1 reward, 20/48/32 nominal/ordinary/hard episode assignment and 29,884,416 additional transitions. See CORE_RULES, CURRENT_STATE and ACTIVE_EXPERIMENT. Held source integration only; no runtime authority.

**Latest active revision v2.3.1 (2026-12-06 ICT):** V1-Hard30M integrated held admission review. See CORE_RULES v2.3.1 and latest ACTIVE_EXPERIMENT entry; target qualification and production authority remain HOLD.

**Latest active revision v2.3.2 (2026-12-06 ICT):** V1-Hard30M exact held qualification and per-stratum lifecycle ledger. CPU/source qualification is not runtime GO; see CORE_RULES and latest ACTIVE_EXPERIMENT.

**Latest active revision v2.3.3 (2026-12-06 ICT):** V1-Hard30M Extended Failure-Driven Experience Curriculum; see CORE_RULES and latest CURRENT_STATE/ACTIVE_EXPERIMENT. Held E1 pure implementation only; final production admission remains HOLD until E2 integration and review.

**Latest active revision v2.3.4 (2026-12-07 ICT):** [V1-SCPHC MASTER DIRECTIVE](CORE_RULES.md), state-conditioned progressive hard curriculum research, only 32% hard stratum affected; exact numerical design and runtime HOLD. Read newest CURRENT_STATE and ACTIVE_EXPERIMENT.

**Latest active revision v2.3.5 (2026-12-07 ICT):** [IARL MASTER DIRECTIVE — V1-SCPHC R4](CORE_RULES.md): temporal eligibility, strict-safe correction, multi-reason progression; R4-A held reference only. R4-B/C and integrated admission HOLD. See newest CURRENT_STATE/ACTIVE_EXPERIMENT.


**Latest active revision v2.3.6 (2026-12-08 ICT):** [IARL MASTER DIRECTIVE](CORE_RULES.md) requires integrated R4-B WP1–WP3 research and held evidence contract. Numerical approval and production HOLD. See CURRENT_STATE and ACTIVE_EXPERIMENT.

**2026-12-08 ICT R4-B7.3/R4-C held addendum:** [SCPHC_R4_B73_HELD_TREATMENT.md](SCPHC_R4_B73_HELD_TREATMENT.md) records the prospective treatment, exact historical R3 exposure audit and bounded CPU R4-C fixture result. Read alongside CURRENT_STATE and ACTIVE_EXPERIMENT; no new GO or governance version change.

**Latest R4-B7.3 disposition (2026-12-08 ICT):** [held numerical and boundary reference](SCPHC_R4_B73_HELD_TREATMENT.md#2026-12-08-ict--r4-b73-final-held-numerical--pre-policy-boundary-reference) CPU24/24 PASS; numerical proposal unapproved, native/production HOLD. B8 full historical replay complete; empirical contract HOLD. Read this current addendum with CURRENT_STATE/ACTIVE_EXPERIMENT. No new governance version or GO.

**Latest R4 integrated held review (2026-12-08 ICT):** [R4 B73 and original-epoch reader review](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped CPU9/9; original-only A/C host route, B73 canonical binding and cohort audit; numerical/variant/native/production HOLD. No new runtime GO.

**Latest mixed variant lifecycle review (2026-12-08 ICT):** [R4 held reader and cohort quota preview](SCPHC_R4_B73_HELD_TREATMENT.md). CPU10/10 scoped, host mixed partition only; parity quota unapproved; native/empirical/production HOLD.

**Latest R4 technical risk fix (2026-12-08 ICT):** [held deadline and original pre-policy RNG/context reference](SCPHC_R4_B73_HELD_TREATMENT.md). Targeted CPU/JAX6/6; no native route or numerical approval. B8 empirical and production HOLD.

**Latest R4 compact pre-SGD guard (2026-12-08 ICT):** [original-only held generator projection and fixture review](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped CPU/JAX9/9; actual pinned generated source, variant/native and B8 numerical HOLD. No execution authority.

**Latest R4 original held admission integration (2026-12-08 ICT):** [per-bin guard and exact target source admission](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped CPU14/14; actual target source/regression, numerical, variant/native and empirical B8 HOLD. No production authority.

**Latest R4 target result (2026-12-08 ICT):** [held admission PASS / regression import-only fix](SCPHC_R4_B73_HELD_TREATMENT.md). Target 115/127 discovery STOP; local R4A package and standalone 13/13 PASS; full 127 target regression pending. Numerical/native/production HOLD.

**Latest R4 target regression closure (2026-12-08 ICT):** [127/127 target PASS and R4-A compact eligibility delta](SCPHC_R4_B73_HELD_TREATMENT.md). Exact uploaded log/receipt verified; local R4-A18/18; delta target binding pending. Numerical, B8 empirical, native and production HOLD.

**Latest Owner-approved R4 treatment (2026-12-08 ICT):** [approved numerical kernel and private held adapter](SCPHC_R4_B73_HELD_TREATMENT.md). Numerical treatment source GO recorded; CPU/JAX9/9 new kernel; B8 empirical, actual native binding and production HOLD. No execution authority.

**Latest R4 transactional risk review (2026-12-08 ICT):** [cursor, quota carry and canonical-command guard](SCPHC_R4_B73_HELD_TREATMENT.md). Focused CPU/JAX5/5; private adapter source only; native/empirical B8/production HOLD.

**Latest R4 native identity source projection (2026-12-08 ICT):** [private coverage/PTR/E2/V1 identity and guard composition](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped CPU/JAX5/5; exact target projection, collector/AutoReset/atomic commit/full392/B8/production pending or HOLD. No execution authority.

**Latest R4 collector / atomic candidate (2026-12-08 ICT):** [private collector and held native binding](SCPHC_R4_B73_HELD_TREATMENT.md). Focused CPU/JAX5/5 mock; generated outer scan/host commit/full392/target/native/B8/production remain pending or HOLD.

**Latest R4 generated collector projection:** [atomic return and mixed callback separation](SCPHC_R4_B73_HELD_TREATMENT.md). Source fixture3/3, exact pinned target projection and callback/392/B8 admission pending; unconditional HOLD.

**Latest R4 identity-specific eligibility:** [partition and pending-edge conservation](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped CPU/JAX4/4, integrated target and host392/controller/B8 remain pending or HOLD.

**R4 compact host reader:** [independent chunk arithmetic](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped NumPy4/4; actual state-edge binding, full392/controller/native/B8 HOLD.

**R4 final host GO — first delta:** [independent host edges, quota and original hard gates](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped NumPy3/3; full392 and actual callbacks still HELD.

**R4 392 gate source binding:** [private actual-domain metric/legacy reader and original hard/dose predicates](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped source fixture3/3; integrated host record binding/target/B8 remain pending.

**R4 final host source:** [receipt-linked host controller, original CDF and 392 reader](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped receipt3/3; full target and durable worker callbacks/B8/production still HELD.

**R4 integrated static admission:** private guard/reducer/reader namespaces and callback factory in [R4 addendum](SCPHC_R4_B73_HELD_TREATMENT.md). Actual target and worker persistence/audit/native/B8 remain unverified, unconditional HOLD.

**R4 report durability delta:** fsync/readback and failure rollback in [R4 addendum](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped2/2, target108 pending; no runtime authority.

**R4 final target admission:** [actual 108/108 PASS at b3a3bef and host ABI delta](SCPHC_R4_B73_HELD_TREATMENT.md). Exact receipt verified; native/worker/B8/production HOLD; post-admission one-expression fix not target-regressed yet.

**R4 final mixed worker source:** [private worker/reader/checkpoint binding](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped link tests3/3; exact target source delta and native/B8/authorization remain HELD.

**R4 constructor/CDF closure:** [private constructor context and original physical-outcome CDF](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped fixture5/5; exact target and native qualification remain HELD.

**R4 physical lifecycle correction:** [per-identity pre-SGD and independent E2 mapping](SCPHC_R4_B73_HELD_TREATMENT.md). Scoped JAX2/2; target delta, native/B8/production HOLD.

**R4 constructor/CDF exact target admission:** [13/13 delta PASS at 1784d1a; receipt verified](SCPHC_R4_B73_HELD_TREATMENT.md). Native qualification path, runtime callbacks, B8 and production remain HELD.

**R4 frozen native qualification/B8 source:** [diagnostic-only generator, recorder and physical evidence](SCPHC_R4_B73_HELD_TREATMENT.md). Local5/5; exact target/runtime admission and B8 relative reference remain HELD.

**R4Q frozen audit:** full typed-state fingerprint, 16384 initial reset-lane proposal and durable report replay. Local7/7; no runtime authorization.

**R4Q final held runtime binding:** [worker, authorization draft, immutable attempt and B8 reader](SCPHC_R4_B73_HELD_TREATMENT.md). Local12/12; exact target admission, separate marker/supervisor/native and B8 HOLD.

**R4Q held admission STOP:** [tuple namespace ABI fix and direct caller regression](SCPHC_R4_B73_HELD_TREATMENT.md). Local14/14; exact target pending. No native authority.

**R4Q exact ABI-corrected target admission:** [14/14 PASS at 67cdb8f, verified receipt](SCPHC_R4_B73_HELD_TREATMENT.md). Historical draft only; final dispatch and separate native authorization, B8 and production HOLD.

**R4Q final supervisor/one-use dispatch:** [source and scope](SCPHC_R4_B73_HELD_TREATMENT.md). Local dispatch 3/3; separate marker authority and integrated exact target/native qualification pending. B8 and production HOLD.

**R4Q final pre-execution risk closure:** [review and exact scope](SCPHC_R4_B73_HELD_TREATMENT.md). Local5/5, integrated focused7, Owner native GO accepted; target actual qualification pending; B8/production HOLD.


## 2026-12-08 ICT — V1-SCPHC R4Q-R2 integrated Runtime Data ABI Correction & Frozen M37 Native Qualification
Owner explicit GO R4Q-R2; original R4Q f7a25475dd0b1dcdd51a56829851cf5fbd42bdc8 consumed TECHNICAL STOP, no retry, no scientific NO-GO or mastery. Uploaded outer log SHA256 07384d1241c56b1cd3978cc7ef75446af96cc920fcf29a21b7eaf49153e3b5c7 (3333 bytes), outer receipt SHA256 5e42dd1bf9beff914eef2929b68d7ef1e12484f61b168583a32f95aa7e0f9bb1 (258 bytes), 11/11 ZIP artifact size/hash match, failure SHA256 684d33df00d91e51836e6c88794eec0d809418cc424b86f6215d6041574d442c, one attempted unroll (262144 upper bound), zero accepted unrolls/anchor rows. Preserve original namespace. Pinned Brax EpisodeWrapper blob 2c09c8268a29d14c832dd07050575e4541ee98af uses default float32 outer steps; pre-policy clock ABI had required int32. Correct without casting/mutating state or changing native integer clock, reject nonfinite/fractional/out-of-range and invalid done, log real clock metadata before each chunk. Correct generator env/state shadowing and reject AST mutation. New HELD/LIVE generated hashes df8abf72556b1a9530748ca0df411100f63b4a092ca8ae405cd5b80590457f35 / ba57008cca9b6a09598c0086f097c9d3781940719554f1e7166b3c7362a7b7a0 derived from actual ZIP generated bytes with reversible old HELD pin and Python compilation. Local isolated NumPy and JAX 0.9.0.1 CPU helper cases 14/14 each; full pinned suite/native not executed by SA. R2 focused inventory 12: 5 dispatch, 2 B8, projection, actual host clock fixture, clock schema, CPU JAX pre-policy RNG, exact root transition. CPU synthetic tests isolated from CUDA producer; no preparation run. R2 source route 97eb3ace375585a45dcdad6fe6f443b475141cbb, distinct launcher/dispatcher, output m463_runs/m470_h4_iarl_v1_scphc_r4q_r2; bind B6 accepted evidence AND all old R4Q STOP files. Source and marker lifecycle separately pinned by root-only closure/opening; exact target admission and native execution still pending on Owner workstation. Keep M37 frozen, 8192 lanes, 16384 initial reset lanes, 19x32, chunks 5/5/5/4, 4980736 cap, 512 MiB output, 392/14 gates, numerical curriculum, physics, rewards, RNG and scientific criteria unchanged. ZERO FIT/PPO SGD/normalizer updates/evaluation, no CTRL/holdout/calibration/promotion. Runtime overflow cast warning unclassified; do not suppress or infer harmlessness. B8 empirical P/R/C and R4-C production HOLD; no relative mastery or backward-pass VRAM conclusion. One-use GO effective only at new exact authorized HEAD after root-only marker issuance. IARL MASTER DIRECTIVE v2.3.6 unchanged.

**Latest R4Q-R3 actual qualification disposition (2026-12-08 ICT):** [SA evidence review and B8 discrimination](SCPHC_R4_B73_HELD_TREATMENT.md#2026-12-08-ict--r4q-r3-consumed-technical-pass--b8-empirical-discrimination-review-sa). Exact 14/14 target, 19/19 unrolls, 71/71 artifact hashes, 4,980,736 transitions, ZERO FIT/PPO SGD. Both bridge native identities observed; strict pre0/254 and tail0/176, relative R BLOCKED, mastery null. Empirical B8 and R4-C production HOLD; no retry, new native, marker closure/issuance or promotion. Directive v2.3.6 unchanged. Current review is in the linked addendum; large historical modular ledgers unchanged.

**Latest Owner GO — R4-L1 held learning preparation (2026-12-08 ICT):** [Learning evidence contract and controlled PPO preparation](SCPHC_R4_B73_HELD_TREATMENT.md#2026-12-08-ict--owner-go-r4-l1-held-learning-evidence-contract-and-controlled-ppo-preparation). New isolated compact learning reducer, linked held host/checkpoint receipts, epoch reporting; scoped CPU/JIT8/8 PASS and actual R4Q-R3 19-file offline reason parity. Production native detailed physical binding, target ABI, GPU backward/admission and B8 learning exception pending; ZERO FIT/NATIVE/PPO SGD. Directive v2.3.6 unchanged. No marker changes or runtime authority.

**Latest R4-L1 native learning binding — HELD (2026-12-08 ICT):** [Native telemetry review and controlled PPO source admission](SCPHC_R4_B73_HELD_TREATMENT.md#2026-12-08-ict--r4-l1-final-native-learning-telemetry-binding--held-ppo-source-admission-review). Exact local/remote source+test blobs, CPU/JIT13/13, archived 19 NPZ replay, native request/stored flag parity 85093/133392 and signed velocity; held constructor, pre/post finite and source admission manifest, linked native learning receipts. No target installed generation or native PPO; full-window P/C/directional comparator, backward resources, live authorization/reader and empirical B8 exception still pending. ZERO FIT/NATIVE/PPO SGD; no marker changes; CORE v2.3.6 unchanged.

**Latest R4-L1 — complete-window and controlled route HELD:** [Exact review](SCPHC_R4_B73_HELD_TREATMENT.md#2026-12-08-ict--r4-l1-final-complete-window-learning-evidence-and-held-one-use-ppo-route). CPU/JIT19/19, 19 archived NPZ, 4324 window rows and 24-bin parity; distinct proposed L1 worker/marker/output, all execution holds retained. Production admission pending, no new native/PPO, no B8 waiver. CORE v2.3.6 unchanged.


## 2026-12-08 ICT — R4-L1 final runtime route source implemented / Owner HOLD
[Exact runtime review and evidence](SCPHC_R4_B73_HELD_TREATMENT.md#2026-12-08-ict--r4-l1-final-exact-runtime-route--candidate-only-ppo-admission--source-implemented-owner-hold). Base 543fb3e9c7c7d5e310bbd604acc32d209d0a8547; learning epoch/clock fix 987da56ad48523b1af5703dee6eb5f3d6c9ef592; dispatcher 5471a68e74b0ab6ddfcf80605cdd527497f49e44, test 1f6fea39836f0b786362b07a1bcf76e50ac733d3, launcher 85ac4cd05269cf79953b8e7829092fd68c9cad83. Actual local 25/25 CPU/JIT fixtures and bash syntax PASS, exact source blobs; no target integrated admission or GPU runtime. Source-derived one-use L1 route, dedicated supervisor/producer/reader, exact two root-only commits and explicit Owner B8 exception required. Inherited PPO evaluation12000 and reset lanes65536/12 distinguished from new scientific eval0; training29884416, optimizer4560, total physical step cap29896416, all392/14 unchanged. Fixed active difficulty under B8 HOLD, relative R BLOCKED/mastery null. No marker changes, native/FIT/PPO SGD/evaluation/normalizer/promotion. Next Owner explicit B8 bounded-learning exception and exact marker closure/issuance plus inherited budget approval, then one integrated target command. No repeat frozen qualification or standalone preparation. CORE v2.3.6 unchanged; Branch A ACTIVE/B HOLD.


## 2026-12-09 ICT — Owner GO R4-L1 integrated candidate-only PPO / exact one-use
[Final pre-run review](SCPHC_R4_B73_HELD_TREATMENT.md#2026-12-09-ict--r4-l1-final-pre-run-review-and-owner-go). CORE v2.3.7 narrow one-attempt B8 learning exception; fixed active levels/R BLOCKED/mastery HELD, no empirical B8 closure or promotion. Dispatcher/test/launcher commits af6bd3b413c955344cb6860261a17db6ba48149e / 7a593669a53975ac7b41c17b11dec00a01fa7b33 / 16e252fb60b1e647e517e87c7be6f326d7cc796f, exact local/remote blobs; 27/27 CPU/JIT, bash syntax, wrong-branch actual shell STOP69 with no reservation, predecessor pins verified. Read-only preflight inside single command before outer files; integrated pinned target 27, actual source projection and native/backward resources still unverified. Budget 29884416 train +12000 inherited internal eval (scientific eval0), 4560 optimizer, reset lanes65536/12, all392/14, M37/V1/PPO/physics/PD unchanged. Root-only closure then exact L1 marker issuance authorized separately from source commit; no runtime performed by SA. One-use, no additional preparation/frozen qualification, retry, FIT/CTRL/holdout/calibration/promotion. Branch A ACTIVE/B HOLD.


## 2026-12-09 ICT — R4-NDC1 post-STOP held reliability review
Source-only review commit f9ea45983a824278962fb9841c15654dca7afe71; [exact evidence and disposition](CURRENT_STATE.md#2026-12-09-ict--r4-ndc1-consumed-technical-stop--post-stop-repair-held). Original authorized run 1a1b6ca10ac0a5516bd6e6cf0933cbbdb222a31c consumed, 135/135 CPU focused PASS, template reset cast warning STOP (8192 attempted/0 recorded reset lanes; 0 training/SGD/evaluation). Full traceback and bounded operand metadata repair in isolated review branch, four extracted Python/NumPy synthetic checks PASS; 139 proposed integrated cases not target-run. The originating cast remains UNKNOWN; no numerical warning suppression, no native/SGD, no new marker or retry, no change to contract, baseline or frozen gates. CORE v2.3.7 unchanged. Exact future runtime admission and separate Owner GO remain HELD; no promotion.


## 2026-12-09 ICT — R4-NDC2 held numerical source candidate
Reopened actual NDC1 ZIP producer.log and generated line357. Upstream Playground G1 warning issue #25 (2025-01-19, JAX0.5.0) supports dependency hypothesis only. Exact public MuJoCo 3.2.7 collision_convex.py blob 465ec2bb323b7f06d48428a1368c912417dcaf04 contains two jp.finfo(float).max sentinels in _box_box and _convex_convex (lines977/1037); pinned JAX0.4.35 xla.py blob 14635a46ea337de881d6e00d123b7b248583f827 canonicalizes ndarray dtype with np.asarray. Local JAX0.9.0.1 CPU / NumPy2.3.5 x64 disabled reproduces exact warning from isolated original expression. Finite dtype-max candidate eliminates warning but changes legacy float32 infinity output: NOT selected. Preferred source-only candidate explicitly represents original positive infinity only for float32 with x64 disabled, leaves other paths untouched; local isolated bit parity for finite, signed zero, ±inf, NaN and same dtype, x64-enabled float32/64 parity; no claim of native collision or reset parity. Six isolated helper/NumPy/JIT tests PASS and two additional equivalence checks PASS; not full target suite. Commit bee52c8c17ac32daeb164ba2cc11fdf2c2959885 adds reversible exact-blob held projection, no live binding, 147 proposed focused inventory (135+4+8). No installed source modified, no warning suppression in runtime, nonfinite guards unchanged. Exact actual workstation source, pinned CPU reproduction, actual offending traceback and full native parity remain unverified. No new marker, no retry or native preparation; distinct integrated authority remains HELD. Preserve all NDC1 numerical budgets, M37/V1/PPO/physics/PD, B8 HOLD, no promotion. CORE v2.3.7 unchanged. Rollback by reviewed revert of held changes only.


## 2026-12-09 ICT — NDC2 historical failure re-review and decision-critical CPU admission HELD
Reviewed exact historical L1 STOP repair, R4Q tuple/clock/AST portability, E2 reverse anchor, target test inventory 115/127, prior sibling receipt storage failure, R3 fixed-dose learning evidence and NDC1 STOP. Local uploaded NDC1 archive CRC and 12/12 exact size/SHA256 independent checks PASS, zero recorded resets/training/optimizer/eval, historical generated Python compile PASS. L1 20 committed chunks/24903680 train/3800 updates; storage failure during chunk21, no final artifact. New self-review caught JAX0.9.0.1 State bool() TypeError in previous x64 test context selection; fixed explicit is None. Actual isolated CPU rerun float32 bit parity including signed zero/Inf/NaN and x64 paths PASS, reproduced original cast warning. Exact target 0.4.35 not available locally. Commit 5f7bf51a691a5596d7d4ad57ec6a410cf3c53fd7: review-only held-numerical role pins NDC1 10 inner+2 outer files, exact branch/HEAD/root, consumed L1 evidence, installed MJX3.2.7 source blob, pinned bootstrap and CPU 0.4.35, 12 named overflow/sentinel regression cases without skip, outputs old compact/double-report footprint (NOT future capacity proof), no reservation/native/SGD or installed-source write. Target command unexecuted. 147 integrated focused inventory unchanged; old route and marker remain consumed and cannot be used on review branch. New distinct native adapter/route and exact authority remain unimplemented/unissued, native cause and collision/restore/SGD/storage/backward/reader qualification remain HELD. Preserve M37/V1/PPO/physics/PD and all 29884416/4560/12000/65536/12/392/14 budgets, fixed B8 HOLD, no retry/CTRL/calibration/holdout/promotion. No full-suite or end-to-end PASS claim. CORE v2.3.7 unchanged.


## 2026-12-09 ICT — NDC2 actual pinned CPU PASS / process-local adapter plan HELD
Owner returned NDC2_HELD_NUMERICAL_CPU_PASS at 0b1084b1283eede4d9b95fb696144b0bb68cb819, 12/12 tests, JAX/JAXLIB0.4.35 and MuJoCo/MJX3.2.7; historical NDC1 12/12 exact artifacts verified, zero recorded steps/updates/resets, L1 20 committed chunks/24903680 transitions/3800 updates. Actual receipt preserved at SCPHC_R4_NDC2_PINNED_CPU_RECEIPT.json blob 703d152ed46c5e7b164fac07d21dbe9734e60f9c (Owner-pasted JSON, not independent workstation execution by SA). Original source SHA256 0e53cb7453fc7f681bb1145469942c7bd18fbc123c616e70b70ea52d799006fa and projected SHA256 47fc8f6d4c8b94b9e70b4a3946fe997b8732975fe7cfe8d89728ff0f9696515c; pinned synthetic numerical parity PASS, actual native root cause and collision/reset parity still UNKNOWN. Old L1 compact bytes10603802, double+external37984820. Linear 24-chunk planning projection12724563 report bytes; double report plus 3 inner log maxima, external reserve and assumed2MiB metadata=94655142 bytes (90.27MiB of128); plus two64MiB policies and one128MiB fullstate=346.27MiB of512. This is an estimate, not a certified worst-case bound; preserve actual storage guards and latch. Source-only commit e1dad60d6e27eb378133d583894a216ad7b1c34a adds exact process-local unregistered CollisionFinder/Loader and driver identity verification in scphc_r4_ndc2_held.py, pin public MJX3.2.7 collision_driver blob 7b947ce103ac76b7f6d6a72b760119f1814a28b8, reject prior native import/reload/foreign path/source drift/false gate, execute in-memory source only after future live gate; no registration or runtime caller currently. Local exact source/test blobs f686494517a9bf877d11c7c95707f567bd6133ac / 59e67654746cfba82eb26022ab531417efa6118f matched git hash-object; Python3.13.5 unittest5/5 PASS on synthetic loader/gate/path mutation/preimport/storage cases, no real MJX imports/native steps, driver binding actual verification not executed. Five new tests not yet included in distinct NDC2 integrated focused suite (planned 152=147+5). No further standalone CPU repetition required solely to repeat previous 12. Distinct NDC2 source route/authority, pre-native adapter registration and post-import identity, complete storage bound and native/typed restore/SGD/reader verification remain open. No root marker change, no new numerical approval, no retry/SGD/CTRL/calibration/holdout/promotion, unchanged original V1/M37/PPO/physics/PD and numerical contract, B8 HOLD/R BLOCKED/mastery null. CORE v2.3.7 unchanged. Review branch only; historical NDC1 unchanged. Reviewed revert only.


## 2026-12-09 ICT — Owner GO R4-NDC2 final integrated runtime and training admission source work
Owner explicitly GO complete distinct producer+collision identity, focused regressions, supervisor/launcher/reader/source-derived authority and final review BEFORE one-use marker. Scope is source/admission preparation; NOT a new exact numerical approval or bounded-before-B8 execution exception. Base f966ffd2cbd98b05bca04c2cf577f19f2b636a10. Source commits a8508786391a451c5119176ebe97e2e4b5d9699b, da75e0b1758e2c5a3320ad3049d91ac42270a64b, bd3d1980639bd00bbd2a5de9a30b82346dabf95b. Distinct future branch experiment/iarl-v1-scphc-r4-ndc2, output m463_runs/m470_h4_iarl_v1_scphc_r4_ndc2, roles, launcher, authority and source composition. EDIT-FIRST reuse exact prior preflight/worker/reader/supervisor/native factory/generator via minimal distinct projections; separate files necessary to preserve consumed NDC1 and avoid old marker/path reuse. Exact old seal blob ffdd294bd9223c1a656ff56966c90dc7f94df725; reverse only worker module name and supervisor launcher PID/print namespace to old projection hashes, generated digest unchanged 74720d9e23d7f262a270d068d66ef6fc873179edb32f913bbcc43cf5bc055b56. Bind NDC1 12-file STOP, L1 STOP and existing prior M37/bootstrap/dependency pins plus Owner-provided pinned CPU receipt. Read-only static prepares unregistered false-gate loader and verifies installed collision and driver source; actual producer registers finder only after exact composition/reservation and before native imports, loader gate requires actual worker PID, authorization and unused dispatch; verify actual loaded code objects and driver mapping before generated reset and again after worker returns; dispatch receipt binds collision identity; independent host reader expects exact witness and replays sources without native imports. No installed file changes, warning suppression, new simulator steps or numerical relaxation. Native origin/parity remain unproven. Proposed 158 integrated focused cases =135 historical +12 numerical/provenance +6 adapter +5 route; increase from proposed152 for independent namespace/owner/root/projection and binding mutation coverage. Actual local Python3.13.5 exact adapter/test blobs ac3a86f72a96c3f5cbf2e6085e7c25ddee547183/2698613212c0adac464a825c19d99cc6729da305 6/6 PASS; exact authority/live/route-test blobs d7093515e33b1e917174f64e5b8764978e430282/de7e08648aec0ef32517baa9c3f9f8f306682c58/1b3d7aeeea14a3909bc66df7a33a0b41d33c31f8 5/5 PASS with isolated inherited fixtures and extracted runtime role/witness functions; actual temporary Git fixture four-edge seal/owner/close/open success and unsealed/dirty/wrong-branch rejection; exact five local Python files py_compile and launcher bash-n PASS, launcher blob09bc8c87fb7c36f9c855a3075cb8f01d09694dd9. Full new runtime module, target static composition and integrated 158 suite not executed by SA. Authority requires static seal-only commit, separate explicit owner-only decision binding seal/contract, two exact root-only closure/issuance edges, correct clean branch; no seal or owner approval created and no marker issued now. Next final exact static admission on Owner target (no native, no repetition of standalone12 CPU); then separately approved exact numerical and before-B8 one-use GO, one integrated runtime. Preserve original V1, M37, PPO, physics, PD, nominal and bridge treatment, budget 29884416 train /4560 SGD /12000 internal evaluation /65536+12 reset lanes /6 epochs /24 chunks /392 exposure /14 scientific, resources unchanged; storage projection90.27/128 MiB other, actual guard mandatory, not certified bound. Fixed B8 HOLD, R BLOCKED, mastery null. No retry/resume L1/NDC1, no separate native preparation, CTRL/calibration/holdout/promotion. CORE v2.3.7 unchanged. Historical NDC1 branch unchanged. Review branch source only; rollback reviewed revert only.


**Latest branch-local revision v2.4.0 (2026-12-09 ICT):** [IARL MASTER DIRECTIVE](CORE_RULES.md) Foundation-First restart on research/iarl-foundation-first, LF0–LF7; see newest CURRENT_STATE and ACTIVE_EXPERIMENT. R4 historical routes preserved. LF0 host-only source GO, no native/SGD/evaluation authority. Branch A ACTIVE/B HOLD.


**Latest branch-local revision v2.4.1 (2026-12-09 ICT):** Foundation-First extended locomotion roadmap including LF3-T practical terrain and final LF8 fallen-state self-righting/stabilization/resume, LF9 integrated qualification. [CORE_RULES](CORE_RULES.md), newest CURRENT_STATE/ACTIVE_EXPERIMENT. LF0 host-only active; Branch B planned final skill, execution HOLD. No runtime authority.


**Latest branch-local revision v2.4.2 (2026-12-09 ICT):** [Integrated LF0 design](LF0_DESIGN.md) unifies physical/reset, reward, balanced command, scratch PPO and prospective qualification/budgets. CORE_RULES v2.4.2, use python3 in pinned environment; target source inventory requested. LF0 ACTIVE, runtime HOLD.


**Latest branch-local revision v2.4.6 (2026-12-14 ICT):** [IARL MASTER DIRECTIVE](CORE_RULES.md) Native Runtime Consolidation & Direct Basic Locomotion Learning; MD-01–24. Reuse LF0 R15 architecture with qualified WP1–WP5; existing source first, decision-relevant checks, minimum necessary physical projection, measured resource closure. See latest CURRENT_STATE, ACTIVE_EXPERIMENT and TASK_LEDGER. Source/CPU engineering GO only; LF1 production NO_GO, Branch A ACTIVE/B HOLD.


**Latest active revision v2.4.7 (2026-12-14 ICT):** Owner-approved [CORE_RULES](CORE_RULES.md) MD-25–28, exact rollout R2 binary evidence UNAVAILABLE and held fresh CPU scope only. Read latest CURRENT_STATE/ACTIVE_EXPERIMENT/TASK_LEDGER. No native or PPO authority.


## v2.4.9 — Owner-directed direct scratch execution
On research/iarl-foundation-first, apply CORE_RULES.md v2.4.9 MD-34–36 and latest CURRENT_STATE/ACTIVE_EXPERIMENT. Repair existing functions, no serial full CPU or retained/point-only qualification before the next bounded actual fresh scratch invocation; integrate required acceptance in that invocation and use the same accepted rollout for PPO. Preserve physical/learning integrity, one-use source/resource scope and historical evidence. All run outputs and archives under /data/nguyenbui/iarl; Downloads only .sh. No claim of actual training readiness from source-only edits.


**Latest foundation-first directive v2.5.1 (2026-12-16 ICT).** Apply [CORE_RULES](CORE_RULES.md) MD-46–47 for scale-aware PPO ratio acceptance and training-first recovery continuation. See the latest CURRENT_STATE and ACTIVE_EXPERIMENT for the exact evidence and execution scope.
