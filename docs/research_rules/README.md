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


**Active M38 (v2.1.0):** [R1 evidence](M38_IARL_V2_R1.md) and [R2 mathematical contract](M38_IARL_V2_CONTRACT.md). Read latest CURRENT_STATE/ACTIVE_EXPERIMENT. No runtime authority.


**M38-R3:** [held implementation and source manifest](M38_IARL_V2_R3.md). Focused host pending; runtime held.


**M38-R5A:** [R4 acceptance and held production binding](M38_IARL_V2_R5A.md). Focused binding pending; no runtime authority.


**M38-R5B:** [R5A acceptance and one-use PPO provenance](M38_IARL_V2_R5B.md). Runtime authorization requires separate root-only child.


**M38-R6:** [training acceptance and DEV provenance](M38_IARL_V2_R6.md). DEV requires distinct root-only marker.


**Active M39-R2 (v2.1.0):** M38 DEV closed/consumed; [R1 evidence/design](M39_IARL_V3_R1.md), [R2 numerical contract](M39_IARL_V3_CONTRACT.md). Numerical design proposed, source and runtime HOLD. Read latest CURRENT_STATE/ACTIVE_EXPERIMENT.


**M39-R3 (v2.1.0):** [partial held implementation](M39_IARL_V3_R3.md) and [source manifest](M39_IARL_V3_R3_SOURCE_MANIFEST.json). R4 and runtime HOLD; read latest CURRENT_STATE/ACTIVE_EXPERIMENT.


**M39-R3 completion (v2.1.0):** [held completion](M39_IARL_V3_R3_COMPLETION.md) and [completion manifest](M39_IARL_V3_R3_COMPLETION_MANIFEST.json). Focused host pending Owner GO; runtime HOLD.


**M39-R4 (v2.1.0):** [focused host authorization](M39_IARL_V3_R4.md) and [R4 source manifest](M39_IARL_V3_R4_SOURCE_MANIFEST.json). Host only, not executed; runtime HOLD.


**M39-R4A (v2.1.0):** [offline re-admission and original evidence pins](M39_IARL_V3_R4A.md). Producer schema explained, original STOP preserved, local upstream provenance incomplete; R5A HOLD.


**M39-R4B (v2.1.0):** [supplemental read-only upstream authorization](M39_IARL_V3_R4B.md). Original STOP preserved; local provenance pending, runtime HOLD.


**M39-R5A (v2.1.0):** [held production binding](M39_IARL_V3_R5A.md), [source manifest](M39_IARL_V3_R5A_SOURCE_MANIFEST.json). Focused binding pending; runtime HOLD.


## H4-M39-R5A-R1 — Owner GO / focused fixture correction (2026-11-30 ICT)
Governance v2.1.0; A ACTIVE/B HOLD. Owner directs repair after R5A STOP at 16409f8801be89f04a27f53a7f446af0966e6b05. Original log/receipt archived byte-identically in evidence/M39_R5A; integrity PASS (2482 bytes, outer1/tee0), constructor1/6 observed, callback8/2 and first five mutations inferred from source ordering, host report absent; zero native execution not certified by receipt. Scalar-collapse fixture used final-chunk legacy metrics and carry at first-chunk schedule, triggering M470_H4_NONINTEGER_COUNT before target IARL3_ROLLOUT_METRIC guard. EDIT-FIRST: qualify.py snapshots first valid metrics and carry, changes only iarl3_committed to scalar, requires named target rejection and no appended chunk/persist. Production binding.py/runtime.py/admission.py, nine V3 scientific modules and legacy sources unchanged. acceptance.py selects fresh R1 report/launcher and includes pinned STOP artifacts/original launcher in source identity. New exclusive R1 host-only launcher derived from original, consumed launcher unchanged. [R1 repair and exact pins](M39_IARL_V3_R5A_R1.md). Source commit 582239e2f067644abd4943ece17804f27a7cfd4c; exact diff five paths. No native/PPO/CTRL/eval/retry of consumed namespace/holdout/promotion; BINDING_ACCEPTANCE=None, root unchanged; same M30 typed,124MiB/86/14/9961472/1520/60 DEV. Focused host pending; no PASS claimed. Exposure/science NOT EVALUATED. NEXT R1 focused host, SA review, separate Owner R5B GO. Rollback reviewed revert only.


## H4-M39-R5B — Owner GO / bounded PPO provenance (2026-11-30 ICT)
Governance v2.1.0; A ACTIVE/B HOLD. Owner accepts R5A-R1 FOCUSED_BINDING_PASS at bb8c5d8d9ea5c8d43142cc82956e47e6c91afdd9, three artifacts rehashed, source inventory58 and aggregate PASS, adapter6 aggregate PASS, R1 pins5/5, V3 pins9/9, constructor1/6, callback8/2,1254 metrics,86 inventory checks,6 mutations,3 HOLD cases. All original R5A STOP and R5A-R1 PASS evidence retained. [R5B provenance](M39_IARL_V3_R5B.md). Only BINDING_ACCEPTANCE line changed; byte reverse to qualified source exact. Normalized source aggregate ec5632a6b012afdfa0fe27eaafe90f6005dc7201f7926fed11a7e03c731a0001; guarded generated 1843207896823c1e82fae41b73b31c3096f80616a3e2a6973055a141f23e8e13; adapter 8359d465c96c9c3d3cb8e739a481047207412a387f7dc89a4db48aee37ee1435. One CAND M30 typed fullstate only,9961472 transitions/1520 updates/38 rollouts/2 epochs/8 chunks,124MiB raw extras,86 exposure and14 scientific gates unchanged. Owner authorizes distinct H4IARL_V3_GO separate root-only child; this source commit has no marker. Native compiled model, typed restore against real tree, endpoint semantics, CUDA/VRAM/actual reader not verified until runtime; exposure/science NOT EVALUATED. No CTRL/smoke/native diagnostic/historical suite/retry/DEV/holdout/promotion. Exclusive full tee and receipt. NEXT exact root-only authorized child, Owner one-use local execution, upload full artifacts for SA review. Rollback reviewed revert only before consumption; no retry.


## H4-M39-R5B-R1 — technical STOP / held generated scope correction (2026-11-30 ICT)
Governance v2.1.0; A ACTIVE/B HOLD. Owner directs source repair. Consumed authorization c2430c3dd50966e50c22a27f91f063a9932abab7 outer rc1/tee0, 5372-byte log rehashed. First failure UnboundLocalError root_endpoint in training_step while tracing jax.eval_shape; downstream producer rc1, reader not executed. Eight internal artifacts listed but not supplied, no counters independently certified. JAX cast warning remains unclassified. [STOP review and correction](M39_IARL_V3_R5B_R1.md). EDIT-FIRST production generator moves exact existing import above first endpoint capture, verifies previous guarded bytes, exact reversible move and rejects original lexical ordering, AST scope and two mutation checks. Frozen R4 nine modules and legacy source unchanged. Reuse archived R5A-R1 constructor/callback evidence and exact six adapters; no historical suites. Distinct held output/launcher/role/boot/marker namespace; BINDING_ACCEPTANCE=None, new marker NOT issued. Old consumed root marker intentionally preserved pending separately explicit Owner closure; source commit invalidates old runtime and original output remains immutable. Fresh scope host requires exact pre-marker root blob e09c35a82f06a97fe5406ba36bb3fd9664913583 after closure. Same M30 typed/124MiB/86/14/9961472/1520/60 DEV. No native/PPO/CTRL/eval/retry/holdout/promotion. SA miniature Python scope model positive1 negative3, not full generated source or host qualification. Exposure/science NOT EVALUATED. NEXT consumed marker closure, one focused generated scope host run, SA review, distinct Owner training GO after new report pins. Rollback reviewed revert only.


## H4-M39-R5B-R2 — Owner GO / corrected bounded PPO provenance (2026-11-30 ICT)
Governance v2.1.0; A ACTIVE/B HOLD. Owner accepts R5B-R1 FOCUSED_BINDING_PASS at 89919b07bb5f4843b70f13222c81601d50dd319a: artifacts3/3, independent SHA256 10/10, unchanged prior blobs55/55, reconstructed normalized source inventory65/65 and aggregate PASS, adapter6/6, original late import rejected, corrected root_endpoint2/replay1/reduce_replay1, scope mutations2/2, reversible projection reported. Constructor1/6 and callback8/2 with1254 metric keys and86 exposure checks are reused R5A-R1 evidence, not rerun. Old H4IARL_V3_GO consumed and closed by root-only 89919b07bb5f4843b70f13222c81601d50dd319a; STOP and PASS evidence preserved. [R5B-R2 provenance](M39_IARL_V3_R5B_R2.md). Only BINDING_ACCEPTANCE line changed; byte reverse to qualified acceptance source exact. Normalized source aggregate ecb6323d94aa43571dfaaef3bc0f0bbf350728c20f4c112df37552998a010b19; guarded generated ee18db4c1059b9b87ddc8e40c4d9ffca9c49aace5ac684d4546d871cdcfa8753; adapter 8359d465c96c9c3d3cb8e739a481047207412a387f7dc89a4db48aee37ee1435. Owner authorizes distinct H4IARL_V3_R1_GO in separate root-only child of this acceptance commit. One CAND M30 typed fullstate only,9961472 transitions/1520 updates/38 rollouts/2 epochs/8 chunks,124MiB raw extras,86 exposure/14 scientific unchanged,60 DEV planned but not authorized here. Independent generated regeneration/native endpoint/real typed restore/CUDA compilation/peak VRAM/actual exposure and reader not verified by SA; old JAX overflow cast warning remains unclassified. No historical suites/native diagnostic/smoke/CTRL/retry/DEV/holdout/promotion. Fresh exclusive output m463_runs/m470_h4_m39_iarl_v3_r1; no old output mutation. NEXT separate exact root-only authorization, Owner one-use execution with tee/receipt, upload all evidence for SA review. Exposure/science NOT EVALUATED. Rollback reviewed revert only before consumption.


## H4-M39-R6 — Owner GO / exploratory DEV provenance (2026-11-30 ICT)
Governance v2.1.0; A ACTIVE/B HOLD. Owner accepts R5B-R2 TECHNICAL_PASS / EXPOSURE_INCONCLUSIVE83/86 and independent artifact11/11, aggregate360/360, V3 1254/1254, halves2508/2508, exposure51/51, carry8/8, epoch2/2, censor168/168, final tails84/84. Consumed H4IARL_V3_R1_GO closed 290d89256248c52b3261b83483e2633d480632c3, root-only exact pre-marker tree. Owner accepts six unresolved JAX cast warnings, diagnostic decline, strict final credit3/7 and safe cycle1/0, exception exploratory DEV only. Exact three failed gates preserved; no threshold relaxation. [R6 provenance](M39_IARL_V3_R6.md). V3 isolated evaluator adapter and launcher reuse M38/M37/M36/M31; report cap983476, normalized source and exact training source identity, frozen reader and all14 gates, historical CLEAR/R12/Official CTRL/M12; M31–M38 descriptive. One final CAND,60 logical/12 groups/max44808 physical/12 resets/0 SGD; fixed seeds/profiles/pushes/DR OFF, CUDA12GiB, tee/receipt, no occupancy/prompt. Source d949ed68c790415417995c57f76f37d7a01a8416ff064b7541ba864cde9b1c2f; provenance aedd50252b21cc622780562e6217678b67ee6a75e763aa6478d824889540ed6f. No native execution by SA, no additional train/CTRL/smoke/native diagnostic/historical suite/comparator rerun/retry/holdout/promotion. Separate root-only H4IARL_V3_DEV_GO after provenance. NEXT one-use Owner DEV and full artifact upload, preserve even STOP. Science NOT EVALUATED.

**Latest governance revision v2.1.1 (2026-11-30):** Owner-approved learning-to-recover North Star extension and [M40 IARL-LC](M40_IARL_LC.md). Consolidated R1–R3 offline review and R4 held direction, material qualification and distinct runtime GO remain. M39 closed; A ACTIVE/B HOLD.

**Latest governance v2.1.2:** Owner approved supplemental M40 recoverability/credit objectives; see North Star and M40 IARL-LC. Held integration, no runtime authority.


**Latest governance v2.1.3 (2026-12-03):** Owner-approved [M41 IARL-RAC Master Research Plan](M41_IARL_RAC.md), persistent C01–C12 ledger; R1 partial source audit, offline work only. Read latest CURRENT_STATE/ACTIVE_EXPERIMENT. Consumed LC1 marker not executable; separate closure pending. No new runtime authority.


**Latest governance v2.1.4:** Owner-specific M41-R6-C3 technical recovery exception, one corrected bounded candidate only; all other rules unchanged. Read CORE_RULES and latest CURRENT_STATE/ACTIVE_EXPERIMENT; no general retry permission.

**Latest revision v2.1.6 (2026-12-03 ICT):** mandatory capability-first Objective–Implementation–Learning Alignment A01–A07 in CORE_RULES and North Star. [M41 R8B/C/D/E](M41_IARL_RAC.md): source audit and held functional design; numerical alignment and executable M42 HOLD. No runtime authority or changes to frozen gates.


**Latest governance v2.1.8 (2026-12-05 ICT):** [IARL MASTER DIRECTIVE](CORE_RULES.md#v218--iarl-master-directive-owner-approved-2026-12-05-ict), mandatory capability/issue closure and binding A01–A07 before production. Read latest M41 master, CURRENT/ACTIVE. No root/runtime authority.
