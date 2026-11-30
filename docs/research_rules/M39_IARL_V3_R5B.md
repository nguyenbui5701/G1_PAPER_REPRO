# H4-M39-R5B — IARL-V3 bounded PPO authorization provenance


## H4-M39-R5B — Owner GO / bounded PPO provenance (2026-11-30 ICT)
Governance v2.1.0; A ACTIVE/B HOLD. Owner accepts R5A-R1 FOCUSED_BINDING_PASS at bb8c5d8d9ea5c8d43142cc82956e47e6c91afdd9, three artifacts rehashed, source inventory58 and aggregate PASS, adapter6 aggregate PASS, R1 pins5/5, V3 pins9/9, constructor1/6, callback8/2,1254 metrics,86 inventory checks,6 mutations,3 HOLD cases. All original R5A STOP and R5A-R1 PASS evidence retained. [R5B provenance](M39_IARL_V3_R5B.md). Only BINDING_ACCEPTANCE line changed; byte reverse to qualified source exact. Normalized source aggregate ec5632a6b012afdfa0fe27eaafe90f6005dc7201f7926fed11a7e03c731a0001; guarded generated 1843207896823c1e82fae41b73b31c3096f80616a3e2a6973055a141f23e8e13; adapter 8359d465c96c9c3d3cb8e739a481047207412a387f7dc89a4db48aee37ee1435. One CAND M30 typed fullstate only,9961472 transitions/1520 updates/38 rollouts/2 epochs/8 chunks,124MiB raw extras,86 exposure and14 scientific gates unchanged. Owner authorizes distinct H4IARL_V3_GO separate root-only child; this source commit has no marker. Native compiled model, typed restore against real tree, endpoint semantics, CUDA/VRAM/actual reader not verified until runtime; exposure/science NOT EVALUATED. No CTRL/smoke/native diagnostic/historical suite/retry/DEV/holdout/promotion. Exclusive full tee and receipt. NEXT exact root-only authorized child, Owner one-use local execution, upload full artifacts for SA review. Rollback reviewed revert only before consumption; no retry.

## Evidence pins
- m470_h4_m39_iarl_v3_binding_r1.json (9255 bytes): 2879c1fdf3dbd4bb297d1b8dbb61ad3c6cee760fbcc6cf1c9ef345865007533b
- m470_h4_m39_iarl_v3_binding_r1_outer.receipt.json (384 bytes): 75998e8e1814ff9743430517858908a3cdce221361bd684487eec56f6814ced0
- m470_h4_m39_iarl_v3_binding_r1_outer.log (1042 bytes): edb358984dd23c97afe50ee85706300e21fe6e5b1980f4f351018671f34e481b

Runtime admission reads the original local R1 report/log/receipt at m463_runs/; byte-identical tracked archive is under evidence/M39_R5A_R1. Both STOP and PASS evidence preserved; no report regeneration. Source normalization in source_identity reverses the single BINDING_ACCEPTANCE line, so marker source_sha256 remains the qualified aggregate (not the unnormalized modified acceptance file). New acceptance SHA256 ae4d34cab058759fff9d2bed2db3d9d0930e163b274a0e883b5da2cd6d91f1af.

## Frozen budget and input
M30 typed parent 1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a; exact original typed actor/critic/Adam/normalizer/RNG. 8192 envs x 32 steps, 38 rollouts, 1520 updates, 8 chunks (5,5,5,4)x2; 4000 diagnostic eval transitions; final counters 35651584 steps, Adam5440, norm436731904. No generic resume/weight-only warmstart. Output m463_runs/m470_h4_m39_iarl_v3; launcher SHA256 72913245cbf1e87b339b2a44491d203e3b8bab23552447ad1da55b81ee7dbee6. GPU-only CUDA, resource safeguards inherited, 124MiB raw extras exclude XLA overhead. No occupancy gate or prompt. Qualification synthetic exposure inconclusive is not training exposure. No actual native/SGD by SA. Independent source rehash was limited; full tracked-source SHA and runtime input checks fail closed at admission. Owner accepts disclosed limits.

## Qualified normalized source map
- docs/research_rules/M39_IARL_V3_CONTRACT.md: 55d13a2af4a8847fd59797a7004af02bb046bc8285dc1648b28d8587f9c2c6f2
- docs/research_rules/M39_IARL_V3_R4_SOURCE_MANIFEST.json: b221edd34f8d61da353cf237c66fe387b98a3bee83da90d9fa71ab981981de32
- docs/research_rules/evidence/M39_R4/m470_h4_m39_iarl_v3_host_v1.json: 5f07189c9b970952049e153e529e8ba3b5d62a8ddbc0cfa6846beb005ea5e6a4
- docs/research_rules/evidence/M39_R4/m470_h4_m39_iarl_v3_host_v1_outer.log: 2d265cb4c0c8dfffef9b282199dc68f0ef0f3762a6c1ba1991c9524924f68985
- docs/research_rules/evidence/M39_R4/m470_h4_m39_iarl_v3_host_v1_outer.receipt.json: 34bed5309677f6ef41c69d86c1a6ad10202a73ba7e8ec266cf5681786c8ffa00
- docs/research_rules/evidence/M39_R4B/m470_h4_m39_iarl_v3_r4b_upstream_outer.log: 50bb0fc20f4e3c37b7db2bff9afad431a9c9e7a6d9899c824883823736bbdf8a
- docs/research_rules/evidence/M39_R4B/m470_h4_m39_iarl_v3_r4b_upstream_outer.receipt.json: 35875dc0e12a56b2c1f4037df4c281d343a149eee45a0d1569124ed5c29aa055
- docs/research_rules/evidence/M39_R5A/m470_h4_m39_iarl_v3_binding_v1_outer.log: b3303c5f1a38fc4cd987c145c0fcd3318b88bae541f8322abee9c5acad9fbc68
- docs/research_rules/evidence/M39_R5A/m470_h4_m39_iarl_v3_binding_v1_outer.receipt.json: dc862e3c3539a1c0d5a36fc8155511c59cd275adaf80e2cb958c359c420064db
- m462_ppo_warmstart_run.py: 2b8846723287b6999db3cc27fbf50e556ce6b6bfd19822ff2bfd7a84a53d5328
- m462_typed_orbax_stage.py: 2dc81e3c3f515745954d189eeaec53bc014fe0e399b98dbe9a3219586dfb85cc
- m463_coverage_env.py: 6cd9de4629df48a575fd7f1ab47e2cf077d6571eed7794304c69f58994c55cbd
- m463_gate3_cp_eval.py: 144447297c89f881f0d0c7944c36ba0529e1a835411db565b1ff250008228add
- m463_iarl_v3_binding_host_launcher.sh: f5a19ef4f54fd0bbd3b06723ddc4f068a06d67347afff15bc168671cdd560bcb
- m463_iarl_v3_binding_host_r1_launcher.sh: 524cf048965bd81797f493de308312897d577fcbcca7c748bec2737944fea7af
- m463_iarl_v3_runtime_launcher.sh: 72913245cbf1e87b339b2a44491d203e3b8bab23552447ad1da55b81ee7dbee6
- m463_instrument_brax.py: 89e5c5f62805eac830f4fce846fbd77bb4533e637dae08cefeefc9adde4dabe6
- m463_ptr_clear_launcher.sh: 5519be47680f5893cb05055e2981bdb2eb5a3c7777932b56bec54c0df2abf420
- m463_push_ppo_train.py: 659564173135d35f4e2f11f7dfab4170cdb1bfb1e65db3a6bf74e27fb2769398
- paper_config.py: db3a6c7189bbd6d952d06e9b13a46929be8a79203510b18e12d8ddd53065c887
- paper_config_preflight.json: 36ab984a162e053a58d6f4313369a95dde77fd84a4db61b54d42ab856fadd19b
- research/active_recovery/__init__.py: a069e1a7fa10586206edcac51c5197d3dae688ca340a32409786f941d9c1790b
- research/active_recovery/acceptance.py: 1ef44574149bc389a64d42d0debb95e6f4b75b1a1f165a91f7e631296fa7731d
- research/active_recovery/binding.py: a3f0286b5d5ef71fb86e941840fa409abac4cb21c8156aa1d8a5c9a6ef34d7b5
- research/active_recovery/config.py: 5eedc145e7853d9ca252cde0c512984fe026257e4df123e72803060bbe605ae5
- research/active_recovery/host.py: 29e246a8ec1482c0830e361e1d47e3a0dda873635bf59b9e3f57cd565a2d3689
- research/active_recovery/instrumentation.py: c6630209c805eeae8ee2f9330fc1107c9597d0b97418fef6fc3b1c3e940c47f2
- research/active_recovery/ledger.py: 759a25b15c9fd5cfd6edd9054a443b5fbe64a2a8f352b3baa318058d484955a4
- research/active_recovery/reward.py: fe7a9e6e808591c93b4b3b6a48dcf4279e8e376fbb9e2dba3867a4c72a5bddd4
- research/active_recovery/runtime.py: e226d1bdabe06e863df844d2041f37fcf6fbf91e32e95efaa07fb1b4c1b6819b
- research/active_recovery/stability.py: 15396dc4fc34eb3acba9ca981fa7a4d2dc0d00e91223815d379ce9614f425619
- research/active_recovery/state.py: 5530881968150d1b75e1def549f9c44a1da959ea9b02dff02c39d9ecceabd90a
- research/active_recovery/stepping.py: a1151f6224b2b43e5370f8ba8eaec14775fddbfb8354eea47e431df8a6874f9c
- research/active_recovery/train.py: 85c22ed157c7d233fee58571b93ad7897772ea00c83816f32bfcbdaa3e075a44
- research/active_recovery/v2/__init__.py: 5d10345e2c5b593862a040fca052ac9d780c9109b2a90c8b290cec17791076be
- research/active_recovery/v2/acceptance.py: 3e6cc19cfd453eb242342d709db06f2044371bc4075922d4ae957488ecd4e685
- research/active_recovery/v2/admission.py: 2168d09e7500ddab519917f3f169dcf3fc7280449ff2260bfb75ab69c7eb2aeb
- research/active_recovery/v2/binding.py: 8717dc39b2b70475160bbb305d802914d516fd960e3af95be1b1fd8172c37aff
- research/active_recovery/v2/config.py: 319f970a88aa8fd457de5291358246a8840ddd21eaf23e0d12ce8b23402fb255
- research/active_recovery/v2/instrumentation.py: bc4481ce33d7c003e11a36e7d30a00e49f4e6085da225827479590dc079a7c75
- research/active_recovery/v2/reserve.py: e4d3ebed3ef09c750f37cef4daa427c8b8d64310610f16ce78bc5c63f24c7598
- research/active_recovery/v2/runtime.py: 4bc6eef88a8fcb1944fd38f717d9aedc31e8b7dc056832a96b0722da4a0a8bf8
- research/active_recovery/v2/state.py: a3fc95b10fbdd8b68bf83f92dcbe524ba6caf2d5bd82513b455ce77418c93244
- research/active_recovery/v3/__init__.py: 474b05b747ca0437d8c5de6c0ba457a7badb20e608dc5e418ca16606cb9bea92
- research/active_recovery/v3/acceptance.py: 904a09eeec1f7a30c5a6c80518f13f758397d81b65c036ef292cef500f54ccc2
- research/active_recovery/v3/admission.py: cc81051f0c6eae32c003ce1145096dc9d3e96a4fee1c5abe8541e388cc0ddc57
- research/active_recovery/v3/binding.py: 8a3ad809fcb601a572be777c5943a4bba20312e54db9f520b7336f32a6e0525a
- research/active_recovery/v3/config.py: f7979c8c6e16e481f3359ddd165825dcc45ca89e79a9acb6a6069bfa691d89f7
- research/active_recovery/v3/env.py: 056d5756bb3c13f8f8151e2f91f1413eeb00885aac5a4c930b353c7d5c644717
- research/active_recovery/v3/fixtures.py: 23b18fa17c3e9849dff6f4be0e4b22de251ae1445695f398cc19fc763278c88e
- research/active_recovery/v3/instrumentation.py: 3f1132a3a2947e4542e141121fec95de2baa96b3b626a8b6115fc500fa6b3f18
- research/active_recovery/v3/ledger.py: d7fe3b103bdf44899f59ff2c352ab55352c7503d188b738a392af0665c40d9d3
- research/active_recovery/v3/predict.py: 68262b0fcfb7bfef5a8c930711fe2974e8d2de7ea8bd54031ddbe68d9e137b1c
- research/active_recovery/v3/qualify.py: daa752542ac8ebceeeb424e2857c4256fd474ad141b04466b1609cdb6eb1e985
- research/active_recovery/v3/reward.py: c78c057f6ebdcc6e4e31e28c05d712befd8d8ae84ead11e1ac7838f0971a2f82
- research/active_recovery/v3/runtime.py: cc9485e23e23fbd36628eab4951397da92d6fac534890560f048032344f8f5a4
- research/active_recovery/v3/state.py: 581b39fe59f33c14ff9525de5af28c9087e18c2a20ea3cca8c58592c5f9ce72f
- train.py: 83e4371a29d96998461b7f5791e08b37bf3647e29c0212d873c6496ce07ed771
