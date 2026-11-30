# H4-M38-R5B — IARL-V2 bounded PPO authorization provenance
Governance v2.1.0 | Owner GO | single CAND | A ACTIVE/B HOLD | no promotion
Owner accepts R5A FOCUSED_BINDING_PASS at 996fec756aec67450c3499cfb09572fca2474d57, with previously disclosed limitations.
R4 accepted at b4713d6b06da83f8e2c39862049eab8908876f13; immutable R4 pins in M38_IARL_V2_R5A.md and acceptance.py. No R4/R5A replay.
R5A evidence (actual uploaded bytes independently rehashed):
- m470_h4_m38_iarl_v2_binding_v1.json (6576 bytes): d3dfaf582998f129e4de12da8bcaa43955b7fbbe2ef6cfc84517efc335339df9
- m470_h4_m38_iarl_v2_binding_v1_outer.log (944 bytes): 2b76ea814b8e6cfabdb2818e53c220ada803449c726417cb37aedb735255e077
- m470_h4_m38_iarl_v2_binding_v1_outer.receipt.json (383 bytes): 7dcc16c52c0e100f1e4ad0aa00729f0b126ca3f1103be7ad20784ddbce503594
Receipt 0/0 CAPTURE_COMPLETE. 43/43 provenance (12 independently hashed source +31 R4 SHA/blob), source aggregate 8ea3fc6845151d1c1ea6359a1b3079fde77bde9bc3c72dc8c43bca070296641a; adapter aggregate 16f125cff2ab51581ef864a4fe97f54d35e1298a03e3c0d23cbb3f2704323f8a; guarded generated SHA256 3e7a61d6b6207babb733b3d3f431710e151821efb52f109eabcbe0c8405b9155. Constructor 1 positive/6 negative, 3 HOLD checks, 8 callback chunks/2 epoch closures, 411 metrics, 78 checks (35 legacy unchanged), 4 mutations rejected. Synthetic zero-credit decision EXPOSURE_INCONCLUSIVE, not actual exposure. No native execution or SGD in R5A.
Acceptance source change ONLY BINDING_ACCEPTANCE=None replaced with exact Python repr pin dictionary; reverse byte projection to R5A verified. 42 other source entries immutable. New acceptance SHA256 3e6cc19cfd453eb242342d709db06f2044371bc4075922d4ae957488ecd4e685, Git blob 2b3ac3dc9aa4a12ea35d56a3c678329330395903. Runtime source map (canonical sorted JSON) aggregate 944fc631dc8ad333844f64ed96c4e8a6a8b1f7d9456d8e94782b183e374364d3. Launcher SHA256 70d8f744bcc7ba5ee80bd5901d85165c13e97788913569ee0affd7bc3eaddd25. No reward, geometry, carry, reducer, worker, launcher, physics, PD, termination, network, PPO, RED/DCR/PTR-CLEAR or science change.
## Frozen runtime
M30 typed fullstate only SHA256 1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a. One independent CAND; 9961472 training transitions, 1520 optimizer updates, 38 rollouts (8192x32), 8 chunks (5,5,5,4)x2, two epochs, 4000 diagnostic eval transitions. Final counters 35651584 steps, Adam5440, norm436731904. Exact typed actor/critic/optimizer/normalizer/RNG restore only; no generic resume or warmstart. Native runtime verification, CUDA compile, actual peak VRAM, actual independent reader remain unverified until execution; 128MiB raw extras excludes legacy/XLA overhead. GPU-only pinned JAX, 12288MiB total and peak <95%, unchanged storage/watchdog, exclusive output m463_runs/m470_h4_m38_iarl_v2, full tee outer log/receipt. No occupancy gate, no confirmation prompt. Distinct one-use H4IARL_V2_GO to be appended in separate root-only child of this source commit; this source commit itself has no marker. No historical tests, native diagnostic, smoke PPO, CTRL, retry, holdout, promotion or DEV authorization. Stop on mismatch; submit all artifacts incl partial evidence without rerun. Exposure 78 checks, actual exposure must be assessed; 14 science gates reserved for separately approved DEV. No guarantee of training success or scientific gain.
## Runtime source map
- m462_ppo_warmstart_run.py: 2b8846723287b6999db3cc27fbf50e556ce6b6bfd19822ff2bfd7a84a53d5328
- m462_typed_orbax_stage.py: 2dc81e3c3f515745954d189eeaec53bc014fe0e399b98dbe9a3219586dfb85cc
- m463_coverage_env.py: 6cd9de4629df48a575fd7f1ab47e2cf077d6571eed7794304c69f58994c55cbd
- m463_gate3_cp_eval.py: 144447297c89f881f0d0c7944c36ba0529e1a835411db565b1ff250008228add
- m463_iarl_v2_binding_host_launcher.sh: 44169e0d141aa03a69ff07ceda4802c40eaae73cca3bd7f79f4cf22a836a4abd
- m463_iarl_v2_host_launcher.sh: 26e0a82be45b599df64b7ce96b7cf8eb9866116594eba412a0e3a18a1c66c343
- m463_iarl_v2_runtime_launcher.sh: 70d8f744bcc7ba5ee80bd5901d85165c13e97788913569ee0affd7bc3eaddd25
- m463_instrument_brax.py: 89e5c5f62805eac830f4fce846fbd77bb4533e637dae08cefeefc9adde4dabe6
- m463_ptr_clear_launcher.sh: 5519be47680f5893cb05055e2981bdb2eb5a3c7777932b56bec54c0df2abf420
- m463_push_ppo_train.py: 659564173135d35f4e2f11f7dfab4170cdb1bfb1e65db3a6bf74e27fb2769398
- paper_config.py: db3a6c7189bbd6d952d06e9b13a46929be8a79203510b18e12d8ddd53065c887
- paper_config_preflight.json: 36ab984a162e053a58d6f4313369a95dde77fd84a4db61b54d42ab856fadd19b
- research/active_recovery/__init__.py: a069e1a7fa10586206edcac51c5197d3dae688ca340a32409786f941d9c1790b
- research/active_recovery/acceptance.py: 1ef44574149bc389a64d42d0debb95e6f4b75b1a1f165a91f7e631296fa7731d
- research/active_recovery/binding.py: a3f0286b5d5ef71fb86e941840fa409abac4cb21c8156aa1d8a5c9a6ef34d7b5
- research/active_recovery/config.py: 5eedc145e7853d9ca252cde0c512984fe026257e4df123e72803060bbe605ae5
- research/active_recovery/env.py: 4893eef7b3188a56d6ee377facaf4917ec3bce28491aea08d23e25bb9967b624
- research/active_recovery/evaluate.py: fbc0943755edfdac56c4d6524c15763e363b07548ee478d46cbdd956665d96f9
- research/active_recovery/host.py: 29e246a8ec1482c0830e361e1d47e3a0dda873635bf59b9e3f57cd565a2d3689
- research/active_recovery/instrumentation.py: c6630209c805eeae8ee2f9330fc1107c9597d0b97418fef6fc3b1c3e940c47f2
- research/active_recovery/ledger.py: 759a25b15c9fd5cfd6edd9054a443b5fbe64a2a8f352b3baa318058d484955a4
- research/active_recovery/qualify.py: b5cc5ab3c388cab8b50e4b26ce41771519f30a85c74d380620fc60279c96f8d5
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
- research/active_recovery/v2/env.py: d03b61d79908c9a098f1acd6d55d5453be5168353f61c62e1153e03732addbc2
- research/active_recovery/v2/host.py: 932a1e9614d655ad6d118d79edf52d8f8adedcc34973b7ddf12697aca6d4be61
- research/active_recovery/v2/instrumentation.py: bc4481ce33d7c003e11a36e7d30a00e49f4e6085da225827479590dc079a7c75
- research/active_recovery/v2/ledger.py: 9158f45ef3833d9fecf49d8e46d04a3c5d92ce9e8b75c283497c349dbc68e286
- research/active_recovery/v2/qualify.py: 698957d870bab36bb91dba37993794c1cb595ddbe42f21d1d84da087e9c68e1f
- research/active_recovery/v2/reserve.py: e4d3ebed3ef09c750f37cef4daa427c8b8d64310610f16ce78bc5c63f24c7598
- research/active_recovery/v2/reward.py: 46f196316b501ffdb81c5c224a82138f2dd227f17b6e3926de7144dc80f20f5a
- research/active_recovery/v2/runtime.py: 4bc6eef88a8fcb1944fd38f717d9aedc31e8b7dc056832a96b0722da4a0a8bf8
- research/active_recovery/v2/state.py: a3fc95b10fbdd8b68bf83f92dcbe524ba6caf2d5bd82513b455ce77418c93244
- train.py: 83e4371a29d96998461b7f5791e08b37bf3647e29c0212d873c6496ce07ed771
