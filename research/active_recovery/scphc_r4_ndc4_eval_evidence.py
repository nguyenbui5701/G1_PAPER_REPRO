"""NDC4 evidence admission for a future held evaluator; no runtime authority.

Pure standard-library verification of the accepted training output. This is
not a replacement for the native training reader or scientific evaluator.
No CLI, checkpoint deserialization, simulator import, marker or dispatch.
"""
import hashlib
import json
from pathlib import Path

TRAIN = Path("m463_runs/m470_h4_iarl_v1_scphc_r4_ndc4")
HEAD = "776e7995ede7df6b6f12cd63251bc89b09c2fbf7"
POLICY = "m463_easy_repeat_support_longtrain_step_065536000.msgpack"
SNAPSHOT = "m463_easy_repeat_support_longtrain_step_050593792.msgpack"
PINS = {
    "attempt.json": "2b09f4d8fb25070b02e1c565176df965aa94c9e1c30e20168b3f967eaaf7c06e",
    "focused.log": "6008550c1f4145302a839b749a983cbf6e23549ce7cb6c83ac9adf75c0cd59cb",
    "admission.json": "97b6e55813609d32163bb689bcbbce70865d7b9e83759da090b94b474236758d",
    "producer.log": "536041a10471f8219c662b71b3c2e05a771536a31e92423e61f3d26a9560a3a5",
    "dispatch.sources.json": "97b6e55813609d32163bb689bcbbce70865d7b9e83759da090b94b474236758d",
    "worker.started.json": "7f12636586691830c3493719f554f566249b27a716a5598a785a17b6281c121b",
    "m463_brax_ppo_instrumented.py": "1c310a80b0fbf4ff16d1499a209473f072d6e190584836c0521be7a7eaac24c1",
    POLICY: "85e54a021a39782f1858e7a33e8e5d13c3525eab66388def94df9d3582ba299d",
    "dispatch.started.json": "192023183972b23512098da743195c0d719564a8f06eb26b8557539843ae4385",
    SNAPSHOT: "200610eccd1524f8a7d0b3d29ae3ff1e78a7f0ab3a8a1b500e182fdf44afca42",
    "r4_epoch3_research_snapshot.json": "23801452a88c570f7c425de3e368cc160ebf09f42f79fc3980ed184da9eea232",
    "m470_fullstate_step_065536000.msgpack": "b4333ba68b34620bad3feaa086b8f49f3aaf582b969d3a5833f17a9fa37b5318",
    "m470_fullstate_step_065536000.json": "b455047a32490258ec0578b2c367a02ea6f8b6c3a90370e997f8295006b93364",
    "attempt_result.json": "fd40594b0490b9a66921d41153144498f620ab8c3167129e1c54c15d0e22f8f1",
    "report.json": "0c771e75d1ec82bca952d84a8f6434e4067dce510c9533239e6710c13d7b2616",
    "reader.log": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "reader.decision.json": "c156c3710fa4743494fa6316d4c08b66c52373685e8f1aac027dfe4ac7709974",
    "supervisor.terminal.json": "11e0b502ec727bed85f84a5fc704b01106e1cdb9fe1b14146de8c943cf6072b8",
}
OUTER = "4318e9db83e2504b1686901b6e56dd0305a8f3dd8cfc3b2fcbcbac376ed66d0a"
RECEIPT = "ea57529fdcc02be0e2b2f69dfc2babab2fc01715683661c9b9c8c93838107484"
BUDGET = dict(training=29884416, optimizer=4560, evaluation=12000,
              train_reset_lanes=65536, eval_reset_lanes=12)
EXPOSURE = dict(status="EXPOSURE_PASS", frozen_v1=64, legacy_hard=56,
                extended=108, actual_dose=164, promotion_authorized=False)

def require(ok, reason):
    if not ok:
        raise RuntimeError("NDC4_EVAL_EVIDENCE_" + reason)

def verify_training_evidence(root):
    """Read-only exact artifact verification; returned receipt is not GO."""
    root = Path(root).resolve()
    out = root / TRAIN
    require(out.parent.is_dir() and not out.parent.is_symlink()
            and out.is_dir() and not out.is_symlink(), "DIRECTORY")
    require({p.name for p in out.iterdir()} == set(PINS), "INVENTORY")
    def pinned(path, expected, cap):
        require(path.is_file() and not path.is_symlink(), "FILE")
        require(path.stat().st_size <= cap, "SIZE")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, "SHA:" + path.name)
        return data
    data = {name: pinned(out / name, h, 64 * 1024**2) for name, h in PINS.items()}
    log = pinned(root / (str(TRAIN) + "_outer.log"), OUTER, 16 * 1024**2)
    rec = json.loads(pinned(root / (str(TRAIN) + "_outer.receipt.json"), RECEIPT, 65536))
    require(rec == dict(authorization_head=HEAD, error=None, outer_log_sha256=OUTER,
                        outer_rc=0, promotion_authorized=False, status="CAPTURE_COMPLETE",
                        stored_log_bytes=len(log)), "OUTER")
    def load(name):
        return json.loads(data[name])
    r, term, dec, attempt, result, snap, manifest, admission = map(load, (
        "report.json", "supervisor.terminal.json", "reader.decision.json",
        "attempt.json", "attempt_result.json", "r4_epoch3_research_snapshot.json",
        "m470_fullstate_step_065536000.json", "admission.json"))
    auth = r["authorization"]
    require(auth["id"] == "H4-IARL-V1-SCPHC-R4-NDC4" and auth["arm"] == "cand"
            and auth["output"] == str(TRAIN) and attempt["authorization_head"] == HEAD
            and admission["head"] == HEAD and len(admission["runtime_sources"]) == 58
            and data["admission.json"] == data["dispatch.sources.json"], "AUTH")
    require(all(v["authorization"] == auth for v in (term, attempt, result, snap, manifest))
            and auth["promotion_authorized"] is False, "AUTH_CHAIN")
    require(r["status"] == "TECHNICAL_PASS" and r["returned_policy_exact"] is True
            and r["promotion_authorized"] is False and r["budget"]["complete"] is True
            and r["budget"]["attempted"] == r["budget"]["recorded"] == BUDGET
            and len(r["clear_chunks"]) == len(r["r4_learning_records"]) == 24
            and len(r["clear_epochs"]) == 6 and r["spec"]["rollouts"] == [5,5,5,4]*6,
            "BUDGET")
    require(term["status"] == "COMPLETE_PENDING_SA_REVIEW"
            and term["producer_rc"] == term["reader_rc"] == result["producer_rc"] == 0
            and result["status"] == "PRODUCER_COMPLETE"
            and term["report_sha256"] == result["report_sha256"] == dec["report_sha256"] == PINS["report.json"]
            and term["decision_sha256"] == PINS["reader.decision.json"]
            and dec["status"] == "CONTROLLED_PPO_EVIDENCE_REPLAYED"
            and dec["exposure"] == EXPOSURE and dec["mastery"] is None
            and term["promotion_authorized"] is dec["promotion_authorized"] is False, "TERMINAL")
    require(all(PINS[k] == h for k, h in r["artifacts"].items())
            and set(r["artifacts"]) == {POLICY, "m470_fullstate_step_065536000.msgpack",
                                        "m470_fullstate_step_065536000.json"}
            and manifest["policy_sha256"] == PINS[POLICY]
            and manifest["fullstate_sha256"] == PINS["m470_fullstate_step_065536000.msgpack"]
            and manifest["counters"] == dict(steps=65536000, adam=10000, normalizer=466616320)
            and manifest["h4_resume_forbidden"] is True
            and manifest["promotion_authorized"] is False, "CHECKPOINT")
    require(snap["policy_sha256"] == PINS[SNAPSHOT] and snap["epoch"] == 3
            and snap["step"] == 50593792 and snap["committed_chunks"] == 12
            and snap["training_transitions"] == 14942208 and snap["optimizer_updates"] == 2280
            and snap["research_only"] is True
            and snap["resume_authorized"] is snap["promotion_authorized"] is snap["scientific_evaluation_authorized"] is False,
            "SNAPSHOT")
    return dict(status="EVIDENCE_VERIFIED_HELD", training_head=HEAD, files=20,
                report_sha256=PINS["report.json"], policy_sha256=PINS[POLICY],
                exposure=EXPOSURE.copy(), scientific_evaluation_authorized=False,
                promotion_authorized=False, retry_authorized=False)
