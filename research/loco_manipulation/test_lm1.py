"""Focused CPU/NumPy fixtures. No native/JAX/Flax/optimizer dispatch."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import msgpack
import numpy as np

from . import interface as abi, runtime as rt, evaluation as ev


def pack(tree):
    def ext(a):
        if isinstance(a, np.ndarray):
            return msgpack.ExtType(1, msgpack.packb((a.shape, a.dtype.name, a.tobytes()), use_bin_type=True))
        raise TypeError(type(a))
    return msgpack.packb(tree, default=ext, use_bin_type=True)


def fake_policy():
    def f(shape, value=0):
        return np.full(shape, value, np.float32)
    def network(widths):
        return {"params": {f"hidden_{i}": {"kernel": f((n, m)), "bias": f((m,))}
            for i, (n, m) in enumerate(zip(widths, widths[1:]))}}
    state = {k: f((v,)) for k, v in abi.OBS.items()}
    norm = dict(count=f((), 446693376), mean=state, summed_variance=state,
                std={k: f((v,), 1) for k, v in abi.OBS.items()})
    return {"0": norm, "1": dict(policy=network((103, 512, 256, 64, 58)),
                                 value=network((216, 256, 256, 256, 256, 1)))}


class LM1Host(unittest.TestCase):
    def test_budget(self):
        c = rt.contract()
        self.assertEqual(len(c["commands"])*c["repeats"]*len(c["policy_modes"]), 96)
        self.assertEqual(c["eval_episodes"]*c["horizon"], 48000)
        self.assertEqual(c["training_transitions"], 0)
        self.assertEqual(c["optimizer_updates"], 0)
        self.assertEqual(c["future_ppo_envs"], 8192)
        self.assertFalse(c["runtime_authorized"])

    def test_no_native_import(self):
        rt.assert_host()

    def test_held_native_before_import(self):
        with self.assertRaisesRegex(RuntimeError, "NATIVE_HOLD"):
            ev.evaluate_held({}, {"runtime_authorized": True}, None)
        with self.assertRaisesRegex(RuntimeError, "NATIVE_HOLD"):
            rt.typed_restore_held({}, {"runtime_authorized": True})
        rt.assert_host()

    def test_gpu_manual_scheduling_keeps_vram_cap(self):
        g = dict(uuid="GPU-fixture", used_mib=200)
        rt.check_gpu(g)
        rt.check_gpu(dict(g, used_mib=11000, compute_pids=[123, 456]), "GPU-fixture")
        with self.assertRaisesRegex(RuntimeError, "GPU_CAP"):
            rt.check_gpu(dict(g, used_mib=11673), "GPU-fixture")
        with self.assertRaisesRegex(RuntimeError, "GPU_CHANGED"):
            rt.check_gpu(g, "GPU-other")

    def test_gpu_sample_never_queries_compute_apps(self):
        with patch.object(rt.subprocess, "check_output",
                          return_value="0, GPU-fixture, NVIDIA GeForce RTX 3060, 12288, 2048\n") as probe:
            g = rt.gpu_sample()
        self.assertEqual(g["used_mib"], 2048)
        self.assertNotIn("compute_pids", g)
        probe.assert_called_once_with(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=5)

    def test_manual_scheduling_admits_foreign_process_and_nonidle_memory(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            root = Path(temp)
            slot = root / "test-slot"
            g = dict(uuid="GPU-fixture", used_mib=2048, compute_pids=[123])
            # Stop at the mocked spawn; no actual GPU/native worker.
            with patch.object(rt, "native_plan", return_value=({}, b"", {})), \
                 patch.object(rt.terrain, "STORAGE", root), patch.object(rt, "SLOT", slot), \
                 patch.object(rt.shutil, "disk_usage", return_value=type("Disk", (), {"free":rt.FREE_RESERVE})()), \
                 patch.object(rt, "gpu_sample", return_value=g), \
                 patch.object(rt.subprocess, "Popen", side_effect=RuntimeError("MOCK_SPAWN")) as spawn:
                with self.assertRaisesRegex(RuntimeError, "MOCK_SPAWN"):
                    rt.supervise(None, None)
                self.assertTrue(slot.exists())
                spawn.assert_called_once()

    def test_vram_cap_before_claim_no_spawn(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            root = Path(temp)
            slot = root / "test-slot"
            g = dict(uuid="GPU-fixture", used_mib=rt.GPU_CAP)
            with patch.object(rt, "native_plan", return_value=({}, b"", {})), \
                 patch.object(rt.terrain, "STORAGE", root), patch.object(rt, "SLOT", slot), \
                 patch.object(rt.shutil, "disk_usage", return_value=type("Disk", (), {"free":rt.FREE_RESERVE})()), \
                 patch.object(rt, "gpu_sample", return_value=g), patch.object(rt.subprocess, "Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError, "GPU_CAP"):
                    rt.supervise(None, None)
                self.assertFalse(slot.exists())
                spawn.assert_not_called()

    def test_consumed_slot_no_spawn(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            root = Path(temp)
            slot = root / "test-slot"
            slot.mkdir()
            with patch.object(rt, "native_plan", return_value=({}, b"", {})), \
                 patch.object(rt.terrain, "STORAGE", root), patch.object(rt, "SLOT", slot), \
                 patch.object(rt.shutil, "disk_usage", return_value=type("Disk", (), {"free":rt.FREE_RESERVE})()), \
                 patch.object(rt, "gpu_sample") as probe, patch.object(rt.subprocess, "Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError, "SLOT_CONSUMED"):
                    rt.supervise(None, None)
                probe.assert_not_called()
                spawn.assert_not_called()

    def test_identity_signed_zero(self):
        x = np.linspace(-1, 1, 29, dtype=np.float32)
        x[2] = -0.
        self.assertIs(abi.zero_boundary(x), x)
        self.assertIs(abi.checked_zero_boundary(x, np.zeros_like(x)), x)
        p = np.zeros(29, np.float32)
        abi.exact_array(abi.targets(p, x), abi.targets(p, abi.zero_boundary(x)), "TARGET")

    def test_reject_nonzero_residual(self):
        with self.assertRaisesRegex(RuntimeError, "ZERO_CORRECTION"):
            abi.checked_zero_boundary(np.zeros(29, np.float32), np.ones(29, np.float32))

    def test_reject_dtype_shape_nonfinite(self):
        for x in (np.zeros(29, np.float64), np.zeros(23, np.float32)):
            with self.assertRaisesRegex(RuntimeError, "ACTION_ABI"):
                abi.zero_boundary(x)
        a = np.full(29, np.nan, np.float32)
        with self.assertRaisesRegex(RuntimeError, "ZERO_CORRECTION"):
            abi.checked_zero_boundary(a, np.zeros_like(a))

    def test_observation_layout(self):
        cmd = np.asarray(rt.COMMANDS, np.float32)
        obs = {k: np.zeros((4, s), np.float32) for k, s in abi.OBS.items()}
        for v in obs.values():
            v[:, 9:12] = cmd
        abi.check_observation(obs, cmd)
        obs["state"][:, 9:12] = cmd[:, ::-1]
        with self.assertRaisesRegex(RuntimeError, "COMMAND_OFFSET"):
            abi.check_observation(obs, cmd)

    def test_wrong_joint_order(self):
        args = (abi.JOINTS, abi.JOINTS, range(7, 36), range(6, 35), range(1, 30))
        self.assertEqual(len(abi.mapping(*args)["joints"]), 29)
        with self.assertRaisesRegex(RuntimeError, "JOINT_ORDER"):
            abi.mapping(args[0][::-1], *args[1:])
        with self.assertRaisesRegex(RuntimeError, "JOINT_ADDRESS"):
            abi.mapping(*args[:-1], range(2, 31))

    def test_policy_and_fullstate_fixture(self):
        tree = fake_policy()
        parts = rt.policy_schema(pack(tree), 446693376)
        self.assertTrue(rt.identity_fixture(parts, np.zeros(29, np.float32))["exact_boundary"])
        full = {"training_state": dict(normalizer_params=tree["0"], params=tree["1"],
                   env_steps=9961472, optimizer_state={})}
        self.assertTrue(rt.fullstate_policy(pack(full), parts, 9961472))
        full["training_state"]["params"]["policy"]["params"]["hidden_0"]["bias"][0] = 1.
        with self.assertRaisesRegex(RuntimeError, "FULLSTATE_ACTOR"):
            rt.fullstate_policy(pack(full), parts, 9961472)

    def test_wrong_checkpoint_shapes_and_count(self):
        tree = fake_policy()
        with self.assertRaisesRegex(RuntimeError, "NORMALIZER_COUNT"):
            rt.policy_schema(pack(tree), 1)
        tree["1"]["policy"]["params"]["hidden_0"]["kernel"] = np.zeros((96, 512), np.float32)
        with self.assertRaisesRegex(RuntimeError, "KERNEL"):
            rt.policy_schema(pack(tree), 446693376)

    def test_wrong_branch(self):
        with patch.object(rt, "git", return_value="experiment/iarl-v1-recovery"):
            with self.assertRaisesRegex(RuntimeError, "WRONG_BRANCH"):
                rt.source_check(Path("."))
        rt.assert_host()

    def test_zero_comparison(self):
        def row(mode, cmd, seed):
            return dict(policy=mode, command=cmd, seed_index=seed, finite=True, survived=True,
                active_controls=500, tracking_rmse=[.1,.1,.1],
                upper_body=dict(torso_gyro_xy_rms=.1, torso_world_accel_z_rms=.1, torso_world_accel_z_p95=.1),
                **{k:[.1,.1] for k in ("palm_world_speed_p95", "palm_torso_speed_p95",
                    "palm_world_angular_speed_p95","palm_torso_angular_speed_p95",
                    "joint_applied_force_abs_p95", "actuator_force_abs_p95")})
        rows = [row(m,c,s) for m in ("R38","R38_ZERO") for c in rt.COMMANDS for s in range(rt.REPEATS)]
        self.assertTrue(ev.zero_comparison(rows)["all_predeclared_metrics_equivalent"])
        rows[-1]["palm_world_speed_p95"] = [.3,.1]
        self.assertFalse(ev.zero_comparison(rows)["all_predeclared_metrics_equivalent"])

    def test_parent_comparison(self):
        rows = [dict(policy=m, command=list(c), seed_index=i, survived=True, active_controls=500,
                     tracking_rmse=[.1, .1, .1])
                for m in ("M37", "R38") for c in rt.COMMANDS for i in range(rt.REPEATS)]
        r = ev.parent_comparison(rows)
        self.assertEqual(len(r["groups"]), 4)
        self.assertIsNone(r["parent_selected"])
        rows[-1]["tracking_rmse"] = [.5, .1, .1]
        self.assertFalse(ev.parent_comparison(rows)["groups"][-1]["pairs"][-1]
                         ["tracking_within_preservation_margin"])

    def test_fault_receipt_json_safe(self):
        n = rt.REPEATS
        ticks = {k:np.ones((1,n), bool) for k in ("numeric_ok", "applied_ok", "command_ok",
                 "push_ok", "clock_ok", "target_ok", "attempted")}
        ticks["numeric_ok"][:]=False
        ticks["valid"]=np.zeros((1,n), bool)
        ticks["fault"]=np.ones((1,n), bool)
        for k in ("requested_targets", "actuator_force", "joint_applied_force", "applied_excess"):
            ticks[k] = np.full((1,n,29), np.nan)
        ticks["min_plane_dist"] = np.full((1,n), np.nan)
        rows = ev.episode_rows(dict(ticks=ticks, invalid=np.ones(n,bool), survived=np.zeros(n,bool)),
                               "M37", rt.COMMANDS[0])
        self.assertEqual(rows[0]["first_fault_control"], 1)
        self.assertIsNone(rows[0]["fault_witness"]["min_plane_dist"])
        rt.terrain.canonical(rows)

    @unittest.skipUnless(os.environ.get("LM1_XML_FIXTURE"), "optional pinned XML bytes")
    def test_exact_upstream_xml(self):
        d = Path(os.environ["LM1_XML_FIXTURE"])
        s, r = (d/name for name in ("scene.xml", "robot.xml"))
        self.assertEqual(abi.blob(s.read_bytes()), abi.SOURCE_PINS[abi.G1_DIR/"xmls/scene_mjx_feetonly_flat_terrain.xml"])
        self.assertEqual(abi.blob(r.read_bytes()), abi.SOURCE_PINS[abi.G1_DIR/"xmls/g1_mjx_feetonly.xml"])
        got = abi.xml_inventory(s.read_bytes(), r.read_bytes())
        self.assertEqual(got["dimensions"], [36, 35, 29])
        wrist = [j for j in got["joints_declared"] if "wrist" in j["name"]]
        self.assertEqual(len(wrist), 6)
        self.assertTrue(all(j["declared_position_kp"] == 2. for j in wrist))
        self.assertFalse(got["compiled_model_verified"])


if __name__ == "__main__":
    unittest.main()
