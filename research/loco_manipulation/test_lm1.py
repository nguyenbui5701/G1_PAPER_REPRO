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

    def test_diag_contract_distinct_budget_and_gate(self):
        c = rt.diag_contract()
        self.assertEqual(c["dispatched_controls_cap"], 2048)
        self.assertEqual(c["eval_episodes"], 128)
        self.assertEqual(c["batches"], 16)
        self.assertEqual(c["training_transitions"], 0)
        self.assertEqual(c["optimizer_updates"], 0)
        self.assertFalse(c["scientific_acceptance"])
        self.assertNotEqual(rt.SLOT, rt.DIAG_SLOT)
        self.assertEqual(rt.contract()["dispatched_controls_cap"],48000)
        with self.assertRaisesRegex(RuntimeError,"NATIVE_HOLD"):
            ev.evaluate_diag({}, {}, None)
        rt.assert_host()

    def test_diag_first_divergent_tick_ignores_dummy(self):
        a = {k:np.zeros((rt.DIAG_HORIZON,rt.REPEATS,2),np.float32) for k in ev.DIAG_FIELDS}
        a["attempted"] = np.ones((rt.DIAG_HORIZON,rt.REPEATS),bool)
        b = {k:v.copy() for k,v in a.items()}
        b["post_qpos"][2,0,0] = .125
        b["raw_action"][3,0,0] = .25
        b["effective_action"][3,0,0] = .25
        b["pre_obs"][0,1,0] = -0.
        b["post_qvel"][5,2,0] = 99.
        a["attempted"][4:,2] = b["attempted"][4:,2] = False
        b["attempted"][8:,3] = False
        r = ev.diagnostic_pairs(dict(ticks=a),dict(ticks=b),rt.COMMANDS[0],"A1_A2")
        self.assertEqual(r[0]["first_different_control"],3)
        self.assertEqual(r[0]["first_different_fields"],["post_qpos"])
        self.assertEqual(r[0]["fields"]["raw_action"]["first_different_control"],4)
        self.assertEqual(r[1]["first_different_control"],1)
        self.assertEqual(r[1]["fields"]["pre_obs"]["max_abs_delta"],0.)
        self.assertIsNone(r[2]["first_different_control"])
        self.assertEqual(r[3]["first_exposure_mismatch_control"],9)

    def test_diag_separate_slot_and_worker(self):
        import json
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            root = Path(temp); old = root/"old"; old.mkdir(); (old/"terminal.json").write_text("untouched")
            new = root/"diag"
            g = dict(uuid="GPU-fixture",used_mib=2048)
            with patch.object(rt,"diagnostic_plan",return_value=({},b"",{})), \
                 patch.object(rt.terrain,"STORAGE",root), patch.object(rt,"SLOT",old), \
                 patch.object(rt,"DIAG_SLOT",new), \
                 patch.object(rt.shutil,"disk_usage",return_value=type("Disk",(),{"free":rt.FREE_RESERVE})()), \
                 patch.object(rt,"gpu_sample",return_value=g), \
                 patch.object(rt.subprocess,"Popen",side_effect=RuntimeError("MOCK_DIAG")) as spawn:
                with self.assertRaisesRegex(RuntimeError,"MOCK_DIAG"):
                    rt.supervise(None,None,diagnostic=True)
                self.assertIn("--diag-worker",spawn.call_args.args[0])
                self.assertEqual((old/"terminal.json").read_text(),"untouched")
                self.assertEqual(json.loads((new/"terminal.json").read_bytes())["charged_controls"],0)
                with self.assertRaisesRegex(RuntimeError,"SLOT_CONSUMED"):
                    rt.supervise(None,None,diagnostic=True)
                spawn.assert_called_once()

    def test_diag_replay_full_budget_and_tamper(self):
        import io
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            slot=Path(temp)
            def trace(name,arrays):
                buf=io.BytesIO()
                np.savez_compressed(buf,**arrays)
                return rt.terrain.write(slot/(name+".npz"),buf.getvalue())
            rows,pairs,resets=[],[],[]
            for ci, command in enumerate(rt.COMMANDS):
                obs=np.zeros((rt.REPEATS,29),np.float32)
                probe=trace("actor_probe_%02d"%ci,dict(raw=obs,effective=obs,base_target=obs,zero_target=obs))
                rt.terrain.record(slot/("actor_probe_%02d.json"%ci),dict(command=list(command),exact=True,trace=probe))
                shared={k:np.zeros((rt.REPEATS,2),np.float32) for k in
                    ("initial_qpos","initial_qvel","initial_obs","initial_privileged_obs")}
                witness=dict(command=list(command),digests={k:rt.terrain.sha(v.tobytes()) for k,v in shared.items()})
                resets.append(dict(**witness,historical_reset_exact=True))
                outs={}
                for mi,mode in enumerate(rt.DIAG_MODES):
                    name="batch_%02d"%(ci*len(rt.DIAG_MODES)+mi)
                    ticks={k:np.zeros((rt.DIAG_HORIZON,rt.REPEATS,2),np.float32) for k in ev.DIAG_FIELDS}
                    ticks.update(valid=np.ones((rt.DIAG_HORIZON,rt.REPEATS),bool),
                                 attempted=np.ones((rt.DIAG_HORIZON,rt.REPEATS),bool))
                    out=dict(ticks=ticks,invalid=np.zeros(rt.REPEATS,bool),survived=np.ones(rt.REPEATS,bool))
                    rr=ev.diagnostic_rows(out,mode,command)
                    receipt=trace(name+"_trace",dict(ticks,**shared,lane_invalid=out["invalid"],lane_survived=out["survived"]))
                    rt.terrain.record(slot/(name+"_dispatch.json"),dict(policy=mode,command=list(command),
                        episodes=rt.REPEATS,charged_controls=rt.REPEATS*rt.DIAG_HORIZON,shared_reset=witness))
                    rt.terrain.record(slot/(name+"_result.json"),dict(rows=rr,trace=receipt,shared_reset_exact=True))
                    rows.extend(rr)
                    outs[mode]=out
                for a,b in (("A1","A2"),("A1","B1"),("B1","B2")):
                    pairs.extend(ev.diagnostic_pairs(outs[a],outs[b],command,a+"_"+b))
                rt.terrain.record(slot/("comparison_%02d.json"%ci),dict(command=list(command),comparisons=pairs[-rt.REPEATS*3:]))
            result=dict(status="COMPLETE_DIAGNOSTIC",typed_restore_verified=True,optimizer_updates=0,
                training_transitions=0,scientific_acceptance=False,parent_selected=None,full_horizon_equivalence_tested=False,
                rows=rows,comparisons=pairs,shared_reset_witnesses=resets)
            rt.validate_diag_completion(slot,result)
            with (slot/"batch_00_trace.npz").open("ab") as f:f.write(b"x")
            with self.assertRaisesRegex(RuntimeError,"DIAG_BATCH_RECEIPT"):
                rt.validate_diag_completion(slot,result)

    def test_confirmation_contract_and_order(self):
        c=rt.confirm_contract()
        self.assertEqual(c["eval_episodes"],96)
        self.assertEqual(c["dispatched_controls_cap"],48000)
        self.assertEqual(c["horizon"],500)
        self.assertEqual(c["optimizer_updates"],0)
        self.assertEqual(len({rt.SLOT,rt.DIAG_SLOT,rt.CONFIRM_SLOT}),3)
        for order in rt.CONFIRM_ORDER:self.assertEqual(set(order),set(rt.CONFIRM_MODES))
        for mode in rt.CONFIRM_MODES:
            counts=[sum(order[j]==mode for order in rt.CONFIRM_ORDER) for j in range(3)]
            self.assertTrue(all(1<=v<=2 for v in counts))
        with self.assertRaisesRegex(RuntimeError,"NATIVE_HOLD"):
            ev.evaluate_confirm({}, {}, None)

    def test_confirmation_triplet_inference(self):
        rows=[]
        for cmd in rt.COMMANDS:
            for mode,value in (("A1",1.),("A2",1.03),("B1",1.015)):
                for i in range(rt.REPEATS):
                    r=dict(policy=mode,command=list(cmd),seed_index=i,finite=True,invalid=False,
                        boundary_exact=True,survived=True,active_controls=rt.HORIZON,
                        attempted_controls=rt.HORIZON,fault_counts={k:0 for k in ev.CONFIRM_FLAGS},
                        upper_body={})
                    for k,_ in ev.CONFIRM_METRICS:
                        if k.startswith("upper_body."):r["upper_body"][k.split(".")[1]]=value
                        else:r[k]=[value]* (3 if k=="tracking_rmse" else 29 if "force" in k else 2)
                    rows.append(r)
        result=ev.confirmation_comparison(rows)
        self.assertEqual(result["legacy_equivalence"]["A1_A2"]["pass_count"],0)
        self.assertEqual(result["evidence_gate"],"REPEATABILITY_AWARE_PASS_REVIEW_REQUIRED")
        self.assertFalse(result["scientific_acceptance"])
        # Systematic bias over old margin cannot be hidden by baseline scatter.
        for r in rows:
            if r["policy"]=="B1":r["tracking_rmse"]=[1.2]*3
        result=ev.confirmation_comparison(rows)
        self.assertEqual(result["evidence_gate"],"HOLD_REPEATABILITY_AWARE_EQUIVALENCE")
        self.assertFalse(result["metrics"]["tracking_rmse"]["signed_pass"])
        rows[0]["survived"]=False
        self.assertEqual(ev.confirmation_comparison(rows)["evidence_gate"],"HOLD_INCOMPLETE_HORIZON_OR_TECHNICAL")

    @staticmethod
    def confirmation_fixture():
        vectors={k:29 for k in ("requested_targets","actuator_force","joint_applied_force",
             "joint_directional_utilization","joint_margin","applied_excess","raw_action","effective_action")}
        vectors.update({k:2 for k in ("torso_gyro_xy","palm_world_speed","palm_torso_speed",
             "palm_world_angular_speed","palm_torso_angular_speed","world_displacement_delta")})
        ticks={k:np.zeros((rt.HORIZON,rt.REPEATS)+((vectors[k],) if k in vectors else ()),np.float32)
            for k in ev.CONFIRM_TRACE_FIELDS}
        for k in (*ev.CONFIRM_FLAGS,"attempted","valid"):ticks[k]=np.ones((rt.HORIZON,rt.REPEATS),bool)
        ticks["fault"]=np.zeros((rt.HORIZON,rt.REPEATS),bool)
        return dict(ticks=ticks,invalid=np.zeros(rt.REPEATS,bool),survived=np.ones(rt.REPEATS,bool))

    def test_confirmation_trace_boundary_and_terminal(self):
        a=self.confirmation_fixture()
        a["ticks"]["effective_action"][0,0,0]=-0.
        rr=ev.confirmation_rows(a,"B1",rt.COMMANDS[0])
        self.assertFalse(rr[0]["boundary_exact"])
        self.assertTrue(rr[1]["boundary_exact"])
        a["ticks"]["effective_action"][0,0,0]=0.
        a["ticks"]["post_done"][3,0]=1.
        a["ticks"]["attempted"][4:,0]=a["ticks"]["valid"][4:,0]=False
        a["survived"][0]=False
        self.assertEqual(ev.confirmation_rows(a,"A1",rt.COMMANDS[0])[0]["active_controls"],4)
        a["ticks"]["attempted"][5,0]=True
        with self.assertRaisesRegex(RuntimeError,"CONFIRM_TRACE_REPLAY"):
            ev.confirmation_rows(a,"A1",rt.COMMANDS[0])

    def test_confirmation_replay_and_tamper(self):
        import io
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            slot=Path(temp)
            rt.terrain.record(slot/"executables.json",dict(same_compiled_object=True,
                modes=list(rt.CONFIRM_MODES),lowered_sha256="a"*64))
            rows,resets=[],[]
            for ci,cmd in enumerate(rt.COMMANDS):
                shared={k:np.zeros((rt.REPEATS,2),np.float32) for k in ev.RESET_FIELDS}
                witness=dict(command=list(cmd),digests={k:rt.terrain.sha(v.tobytes()) for k,v in shared.items()})
                resets.append(witness)
                for mi,mode in enumerate(rt.CONFIRM_ORDER[ci]):
                    name="batch_%02d"%(ci*len(rt.CONFIRM_MODES)+mi)
                    a=self.confirmation_fixture()
                    rr=ev.confirmation_rows(a,mode,cmd)
                    buf=io.BytesIO()
                    np.savez_compressed(buf,**a["ticks"],**shared,lane_invalid=a["invalid"],lane_survived=a["survived"])
                    rec=rt.terrain.write(slot/(name+"_trace.npz"),buf.getvalue())
                    rt.terrain.record(slot/(name+"_dispatch.json"),dict(policy=mode,command=list(cmd),
                        episodes=rt.REPEATS,charged_controls=rt.REPEATS*rt.HORIZON,shared_reset=witness))
                    rt.terrain.record(slot/(name+"_result.json"),dict(rows=rr,trace=rec,shared_reset_exact=True))
                    rows.extend(rr)
            r=dict(status="COMPLETE_CONFIRMATION",typed_restore_verified=True,optimizer_updates=0,
                training_transitions=0,scientific_acceptance=False,parent_selected=None,
                full_horizon_equivalence_tested=True,rows=rows,shared_reset_witnesses=resets,
                confirmation=ev.confirmation_comparison(rows))
            rt.validate_confirm_completion(slot,r)
            with (slot/"batch_00_trace.npz").open("ab") as f:f.write(b"x")
            with self.assertRaisesRegex(RuntimeError,"CONFIRM_BATCH_RECEIPT"):
                rt.validate_confirm_completion(slot,r)

    def test_confirmation_slot_and_worker(self):
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory() as temp:
            root=Path(temp); old=root/"old"; diag=root/"diag"; new=root/"confirm"
            old.mkdir();diag.mkdir()
            (old/"terminal.json").write_text("old");(diag/"terminal.json").write_text("diag")
            with patch.object(rt,"confirmation_plan",return_value=({},b"",{})), \
                 patch.object(rt.terrain,"STORAGE",root),patch.object(rt,"SLOT",old), \
                 patch.object(rt,"DIAG_SLOT",diag),patch.object(rt,"CONFIRM_SLOT",new), \
                 patch.object(rt.shutil,"disk_usage",return_value=type("Disk",(),{"free":rt.FREE_RESERVE})()), \
                 patch.object(rt,"gpu_sample",return_value=dict(uuid="GPU-fixture",used_mib=2048)), \
                 patch.object(rt.subprocess,"Popen",side_effect=RuntimeError("MOCK_CONFIRM")) as spawn:
                with self.assertRaisesRegex(RuntimeError,"MOCK_CONFIRM"):
                    rt.supervise(None,None,confirmation=True)
                self.assertIn("--confirm-worker",spawn.call_args.args[0])
                self.assertEqual(json.loads((new/"terminal.json").read_bytes())["charged_controls"],0)
                self.assertEqual((old/"terminal.json").read_text(),"old")
                self.assertEqual((diag/"terminal.json").read_text(),"diag")
                with self.assertRaisesRegex(RuntimeError,"SLOT_CONSUMED"):
                    rt.supervise(None,None,confirmation=True)
                spawn.assert_called_once()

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
