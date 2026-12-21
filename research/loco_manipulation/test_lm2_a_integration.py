"""Host-only source, lifecycle, collector and admission regression for LM2-A."""
from __future__ import annotations

import ast
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from . import interface as abi, lm2_binding as legacy, runtime as rt
from . import lm2_a_binding as b, lm2_a_collector as c, lm2_a_preflight as p


def tree_map(f,*xs):
    first=xs[0]
    if isinstance(first,dict):
        assert all(x.keys()==first.keys() for x in xs)
        return {k:tree_map(f,*[x[k] for x in xs]) for k in first}
    return f(*xs)


fake_jax=SimpleNamespace(tree_util=SimpleNamespace(tree_map=tree_map))


@dataclass
class State:
    data: object
    obs: object
    reward: object
    done: object
    metrics: dict
    info: dict
    def replace(self,**kw):return replace(self,**kw)


class Wrap:
    def __init__(self,env):self.env=env


class FakeEpisode:
    """Synthetic lane fixtures; actual source masks mirror EpisodeWrapper."""
    def __init__(self):self.calls=0
    def reset(self,rng):
        n=len(rng);z=np.zeros(n,np.float32);o=np.ones(n,np.float32)
        f={k:o.copy() if k in p.GATES else z.copy() for k in b.FIELDS}
        info=dict(f,steps=z.copy(),truncation=z.copy(),rng=rng.copy(),
                  phase=np.arange(n,dtype=np.float32),command=np.arange(n*3).reshape(n,3),
                  carry={"foot":np.arange(n*2).reshape(n,2)},terrain_valid=o.copy())
        return State(np.arange(n*2).reshape(n,2),{"state":info["command"].copy()},z,z,dict(f),info)
    def step(self,s,action):
        self.calls+=1
        self.pre=s
        n=len(s.done);steps=s.info["steps"]+1
        terminal=action[:,0]>0
        timeout=steps>=1000
        done=terminal|timeout
        info={**s.info,"steps":steps,"truncation":(timeout&~terminal).astype(np.float32),
              "lm2_terminal":terminal.astype(np.float32),"rng":s.info["rng"]+11,
              "phase":s.info["phase"]+1,"command":s.info["command"]+1,
              "carry":{"foot":s.info["carry"]["foot"]+1}}
        return s.replace(data=s.data+1,obs={"state":s.obs["state"]+1},
                         reward=np.ones(n,np.float32),done=done.astype(np.float32),info=info)


class LM2AIntegration(unittest.TestCase):
    def test_exact_builder_anchor_projection(self):
        path=rt.ROOT/"research/active_recovery/terrain_recovery.py"
        raw=path.read_bytes()
        self.assertEqual(abi.blob(raw),b.TERRAIN_BLOB)
        fn=legacy.top_function(raw.decode(),"build_native_environment")
        result=b.project_builder(fn)
        compile(result,"<actual projection>","exec")
        self.assertIn("self._terrain_eval_off=True",result)
        self.assertIn("return lm2_seed(qpos,qvel,rng)",result)
        self.assertIn("return lm2_terminal(self,data,termination)",result)
        self.assertIn("return lm2_step_fields(self,s,action,command,source_step,source_clock)",result)
        self.assertIn("terrain_v1_step",result)
        self.assertEqual(path.read_bytes(),raw)
        with self.assertRaises(RuntimeError):b.project_builder(fn.replace("self._terrain_eval_off=evaluation is not None","self._terrain_eval_off=False"))

    def test_v2_collector_extras_selection_static(self):
        # A small source fixture exercises selection only; the pinned full
        # Brax generation test above/below needs the original train.py.
        block="    data = acting.generate(extra_fields=('truncation',),)\n"
        with patch.object(c,"source_block",return_value=block):
            legacy_src=c.collect_source(b"fixture")
            updated=c.collect_source(b"fixture",reward_profile=b.a.REWARD_PROFILE_HELD)
        self.assertIn(repr(c.EXTRAS),legacy_src)
        self.assertNotIn("lm2_v2_reward_arm_posture",legacy_src)
        self.assertIn(repr(c.EXTRAS+b.REVISION_FIELDS),updated)
        compile(updated,"<V2 collector fixture>","exec")

    @unittest.skipUnless(os.environ.get("LM2_PIN_FIXTURE"),"exact upstream files optional on other hosts")
    def test_actual_upstream_joystick_and_brax_projection(self):
        root=Path(os.environ["LM2_PIN_FIXTURE"])
        for name,pin in (("joystick.py","561a18948e3467ab924468eaf362150dadb9d4a6"),
                         ("acting.py",c.ACTING_BLOB),("losses.py",c.LOSSES_BLOB),
                         ("wrapper.py","62e2823b80b692befe29e4640d0b7a816e52271c"),
                         ("training.py","2c09c8268a29d14c832dd07050575e4541ee98af")):
            self.assertEqual(abi.blob((root/name).read_bytes()),pin)
        from research.active_recovery.hard30_e2_binding import extract_method
        js=(root/"joystick.py").read_text()
        reset=extract_method(js,"Joystick","reset")
        self.assertEqual(b.native_projection("reset",reset),reset)
        eval_reset=b.native_projection("reset",reset,fixed_pose_gait=True)
        self.assertIn("1.375",eval_reset)
        self.assertIn("qpos[7:] * jax.random.uniform",eval_reset)
        ppo=(root/"train.py").read_bytes()
        gen=c.held_ppo_source(ppo)
        compile(gen,"<held exact PPO>","exec")
        self.assertIn(c.collect_source(ppo),gen)
        self.assertIn("raise RuntimeError('"+c.HOLD+"')",gen)
        self.assertIn("data = lm2_collect",gen)
        self.assertIn("lm2_extra['lm2_valid']==1",gen)
        self.assertNotIn("extra_fields=('truncation',),",gen)
        v2=c.held_ppo_source(ppo,reward_profile=b.a.REWARD_PROFILE_HELD)
        self.assertIn("lm2_v2_reward_arm_posture",v2)
        self.assertIn("raise RuntimeError('"+c.HOLD+"')",v2)
        self.assertNotIn("lm2_v2_reward_arm_posture",gen)

        with self.assertRaises(RuntimeError):c.collect_source(ppo+b"\n")

    @unittest.skipUnless(os.environ.get("LM2_JOYSTICK_FIXTURE"),"exact joystick source optional")
    def test_v2_action_history_source_order(self):
        path=Path(os.environ["LM2_JOYSTICK_FIXTURE"])
        raw=path.read_bytes()
        self.assertEqual(abi.blob(raw),"561a18948e3467ab924468eaf362150dadb9d4a6")
        from research.active_recovery.hard30_e2_binding import extract_method
        reset=extract_method(raw.decode(),"Joystick","reset")
        step=extract_method(raw.decode(),"Joystick","step")
        self.assertIn('"last_act": jp.zeros(self.mjx_model.nu)',reset)
        self.assertIn('"last_last_act": jp.zeros(self.mjx_model.nu)',reset)
        self.assertLess(step.index('state.info["last_last_act"] = state.info["last_act"]'),
                        step.index('state.info["last_act"] = action'))

    def test_v2_autoreset_preserves_reward_row_not_old_action_history(self):
        class RevisionEpisode(FakeEpisode):
            def reset(self,rng):
                s=super().reset(rng);n=len(rng)
                info={**s.info,**{k:np.zeros(n) for k in b.REVISION_FIELDS},
                      "last_act":np.zeros((n,29)),"last_last_act":np.zeros((n,29))}
                return s.replace(info=info,metrics={**s.metrics,**{k:info[k] for k in b.REVISION_FIELDS}})
            def step(self,s,u):
                post=super().step(s,u)
                info={**post.info,"last_act":u.copy(),"last_last_act":s.info["last_act"].copy(),
                      "lm2_v2_reward_arm_posture":np.full(len(u),.02)}
                return post.replace(info=info)
        f=RevisionEpisode();env=b.wrapper_type(fake_jax,np,Wrap)(f)
        init=env.reset(np.arange(4).reshape(2,2))
        u=np.zeros((2,29));u[:,15:]=.4;u[0,0]=1.
        post=env.step(init,u)
        np.testing.assert_array_equal(post.info["lm2_v2_reward_arm_posture"],[.02,.02])
        np.testing.assert_array_equal(post.info["last_act"][0],np.zeros(29))
        np.testing.assert_array_equal(post.info["last_act"][1],u[1])
        env.step(post,np.zeros((2,29)))
        np.testing.assert_array_equal(f.pre.info["lm2_v2_reward_arm_posture"],[0.,.02])
        np.testing.assert_array_equal(f.pre.info["last_act"][0],np.zeros(29))
        np.testing.assert_array_equal(f.pre.info["last_act"][1],u[1])

    def test_full_autoreset_terminal_and_timeout(self):
        f=FakeEpisode();env=b.wrapper_type(fake_jax,np,Wrap)(f)
        init=env.reset(np.arange(6).reshape(3,2))
        cached=init.info[b.CACHE]
        # Third lane at time limit, first terminates physically.
        info=dict(init.info,steps=np.array([50.,20.,999.],np.float32))
        s=init.replace(info=info)
        post=env.step(s,np.array([[1.],[0.],[0.]]))
        np.testing.assert_array_equal(post.done,[1,0,1])
        np.testing.assert_array_equal(post.info["truncation"],[0,0,1])
        np.testing.assert_array_equal(post.info["lm2_terminal"],[1,0,0])
        np.testing.assert_array_equal(post.info["steps"],[51,21,1000])
        np.testing.assert_array_equal(post.info["command"][[0,2]],cached["info"]["command"][[0,2]])
        np.testing.assert_array_equal(post.data[[0,2]],cached["data"][[0,2]])
        np.testing.assert_array_equal(post.obs["state"][[0,2]],cached["obs"]["state"][[0,2]])
        np.testing.assert_array_equal(post.info["phase"][[0,2]],cached["info"]["phase"][[0,2]])
        np.testing.assert_array_equal(post.info["carry"]["foot"][[0,2]],cached["info"]["carry"]["foot"][[0,2]])
        np.testing.assert_array_equal(post.info["rng"],cached["info"]["rng"]+11)
        np.testing.assert_array_equal(post.info["lm2_valid"],[1,1,1])
        env.step(post,np.zeros((3,1)))
        np.testing.assert_array_equal(f.pre.info["steps"],[0,21,0])
        np.testing.assert_array_equal(f.pre.info["truncation"],[0,0,0])
        np.testing.assert_array_equal(f.pre.info["rng"],cached["info"]["rng"]+11)
        np.testing.assert_array_equal(f.pre.done,[0,0,0])
        self.assertEqual(f.calls,2)  # no extra simulation or reset call

    def test_timeout_true_terminal_priority_and_fault_preservation(self):
        f=FakeEpisode();env=b.wrapper_type(fake_jax,np,Wrap)(f)
        s=env.reset(np.arange(4).reshape(2,2))
        s=s.replace(info=dict(s.info,steps=np.array([999.,999.])))
        s.info[b.CACHE]["info"]["lm2_valid"]=np.array([0.,1.])
        post=env.step(s,np.ones((2,1)))
        np.testing.assert_array_equal(post.info["truncation"],[0,0])
        np.testing.assert_array_equal(post.info["lm2_terminal"],[1,1])
        np.testing.assert_array_equal(post.info["lm2_valid"],[0,1])

    def test_signed_force_gate(self):
        caps=np.tile([-5.,5.],(29,1));lim=np.ones(29,bool)
        self.assertTrue(b.signed_force_ok(np,np.full(29,5.),caps,lim))
        self.assertFalse(b.signed_force_ok(np,np.full(29,-5.01),caps,lim))
        self.assertFalse(b.signed_force_ok(np,np.full(29,np.nan),caps,lim))

    def test_pinned_r38_actual_reset_contact_schema(self):
        # Evaluate only the original pure field initializer, never import
        # the native environment. Check actual constructor mode/defaults.
        raw=(rt.ROOT/"m463_coverage_env.py").read_bytes()
        self.assertEqual(abi.blob(raw),"fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b")
        mod=ast.parse(raw)
        def constructor(cls):
            obj=next(n for n in mod.body if isinstance(n,ast.ClassDef) and n.name==cls)
            return next(n for n in obj.body if isinstance(n,ast.FunctionDef) and n.name=="__init__")
        cov=constructor("CoverageJoystick")
        defaults={k.arg:ast.literal_eval(v) for k,v in zip(cov.args.kwonlyargs,cov.args.kw_defaults)
                  if v is not None}
        self.assertIs(defaults["r11"],False)
        red=constructor("PTRRedHeldCoverageJoystick")
        call=next(n for n in ast.walk(red) if isinstance(n,ast.Call)
                  and ast.unparse(n.func)=="CoverageJoystick.__init__")
        kwargs={k.arg:k.value for k in call.keywords}
        self.assertIs(ast.literal_eval(kwargs["r12"]),True)
        self.assertIs(ast.literal_eval(kwargs["r12_red_timing"]),True)
        self.assertNotIn("r11",kwargs)
        names={"R12_INTS","R12_FLOATS","R12_CARRY"}
        nodes=[n for n in mod.body if (isinstance(n,ast.Assign) and
                    any(isinstance(t,ast.Name) and t.id in names for t in n.targets)) or
                    (isinstance(n,ast.FunctionDef) and n.name=="r12_init")]
        ns={}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"<pinned pure r12_init>","exec"),ns)
        from research.active_recovery.state import fields_init
        info={**ns["r12_init"](np),**fields_init(np)}
        self.assertIn("r12_bad",info)
        self.assertNotIn("r11_bad",info)
        b.require_contact_schema(info)
        b.require_r38_contact_mode(SimpleNamespace(_r11=False,_r12=True,_r12_red_timing=True))
        with self.assertRaisesRegex(RuntimeError,"A_R38_CONTACT_MODE"):
            b.require_r38_contact_mode(SimpleNamespace(_r11=True,_r12=True,_r12_red_timing=True))
        for k in b.CONTACT_FIELDS:
            with self.assertRaisesRegex(RuntimeError,"A_R38_CONTACT_SCHEMA"):
                b.require_contact_schema({x:v for x,v in info.items() if x!=k})
        with self.assertRaisesRegex(RuntimeError,"A_R38_CONTACT_SCHEMA"):
            b.require_contact_schema(dict(info,r11_bad=np.asarray(0,np.int32)))

    def test_actual_field_arithmetic_and_post_physics_gates(self):
        cap=np.tile([-5.,5.],(29,1)).astype(np.float32)
        e=SimpleNamespace(_lm2_pelvis=0,_lm2_wrist=np.array([1,2]),_lm2_pad_top=np.zeros(3),
             _lm2_targets=np.array([[.3,.1,.2],[.3,-.1,.2]]),_lm2_caps=cap,_lm2_act_caps=cap,
             _lm2_act_limited=np.ones(29,bool),_default_pose=np.zeros(29),
             _lm2_pose=np.zeros(29),_lm2_commands=np.asarray(b.a.COMMANDS,np.float32))
        d=SimpleNamespace(xpos=np.vstack((np.zeros(3),e._lm2_targets)),xmat=np.tile(np.eye(3),(3,1,1)),
             qfrc_actuator=np.zeros(35),actuator_force=np.zeros(29),xfrc_applied=np.zeros((3,6)),
             qfrc_applied=np.zeros(35),ctrl=np.zeros(29),qpos=np.zeros(36),qvel=np.zeros(35))
        cmd=e._lm2_commands[0];obs={k:np.zeros(n,np.float32) for k,n in abi.OBS.items()}
        for x in obs.values():x[9:12]=cmd
        info=dict(push=np.zeros(2),m463_event=0,command=cmd,motor_targets=np.zeros(29),steps=0,step=1,
                  iarl_pre_valid=np.int32(1),iarl_post_valid=np.int32(1),r12_bad=np.int32(0),terrain_seeded_start=True)
        s=State(d,obs,np.float32(.1),np.float32(0),dict(terrain_valid=1,terrain_min_plane_dist=0.),info)
        def leaves(x):
            if isinstance(x,dict):return [v for y in x.values() for v in leaves(y)]
            if isinstance(x,tuple):return [v for y in x for v in leaves(y)]
            return [x]
        j=SimpleNamespace(tree_util=SimpleNamespace(tree_leaves=leaves))
        out=b.fields(j,np,e,s,np.zeros(29),cmd,0,0)
        self.assertEqual(set(b.FIELDS),set(out.info)-set(info))
        self.assertEqual(out.info["lm2_valid"],1)
        self.assertAlmostEqual(out.reward,.12,places=7)
        d.actuator_force[0]=5.1
        out=b.fields(j,np,e,s,np.zeros(29),cmd,0,0)
        self.assertEqual(out.info["lm2_force_ok"],0)
        self.assertEqual(out.info["lm2_valid"],0)
        d.actuator_force[0]=0
        info["step"]=0
        info["command"]=e._lm2_commands[1]
        out=b.fields(j,np,e,s,np.zeros(29),cmd,500,0)
        self.assertEqual(out.info["lm2_clock_ok"],1)
        self.assertEqual(out.info["lm2_command_ok"],1)
        info["r12_bad"]=np.int32(1)
        out=b.fields(j,np,e,s,np.zeros(29),cmd,500,0)
        self.assertEqual(out.info["lm2_contact_ok"],0)
        self.assertEqual(out.info["lm2_valid"],0)
        info["r12_bad"]=np.int32(0)
        for key in ("iarl_pre_valid","iarl_post_valid"):
            info[key]=np.int32(0)
            out=b.fields(j,np,e,s,np.zeros(29),cmd,500,0)
            self.assertEqual(out.info["lm2_contact_ok"],0)
            info[key]=np.int32(1)

        # V2 uses the same actual post-physics path without changing V1 defaults.
        e._lm2_reward_profile=b.a.REWARD_PROFILE_HELD
        info["command"]=cmd;info["step"]=1
        info["last_act"]=np.zeros(29);info["last_last_act"]=np.zeros(29)
        out=b.fields(j,np,e,s,np.zeros(29),cmd,0,0)
        self.assertEqual(out.info["lm2_valid"],1)
        self.assertAlmostEqual(out.reward,.16,places=7)
        self.assertTrue(set(b.REVISION_FIELDS)<=set(out.info))
        self.assertTrue(b.revision_reward_ok(np,out.info,out.reward))
        tamper=dict(out.info,lm2_v2_reward_arm_posture=np.float32(.123))
        self.assertFalse(b.revision_reward_ok(np,tamper,out.reward))
        reset=b.fields(j,np,e,s)
        self.assertEqual(reset.info["lm2_delta"],0.)
        self.assertEqual(reset.info["lm2_v2_reward_arm_posture"],0.)
        self.assertAlmostEqual(reset.reward,.1,places=7)
        info["last_last_act"][15:]=.4
        # First physical control after reset has no previous delivered target.
        out=b.fields(j,np,e,s,np.zeros(29),cmd,0,0)
        self.assertEqual(out.info["lm2_v2_arm_target_rate"],0.)
        # Later steps, including a command refresh, retain actual action history.
        info["steps"]=1
        out=b.fields(j,np,e,s,np.zeros(29),cmd,0,1)
        self.assertAlmostEqual(out.info["lm2_v2_arm_target_rate"],14*.2**2,places=6)
        self.assertTrue(b.revision_reward_ok(np,out.info,out.reward))
        info["last_act"][15]=.1  # action/history mismatch
        out=b.fields(j,np,e,s,np.zeros(29),cmd,0,0)
        self.assertEqual(out.info["lm2_target_ok"],0)
        self.assertEqual(out.info["lm2_valid"],0)
        del info["last_last_act"]
        with self.assertRaisesRegex(RuntimeError,"A_REWARD_V2_HISTORY"):
            b.fields(j,np,e,s,np.zeros(29),cmd,0,0)
        self.assertEqual(b.reward_fields(b.a.REWARD_PROFILE_LEGACY),b.FIELDS)
        self.assertEqual(b.reward_fields(b.a.REWARD_PROFILE_HELD),b.FIELDS+b.REVISION_FIELDS)
        with self.assertRaisesRegex(RuntimeError,"A_REWARD_PROFILE"):
            b.reward_fields("NOVEL")

    def test_mask_reducer_and_tamper(self):
        m={k:np.ones((p.N,p.T),np.uint8) if k in p.GATES+("terrain_valid","discount")
           else np.zeros((p.N,p.T),np.uint8) for k in p.MASKS}
        m["lm2_terminal"][0,0]=1;m["discount"][0,0]=0
        m["truncation"][1,1]=1;m["discount"][1,1]=0
        out=p.reduce_masks(m)
        self.assertTrue(out["all_valid"])
        self.assertEqual(out["charged_controls"],262144)
        self.assertEqual(out["true_terminals"],1)
        self.assertEqual(out["truncations"],1)
        m["lm2_force_ok"][3,7]=0
        self.assertEqual(p.reduce_masks(m)["first_fault"],[3,7])
        m["truncation"][0,0]=1
        self.assertEqual(p.reduce_masks(m)["first_fault"],[0,0])
        m["lm2_command_id"][0,0]=8
        with self.assertRaises(RuntimeError):p.reduce_masks(m)

    def test_consumed_slot_cap_and_no_native_import(self):
        rt.assert_host()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);slot=root/"once";slot.mkdir()
            with patch.object(p,"admission",return_value=({},b"",{},{})),patch.object(p,"SLOT",slot), \
                 patch.object(p.terrain,"STORAGE",root),patch.object(p.shutil,"disk_usage",return_value=SimpleNamespace(free=rt.FREE_RESERVE)), \
                 patch.object(rt,"gpu_sample") as gpu,patch.object(p.subprocess,"Popen") as spawn:
                with self.assertRaisesRegex(RuntimeError,"A_SLOT_CONSUMED"):p.supervise(None,None)
                gpu.assert_not_called();spawn.assert_not_called()
                slot.rmdir();gpu.return_value=dict(uuid="mock",used_mib=rt.GPU_CAP)
                with self.assertRaisesRegex(RuntimeError,"GPU_CAP"):p.supervise(None,None)
                self.assertFalse(slot.exists());spawn.assert_not_called()
        rt.assert_host()

    def test_dispatch_charge_and_hold(self):
        self.assertFalse(p.contract()["ppo_authorized"])
        self.assertEqual(p.contract()["optimizer_updates"],0)
        with TemporaryDirectory() as tmp:
            slot=Path(tmp)
            self.assertEqual(p.charged(slot),0)
            (slot/"dispatch.json").write_text(json.dumps(dict(schema=p.SCHEMA,charged_controls=p.CAP,
                environments=p.N,unroll=p.T,optimizer_updates=0,training_transitions=0)))
            self.assertEqual(p.charged(slot),p.CAP)
            (slot/"dispatch.json").write_text("{}")
            with self.assertRaises(RuntimeError):p.charged(slot)

    @unittest.skipUnless(os.environ.get("LM2_R1_FIXTURE"),"retained R1 receipt optional")
    def test_actual_r1_replay(self):
        result=p.retained_r1(Path(os.environ["LM2_R1_FIXTURE"]))
        self.assertEqual(result["valid_controls"],4626)
        self.assertEqual(result["fixed_survived"],0)
        self.assertEqual(result["reference_survived"],8)



    @unittest.skipUnless(os.environ.get("LM2_PREVIOUS_A_FIXTURE"),"retained preflight STOP optional")
    def test_actual_previous_preflight_and_no_dispatch(self):
        slot=Path(os.environ["LM2_PREVIOUS_A_FIXTURE"])
        result=p.retained_failed_preflight(slot)
        self.assertEqual(result["root_cause"],"inactive_r11_bad_key")
        self.assertEqual(result["charged_controls"],0)
        self.assertNotEqual(p.SLOT,p.PREVIOUS_SLOT)
        with TemporaryDirectory() as temp:
            dest=Path(temp)
            for name in p.PREVIOUS_PINS:
                (dest/name).write_bytes((slot/name).read_bytes())
            self.assertEqual(p.retained_failed_preflight(dest),result)
            (dest/"dispatch.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError,"A_PREVIOUS_STOP"):
                p.retained_failed_preflight(dest)
            (dest/"dispatch.json").unlink()
            (dest/"worker.log").write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                p.retained_failed_preflight(dest)

if __name__=="__main__":unittest.main()
