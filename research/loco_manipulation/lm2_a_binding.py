"""Private flat LM2-A projection and full-episode AutoReset.

No imported native module, model mutation, optimizer or execution at import time.
Legacy LM2 / R38 implementations are not modified.
"""
from __future__ import annotations

import numpy as np
from . import lm2, lm2_binding as tools, lm2_a_contract as a
from research.active_recovery import terrain_recovery as tr

TERRAIN_BLOB = "5fa0caf56ea0f3c7003592bda3f9c37c3f3a2ffa"
# All fields are scalar per lane (EvalWrapper and PPO extra fields).
FIELDS = ("lm2_valid", "lm2_finite", "lm2_force_ok", "lm2_command_ok",
          "lm2_target_ok", "lm2_push_ok", "lm2_external_ok", "lm2_contact_ok",
          "lm2_penetration_ok", "lm2_clock_ok", "lm2_terminal", "lm2_reset_ok",
          "lm2_pose_seed", "lm2_command_id", "lm2_native_reward", "lm2_delta",
          "lm2_position", "lm2_orientation", "lm2_torque",
          "lm2_left_error", "lm2_right_error", "lm2_left_tilt", "lm2_right_tilt")
# V2 is opt-in; do not alter the old collector/receipt schema.
REVISION_FIELDS = ("lm2_v2_left_posture", "lm2_v2_right_posture",
                   "lm2_v2_arm_target_rate", "lm2_v2_arm_velocity") + tuple(
                       "lm2_v2_reward_" + n for n in a.REWARD_V2_TERM_NAMES)
EXTRA_FIELDS = ("truncation",) + FIELDS


def reward_fields(profile):
    lm2.need(profile in (a.REWARD_PROFILE_LEGACY, a.REWARD_PROFILE_HELD),
             "A_REWARD_PROFILE")
    return FIELDS + (REVISION_FIELDS if profile == a.REWARD_PROFILE_HELD else ())
CACHE = "_lm2_first"
# These describe the completed transition; do not erase them before actor_step.
TERMINAL_FIELDS = frozenset(FIELDS + REVISION_FIELDS + ("steps", "truncation", "terrain_valid"))


def project_builder(raw):
    """Exact-count targeted projection of the existing terrain constructor."""
    edits = (
        ("self._terrain_eval_off=evaluation is not None", "self._terrain_eval_off=True"),
        ("            floor=self._floor_geom_id\n", "            lm2_setup(self)\n            floor=self._floor_geom_id\n"),
        ("        _get_termination=termination", """        def _get_termination(self,data):
            return lm2_terminal(self,data,termination)

        def _cost_pose(self,qpos):
            return lm2_pose_cost(self,qpos)

        def _cost_stand_still(self,commands,qpos):
            return lm2_stand_cost(self,commands,qpos)"""),
        ("""            return (super().sample_command(rng) if evaluation is None else
                    jp.asarray([evaluation[1],0.,0.],jp.float32))""",
         "            return lm2_command(rng)"),
        ("""            if not recovery:
                return qpos,qvel,jp.asarray(False)""",
         "            if not recovery:\n                return lm2_seed(qpos,qvel,rng)"),
        ("""            return jp.where(seeded&(jp.linalg.norm(command[:2])<.1),
                            jp.asarray([.2,0.,0.],jp.float32),command)""",
         "            return command"),
        # Preserve the original source randomization and phase draw during
        # training; only the separate pose-evaluation profile fixes gait.
        ("projected=patch(text,edits)", "projected=lm2_project(name,patch(text,edits))"),
        ("""            return s.replace(metrics={**s.metrics,**metrics},
                             info={**s.info,'terrain_valid':metrics['terrain_valid']})

        def step""",
         """            s=s.replace(metrics={**s.metrics,**metrics},
                        info={**s.info,'terrain_valid':metrics['terrain_valid']})
            return lm2_reset_fields(self,s)

        def step"""),
        ("        def step(self,state,action):\n            command=state.info['command']",
         "        def step(self,state,action):\n            command=state.info['command']\n            source_step=state.info['step']\n            source_clock=state.info['steps']"),
        ("""            return s.replace(metrics={**s.metrics,**metrics},
                             info={**s.info,'terrain_valid':metrics['terrain_valid']})

    return TerrainJoystick()""",
         """            s=s.replace(metrics={**s.metrics,**metrics},
                        info={**s.info,'terrain_valid':metrics['terrain_valid']})
            return lm2_step_fields(self,s,action,command,source_step,source_clock)

    return TerrainJoystick()"""),
    )
    for old,new in edits:
        raw=tools.replace(raw,old,new)
    compile(raw,"<LM2-A private constructor>","exec")
    return raw


def native_projection(name, raw, *, fixed_pose_gait=False):
    if name=="reset" and fixed_pose_gait:
        raw=tools.replace(raw,"gait_freq = jax.random.uniform(key, (1,), minval=1.25, maxval=1.5)",
                          "gait_freq = jp.full((1,), 1.375, dtype=jp.float32)")
    compile(raw,"<LM2-A joystick "+name+">","exec")
    return raw


def row_where(xp, mask, new, old):
    """Select a whole lane (never a coordinate), shape checked statically."""
    lm2.need(mask.ndim==1 and new.shape==old.shape and new.shape[:1]==mask.shape,"RESET_LANE_SHAPE")
    return xp.where(mask.reshape(mask.shape+(1,)*(new.ndim-1)),new,old)


def actual_terms(xp,e,s):
    d=s.data
    p=e._lm2_pelvis;w=e._lm2_wrist
    return a.holder_terms(xp,d.xpos[p],d.xmat[p],d.xpos[w],d.xmat[w],
                          e._lm2_pad_top,e._lm2_targets,d.qfrc_actuator[6:35],e._lm2_caps)


def signed_force_ok(xp, applied, limits, limited):
    tol=xp.maximum(.001,1e-5*xp.max(xp.abs(limits),axis=-1))
    return xp.all(xp.isfinite(applied)&(~limited|((applied>=limits[:,0]-tol)&(applied<=limits[:,1]+tol))))


def finite_tree(jax,xp,tree):
    good=xp.asarray(True)
    for leaf in jax.tree_util.tree_leaves(tree):
        good=good&xp.all(xp.isfinite(leaf))
    return good


CONTACT_FIELDS=("iarl_pre_valid","iarl_post_valid","r12_bad")


def require_r38_contact_mode(e):
    # PTRRedHeldCoverageJoystick enables R12 and leaves R11 disabled.
    # CoverageJoystick's constructor explicitly forbids both at once.
    lm2.need(e._r11 is False and e._r12 is True and e._r12_red_timing is True,
             "A_R38_CONTACT_MODE")


def require_contact_schema(info):
    # Static dict keys/shapes: valid at reset and during JAX tracing.
    # Never supply a synthetic zero for an absent required source field.
    lm2.need(all(k in info and info[k].shape==() for k in CONTACT_FIELDS)
             and "r11_bad" not in info,"A_R38_CONTACT_SCHEMA")


def fields(jax,xp,e,s,action=None,command=None,source_step=None,source_clock=None):
    """Measure only the retained physical state before external AutoReset."""
    d=s.data;i=s.info
    require_contact_schema(i)
    terms=actual_terms(xp,e,s)
    before=s.reward
    profile=getattr(e,"_lm2_reward_profile",a.REWARD_PROFILE_LEGACY)
    revision=profile==a.REWARD_PROFILE_HELD
    lm2.need(profile in (a.REWARD_PROFILE_LEGACY,a.REWARD_PROFILE_HELD),"A_REWARD_PROFILE")
    revision_extra={}
    history_ok=xp.asarray(True)
    if revision:
        # The pinned Joystick.step stores old last_act in last_last_act before
        # returning. FullEpisodeAutoReset restores both histories, so no
        # cross-episode target-rate penalty. At reset no reward is charged.
        lm2.need(all(k in i and i[k].shape==(29,) for k in ("last_act","last_last_act")),
                 "A_REWARD_V2_HISTORY")
        current=i["last_act"] if action is None else action
        previous=i["last_last_act"]
        history_ok=xp.all(i["last_act"]==current)
        history_ok &= xp.all(xp.isfinite(previous)&(xp.abs(previous)<=1.000001))
        if action is None:
            history_ok &= xp.all(current==0)&xp.all(previous==0)
        # A reset history of zero is a placeholder, not a delivered target.
        # In particular, don't punish the first IK-consistent command after
        # a pose-seeded reset. Use episode clock, not the command-refresh clock.
        rate_previous=current if action is None else xp.where(source_clock==0,current,previous)
        raw,side=a.reward_revision_terms(xp,terms["holder_error_m"],
            terms["orientation_reward"],terms["torque_cost"],d.qpos,d.qvel,
            e._lm2_pose,current,rate_previous)
        parts=a.reward_revision_parts(raw)
        if action is None:
            parts={k:xp.zeros_like(before) for k in parts}
        # Keep the common position/rotation/torque score semantics explicit.
        terms={**terms,"position_reward":raw["position"]}
        revision_extra=dict(lm2_v2_left_posture=side[0],lm2_v2_right_posture=side[1],
                            lm2_v2_arm_target_rate=raw["arm_target_rate"],
                            lm2_v2_arm_velocity=raw["arm_velocity"],
                            **{"lm2_v2_reward_"+k:v for k,v in parts.items()})
        delta=sum(parts.values())
    else:
        delta=a.shaping_delta(terms) if action is not None else xp.zeros_like(before)
    force=signed_force_ok(xp,d.qfrc_actuator[6:35],e._lm2_caps,xp.ones((29,),bool))
    force &= signed_force_ok(xp,d.actuator_force,e._lm2_act_caps,e._lm2_act_limited)
    external=xp.all(d.xfrc_applied==0)&xp.all(d.qfrc_applied==0)
    push=xp.all(i["push"]==0)&(i["m463_event"]==0)
    penetration=s.metrics["terrain_min_plane_dist"]>=-.08
    finite=(s.metrics["terrain_valid"]==1)&finite_tree(jax,xp,(terms,before,delta,revision_extra,d.qfrc_actuator[6:35],d.xmat,d.xpos))
    terminal=s.done!=0
    cmd=i["command"] if action is None else command
    cmd_id=xp.argmin(xp.sum(xp.abs(e._lm2_commands-cmd),axis=-1))
    command_ok=xp.all(cmd==e._lm2_commands[cmd_id])
    command_ok &= all_obs_command(xp,s.obs,cmd)
    command_ok &= xp.any(xp.all(i["command"]==e._lm2_commands,axis=-1))
    target_ok=history_ok;clock_ok=xp.asarray(True)
    contact_ok=xp.asarray(True)
    reset_ok=xp.asarray(True)
    if action is not None:
        target=e._default_pose+.5*action
        target_ok &= xp.all(xp.isfinite(action)&(xp.abs(action)<=1.000001))
        target_ok &= xp.all(xp.abs(d.ctrl-target)<=2e-6)&xp.all(xp.abs(i["motor_targets"]-target)<=2e-6)
        # The source observes the pre-refresh command; preserve that exact
        # behavior, including the one-control lag at step 501.
        refresh=source_step+1>500
        command_ok &= refresh|xp.all(i["command"]==cmd)
        clock_ok=(i["steps"]==source_clock)&(i["step"]==xp.where(terminal|refresh,0,source_step+1))
        contact_ok=(i["iarl_pre_valid"]==1)&(i["iarl_post_valid"]==1)&(i["r12_bad"]==0)
    else:
        reset_ok=xp.where(i["terrain_seeded_start"],
                         xp.all(d.qpos[7:]==e._lm2_pose)&xp.all(d.qvel==0),True)
    ok=finite&force&command_ok&target_ok&push&external&contact_ok&penetration&clock_ok&reset_ok
    vals=(ok,finite,force,command_ok,target_ok,push,external,contact_ok,penetration,clock_ok,
          terminal,reset_ok,i["terrain_seeded_start"],cmd_id,before,delta,
          terms["position_reward"],terms["orientation_reward"],terms["torque_cost"],
          terms["holder_error_m"][0],terms["holder_error_m"][1],
          terms["holder_world_tilt_rad"][0],terms["holder_world_tilt_rad"][1])
    out={k:xp.asarray(v,xp.float32) for k,v in zip(FIELDS,vals)}
    out.update({k:xp.asarray(v,xp.float32) for k,v in revision_extra.items()})
    # Preserve V1/R11/R12 delivered reward and add exactly one dt-scaled delta.
    return s.replace(reward=before+delta,info={**i,**out},
                     metrics={**s.metrics,**out})


def revision_reward_ok(xp, extra, reward):
    """Future pre-SGD audit for every collected V2 transition; no execution."""
    raw=dict(position=extra["lm2_position"],orientation=extra["lm2_orientation"],
             arm_posture=.5*(extra["lm2_v2_left_posture"]+extra["lm2_v2_right_posture"]),
             arm_target_rate=extra["lm2_v2_arm_target_rate"],
             arm_velocity=extra["lm2_v2_arm_velocity"],torque=extra["lm2_torque"])
    expected=a.reward_revision_parts(raw)
    ok=xp.asarray(True)
    total=xp.zeros_like(reward)
    for k,v in expected.items():
        actual=extra["lm2_v2_reward_"+k]
        ok &= xp.all(xp.isfinite(v)&xp.isfinite(actual)&(xp.abs(v-actual)<=2e-6))
        total=total+actual
    ok &= xp.all(xp.isfinite(reward)&(xp.abs(total-extra["lm2_delta"])<=2e-6))
    ok &= xp.all(xp.abs(reward-(extra["lm2_native_reward"]+total))<=2e-6)
    return ok


def all_obs_command(xp,obs,cmd):
    return xp.all(obs["state"][9:12]==cmd)&xp.all(obs["privileged_state"][9:12]==cmd)


def build(root,cfg,geometry,*,reset_kind="mixed",fixed_command=None,
          reward_profile=a.REWARD_PROFILE_LEGACY):
    """Construct object-free candidate only; caller must be an admitted worker."""
    # Historical caller defaults to V1. V2 has no approved production caller.
    reward_fields(reward_profile)
    # Direct construction outside the one-use child remains blocked.
    from . import runtime as rt
    from research.active_recovery.hard30_admission import source
    lm2.need(rt.NATIVE_AUTHORIZED and reset_kind in ("mixed","pose","nominal"),
             "A_CONSTRUCTOR_AUTHORITY")
    lm2.need(not cfg.push_config.enable and float(cfg.action_scale)==.5 and
             int(cfg.episode_length)==a.HORIZON,"A_CONFIG")
    lm2.need(fixed_command is None or tuple(fixed_command) in a.COMMANDS,"A_COMMAND")
    import jax
    import jax.numpy as jp
    pose=jp.asarray(geometry["pose_target"],jp.float32)
    lm2.need(pose.shape==(29,),"A_POSE")
    def setup(e):
        require_r38_contact_mode(e)
        m=e.mj_model
        lm2.need((m.nq,m.nv,m.nu,m.nbody)==(36,35,29,31) and m.neq==m.nmocap==0,
                 "A_UNLOADED")
        e._lm2_pose=pose
        e._lm2_reward_profile=reward_profile
        e._lm2_pelvis=m.body("pelvis").id
        e._lm2_wrist=np.array([m.body(side+"_wrist_yaw_link").id for side in ("left","right")])
        e._lm2_torso=int(np.asarray(m.site("imu_in_torso").bodyid).item())
        e._lm2_caps=jp.asarray(m.jnt_actfrcrange[1:30],jp.float32)
        e._lm2_act_caps=jp.asarray(m.actuator_forcerange,jp.float32)
        e._lm2_act_limited=jp.asarray(m.actuator_forcelimited,bool)
        lm2.need(np.all(m.jnt_actfrclimited[1:30]) and np.isfinite(m.jnt_actfrcrange[1:30]).all() and
                 np.all(m.jnt_actfrcrange[1:30,0]<0) and np.all(m.jnt_actfrcrange[1:30,1]>0),"A_CAPS")
        e._lm2_pad_top=jp.asarray(lm2.PAD_TOP,jp.float32)
        e._lm2_targets=jp.asarray([i["target_pelvis_m"] for i in geometry["ik"]],jp.float32)
        e._lm2_commands=jp.asarray(a.COMMANDS,jp.float32)
    def seed(q,v,rng):
        u=jax.random.uniform(jax.random.fold_in(rng,2602112),())
        u=jp.asarray(0. if reset_kind=="pose" else 1.,jp.float32) if reset_kind!="mixed" else u
        return a.choose_reset(jp,q,v,pose,u)
    def command(rng):
        return (a.curriculum_command(jp,jax.random.uniform(rng,())) if fixed_command is None
                else jp.asarray(fixed_command,jp.float32))
    def terminal(e,d,native):
        return a.true_terminal(jp,native(e,d),d.qpos[2],d.xmat[e._lm2_torso,2,2])
    def pose_cost(e,q):
        return jp.sum(jp.square(q[:a.LOWER_WAIST]-e._default_pose[:a.LOWER_WAIST]))
    def stand_cost(e,cmd,q):
        return jp.sum(jp.abs(q[:a.LOWER_WAIST]-e._default_pose[:a.LOWER_WAIST]))*(jp.linalg.norm(cmd)<.01)
    raw=source(root,"research/active_recovery/terrain_recovery.py",TERRAIN_BLOB)
    ns=dict(vars(tr),lm2_setup=setup,lm2_seed=seed,lm2_command=command,
            lm2_terminal=terminal,lm2_pose_cost=pose_cost,lm2_stand_cost=stand_cost,
            lm2_project=lambda n,t:native_projection(n,t,fixed_pose_gait=reset_kind=="pose"),
            lm2_reset_fields=lambda e,s:fields(jax,jp,e,s),
            lm2_step_fields=lambda e,s,u,c,k,clock:fields(jax,jp,e,s,u,c,k,clock))
    exec(compile(project_builder(tools.top_function(raw,"build_native_environment")),
                 "<LM2-A builder>","exec"),ns)
    seen=[]
    def claim(e,config):
        lm2.need(config is cfg and not seen,"A_CONSTRUCTOR_CLAIM")
        seen.append(e)
    e=ns["build_native_environment"](root,cfg,claim)
    lm2.need(seen==[e] and e.action_size==29 and e.n_substeps==10 and float(e.dt)==.02,"A_ABI")
    return e


def wrapper_type(jax,xp,base):
    """Full cache, with terminal outputs retained for the actual Brax transition."""
    def choose(mask,first,post):
        return jax.tree_util.tree_map(lambda x,y:row_where(xp,mask,x,y),first,post)

    class FullEpisodeAutoReset(base):
        def reset(self,rng):
            state=self.env.reset(rng)
            first=dict(data=state.data,obs=state.obs,metrics=dict(state.metrics),info=dict(state.info))
            return state.replace(info={**state.info,CACHE:first})

        def step(self,state,action):
            first=state.info[CACHE]
            previous_done=state.done!=0
            info={k:v for k,v in state.info.items() if k!=CACHE}
            # Terminal extras and elapsed clock survived the preceding row.
            # Erase them only now, just before the next original physics step.
            for k in TERMINAL_FIELDS:
                if k in first["info"]:
                    info[k]=choose(previous_done,first["info"][k],info[k])
            metrics={k:choose(previous_done,first["metrics"].get(k,xp.zeros_like(v)),v)
                     for k,v in state.metrics.items()}
            state=state.replace(info=info,metrics=metrics,done=xp.zeros_like(state.done))
            previous_steps=info["steps"]
            post=self.env.step(state,action)
            done=post.done!=0
            masks=a.episode_masks(xp,post.info["lm2_terminal"]!=0,previous_steps+1)
            clock=(post.info["steps"]==previous_steps+1)&(done==masks["done"])&(
                post.info["truncation"]==masks["truncation"])
            info=dict(post.info)
            info["lm2_clock_ok"]=info["lm2_clock_ok"]*clock
            info["lm2_valid"]=info["lm2_valid"]*clock
            metrics={**post.metrics,"lm2_clock_ok":info["lm2_clock_ok"],"lm2_valid":info["lm2_valid"]}
            # Every actual carry restored, except advanced RNG and row-visible
            # terminal telemetry. No additional MJX reset/physics call.
            for k,v in first["info"].items():
                if k!="rng" and k not in TERMINAL_FIELDS:
                    info[k]=choose(done,v,info[k])
            # Validate the cached reset alongside the transition that uses it.
            good=xp.where(done,first["info"]["lm2_valid"],xp.ones_like(post.done))
            info["lm2_reset_ok"]=info["lm2_reset_ok"]*good
            info["lm2_valid"]=info["lm2_valid"]*good
            metrics.update(lm2_reset_ok=info["lm2_reset_ok"],lm2_valid=info["lm2_valid"])
            return post.replace(data=choose(done,first["data"],post.data),
                                obs=choose(done,first["obs"],post.obs),
                                info={**info,CACHE:first},metrics=metrics)
    return FullEpisodeAutoReset


def wrap_environment(jax,xp,env,*,episode_length=1000,action_repeat=1,randomization_fn=None):
    lm2.need(episode_length==a.HORIZON and action_repeat==1 and randomization_fn is None,"A_WRAP")
    from brax.envs.wrappers.training import EpisodeWrapper,VmapWrapper
    from mujoco_playground._src.wrapper import Wrapper
    return wrapper_type(jax,xp,Wrapper)(EpisodeWrapper(VmapWrapper(env),episode_length,action_repeat))
