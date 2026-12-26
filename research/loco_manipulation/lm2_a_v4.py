"""Held V4 numerical design and isolated source bindings.

No GPU import, rollout, optimizer or checkpoint write at entry. Separate native
preflight/SGD authorization required. Historical V1/V2/V3 modules unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import FunctionType, SimpleNamespace
import textwrap

import numpy as np
from . import lm2, runtime as rt, interface as abi, lm2_binding as tools
from . import lm2_a_contract as a, lm2_a_binding as b, lm2_a_collector as c
from . import lm2_a_v3_objective as obj, lm2_a_v3_r1_control as kl
from . import lm2_a_v3_r1_eval as old
from research.active_recovery import terrain_runtime as terrain

need = lm2.need
PARENT = "0d859980c56b9a5fe901fa8fc09056b19f8e2543"
TREE = "b10cd8bde2d32a5a5d8a89887621f2886f10ba4f"
EVAL_MANIFEST = "6153a383d30c7c0b8b30b8b0165b289b472bc2c4a217377e68b7adcb2c9fade3"
EVAL_PLAN = "40fcee6364b91468cc7083ecad7d09c88514bd68a40da9315d6e17ed4823690c"
PROFILE = "LM2_A_V4_HELD"
NATIVE_GO = False
# Per-stage fixed contract. No in-episode change of reward or command sampler.
# C2 introduces weight transfer with original +0.2 m/s command, no new ABI.
STAGES = (
    dict(name="C1", horizon=64, probabilities=(1.,0.,0.,0.), pose_probability=.75,
         position_m=.15, tilt_deg=30., sigma_m=.20, sigma_deg=45.),
    dict(name="C2", horizon=128, probabilities=(.75,.25,0.,0.), pose_probability=.75,
         position_m=.10, tilt_deg=20., sigma_m=.15, sigma_deg=35.),
    dict(name="C3", horizon=256, probabilities=(.25,.75,0.,0.), pose_probability=.50,
         position_m=.075, tilt_deg=15., sigma_m=.10, sigma_deg=25.),
    dict(name="C4", horizon=1000, probabilities=a.COMMAND_PROBABILITIES, pose_probability=.50,
         position_m=.05, tilt_deg=10., sigma_m=.075, sigma_deg=15.),
)
WEIGHTS = dict(position=1.5, world_tilt=1., bilateral=.75, geometry=.5,
               hold=.5, posture=.2, orientation=.2,
               arm_target_rate=-.05, arm_velocity=-.001, torque=-.05)
POS_SCALE = 3./sum(v for v in WEIGHTS.values() if v>0)
HOLD_RAMP = 10
LOSS_WEIGHTS = dict(anchor=.25, dynamic=.50, retention=1.)
RAW_FIELDS = tuple("lm2_v4_raw_"+k for k in WEIGHTS)
PART_FIELDS = tuple("lm2_v4_reward_"+k for k in WEIGHTS)
# Include side position/tilt in original FIELDS; raw geometry errors and actual
# streak/clock are sufficient to independently recompute the extra reward.
AUX_FIELDS = ("lm2_v4_streak","lm2_v4_preclock","lm2_v4_prev_streak","lm2_v4_geometry_error",
              "lm2_v4_height_difference","lm2_v4_left_posture","lm2_v4_right_posture",
              "lm2_v4_left_quality","lm2_v4_right_quality")
FIELDS = RAW_FIELDS+PART_FIELDS+AUX_FIELDS
EXTRAS = ("truncation","terrain_valid")+b.FIELDS+FIELDS

def stage(name):
    matches = [s for s in STAGES if s["name"]==name]
    need(len(matches)==1,"V4_STAGE")
    return dict(matches[0])

def dense(xp, error, sigma):
    return 1./(1.+(error/sigma)**2)

def reward_terms(xp, s, error, tilt, relative_error, height_difference,
                 qpos, qvel, ik, action, previous_action, orientation, torque,
                 prev_streak, preclock, terminal, *, reset=False):
    """Physical post-state; tilt radians, relative displacement in pelvis frame,
    height difference in world frame. Counters are per episode; no reset reward.
    All array inputs can have arbitrary common batch prefix.
    """
    shape=error.shape[:-1]
    need(error.shape==tilt.shape==shape+(2,) and qpos.shape==shape+(36,)
         and qvel.shape==shape+(35,) and ik.shape==(29,)
         and action.shape==previous_action.shape==shape+(29,)
         and all(v.shape==shape for v in (relative_error,height_difference,
                  orientation,torque,prev_streak,preclock,terminal)), "V4_REWARD_SHAPE")
    p=dense(xp,error,s["sigma_m"])
    t=dense(xp,tilt,math.radians(s["sigma_deg"]))
    side=p*t
    bilateral=.5*xp.mean(side,axis=-1)+.5*xp.min(side,axis=-1)
    geometry=.5*dense(xp,relative_error,s["sigma_m"])+.5*dense(xp,height_difference,s["sigma_m"])
    qerr=(qpos[...,22:]-ik[15:]).reshape(shape+(2,7))
    posture=xp.exp(-xp.mean((qerr/.35)**2,axis=-1))
    gate=xp.all((error<=s["position_m"])&(tilt<=math.radians(s["tilt_deg"])),axis=-1)
    streak=xp.where(gate & ~terminal & (not reset),xp.where(preclock==0,0,prev_streak)+1,0)
    # No action history cost on initializing state or first real control.
    rate=.5*(action[...,15:]-previous_action[...,15:])
    rate=xp.where((preclock==0)[...,None],0.,rate)
    raw=dict(position=xp.mean(p,axis=-1),world_tilt=xp.mean(t,axis=-1),
             bilateral=bilateral,geometry=geometry,hold=xp.minimum(streak/HOLD_RAMP,1.),
             posture=xp.mean(posture,axis=-1),orientation=orientation,
             arm_target_rate=xp.sum(rate**2,axis=-1),
             arm_velocity=xp.sum(qvel[...,21:]**2,axis=-1),torque=torque)
    parts=reward_parts(xp,raw,terminal,reset=reset)
    return raw,parts,dict(streak=streak,preclock=preclock,prev_streak=prev_streak,
                 geometry_error=relative_error,height_difference=height_difference,
                 left_posture=posture[...,0],right_posture=posture[...,1],
                 left_quality=side[...,0],right_quality=side[...,1])

def reward_parts(xp,raw,terminal,*,reset=False):
    need(set(raw)==set(WEIGHTS),"V4_REWARD_KEYS")
    return {k:a.DT*w*raw[k]*(POS_SCALE*(~terminal) if w>0 else 1.)*(not reset)
            for k,w in WEIGHTS.items()}

def command(s,xp,u):
    # Index from CDF using strictly positive intervals; no zero-probability draw.
    idx=xp.minimum(xp.sum(u>=xp.asarray(np.cumsum(s["probabilities"])[:-1])),3)
    return xp.asarray(a.COMMANDS,xp.float32)[idx]

def choose_reset(s,xp,q,v,ik,u):
    pose=u<s["pose_probability"]
    return xp.where(pose,xp.concatenate((q[:7],ik)),q),xp.where(pose,xp.zeros_like(v),v),pose

def masks(s,xp,terminal,elapsed):
    terminal=xp.asarray(terminal,dtype=bool)
    timeout=elapsed>=s["horizon"]
    return dict(done=terminal|timeout,truncation=timeout&~terminal,
                discount=xp.asarray(~(terminal|timeout),xp.float32))

def aux_loss(xp, anchor_mode, anchor_pose, dynamic_mode, dynamic_valid, preclock, teacher_mode, target):
    """Post-tanh modes on the SAME authentic collector prestates. Fixed IK is
    a weak reference, not a dynamic inverse-dynamics solution or action override.
    Dynamic arm loss is enabled also for nominal lanes, excludes preclock zero.
    The frozen teacher uses ALL valid prestates and is stop-grad'd by caller.
    """
    need(dynamic_mode.shape==teacher_mode.shape and dynamic_mode.shape[-1]==29
         and dynamic_valid.shape==preclock.shape==dynamic_mode.shape[:-1],"V4_AUX_SHAPE")
    m=dynamic_valid.astype(xp.float32)
    dyn=m*(preclock>0)
    an,asides=obj.arm_loss(xp,anchor_mode,target,anchor_pose)
    dy,dsides=obj.arm_loss(xp,dynamic_mode.reshape(-1,29),target,dyn.reshape(-1))
    low=xp.sum(xp.mean((dynamic_mode[...,:15]-teacher_mode[...,:15])**2,axis=-1)*m)/xp.maximum(xp.sum(m),1.)
    out=dict(anchor_loss=an,dynamic_loss=dy,retention_loss=low,
             anchor_rows=xp.sum(anchor_pose),dynamic_rows=xp.sum(dyn),
             valid_rows=xp.sum(m),dynamic_left=dsides[0],dynamic_right=dsides[1])
    out["aux_total"]=sum(LOSS_WEIGHTS[k]*out[k+"_loss"] for k in LOSS_WEIGHTS)
    return out

def objective(api,nets,stock,params,norm,batch,anchor,pose,target,key,teacher_norm,teacher_actor):
    """Actual Brax-shaped objective inputs; callable by future admitted gradient
    preflight. No optimizer update. stock is the pinned PPO loss partial.
    """
    jax,xp=api["jax"],api["jp"]
    dist=nets.parametric_action_distribution
    def mode(n,p,obs):
        logits=nets.policy_network.apply(n,p,obs)
        need(logits.shape[-1]==58,"V4_POLICY_LOGITS")
        return dist.mode(logits)
    base,metrics=stock(params,norm,batch,key)
    extra=batch.extras["state_extras"]
    teacher=jax.lax.stop_gradient(mode(teacher_norm,teacher_actor,batch.observation))
    student=mode(norm,params.policy,batch.observation)
    aux=aux_loss(xp,mode(norm,params.policy,anchor),pose,student,
                extra["lm2_valid"]==1,extra["lm2_v4_preclock"],teacher,target)
    logits=nets.policy_network.apply(norm,params.policy,batch.observation)
    lp=dist.log_prob(logits,batch.extras["policy_extras"]["raw_action"])
    ratio=lp-batch.extras["policy_extras"]["log_prob"]
    need(ratio.shape==batch.reward.shape,"V4_RATIO_SHAPE")
    total=base+aux["aux_total"]
    return total,{**metrics,**aux,"ppo_loss":base,"combined_loss":total,
                   "diagnostic_approx_kl":xp.mean(xp.expm1(ratio)-ratio),
                   "diagnostic_clip_fraction":xp.mean(xp.abs(xp.exp(ratio)-1.)>.2)}

def make_gradient_only(api,nets,stock,teacher_norm,teacher_actor):
    """Prepared native gradient-only kernel. No Adam or normalization update."""
    need(NATIVE_GO and rt.NATIVE_AUTHORIZED,"V4_NATIVE_PREFLIGHT_SEPARATE_GO_REQUIRED")
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    @jax.jit
    def gradient(params,norm,batch,anchor,pose,target,key):
        def loss(p):
            return objective(api,nets,stock,p,norm,batch,anchor,pose,target,key,teacher_norm,teacher_actor)
        (value,metrics),grads=jax.value_and_grad(loss,has_aux=True)(params)
        gn=ox.global_norm(grads)
        return grads,metrics,gn,b.finite_tree(jax,xp,(value,metrics,grads,gn))
    return gradient

def transition_audit(s,xp,extra,reward,discount):
    term=extra["lm2_terminal"]==1;trunc=extra["truncation"]==1
    clock=extra["lm2_v4_preclock"]
    expected=masks(s,xp,term,clock+1)
    ok=xp.all((extra["lm2_terminal"]==0)|term)&xp.all((extra["truncation"]==0)|trunc)
    ok &= xp.all(trunc==expected["truncation"])&xp.all(discount==expected["discount"])
    ok &= xp.all(extra["terrain_valid"]==1)
    return ok&reward_audit(s,xp,extra,reward)

def gradient_admission(metrics,grad_norm,finite,lr):
    """V4 loss schema, same per-minibatch KL guard as V3-R1.
    Never dispatch Adam here. Separate runtime route must enforce the receipt.
    """
    need(kl.valid_lr(lr),"V4_LR")
    keys=("anchor_loss","dynamic_loss","retention_loss","anchor_rows","dynamic_rows",
          "valid_rows","aux_total","ppo_loss","combined_loss","dynamic_left","dynamic_right",
          "diagnostic_approx_kl","diagnostic_clip_fraction")
    if not (finite is True and math.isfinite(grad_norm) and grad_norm>=0 and
            all(k in metrics and math.isfinite(metrics[k]) for k in keys)):
        return "HARD_INVALID",lr
    m=metrics
    if not (0<m["anchor_rows"]<1024 and 0<m["dynamic_rows"]<=m["valid_rows"]==1024*32 and
            all(float(m[k]).is_integer() for k in ("anchor_rows","dynamic_rows","valid_rows")) and
            all(m[k]>=0 for k in ("anchor_loss","dynamic_loss","retention_loss","dynamic_left","dynamic_right")) and
            m["diagnostic_approx_kl"]>=-1e-6 and 0<=m["diagnostic_clip_fraction"]<=1 and
            math.isclose(m["aux_total"],sum(w*m[k+"_loss"] for k,w in LOSS_WEIGHTS.items()),rel_tol=1e-6,abs_tol=1e-6) and
            math.isclose(m["combined_loss"],m["ppo_loss"]+m["aux_total"],rel_tol=1e-6,abs_tol=1e-6)):
        return "HARD_INVALID",lr
    value=m["diagnostic_approx_kl"]
    if value>kl.HARD_KL:return "HARD_KL",lr
    nxt=max(kl.MIN_LR,lr*.5) if value>kl.REDUCE_KL else lr
    return ("SOFT_STOP" if value>=kl.SOFT_KL else "UPDATE"),nxt

def occupancy_review(s,episodes):
    """Prospective intermediate-stage screen, no automatic promotion.
    Each enabled command x reset cohort needs >=4 full paired episodes.
    Score only second-half actual controls (no seeded reset credit).
    Each row: exact bool survival/retention and per-control physical metrics.
    """
    result={}
    for cmd,prob in enumerate(s["probabilities"]):
        if prob==0:continue
        for reset in ("pose","nominal"):
            rows=[r for r in episodes if r["command_id"]==cmd and r["reset_kind"]==reset]
            passes=0;all_retained=len(rows)>=4
            for r in rows:
                e=np.asarray(r["error_m"]);t=np.asarray(r["tilt_rad"])
                good=(r["survived"] is True and r["tracking_pass"] is True and
                      e.shape==t.shape==(s["horizon"],2) and np.isfinite(e).all() and
                      np.isfinite(t).all() and (e>=0).all() and (t>=0).all())
                all_retained &= good
                if not good:continue
                gate=np.all((e<=s["position_m"])&(t<=math.radians(s["tilt_deg"])),axis=-1)
                gate=gate[s["horizon"]//2:]
                segment=np.diff(np.flatnonzero(np.diff(np.r_[False,gate,False].astype(int))!=0))
                # Run lengths from alternating start/end positions.
                longest=int(segment[::2].max()) if len(segment) else 0
                passes+=int(gate.mean()>=.5 and longest>=25)
            result[str(cmd)+":"+reset]=dict(episodes=len(rows),passes=passes,
                    retained=bool(all_retained),passed=bool(all_retained and passes>=math.ceil(.8*len(rows))))
    return dict(cohorts=result,review_ready=bool(result and all(v["passed"] for v in result.values())),
                next_stage_authorized=False,scientific_acceptance=False)

def private_fields(s,jax,xp,e,state,action=None,command=None,source_step=None,source_clock=None):
    # Keep EVERY original gate/history check. Reuse the V2 fields only as source
    # measurements, then replace its delivered shaping once from native reward.
    post=b.fields(jax,xp,e,state,action,command,source_step,source_clock)
    i=post.info;d=post.data
    wrist=d.xpos[e._lm2_wrist]+d.xmat[e._lm2_wrist]@e._lm2_pad_top
    local=(wrist-d.xpos[e._lm2_pelvis])@d.xmat[e._lm2_pelvis]
    rel=xp.linalg.norm((local[0]-local[1])-(e._lm2_targets[0]-e._lm2_targets[1]))
    height=xp.abs(wrist[0,2]-wrist[1,2])
    reset=action is None
    clock=xp.asarray(0,xp.float32) if reset else xp.asarray(source_clock,xp.float32)
    prev=xp.asarray(0,xp.float32) if reset else i["lm2_v4_streak"]
    act=i["last_act"] if reset else action
    raw,parts,tele=reward_terms(xp,s,xp.stack((i["lm2_left_error"],i["lm2_right_error"])),
                xp.stack((i["lm2_left_tilt"],i["lm2_right_tilt"])),rel,height,d.qpos,d.qvel,
                e._lm2_pose,act,i["last_last_act"],i["lm2_orientation"],i["lm2_torque"],
                prev,clock,i["lm2_terminal"]!=0,reset=reset)
    delta=sum(parts.values())
    fields={**{"lm2_v4_raw_"+k:v for k,v in raw.items()},
            **{"lm2_v4_reward_"+k:v for k,v in parts.items()},
            **{"lm2_v4_"+k:v for k,v in tele.items()},
            "lm2_delta":delta,"lm2_position":raw["position"]}
    finite=b.finite_tree(jax,xp,fields)
    fields["lm2_finite"]=i["lm2_finite"]*finite
    fields["lm2_valid"]=i["lm2_valid"]*finite
    # Remove old V2 reward accounting from the V4 collector schema.
    fields={k:xp.asarray(v,xp.float32) for k,v in fields.items()}
    info={k:v for k,v in i.items() if k not in b.REVISION_FIELDS}
    met={k:v for k,v in post.metrics.items() if k not in b.REVISION_FIELDS}
    return post.replace(info={**info,**fields},metrics={**met,**fields},
                       reward=i["lm2_native_reward"]+delta)

def reward_audit(s,xp,extra,reward):
    raw={k:extra["lm2_v4_raw_"+k] for k in WEIGHTS}
    term=extra["lm2_terminal"]==1
    expected=reward_parts(xp,raw,term)
    err=xp.stack((extra["lm2_left_error"],extra["lm2_right_error"]),axis=-1)
    tilt=xp.stack((extra["lm2_left_tilt"],extra["lm2_right_tilt"]),axis=-1)
    p=dense(xp,err,s["sigma_m"]);t=dense(xp,tilt,math.radians(s["sigma_deg"]))
    quality=p*t
    clock=extra["lm2_v4_preclock"];prev=extra["lm2_v4_prev_streak"]
    streak=xp.where(xp.all((err<=s["position_m"])&(tilt<=math.radians(s["tilt_deg"])),axis=-1)&~term,
                    xp.where(clock==0,0.,prev)+1,0.)
    derived=dict(position=xp.mean(p,axis=-1),world_tilt=xp.mean(t,axis=-1),
                 bilateral=.5*xp.mean(quality,axis=-1)+.5*xp.min(quality,axis=-1),
                 geometry=.5*dense(xp,extra["lm2_v4_geometry_error"],s["sigma_m"])+
                          .5*dense(xp,extra["lm2_v4_height_difference"],s["sigma_m"]),
                 posture=.5*(extra["lm2_v4_left_posture"]+extra["lm2_v4_right_posture"]),
                 hold=xp.minimum(streak/HOLD_RAMP,1.),orientation=extra["lm2_orientation"],
                 torque=extra["lm2_torque"])
    total=xp.zeros_like(reward)
    ok=xp.all(extra["lm2_valid"]==1)&xp.all(xp.isfinite(reward))
    ok &= xp.all(xp.isfinite(err)&(err>=0))&xp.all(xp.isfinite(tilt)&(tilt>=0)&(tilt<=math.pi+1e-6))
    ok &= xp.all(xp.isfinite(clock)&(clock>=0)&(clock<s["horizon"])&(clock==xp.floor(clock)))
    ok &= xp.all(xp.isfinite(prev)&(prev>=0)&(prev<=clock)&(prev==xp.floor(prev)))
    ok &= xp.all(streak==extra["lm2_v4_streak"])
    ok &= xp.all(xp.abs(quality[...,0]-extra["lm2_v4_left_quality"])<=2e-6)
    ok &= xp.all(xp.abs(quality[...,1]-extra["lm2_v4_right_quality"])<=2e-6)
    for k in ("lm2_v4_geometry_error","lm2_v4_height_difference","lm2_v4_left_posture","lm2_v4_right_posture"):
        ok &= xp.all(xp.isfinite(extra[k])&(extra[k]>=0))
    for k,v in derived.items():ok &= xp.all(xp.abs(v-raw[k])<=2e-6)
    ok &= xp.all((clock!=0)|(raw["arm_target_rate"]==0))
    # Unroll order before shuffling. On an episode boundary previous streak is
    # zero on the next prestate, otherwise the preceding post-streak.
    if clock.ndim>=2:
        reset_next=term[...,:-1]|(extra["truncation"][...,:-1]==1)
        ok &= xp.all(clock[...,1:]==xp.where(reset_next,0.,clock[...,:-1]+1))
        ok &= xp.all(prev[...,1:]==xp.where(reset_next,0.,streak[...,:-1]))
    for k,v in expected.items():
        actual=extra["lm2_v4_reward_"+k]
        ok &= xp.all(xp.isfinite(raw[k]) & (raw[k]>=0))
        if WEIGHTS[k]>0:ok &= xp.all(raw[k]<=1.000001)
        ok &= xp.all(xp.isfinite(actual)&(xp.abs(v-actual)<=2e-6))
        total+=actual
    ok &= xp.all(xp.abs(total-extra["lm2_delta"])<=2e-6)
    ok &= xp.all(xp.abs(reward-(extra["lm2_native_reward"]+total))<=2e-6)
    return ok

def clone(fn,ns):
    return FunctionType(fn.__code__,ns,fn.__name__,fn.__defaults__,fn.__closure__)

def binding_namespace(name):
    """Isolate original builder/wrapper globals. No mutation of a or b.
    Source checked by original builder when a later native route is authorized.
    """
    s=stage(name)
    proxy=SimpleNamespace(**{k:v for k,v in vars(a).items() if not k.startswith("__")})
    proxy.HORIZON=s["horizon"]
    proxy.choose_reset=lambda xp,q,v,ik,u:choose_reset(s,xp,q,v,ik,u)
    proxy.curriculum_command=lambda xp,u:command(s,xp,u)
    proxy.episode_masks=lambda xp,term,elapsed:masks(s,xp,term,elapsed)
    ns=dict(vars(b),a=proxy,TERMINAL_FIELDS=b.TERMINAL_FIELDS|frozenset(FIELDS))
    ns["fields"]=lambda *args,**kwargs:private_fields(s,*args,**kwargs)
    for key in ("build","wrapper_type","wrap_environment"):
        fn=getattr(b,key)
        ns[key]=clone(fn,ns)
        ns[key].__kwdefaults__=fn.__kwdefaults__
    original_build=ns["build"];original_wrap=ns["wrap_environment"]
    def held_build(root,cfg,geometry,*,reset_kind="mixed",fixed_command=None):
        need(NATIVE_GO,"V4_NATIVE_PREFLIGHT_SEPARATE_GO_REQUIRED")
        return original_build(root,cfg,geometry,reset_kind=reset_kind,fixed_command=fixed_command,
                              reward_profile=a.REWARD_PROFILE_HELD)
    def held_wrap(jax,xp,env):
        need(NATIVE_GO,"V4_NATIVE_PREFLIGHT_SEPARATE_GO_REQUIRED")
        return original_wrap(jax,xp,env,episode_length=s["horizon"])
    ns.update(build=held_build,wrap_environment=held_wrap)
    return ns

def collector_source(raw):
    """Exact pinned Brax collection projection, no standalone train entry."""
    block=c.source_block(raw)
    block=tools.replace(block,"extra_fields=('truncation',),",f"extra_fields={EXTRAS!r},")
    out=("def lm2_collect(env, state, policy, key_generate_unroll, unroll_length, "
         "batch_size, num_minibatches, num_envs):\n"+
         textwrap.indent(textwrap.dedent(block),"    ")+"    return state, data\n")
    compile(out,"<V4 held collector>","exec")
    return out

def contract():
    ppo=kl.ppo_config()
    ppo["episode_length"]=stage("C1")["horizon"]
    return dict(schema=PROFILE, parent=dict(policy_sha256=a.R38_POLICY_SHA256,
                fullstate_sha256=a.R38_FULLSTATE_SHA256,normalizer_count=a.R38_NORMALIZER_COUNT,
                adam=0,teacher="frozen_R38"), geometry="unchanged_LM2_host_IK",
                curriculum=list(STAGES), initial_stage="C1", hold_ramp_controls=HOLD_RAMP,
                reward=dict(weights=WEIGHTS,positive_scale=POS_SCALE,positive_cap_per_control=.06,
                            dt=a.DT,terminal_positive_zero=True),
                loss=dict(weights=LOSS_WEIGHTS,reference="fixed_reachable_IK_on_actual_prestate",
                          dynamic_mask="valid_and_preclock_gt_zero",teacher="same_prestates_frozen_normalizer"),
                prospective_preflight=dict(controls=262144,optimizer_updates=0,gradient_only=True,
                    required_checks=["typed_R38_fresh_Adam","full_actual_transition_and_reward_audit",
                                     "observed_short_timeout_and_terminal_priority","dynamic_arm_gradient_and_teacher",
                                     "native_JAX_compile_and_GAE_timeout_semantics","per_side_tracking_and_joint_limits"],
                    lifecycle_controls_prospective=256,total_controls_prospective=262400,
                    notes="4 lanes x 64 controls lifecycle diagnostic; gradient collection alone cannot qualify timeout"),
                prospective_pilot=dict(ppo=ppo,training_transitions=1048576,internal_eval_controls=256,
                    controls_cap=1048832,optimizer_attempt_cap=96,lr=kl.lr_policy(),stage="C1"),
                evaluation=dict(old.contract(),runtime_authorized=False,matched_eval_authorized=False), curriculum_advancement=dict(rule="separate_review_no_automatic_advance",minimum_pairs_per_command_reset=4,
                                            fraction_episodes=.8,second_half_gate_fraction=.5,
                                            second_half_consecutive_controls=25,all_pairs_survive_track=True),
                runtime_authorized=False,training_authorized=False,matched_eval_authorized=False,
                native_controls_authorized=0,optimizer_updates_authorized=0,
                training_transitions=0,continuation_authorized=False)

def source_check(head):
    root=rt.ROOT
    need(rt.git(root,"symbolic-ref","--short","HEAD")==rt.BRANCH
         and rt.git(root,"rev-parse","HEAD")==head
         and rt.git(root,"rev-list","--parents","-n","1",head).split()==[head,PARENT]
         and rt.git(root,"rev-parse",PARENT+"^{tree}")==TREE
         and not rt.git(root,"--no-optional-locks","status","--porcelain","--untracked-files=no"),"V4_SOURCE")
    changed=set(rt.git(root,"diff","--name-only",PARENT,head).splitlines())
    allowed={"research/loco_manipulation/"+f for f in
             ("lm2_a_v4.py","test_lm2_a_v4.py","launch.sh","LM2_DESIGN.md")}
    need(allowed<=changed<=allowed|lm2.GOVERNANCE,"V4_SCOPE")
    for path in allowed:
        f=root/path
        need(f.is_file() and not f.is_symlink()
             and abi.blob(f.read_bytes())==rt.git(root,"rev-parse",head+":"+path),"V4_BLOB")
    return dict(head=head,tree=rt.git(root,"rev-parse",head+"^{tree}"))

def retained_eval(slot=old.SLOT):
    slot=Path(slot)
    need(slot.resolve()==slot and slot.is_dir() and not slot.is_symlink(),"V4_EVAL_SLOT")
    files=sorted(slot.iterdir())
    need(len(files)==70 and all(f.is_file() and not f.is_symlink() for f in files),"V4_EVAL_FILES")
    manifest={f.name:terrain.receipt(f) for f in files}
    need(terrain.sha(terrain.canonical(manifest))==EVAL_MANIFEST,"V4_EVAL_MANIFEST")
    plan=json.loads((slot/"plan.json").read_bytes())
    term=json.loads((slot/"terminal.json").read_bytes())
    need(manifest["plan.json"]["sha256"]==EVAL_PLAN and plan["source"]==dict(head=PARENT,tree=TREE)
         and term["plan_sha256"]==EVAL_PLAN and term["status"]=="COMPLETE_EVALUATION"
         and term["error"] is None and term["worker_rc"]==0 and term["optimizer_updates"]==0
         and term["training_transitions"]==0 and not term["continuation_authorized"],"V4_EVAL_TERMINAL")
    ledger,report=old.replay(slot,plan)
    need(ledger["complete"] and ledger["charged_controls"]==48000
         and ledger["valid_controls"]==48000 and ledger["completed_episodes"]==96
         and all(term[k]==v for k,v in ledger.items())
         and report==json.loads((slot/"evaluation.json").read_bytes())
         and report["disposition"]==term["disposition"]=="HOLD_LOCOMOTION"
         and not report["scientific_acceptance"] and not report["continuation_authorized"]
         and json.loads((slot/"worker_complete.json").read_bytes())==
             dict(status="COMPLETE_EVALUATION",evaluation=manifest["evaluation.json"],ledger=ledger),"V4_EVAL_REPLAY")
    return plan,dict(manifest_sha256=EVAL_MANIFEST,plan_sha256=EVAL_PLAN,
                     evaluation=manifest["evaluation.json"],terminal=manifest["terminal.json"],ledger=ledger,
                     summary=report["summary"],disposition=report["disposition"])

def admission(host_path,head):
    """Lab host-only plan. R38 exact live checkpoints; historical M37 receipt only."""
    rt.assert_host()
    current=source_check(head)
    previous,evidence=retained_eval()
    retained,prior=old.retained_r1()
    raw,files,_=old.historical_r1(host_path,retained,prior)
    need(previous["prior_v3_r1"]==retained and all(previous[k]==prior[k] for k in
            (*old.v3.MATERIAL_KEYS,"distribution_sources","prior_r2")),"V4_HISTORICAL_MATERIAL")
    need(terrain.sha(raw)==a.LM2_HOST_SHA256 and all((old.SLOT/k).read_bytes()==v for k,v in files.items()),
         "V4_HOST_XML")
    target=obj.target_action(previous["geometry"])
    # Inspect actual pinned Brax source for field projection. No JAX import.
    train_path=Path(previous["native_bootstrap"]["origins"]["brax"]["path"]).parent/"training/agents/ppo/train.py"
    collector=collector_source(train_path.read_bytes())
    plan=dict(source=current,contract=contract(),prior_evaluation=evidence,
              arm_target_action=target.tolist(),collector_sha256=terrain.sha(collector.encode()),
              checkpoint_validation=previous["checkpoint_validation"],
              status="HOST_V4_DESIGN_PLAN_COMPLETE",native_controls=0,optimizer_updates=0)
    rt.assert_host()
    return plan

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan",action="store_true")
    group.add_argument("--review",type=Path,help="CPU replay of retained matched slot")
    parser.add_argument("--host-plan",type=Path)
    parser.add_argument("--expected-head")
    args=parser.parse_args(argv)
    rt.assert_host()
    if args.review:
        _,evidence=retained_eval(args.review.resolve())
        print(terrain.canonical(dict(status="V4_RETAINED_REVIEW_COMPLETE",evidence=evidence,
                   contract=contract(),native_controls=0,optimizer_updates=0)).decode(),end="")
    else:
        need(args.host_plan is not None and args.expected_head is not None,"V4_PLAN_ARGS")
        plan=admission(args.host_plan,args.expected_head)
        print(terrain.canonical(dict(**plan,plan_sha256=terrain.sha(terrain.canonical(plan)))).decode(),end="")

if __name__=="__main__":main()
