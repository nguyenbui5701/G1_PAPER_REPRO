"""R38 V4.1 C1. Physical reward and differentiable task-space surrogate."""
from __future__ import annotations
import math
import numpy as np
from . import lm2, lm2_a_v4 as base, lm2_a_contract as a, lm2_a_binding as b
from . import lm2_a_v3_r1_control as kl, runtime as rt
from .lm2_a_v4 import stage,dense,masks,clone,command,choose_reset,STAGES,LOSS_WEIGHTS
from types import SimpleNamespace
need=lm2.need
NATIVE_GO=False
JOINT=(3.,2.5,1.,2.5,.75,1.5,.75)
PRE=tuple("v41_pre_"+k for k in ("yaw","roll","pitch","up_x","up_y","up_z"))
FK_WEIGHT=.25
# Waist followed by L/R arms. Derived from the signed G1 XML. No simulator import.
NODES=(
    (None, None, [0.0, 0.0, 1.0]),
    ('-0.0039635 0 0.044', None, [1.0, 0.0, 0.0]),
    (None, None, [0.0, 1.0, 0.0]),
    ('0.0039563 0.10022 0.24778', '0.990264 0.139201 1.38722e-05 -9.86868e-05', [0.0, 1.0, 0.0]),
    ('0 0.038 -0.013831', '0.990268 -0.139172 0 0', [1.0, 0.0, 0.0]),
    ('0 0.00624 -0.1032', None, [0.0, 0.0, 1.0]),
    ('0.015783 0 -0.080518', None, [0.0, 1.0, 0.0]),
    ('0.1 0.00188791 -0.01', None, [1.0, 0.0, 0.0]),
    ('0.038 0 0', None, [0.0, 1.0, 0.0]),
    ('0.046 0 0', None, [0.0, 0.0, 1.0]),
    ('0.0039563 -0.10021 0.24778', '0.990264 -0.139201 1.38722e-05 9.86868e-05', [0.0, 1.0, 0.0]),
    ('0 -0.038 -0.013831', '0.990268 0.139172 0 0', [1.0, 0.0, 0.0]),
    ('0 -0.00624 -0.1032', None, [0.0, 0.0, 1.0]),
    ('0.015783 0 -0.080518', None, [0.0, 1.0, 0.0]),
    ('0.1 -0.00188791 -0.01', None, [1.0, 0.0, 0.0]),
    ('0.038 0 0', None, [0.0, 1.0, 0.0]),
    ('0.046 0 0', None, [0.0, 0.0, 1.0]),
)
IK=(-0.13323357955502568, -0.03749630144914607, -0.08858251966826387, 0.3348713145544183, 0.03400500762063983, -0.2763414156331302, 0.13661066705160907, -0.1332286726583452, 0.037471195655352556, 0.08856456023877922, 0.33486240193660977, -0.03398066213199821, -0.2763402811118846, -0.13658310462369833)
DEFAULT=(0.20000000298023224, 0.20000000298023224, 0.0, 0.6000000238418579, 0.0, 0.0, 0.0, 0.20000000298023224, -0.20000000298023224, 0.0, 0.6000000238418579, 0.0, 0.0, 0.0)
TARGET=([0.3, 0.115, 0.12000000000000001], [0.3, -0.115, 0.12000000000000001])

def forward(xp,arm,waist,up):
    """Batched angles in radians, world up expressed in pelvis coordinates."""
    need(arm.shape[-1]==14 and waist.shape==up.shape==arm.shape[:-1]+(3,),"V41_FK_SHAPE")
    def link(i,angle,pos,rot):
        xyz,quat,axis=NODES[i]
        offset=lm2.vec(xyz,[0,0,0])
        fixed=lm2.quat_matrix(lm2.vec(quat,[1,0,0,0]))
        x,y,z=axis
        k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        ang=angle[...,None,None]
        mat=xp.eye(3,dtype=arm.dtype)+xp.sin(ang)*xp.asarray(k,arm.dtype)+(1-xp.cos(ang))*xp.asarray(k@k,arm.dtype)
        return pos+rot@xp.asarray(offset,arm.dtype),rot@xp.asarray(fixed,arm.dtype)@mat
    pos=xp.zeros_like(up)
    rot=xp.eye(3,dtype=arm.dtype)
    for i in range(3):pos,rot=link(i,waist[...,i],pos,rot)
    errors=[];cosines=[]
    for side in range(2):
        x,r=pos,rot
        for j in range(7):
            i=side*7+j
            x,r=link(3+i,arm[...,i],x,r)
        errors.append(x+r@xp.asarray(lm2.PAD_TOP,arm.dtype)-xp.asarray(TARGET[side],arm.dtype))
        cosines.append(xp.sum(up*r[...,2],axis=-1))
    return xp.stack(errors,-2),xp.stack(cosines,-1)

def task_loss(xp,mode,waist,up,mask):
    arm=xp.asarray(DEFAULT,mode.dtype)+.5*mode[...,15:]
    err,cos=forward(xp,arm,waist,up)
    # Bounded smooth costs. Avoid acos and sqrt at exact alignment.
    d=xp.sum(err**2,axis=-1)/.20**2
    t=xp.maximum(0.,1.-cos)/(1.-math.cos(math.pi/4))
    side=.5*(d/(1+d)+t/(1+t))
    costs=.5*xp.mean(side,-1)+.5*xp.max(side,-1)
    return xp.sum(costs*mask)/xp.maximum(1.,xp.sum(mask))

def weighted_arm(xp,mode,target,mask):
    err=(mode[...,15:]-target).reshape(mask.shape+(2,7))
    side=xp.sum(err**2*xp.asarray(JOINT,mode.dtype),-1)/sum(JOINT)
    n=xp.maximum(1.,xp.sum(mask))
    sides=xp.sum((side*mask[...,None]).reshape((-1,2)),axis=0)/n
    return xp.sum((.5*xp.mean(side,-1)+.5*xp.max(side,-1))*mask)/n,sides

WEIGHTS=dict(base.WEIGHTS,bilateral=1.,geometry=.35,posture=.8,soft_hold=.75,departure=-1.)
POS_SCALE=3./sum(w for w in WEIGHTS.values() if w>0)
HOLD_RAMP=25
RAW_FIELDS=tuple("lm2_v4_raw_"+k for k in WEIGHTS)
PART_FIELDS=tuple("lm2_v4_reward_"+k for k in WEIGHTS)
FIELDS=RAW_FIELDS+PART_FIELDS+base.AUX_FIELDS+("lm2_v4_absolute_z",)+PRE
EXTRAS=("truncation","terrain_valid")+b.FIELDS+FIELDS

def coupled(xp,p,relative,height,z,sigma):
    return (.5*dense(xp,relative,sigma)+.25*dense(xp,height,sigma)+.25*dense(xp,z,sigma))*xp.sqrt(p[...,0]*p[...,1])

def reward_terms(xp, s, error, tilt, relative_error, height_difference,
                 qpos, qvel, ik, action, previous_action, orientation, torque,
                 prev_streak, preclock, terminal, *, seeded, absolute_z, reset=False):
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
    geometry=coupled(xp,p,relative_error,height_difference,absolute_z,s["sigma_m"])
    qerr=(qpos[...,22:]-ik[15:]).reshape(shape+(2,7))
    posture=xp.exp(-xp.sum((qerr/.35)**2*xp.asarray(JOINT),axis=-1)/sum(JOINT))
    gate=xp.all((error<=s["position_m"])&(tilt<=math.radians(s["tilt_deg"])),axis=-1)
    streak=xp.where(gate & ~terminal & (not reset),xp.where(preclock==0,0,prev_streak)+1,0)
    # No action history cost on initializing state or first real control.
    rate=.5*(action[...,15:]-previous_action[...,15:])
    rate=xp.where((preclock==0)[...,None],0.,rate)
    initial=xp.asarray(DEFAULT)+.5*action[...,15:]
    departure=xp.where((preclock==0)&(seeded==1),xp.mean((initial-ik[15:])**2,axis=-1),0.)
    raw=dict(soft_hold=xp.min(side,axis=-1),departure=departure,position=xp.mean(p,axis=-1),world_tilt=xp.mean(t,axis=-1),
             bilateral=bilateral,geometry=geometry,hold=xp.minimum(streak/HOLD_RAMP,1.),
             posture=xp.mean(posture,axis=-1),orientation=orientation,
             arm_target_rate=xp.sum(rate**2,axis=-1),
             arm_velocity=xp.sum(qvel[...,21:]**2,axis=-1),torque=torque)
    parts=reward_parts(xp,raw,terminal,reset=reset)
    return raw,parts,dict(absolute_z=absolute_z,streak=streak,preclock=preclock,prev_streak=prev_streak,
                 geometry_error=relative_error,height_difference=height_difference,
                 left_posture=posture[...,0],right_posture=posture[...,1],
                 left_quality=side[...,0],right_quality=side[...,1])

def reward_parts(xp,raw,terminal,*,reset=False):
    need(set(raw)==set(WEIGHTS),"V4_REWARD_KEYS")
    return {k:a.DT*w*raw[k]*(POS_SCALE*(~terminal) if w>0 else 1.)*(not reset)
            for k,w in WEIGHTS.items()}

def aux_loss(xp, anchor_mode, anchor_pose, dynamic_mode, dynamic_valid, preclock, teacher_mode, target, context):
    """Post-tanh modes on the SAME authentic collector prestates. Fixed IK is
    a weak reference, not a dynamic inverse-dynamics solution or action override.
    IK excludes preclock zero. FK includes the initial action on both reset types.
    The frozen teacher uses ALL valid prestates and is stop-grad'd by caller.
    """
    need(dynamic_mode.shape==teacher_mode.shape and dynamic_mode.shape[-1]==29
         and dynamic_valid.shape==preclock.shape==dynamic_mode.shape[:-1],"V4_AUX_SHAPE")
    m=dynamic_valid.astype(xp.float32)
    dyn=m*(preclock>0)
    an,asides=weighted_arm(xp,anchor_mode,target,anchor_pose)
    dy,dsides=weighted_arm(xp,dynamic_mode.reshape(-1,29),target,dyn.reshape(-1))
    waist=xp.stack([context[k] for k in PRE[:3]],-1)
    up=xp.stack([context[k] for k in PRE[3:]],-1)
    fk=task_loss(xp,dynamic_mode,waist,up,m)
    low=xp.sum(xp.mean((dynamic_mode[...,:15]-teacher_mode[...,:15])**2,axis=-1)*m)/xp.maximum(xp.sum(m),1.)
    out=dict(anchor_loss=an,dynamic_loss=dy+FK_WEIGHT*fk,ik_loss=dy,fk_loss=fk,retention_loss=low,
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
                extra["lm2_valid"]==1,extra["lm2_v4_preclock"],teacher,target,extra)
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
    keys=("fk_loss","ik_loss","anchor_loss","dynamic_loss","retention_loss","anchor_rows","dynamic_rows",
          "valid_rows","aux_total","ppo_loss","combined_loss","dynamic_left","dynamic_right",
          "diagnostic_approx_kl","diagnostic_clip_fraction")
    if not (finite is True and math.isfinite(grad_norm) and grad_norm>=0 and
            all(k in metrics and math.isfinite(metrics[k]) for k in keys)):
        return "HARD_INVALID",lr
    m=metrics
    if not (0<=m["fk_loss"]<=1.00001 and m["ik_loss"]>=0 and math.isclose(m["dynamic_loss"],m["ik_loss"]+FK_WEIGHT*m["fk_loss"],abs_tol=1e-6) and 0<m["anchor_rows"]<1024 and 0<m["dynamic_rows"]<=m["valid_rows"]==1024*32 and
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
                prev,clock,i["lm2_terminal"]!=0,seeded=i["lm2_pose_seed"],absolute_z=xp.mean(xp.abs(local[:,2]-e._lm2_targets[:,2])),reset=reset)
    delta=sum(parts.values())
    fields={**{k:xp.asarray(0.,xp.float32) for k in PRE},**{"lm2_v4_raw_"+k:v for k,v in raw.items()},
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
                 geometry=coupled(xp,p,extra["lm2_v4_geometry_error"],extra["lm2_v4_height_difference"],extra["lm2_v4_absolute_z"],s["sigma_m"]),
                 soft_hold=xp.min(quality,axis=-1),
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
    ok &= xp.all(extra["lm2_v4_absolute_z"]>=0)
    ok &= xp.all(((clock==0)&(extra["lm2_pose_seed"]==1))|(raw["departure"]==0))
    ok &= xp.all(xp.abs(sum(extra[k]**2 for k in PRE[3:])-1)<1e-4)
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
    parent=ns["wrapper_type"]
    def wrapper(jax,xp,base_cls):
        class Context(parent(jax,xp,base_cls)):
            def step(self,state,action):
                # Before physics, including the authentic cached state after a timeout.
                q=state.data.qpos
                w,x,y,z=(q[:,j] for j in range(3,7))
                ctx=(q[:,19],q[:,20],q[:,21],2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y))
                post=super().step(state,action)
                return post.replace(info={**post.info,**dict(zip(PRE,ctx))})
        return Context
    ns["wrapper_type"]=wrapper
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


collector_source=clone(base.collector_source,dict(vars(base),EXTRAS=EXTRAS))
