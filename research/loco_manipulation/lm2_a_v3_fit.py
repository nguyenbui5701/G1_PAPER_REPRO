"""Native V3 pilot: exact V2 physical reward, soft arm/retention objectives.

No native imports here. The admitted worker supplies the pinned native API.
All physical collection and applied optimizer attempts use the durable ledger.
"""
from __future__ import annotations

import functools
import io
import json
import math
import numpy as np

from . import lm2, interface as abi, runtime as rt, lm2_a_contract as a
from . import lm2_a_binding as b, lm2_a_collector as c, lm2_a_preflight as pre
from . import lm2_a_ppo as ppo, lm2_a_v2 as v2, lm2_a_v3_objective as obj
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
PER_ROLLOUT=obj.PASSES*ppo.M
AUX_KEYS=("ppo_loss","arm_loss","lower_loss","combined_loss","arm_left_mse","arm_right_mse",
          "diagnostic_approx_kl","diagnostic_clip_fraction","pose_rows")


def metrics_ok(m):
    return (set(AUX_KEYS)<=set(m) and all(isinstance(v,(int,float)) and math.isfinite(v) for v in m.values())
            and all(m[k]>=0 for k in ("arm_loss","lower_loss","arm_left_mse","arm_right_mse"))
            and 0<m["pose_rows"]<ppo.B and int(m["pose_rows"])==m["pose_rows"]
            and m["diagnostic_approx_kl"]>=-1e-6 and 0<=m["diagnostic_clip_fraction"]<=1
            and math.isclose(m["combined_loss"],m["ppo_loss"]+m["arm_loss"]+m["lower_loss"],rel_tol=2e-6,abs_tol=2e-6))


def update_allowed(m,gn,finite,lr):
    return (bool(finite) and metrics_ok(m) and math.isfinite(gn) and gn>=0
            and obj.MIN_LR<=lr<=obj.INITIAL_LR
            and m["diagnostic_approx_kl"]<=obj.HARD_KL)


def make_v3_kernels(api,nets,teacher_norm,teacher_actor):
    need(rt.NATIVE_AUTHORIZED,"V3_FIT_NATIVE")
    jax,xp,ox=api["jax"],api["jp"],api["optax"]
    cfg=a.ppo_kwargs()
    dist=nets.parametric_action_distribution
    stock=functools.partial(api["losses"].compute_ppo_loss,ppo_network=nets,
                           **{k:cfg[k] for k in ppo.LOSS_ARGS})
    # Optax Adam defaults as in the existing PPO route. The scalar LR is
    # applied after clipping and Adam moment normalization, without resetting
    # moments when LR changes. No extra std regularizer.
    tx=ox.chain(ox.clip_by_global_norm(cfg["max_grad_norm"]),ox.scale_by_adam())
    def mode(norm,actor,obs):
        logits=nets.policy_network.apply(norm,actor,obs)
        need(logits.shape[-1]==58,"V3_FIT_LOGITS")
        return dist.mode(logits)

    @jax.jit
    def gradient(params,norm,batch,anchor,pose,target,key):
        teacher=jax.lax.stop_gradient(mode(teacher_norm,teacher_actor,batch.observation))
        def objective(p):
            base,metrics=stock(p,norm,batch,key)
            am,side=obj.arm_loss(xp,mode(norm,p.policy,anchor),target,pose)
            lo=obj.lower_loss(xp,mode(norm,p.policy,batch.observation),teacher)
            am=obj.ARM_WEIGHT*am;lo=obj.RETENTION_WEIGHT*lo
            total=base+am+lo
            logits=nets.policy_network.apply(norm,p.policy,batch.observation)
            lp=dist.log_prob(logits,batch.extras["policy_extras"]["raw_action"])
            old=batch.extras["policy_extras"]["log_prob"]
            need(lp.shape==old.shape==batch.reward.shape,"V3_FIT_LOGPROB")
            ratio=lp-old
            return total,{**metrics,"ppo_loss":base,"arm_loss":am,"lower_loss":lo,
                          "combined_loss":total,"arm_left_mse":side[0],"arm_right_mse":side[1],
                          "diagnostic_approx_kl":xp.mean(xp.expm1(ratio)-ratio),
                          "diagnostic_clip_fraction":xp.mean(xp.abs(xp.exp(ratio)-1.)>cfg["clipping_epsilon"]),
                          "pose_rows":xp.sum(pose)}
        (value,metrics),grads=jax.value_and_grad(objective,has_aux=True)(params)
        gn=ox.global_norm(grads)
        return grads,metrics,gn,b.finite_tree(jax,xp,(value,metrics,grads,gn))

    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        delta=jax.tree_util.tree_map(lambda x:-lr*x,delta)
        p=ox.apply_updates(params,delta)
        return p,nxt,ppo.adam_counter(api,nxt),b.finite_tree(jax,xp,(delta,p,nxt))

    @jax.jit
    def anchor_mode(norm,actor,anchor):
        return mode(norm,actor,anchor)

    return dict(tx=tx,gradient=gradient,update=update,anchor_mode=anchor_mode)


def archive(slot,name,**arrays):
    buf=io.BytesIO();np.savez_compressed(buf,**arrays);raw=buf.getvalue()
    need(len(raw)<=rt.LOG_CAP,"V3_FIT_FILE_CAP")
    return dict(name=name,**terrain.write(slot/name,raw))


def permutation_ok(indices):
    return (indices.shape==(ppo.M,ppo.B) and indices.dtype==np.int32
            and np.array_equal(np.sort(indices.reshape(-1)),np.arange(ppo.N,dtype=np.int32)))


def anchor_bank(slot,obs,pose,command,target):
    abi.check_observation(obs,command)
    need(pose.shape==(ppo.N,) and np.all((pose==0)|(pose==1)) and 0<pose.sum()<ppo.N
         and target.shape==(14,) and np.isfinite(target).all(),"V3_FIT_ANCHOR")
    return archive(slot,"anchor_bank.npz",**obs,pose=pose.astype(np.uint8),
                   command=command,target=target)


def anchor_metrics(mode,pose,target):
    need(mode.shape==(ppo.N,29) and np.isfinite(mode).all() and np.all(np.abs(mode)<=1.000001),
         "V3_FIT_ANCHOR_MODE")
    loss,side=obj.arm_loss(np,mode,target,pose.astype(np.float32))
    return dict(arm_loss=float(loss),arm_left_mse=float(side[0]),arm_right_mse=float(side[1]),pose_rows=int(pose.sum()))


def anchor_review(slot,rollout,mode,pose,target):
    return dict(rollout=rollout,metrics=anchor_metrics(mode,pose,target),
                mode=archive(slot,f"anchor_mode_{rollout:02d}.npz",mode=mode))


def read_anchor(slot,rec,expected_target):
    need(rec["name"]=="anchor_bank.npz" and rec["bytes"]<=rt.LOG_CAP,"V3_FIT_BANK_NAME")
    with np.load(io.BytesIO(terrain.read_pinned(slot/rec["name"],rec)),allow_pickle=False) as z:
        need(set(z.files)==set(abi.OBS)|{"pose","command","target"},"V3_FIT_BANK_KEYS")
        obs={k:z[k] for k in abi.OBS};pose=z["pose"];command=z["command"];target=z["target"]
    abi.check_observation(obs,command)
    need(pose.dtype==np.uint8 and pose.shape==(ppo.N,) and np.all((pose==0)|(pose==1))
         and 0<pose.sum()<ppo.N and command.shape==(ppo.N,3) and target.dtype==np.float32
         and np.array_equal(target,np.asarray(expected_target,np.float32)),"V3_FIT_BANK_REPLAY")
    return obs,pose,target


def replay_anchor_review(slot,index,pose,target):
    rec=json.loads((slot/f"anchor_review_{index:02d}.json").read_bytes())
    pin=rec["mode"]
    need(rec["rollout"]==index and pin["name"]==f"anchor_mode_{index:02d}.npz"
         and pin["bytes"]<=rt.LOG_CAP,"V3_FIT_MODE_NAME")
    with np.load(io.BytesIO(terrain.read_pinned(slot/pin["name"],pin)),allow_pickle=False) as z:
        need(z.files==["mode"] and z["mode"].dtype==np.float32,"V3_FIT_MODE_KEYS")
        got=anchor_metrics(z["mode"],pose,target)
    need(got==rec["metrics"],"V3_FIT_MODE_REPLAY")
    return rec


def write_checkpoint(api,slot,norm,params,opt,local_key,reset_keys,eval_key,lr):
    steps=obj.ROLLOUTS*ppo.CAP;count=a.R38_NORMALIZER_COUNT+steps
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(ppo.adam_counter(api,opt)))==obj.ROLLOUTS*PER_ROLLOUT
         and float(jax.device_get(norm.count))==count,"V3_FIT_CHECKPOINT_COUNTER")
    payload=dict(training_state=dict(normalizer_params=norm,params=params,optimizer_state=opt,
                  env_steps=api["jp"].asarray(steps,api["jp"].int32)),
                 local_key=local_key,reset_keys=reset_keys,eval_key=eval_key,learning_rate=lr)
    need(all(np.isfinite(np.asarray(jax.device_get(x))).all() for x in jax.tree_util.tree_leaves(payload)),
         "V3_FIT_CHECKPOINT_FINITE")
    row=dict(label="V3_4",rollout=obj.ROLLOUTS,training_transitions=steps,
             adam=obj.ROLLOUTS*PER_ROLLOUT,normalizer_count=count,reset_boundary=True,
             resume_authorized=False,learning_rate=lr)
    for kind,value in (("policy",(norm,params)),("fullstate",payload)):
        name=f"{kind}_V3_4.msgpack";raw=ser.to_bytes(value)
        need(len(raw)<=rt.LOG_CAP,"V3_FIT_CHECKPOINT_CAP")
        row[kind]=dict(name=name,**terrain.write(slot/name,raw))
        terrain.exact(jax,np,value,ser.from_bytes(value,(slot/name).read_bytes()),"V3_FIT_READBACK")
    parts=rt.policy_schema((slot/row["policy"]["name"]).read_bytes(),count)
    rt.fullstate_policy((slot/row["fullstate"]["name"]).read_bytes(),parts,steps)
    terrain.record(slot/"checkpoint_V3_4.json",row)
    return row


def fit(api,plan,slot,ledger):
    need(rt.NATIVE_AUTHORIZED and plan["training_authorized"] and plan["runtime_authorized"]
         and plan["training"]["ppo"]==obj.pilot_contract()["ppo"]
         and plan["training"]["optimizer_updates_authorized"]==obj.ROLLOUTS*PER_ROLLOUT
         and not plan["matched_eval_authorized"],"V3_FIT_AUTH")
    jax,jp=api["jax"],api["jp"]
    nets,original=pre.typed_parent(api,plan)
    norm,actor,critic=original
    teacher_norm,teacher_actor=norm,actor
    params=api["losses"].PPONetworkParams(policy=actor,value=critic)
    aux=make_v3_kernels(api,nets,teacher_norm,teacher_actor)
    opt=aux["tx"].init(params)
    need(int(jax.device_get(ppo.adam_counter(api,opt)))==0,"V3_FIT_ADAM")
    terrain.record(slot/"initial.json",dict(actor_critic_normalizer_exact=True,normalizer_count=a.R38_NORMALIZER_COUNT,
                   adam=0,training_transitions=0))
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"]
         and cfg.push_config.enable and float(cfg.action_scale)==.5,"V3_FIT_CONFIG")
    cfg.push_config.enable=False
    native=b.build(rt.ROOT,cfg,plan["geometry"],reward_profile=a.REWARD_PROFILE_HELD)
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    abi.exact_array(np.asarray(native._default_pose),np.asarray(plan["geometry"]["base_default_pose"],np.float32),"V3_FIT_DEFAULT")
    need(terrain.sha(terrain.canonical(inv))==plan["prior_r2"]["pins"]["compiled_inventory.json"]["sha256"],
         "V3_FIT_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    env=b.wrap_environment(jax,jp,native)
    k=ppo.make_kernels(api,nets,env,reward_profile=a.REWARD_PROFILE_HELD)
    generated={"collector.py":c.collect_source(api["ppo_raw"],reward_profile=a.REWARD_PROFILE_HELD).encode(),
               "ppo_HELD.py":c.held_ppo_source(api["ppo_raw"],reward_profile=a.REWARD_PROFILE_HELD).encode()}
    need({name:dict(bytes=len(raw),sha256=terrain.sha(raw)) for name,raw in generated.items()}==
         plan["projection"],"V3_FIT_PROJECTION")
    for name,raw in generated.items():terrain.write(slot/name,raw)
    _,local_key=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED))
    local_key=jax.random.fold_in(local_key,0)
    local_key,key_env,eval_key=jax.random.split(local_key,3)
    reset_keys=jax.random.split(key_env,ppo.N)
    state=k["reset"](reset_keys)
    terrain.record(slot/"reset_00.json",ppo.validate_reset(api,state))
    anchor,pose=state.obs,state.info["lm2_pose_seed"]
    target=jp.asarray(plan["arm_target_action"],jp.float32)
    host=jax.device_get
    bank=anchor_bank(slot,host(anchor),np.asarray(host(pose)),np.asarray(host(state.info["command"])),np.asarray(host(target)))
    terrain.record(slot/"anchor_bank.json",bank)
    def save_anchor(rollout):
        rec=anchor_review(slot,rollout,np.asarray(host(aux["anchor_mode"](norm,params.policy,anchor))),
                          np.asarray(host(pose)),np.asarray(host(target)))
        terrain.record(slot/f"anchor_review_{rollout:02d}.json",rec)
    def policy():return norm,params.policy,params.value
    eval_compiled=None;collect_compiled=None
    def evaluate(rollout,key):
        nonlocal eval_compiled
        key,unroll=jax.random.split(key)
        if eval_compiled is None:eval_compiled=k["eval"].lower(policy(),unroll).compile()
        idx=ledger.begin("eval",rollout)
        data,boundary,init_ok=eval_compiled(policy(),unroll)
        good,report=ppo.audit_collection(api,k,data,ppo.EVAL_N,ppo.EVAL_T,slot,idx,
            boundary=boundary,init_ok=init_ok,reward_profile=a.REWARD_PROFILE_HELD,revision_audit=v2.audit_reward)
        ledger.end(idx,good,report);need(good,"V3_FIT_EVAL")
        return key
    save_anchor(0);eval_key=evaluate(0,eval_key)
    epoch_key,local_key=jax.random.split(local_key)
    key=jax.random.split(epoch_key,1)[0]
    lr=obj.INITIAL_LR
    @jax.jit
    def permute(data,key):
        indices=jax.random.permutation(key,jp.arange(ppo.N,dtype=jp.int32)).reshape(ppo.M,ppo.B)
        return jax.tree_util.tree_map(lambda x:x[indices],data),indices
    for rollout in range(1,obj.ROLLOUTS+1):
        key_sgd,key_collect,key=jax.random.split(key,3)
        if collect_compiled is None:collect_compiled=k["collect"].lower(policy(),state,key_collect).compile()
        idx=ledger.begin("collect",rollout)
        state,data=collect_compiled(policy(),state,key_collect)
        good,report=ppo.audit_collection(api,k,data,ppo.N,ppo.T,slot,idx,
            reward_profile=a.REWARD_PROFILE_HELD,revision_audit=v2.audit_reward)
        if rollout==1:
            need(all(bool(host(jp.all(data.observation[name][:,0]==anchor[name]))) for name in abi.OBS)
                 and bool(host(jp.all(data.extras["state_extras"]["lm2_pose_seed"][:,0]==pose))),
                 "V3_FIT_ANCHOR_PRESTATE")
            terrain.record(slot/"anchor_verified.json",dict(event=idx,bank=bank,first_prestate_exact=True))
        ledger.end(idx,good,report);need(good,"V3_FIT_COLLECTION")
        new_norm,ok=k["normalize"](norm,data.observation)
        need(bool(host(ok)) and float(host(new_norm.count))==a.R38_NORMALIZER_COUNT+rollout*ppo.CAP,
             "V3_FIT_NORMALIZER")
        norm=new_norm;data=ppo.loss_only_data(data)
        for pass_id in range(obj.PASSES):
            key_sgd,key_perm,key_grad=jax.random.split(key_sgd,3)
            # Single Brax-style permutation, used for both transition and
            # frozen anchor rows. Preserve its exact partition for replay.
            shuffled,indices=permute(data,key_perm)
            host_indices=np.asarray(host(indices))
            need(permutation_ok(host_indices),"V3_FIT_PERMUTATION")
            perm=archive(slot,f"permutation_{rollout:02d}_{pass_id}.npz",indices=host_indices)
            terrain.record(slot/f"permutation_{rollout:02d}_{pass_id}.json",perm)
            values=[]
            for mb in range(ppo.M):
                batch=jax.tree_util.tree_map(lambda x:x[mb],shuffled)
                ids=indices[mb]
                ref=jax.tree_util.tree_map(lambda x:x[ids],anchor)
                mask=pose[ids].astype(jp.float32)
                key_grad,key_loss=jax.random.split(key_grad)
                grads,metrics,gn,ok=aux["gradient"](params,norm,batch,ref,mask,target,key_loss)
                metrics={name:float(val) for name,val in host(metrics).items()}
                gn=float(host(gn))
                need(metrics["pose_rows"]==int(np.asarray(host(pose[ids])).sum()),"V3_FIT_POSE_ROWS")
                if not update_allowed(metrics,gn,bool(host(ok)),lr):
                    clean=lambda x:x if math.isfinite(x) else None
                    terrain.record(slot/"gradient_stop.json",dict(rollout=rollout,pass_id=pass_id,minibatch=mb,
                        learning_rate=lr,grad_norm=clean(gn),loss={name:clean(val) for name,val in metrics.items()},
                        finite=bool(host(ok)),reason="PRE_UPDATE_KL_OR_GRAD_GATE",optimizer_attempted=False))
                    raise RuntimeError("V3_FIT_PRE_UPDATE_GATE")
                idx=ledger.begin("sgd",rollout,pass_id=pass_id,minibatch=mb)
                new_p,new_opt,count,ok=aux["update"](params,opt,grads,jp.asarray(lr,jp.float32))
                count=int(host(count));good=bool(host(ok)) and count==(rollout-1)*PER_ROLLOUT+pass_id*ppo.M+mb+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=metrics,learning_rate=lr))
                need(good,"V3_FIT_UPDATE")
                params,opt=new_p,new_opt;values.append(metrics["diagnostic_approx_kl"])
            mean=float(np.mean(values));nxt=obj.next_lr(lr,mean)
            terrain.record(slot/f"lr_{rollout:02d}_{pass_id}.json",dict(rollout=rollout,pass_id=pass_id,
                           mean_kl=mean,learning_rate=lr,next_learning_rate=nxt))
            lr=nxt;del shuffled,batch,grads
        del data
        save_anchor(rollout)
        print("LM2_A_V3_ROLLOUT",rollout,f"/{obj.ROLLOUTS}","lr",lr,flush=True)
    reset_keys=jax.random.split(reset_keys[0],ppo.N)
    state=k["reset"](reset_keys)
    terrain.record(slot/"reset_04.json",ppo.validate_reset(api,state))
    eval_key=evaluate(obj.ROLLOUTS,eval_key)
    return [write_checkpoint(api,slot,norm,params,opt,local_key,reset_keys,eval_key,lr)]
