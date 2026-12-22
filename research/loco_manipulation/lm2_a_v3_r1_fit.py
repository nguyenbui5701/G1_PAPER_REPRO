"""Native V3-R1 driver: original V3 kernels, variable SGD budget.
The previous V3 route and all environment/actor objective code are immutable.
"""
from __future__ import annotations
import numpy as np
from . import lm2, interface as abi, runtime as rt, lm2_a_contract as a
from . import lm2_a_binding as b, lm2_a_collector as c, lm2_a_preflight as pre
from . import lm2_a_ppo as ppo, lm2_a_v2 as v2, lm2_a_v3_objective as obj
from . import lm2_a_v3_r1_control as ctrl
from .lm2_a_v3_fit import make_v3_kernels, anchor_bank, anchor_review, archive, permutation_ok
from research.active_recovery import terrain_runtime as terrain

need=lm2.need

def write_checkpoint(api,slot,norm,params,opt,local_key,reset_keys,eval_key,lr,adam):
    steps=obj.ROLLOUTS*ppo.CAP;count=a.R38_NORMALIZER_COUNT+steps
    jax,ser=api["jax"],api["serialization"]
    need(int(jax.device_get(ppo.adam_counter(api,opt)))==adam and 0<=adam<=ctrl.ATTEMPTS
         and float(jax.device_get(norm.count))==count,"V3_FIT_CHECKPOINT_COUNTER")
    payload=dict(training_state=dict(normalizer_params=norm,params=params,optimizer_state=opt,
                  env_steps=api["jp"].asarray(steps,api["jp"].int32)),
                 local_key=local_key,reset_keys=reset_keys,eval_key=eval_key,learning_rate=lr)
    need(all(np.isfinite(np.asarray(jax.device_get(x))).all() for x in jax.tree_util.tree_leaves(payload)),
         "V3_FIT_CHECKPOINT_FINITE")
    row=dict(label=ctrl.LABEL,rollout=obj.ROLLOUTS,training_transitions=steps,
             adam=adam,normalizer_count=count,reset_boundary=True,
             resume_authorized=False,learning_rate=lr)
    for kind,value in (("policy",(norm,params)),("fullstate",payload)):
        name=f"{kind}_{ctrl.LABEL}.msgpack";raw=ser.to_bytes(value)
        need(len(raw)<=rt.LOG_CAP,"V3_FIT_CHECKPOINT_CAP")
        row[kind]=dict(name=name,**terrain.write(slot/name,raw))
        terrain.exact(jax,np,value,ser.from_bytes(value,(slot/name).read_bytes()),"V3_FIT_READBACK")
    parts=rt.policy_schema((slot/row["policy"]["name"]).read_bytes(),count)
    rt.fullstate_policy((slot/row["fullstate"]["name"]).read_bytes(),parts,steps)
    terrain.record(slot/f"checkpoint_{ctrl.LABEL}.json",row)
    return row


def fit(api,plan,slot,ledger):
    need(rt.NATIVE_AUTHORIZED and plan["training_authorized"] and plan["runtime_authorized"]
         and plan["training"]["schema"]==ctrl.SCHEMA
         and plan["training"]["ppo"]==ctrl.ppo_config()
         and plan["training"]["lr_policy"]==ctrl.lr_policy()
         and plan["training"]["native_controls_authorized"]==ctrl.PHYSICAL
         and plan["training"]["optimizer_updates_authorized"]==ctrl.ATTEMPTS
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
    lr=ctrl.INITIAL_LR;adam=0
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
        soft=False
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
                finite=bool(host(ok)) and metrics["pose_rows"]==int(np.asarray(host(pose[ids])).sum())
                action,used=ctrl.decision(metrics,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(metrics,gn,finite,lr)
                    raise RuntimeError("V3_R1_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(metrics,gn,finite,lr)
                    soft=True
                    print("LM2_V3_R1_SOFT_STOP",rollout,pass_id,mb,
                          "sample_kl",metrics["diagnostic_approx_kl"],"next_lr",lr,flush=True)
                    break
                # The actual update uses the LR adjusted for THIS minibatch.
                # Mean KL may raise LR only after a complete low-KL pass.
                values.append(metrics["diagnostic_approx_kl"])
                nxt,mean=ctrl.after_update(used,values,mb==ppo.M-1)
                idx=ledger.begin("sgd",rollout,pass_id=pass_id,minibatch=mb)
                new_p,new_opt,count,ok=aux["update"](params,opt,grads,jp.asarray(used,jp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=metrics,gradient_finite=True,
                    learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"V3_R1_UPDATE")
                params,opt,adam,lr=new_p,new_opt,count,nxt
            del shuffled,batch,grads
            if soft:break
        del data
        save_anchor(rollout)
        print("LM2_A_V3_R1_ROLLOUT",rollout,f"/{obj.ROLLOUTS}","adam",adam,"lr",lr,flush=True)
    reset_keys=jax.random.split(reset_keys[0],ppo.N)
    state=k["reset"](reset_keys)
    terrain.record(slot/"reset_04.json",ppo.validate_reset(api,state))
    eval_key=evaluate(obj.ROLLOUTS,eval_key)
    return [write_checkpoint(api,slot,norm,params,opt,local_key,reset_keys,eval_key,lr,adam)]
