"""Single-GPU LM2-A continuation kernels. No runtime authority on import.

The successful R2 collector and Brax 0.12.1 loss are not modified. Split
Brax's training_step at the collection/normalizer/gradient/update boundaries
so the host can charge and validate each operation before dispatching the next.
"""
from __future__ import annotations

import functools
import io
import math
import numpy as np

from . import lm2, runtime as rt, lm2_a_contract as a, lm2_a_binding as b
from . import lm2_a_collector as c, lm2_a_preflight as pre
from research.active_recovery import terrain_runtime as terrain

need=lm2.need
N,T,B,M,E=8192,32,1024,8,5
ROLLOUTS=20
EVAL_N,EVAL_T=2,1000
UPDATES=M*E
CAP=N*T
GRAD_SHA="8f29ed21f0bc35a151fdf99a67587e1da49592c93afbd69172530bf432024d90"
STATS_SHA="f964a01caabb9b5b5259da255101cf593e4892fab0cb3fc767725640c1805958"
LOSS_ARGS=("entropy_cost","discounting","reward_scaling","gae_lambda",
           "clipping_epsilon","normalize_advantage")


def verify_stock(raw):
    """Exact source pin plus anchors for the single-device host split."""
    c.source_block(raw)
    text=raw.decode()
    for anchor in (
        "key_sgd, key_generate_unroll, new_key = jax.random.split(key, 3)",
        "key, key_perm, key_grad = jax.random.split(key, 3)",
        "key, key_loss = jax.random.split(key)",
        "x = jax.random.permutation(key_perm, x)",
        "x = jnp.reshape(x, (num_minibatches, -1) + x.shape[1:])",
        "_remove_pixels(data.observation)",
        "pmap_axis_name=_PMAP_AXIS_NAME",
        "epoch_key, local_key = jax.random.split(local_key)",
        "epoch_keys = jax.random.split(epoch_key, local_devices_to_use)",
        "lambda x, s: jax.random.split(x[0], s)",
    ):
        need(anchor in text,"PPO_STOCK_ANCHOR_"+anchor)


def optimizer(api):
    cfg=a.ppo_kwargs();ox=api["optax"]
    return ox.chain(ox.clip_by_global_norm(cfg["max_grad_norm"]),ox.adam(cfg["learning_rate"]))


def adam_counter(api,state):
    jax,ox=api["jax"],api["optax"]
    counts=[x.count for x in jax.tree_util.tree_leaves(state,
        is_leaf=lambda x:isinstance(x,ox.ScaleByAdamState)) if isinstance(x,ox.ScaleByAdamState)]
    need(len(counts)==1,"PPO_ADAM_LAYOUT")
    return counts[0]


def mask_summary(m,n,t):
    """Replay the exact R2 binary gate for either train or internal eval shape."""
    need(set(m)==set(pre.MASKS) and all(v.shape==(n,t) and np.isfinite(v).all()
         for v in m.values()),"PPO_MASK_SCHEMA")
    for k,v in m.items():
        good=((v>=0)&(v<=3)&(v==np.floor(v))) if k=="lm2_command_id" else ((v==0)|(v==1))
        need(np.all(good),"PPO_MASK_DOMAIN_"+k)
    valid=np.ones((n,t),bool)
    for k in pre.GATES+("terrain_valid",):valid &= m[k]==1
    term=m["lm2_terminal"]==1;trunc=m["truncation"]==1
    boundary=m["discount"]==0
    coherence=~(term&trunc)&(boundary==(term|trunc))
    valid &= coherence
    first=np.argwhere(~valid)
    return dict(charged_controls=n*t,all_valid=bool(valid.all()),valid_controls=int(valid.sum()),
        fault_counts={k:int(np.sum(m[k]!=1)) for k in pre.GATES+("terrain_valid",)},
        mask_faults=int(np.sum(~coherence)),first_fault=None if not len(first) else first[0].tolist(),
        true_terminals=int(term.sum()),truncations=int(trunc.sum()),reset_controls=int(boundary.sum()),
        pose_controls=int(np.sum(m["lm2_pose_seed"]==1)),
        command_controls=[int(np.sum(m["lm2_command_id"]==k)) for k in range(4)])


def boundary_audit(jax,xp,previous,post):
    """Check actual reset cache restore at a done row and next-row clock.

    Executed only in internal evaluation, without changing state/physics.
    Compare every restored info/data/obs leaf at done, except the retained
    terminal telemetry and advanced RNG, which is separately checked.
    """
    done=post.done!=0;prior_done=previous.done!=0
    first=previous.info[b.CACHE]
    def eq_rows(x,y):
        need(x.shape==y.shape and x.shape[0]==done.shape[0],"PPO_BOUNDARY_SHAPE")
        return xp.all((x==y).reshape((done.shape[0],math.prod(x.shape[1:]))),axis=1)
    carry={k:v for k,v in first["info"].items() if k!="rng" and k not in b.TERMINAL_FIELDS}
    actual={k:post.info[k] for k in carry}
    def restored(_):
        ok=xp.ones_like(done)
        observed=(post.data,post.obs,actual)
        expected=(first["data"],first["obs"],carry)
        need(jax.tree_util.tree_structure(observed)==jax.tree_util.tree_structure(expected),"PPO_BOUNDARY_TREE")
        for x,y in zip(jax.tree_util.tree_leaves(observed),jax.tree_util.tree_leaves(expected)):
            ok &= eq_rows(x,y)
        # Native RNG must advance, not revert to cached reset RNG.
        ok &= ~eq_rows(post.info["rng"],previous.info["rng"])
        ok &= ~eq_rows(post.info["rng"],first["info"]["rng"])
        return (~done)|ok
    restored_ok=jax.lax.cond(xp.any(done),restored,lambda _:xp.ones_like(done),None)
    next_ok=(~prior_done)|((post.info["steps"]==1)&(post.info["truncation"]==0))
    return restored_ok&next_ok


def make_kernels(api,nets,env,*,reward_profile=a.REWARD_PROFILE_LEGACY):
    """Construct JIT kernels in an admitted child, no dispatch on construction."""
    need(rt.NATIVE_AUTHORIZED,"PPO_NATIVE_AUTHORITY")
    jax,jp,ox=api["jax"],api["jp"],api["optax"]
    cfg=a.ppo_kwargs();verify_stock(api["ppo_raw"])
    tx=optimizer(api);inference=api["networks"].make_inference_fn(nets)
    revision=reward_profile==a.REWARD_PROFILE_HELD
    extras=("truncation","terrain_valid")+b.reward_fields(reward_profile)
    collect=c.make_collector(api["ppo_raw"],jax,jp,api["acting"],reward_profile=reward_profile)
    metric_keys=pre.METRICS+(b.REVISION_FIELDS if revision else ())
    loss=functools.partial(api["losses"].compute_ppo_loss,ppo_network=nets,
                           **{k:cfg[k] for k in LOSS_ARGS})
    # This is exactly gradients.loss_and_pgrad with no pmean: one device.
    gradfn=api["gradients"].loss_and_pgrad(loss,pmap_axis_name=None,has_aux=True)
    def check(tree):
        return b.finite_tree(jax,jp,tree)

    @jax.jit
    def train_collect(p,s,key):
        return collect(env,s,inference(p,deterministic=False),key,T,B,M,N)

    @jax.jit
    def summarize(data):
        extra=data.extras["state_extras"]
        finite=check(data)
        reward_ok=jp.all(jp.abs(data.reward-(extra["lm2_native_reward"]+extra["lm2_delta"]))<=2e-6)
        if revision:
            reward_ok &= b.revision_reward_ok(jp,extra,data.reward)
        metrics={k:jp.stack((jp.min(extra[k]),jp.mean(extra[k]),jp.max(extra[k]))) for k in metric_keys}
        return finite,reward_ok,metrics

    @jax.jit
    def normalizer(norm,obs):
        # No pixel keys in the pinned state/privileged_state ABI.
        nxt=api["running_statistics"].update(norm,obs,pmap_axis_name=None)
        ok=check(nxt)
        for x in jax.tree_util.tree_leaves(nxt.std):ok &= jp.all(x>0)
        for x in jax.tree_util.tree_leaves(nxt.summed_variance):ok &= jp.all(x>=0)
        return nxt,ok

    @jax.jit
    def shuffled(data,key_perm):
        # Exact Brax sgd_step conversion, same permutation key for every leaf.
        def convert_data(x):
            x=jax.random.permutation(key_perm,x)
            return jp.reshape(x,(M,-1)+x.shape[1:])
        return jax.tree_util.tree_map(convert_data,data)

    @jax.jit
    def gradient(params,norm,batch,key):
        (value,metrics),grads=gradfn(params,norm,batch,key)
        grad_norm=ox.global_norm(grads)
        if revision:
            # Compare current actor (including the updated normalizer) with
            # stored behavior log-prob on exactly the sampled raw actions.
            # Diagnostics only; never feed these into the loss or optimizer.
            logits=nets.policy_network.apply(norm,params.policy,batch.observation)
            lp=nets.parametric_action_distribution.log_prob(logits,batch.extras["policy_extras"]["raw_action"])
            old=batch.extras["policy_extras"]["log_prob"]
            need(lp.shape==old.shape==batch.reward.shape,"PPO_DIAGNOSTIC_ABI")
            log_ratio=lp-old
            ratio=jp.exp(log_ratio)
            metrics={**metrics,"diagnostic_approx_kl":jp.mean(jp.expm1(log_ratio)-log_ratio),
                     "diagnostic_clip_fraction":jp.mean(jp.abs(ratio-1.)>cfg["clipping_epsilon"])}
        ok=check((value,metrics,grads,grad_norm))
        if revision:
            ok &= (metrics["diagnostic_approx_kl"]>=-1e-6)&(metrics["diagnostic_clip_fraction"]>=0)&(metrics["diagnostic_clip_fraction"]<=1)
        return grads,metrics,grad_norm,ok

    @jax.jit
    def update(params,opt_state,grads):
        delta,next_opt=tx.update(grads,opt_state)
        nxt=ox.apply_updates(params,delta)
        return nxt,next_opt,adam_counter(api,next_opt),check((delta,nxt,next_opt))

    @jax.jit
    def eval_collect(p,key):
        # Same RNG and stochastic inference as Brax Evaluator; keep all
        # rows for technical audit rather than discarding post-done rows.
        s=env.reset(jax.random.split(key,EVAL_N))
        policy=inference(p,deterministic=False)
        init_ok=jp.all(s.info["lm2_valid"]==1)&jp.all(s.info["steps"]==0)
        def step(carry,_):
            previous,k=carry
            k,next_key=jax.random.split(k)
            post,row=api["acting"].actor_step(env,previous,policy,k,extra_fields=extras)
            ok=boundary_audit(jax,jp,previous,post)
            return (post,next_key),(row,ok)
        (_, _),(data,ok)=jax.lax.scan(step,(s,key),(),length=EVAL_T)
        return jax.tree_util.tree_map(lambda x:jp.swapaxes(x,0,1),data),jp.swapaxes(ok,0,1),init_ok

    return dict(collect=train_collect,summary=summarize,normalize=normalizer,
                shuffle=shuffled,gradient=gradient,update=update,eval=eval_collect,
                reset=jax.jit(env.reset))


def transition_shapes(data,n,t,*,reward_profile=a.REWARD_PROFILE_LEGACY):
    need(data.discount.shape==data.reward.shape==(n,t) and data.action.shape==(n,t,29),
         "PPO_TRANSITION_ABI")
    for obs in (data.observation,data.next_observation):
        need(set(obs)==set(rt.abi.OBS) and all(obs[k].shape==(n,t,d) for k,d in rt.abi.OBS.items()),
             "PPO_OBSERVATION_ABI")
    e=data.extras
    need(set(e["state_extras"])==set(("truncation","terrain_valid")+b.reward_fields(reward_profile)) and
         e["policy_extras"]["raw_action"].shape==(n,t,29) and
         e["policy_extras"]["log_prob"].shape==(n,t),"PPO_EXTRAS_ABI")


def audit_collection(api,kernels,data,n,t,slot,idx,*,boundary=None,init_ok=True,
                     reward_profile=a.REWARD_PROFILE_LEGACY,revision_audit=None):
    transition_shapes(data,n,t,reward_profile=reward_profile)
    finite,reward_ok,values=api["jax"].device_get(kernels["summary"](data))
    extra=data.extras["state_extras"]
    m={k:np.asarray(data.discount if k=="discount" else extra[k]) for k in pre.MASKS}
    summary=mask_summary(m,n,t)
    bits={k:v.astype(np.uint8) for k,v in m.items()}
    boundary_faults=0
    if boundary is not None:
        v=np.asarray(boundary)
        need(v.shape==(n,t) and np.all((v==0)|(v==1)),"PPO_BOUNDARY_MASK")
        bits["boundary_audit"]=v.astype(np.uint8)
        boundary_faults=int(np.sum(v!=1))
    out=io.BytesIO();np.savez_compressed(out,**bits)
    name=f"mask_{idx:04d}.npz"
    rec=terrain.write(slot/name,out.getvalue())
    report=dict(summary=summary,mask=dict(name=name,**rec),finite=bool(finite),
        reward_identity=bool(reward_ok),init_ok=bool(init_ok),boundary_faults=boundary_faults,
        metrics={k:[float(x) if np.isfinite(x) else None for x in val] for k,val in values.items()})
    if boundary is not None:
        # Match Brax EvalWrapper active episode accounting (first terminal).
        active=np.concatenate((np.ones((n,1),bool),np.cumprod(m["discount"][:,:-1],axis=1).astype(bool)),axis=1)
        reward=np.asarray(data.reward)
        report["first_episode_controls"]=active.sum(axis=1).astype(int).tolist()
        report["first_episode_reward"]=[float(x) if np.isfinite(x) else None
                                       for x in np.sum(np.where(active,reward,0),axis=1)]
    ok=summary["all_valid"] and bool(finite) and bool(reward_ok) and bool(init_ok) and boundary_faults==0
    if boundary is not None:ok &= bool(np.all(np.any(m["discount"]==0,axis=1)))
    if reward_profile==a.REWARD_PROFILE_HELD:
        need(revision_audit is not None,"PPO_V2_AUDIT")
        revision_ok,revision_report=revision_audit(slot,idx,extra,data.reward,m,is_eval=boundary is not None)
        report["revision"]=revision_report
        ok &= revision_ok
    return bool(ok),report


def validate_reset(api,s):
    host=api["jax"].device_get
    valid=np.asarray(host(s.info["lm2_valid"]))
    need(valid.shape==(N,) and np.all(valid==1) and np.all(np.asarray(host(s.info["steps"]))==0)
         and np.all(np.asarray(host(s.info["truncation"]))==0),"PPO_RESET")
    rt.abi.check_observation(host(s.obs),np.asarray(host(s.info["command"])))
    pose=np.asarray(host(s.info["lm2_pose_seed"]));cmd=np.asarray(host(s.info["lm2_command_id"]))
    need(np.all((pose==0)|(pose==1)) and 0<pose.sum()<N and set(cmd)==set(range(4)),"PPO_RESET_EXPOSURE")
    return dict(lanes=N,valid=N,pose_lanes=int(pose.sum()),
                command_lanes=[int(np.sum(cmd==i)) for i in range(4)])


def loss_only_data(data):
    """Only discard telemetry unused by pinned compute_ppo_loss, after audit."""
    return type(data)(observation=data.observation, action=data.action, reward=data.reward,
                      discount=data.discount,next_observation=data.next_observation,
                      extras={"policy_extras":data.extras["policy_extras"],
                              "state_extras":{"truncation":data.extras["state_extras"]["truncation"]}})


def write_checkpoint(api,slot,rollout,norm,params,opt_state,local_key,reset_keys,eval_key,
                     *,checkpoint_rollouts=(10,20),label_prefix="A"):
    need(rollout in checkpoint_rollouts,"PPO_CHECKPOINT_SCHEDULE")
    tag=f"{label_prefix}{rollout}"
    jax,ser=api["jax"],api["serialization"]
    count=int(jax.device_get(adam_counter(api,opt_state)))
    steps=rollout*CAP;normalizer_count=a.R38_NORMALIZER_COUNT+steps
    need(count==rollout*UPDATES and float(jax.device_get(norm.count))==normalizer_count,
         "PPO_CHECKPOINT_COUNTERS")
    pair=(norm,params)
    payload=dict(training_state=dict(normalizer_params=norm,params=params,optimizer_state=opt_state,
                 env_steps=api["jp"].asarray(steps,api["jp"].int32)),
                 local_key=local_key,reset_keys=reset_keys,eval_key=eval_key)
    for leaf in jax.tree_util.tree_leaves(payload):
        need(np.isfinite(np.asarray(jax.device_get(leaf))).all(),"PPO_CHECKPOINT_FINITE")
    records={}
    for label,obj in (("policy",pair),("fullstate",payload)):
        name=f"{label}_{tag}.msgpack";raw=ser.to_bytes(obj)
        rec=terrain.write(slot/name,raw)
        terrain.exact(jax,np,obj,ser.from_bytes(obj,(slot/name).read_bytes()),"PPO_READBACK_"+label)
        records[label]=dict(name=name,**rec)
    parts=rt.policy_schema((slot/records["policy"]["name"]).read_bytes(),normalizer_count)
    rt.fullstate_policy((slot/records["fullstate"]["name"]).read_bytes(),parts,steps)
    row=dict(label=tag,rollout=rollout,training_transitions=steps,adam=count,
             normalizer_count=normalizer_count,reset_boundary=True,resume_authorized=False,**records)
    terrain.record(slot/f"checkpoint_{tag}.json",row)
    return row


def train(api,plan,slot,ledger,*,checkpoint_rollouts=(10,20),
          label_prefix="A",reward_profile=a.REWARD_PROFILE_LEGACY,revision_audit=None):
    """Admitted worker only; all actual collection/update charges via ledger."""
    need(rt.NATIVE_AUTHORIZED and plan["training_authorized"] and plan["runtime_authorized"],"PPO_HOLD")
    revision=reward_profile==a.REWARD_PROFILE_HELD
    if revision:
        need(plan["training"]["reward"]["profile"]==reward_profile and checkpoint_rollouts==(4,)
             and label_prefix=="V2_" and revision_audit is not None
             and plan["training"]["ppo"]==dict(a.ppo_kwargs(),num_timesteps=4*CAP,num_evals=2)
             and plan["training"]["charged_controls_cap"]==4*CAP+2*EVAL_N*EVAL_T
             and plan["training"]["optimizer_attempt_cap"]==4*UPDATES,"PPO_V2_CONTRACT")
    else:
        need(reward_profile==a.REWARD_PROFILE_LEGACY and checkpoint_rollouts==(10,20)
             and label_prefix=="A" and revision_audit is None,"PPO_LEGACY_CONTRACT")
    jax,jp=api["jax"],api["jp"]
    nets,original=pre.typed_parent(api,plan)
    norm,actor,critic=original
    params=api["losses"].PPONetworkParams(policy=actor,value=critic)
    opt=c.fresh_state(jax,jp,api["optax"],api["losses"],original)
    need(int(jax.device_get(adam_counter(api,opt)))==0,"PPO_INITIAL_ADAM")
    terrain.record(slot/"initial.json",dict(actor_critic_normalizer_exact=True,
        normalizer_count=a.R38_NORMALIZER_COUNT,adam=0,training_transitions=0))
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and
         cfg.push_config.enable and float(cfg.action_scale)==.5,"PPO_ORIGINAL_CONFIG")
    cfg.push_config.enable=False
    native=b.build(rt.ROOT,cfg,plan["geometry"],reward_profile=reward_profile)
    inv=rt.abi.compiled_inventory(native.mj_model,plan["mechanics"])
    rt.abi.exact_array(np.asarray(native._default_pose),np.asarray(plan["geometry"]["base_default_pose"],np.float32),"PPO_DEFAULT")
    need(terrain.sha(terrain.canonical(inv))==plan["prior_r2"]["pins"]["compiled_inventory.json"]["sha256"],
         "PPO_R2_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    env=b.wrap_environment(jax,jp,native)
    kernels=make_kernels(api,nets,env,reward_profile=reward_profile)
    if revision:
        generated={"collector.py":c.collect_source(api["ppo_raw"],reward_profile=reward_profile).encode(),
                   "ppo_HELD.py":c.held_ppo_source(api["ppo_raw"],reward_profile=reward_profile).encode()}
        need({name:dict(bytes=len(raw),sha256=terrain.sha(raw)) for name,raw in generated.items()}==
             plan["projection"],"PPO_V2_PROJECTION")
        for name,raw in generated.items():terrain.write(slot/name,raw)
    # Mirror stock Brax single-process initial key and epoch/reset schedule.
    _,local_key=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED))
    local_key=jax.random.fold_in(local_key,0)
    local_key,key_env,eval_key=jax.random.split(local_key,3)
    reset_keys=jax.random.split(key_env,N)
    state=kernels["reset"](reset_keys)
    terrain.record(slot/"reset_00.json",validate_reset(api,state))
    def policy_tuple():return norm,params.policy,params.value

    eval_compiled=None
    collect_compiled=None
    def evaluate(rollout,key):
        nonlocal eval_compiled
        key,unroll_key=jax.random.split(key)
        if eval_compiled is None:eval_compiled=kernels["eval"].lower(policy_tuple(),unroll_key).compile()
        idx=ledger.begin("eval",rollout)
        data,boundary,init_ok=eval_compiled(policy_tuple(),unroll_key)
        good,report=audit_collection(api,kernels,data,EVAL_N,EVAL_T,slot,idx,
                                     boundary=boundary,init_ok=init_ok,reward_profile=reward_profile,revision_audit=revision_audit)
        ledger.end(idx,good,report)
        need(good,"PPO_INTERNAL_EVAL_GATE")
        return key

    eval_key=evaluate(0,eval_key)
    checkpoints=[]
    previous_rollout=0
    for end_rollout in checkpoint_rollouts:
        epoch_key,local_key=jax.random.split(local_key)
        key=jax.random.split(epoch_key,1)[0]
        for rollout in range(previous_rollout+1,end_rollout+1):
            key_sgd,key_collect,key=jax.random.split(key,3)
            if collect_compiled is None:
                collect_compiled=kernels["collect"].lower(policy_tuple(),state,key_collect).compile()
            idx=ledger.begin("collect",rollout)
            state,data=collect_compiled(policy_tuple(),state,key_collect)
            good,report=audit_collection(api,kernels,data,N,T,slot,idx,reward_profile=reward_profile,revision_audit=revision_audit)
            ledger.end(idx,good,report)
            need(good,"PPO_COLLECTION_GATE")
            # No normalizer update until the actual full collection passed.
            new_norm,ok=kernels["normalize"](norm,data.observation)
            need(bool(jax.device_get(ok)) and float(jax.device_get(new_norm.count))==
                 a.R38_NORMALIZER_COUNT+rollout*CAP,"PPO_NORMALIZER_GATE")
            norm=new_norm
            data=loss_only_data(data)
            for pass_id in range(E):
                key_sgd,key_perm,key_grad=jax.random.split(key_sgd,3)
                shuffled=kernels["shuffle"](data,key_perm)
                for mb in range(M):
                    batch=jax.tree_util.tree_map(lambda x:x[mb],shuffled)
                    key_grad,key_loss=jax.random.split(key_grad)
                    grads,metrics,gn,ok=kernels["gradient"](params,norm,batch,key_loss)
                    # Actual loss and all gradients finite BEFORE optimizer.update.
                    need(bool(jax.device_get(ok)),"PPO_GRADIENT_GATE")
                    metrics={k:float(x) for k,x in jax.device_get(metrics).items()}
                    gn=float(jax.device_get(gn))
                    idx=ledger.begin("sgd",rollout,pass_id=pass_id,minibatch=mb)
                    new_p,new_opt,count,ok=kernels["update"](params,opt,grads)
                    count=int(jax.device_get(count))
                    good=bool(jax.device_get(ok)) and count==(rollout-1)*UPDATES+pass_id*M+mb+1
                    ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=metrics))
                    need(good,"PPO_UPDATE_GATE")
                    params,opt=new_p,new_opt
                del shuffled,batch,grads
            del data
            print("LM2_A_PPO_ROLLOUT",rollout,f"/{checkpoint_rollouts[-1]}",flush=True)
        # Stock num_resets_per_eval=1 reset edge, including the final edge.
        reset_keys=jax.random.split(reset_keys[0],N)
        state=kernels["reset"](reset_keys)
        terrain.record(slot/f"reset_{rollout:02d}.json",validate_reset(api,state))
        eval_key=evaluate(rollout,eval_key)
        checkpoints.append(write_checkpoint(api,slot,rollout,norm,params,opt,local_key,reset_keys,eval_key,
                                            checkpoint_rollouts=checkpoint_rollouts,label_prefix=label_prefix))
        previous_rollout=rollout
    return checkpoints
