"""V4.1 C1 native kernels and bounded conditional training; historical sources untouched."""
from __future__ import annotations
import functools
import io
import math
import json
import numpy as np
from types import SimpleNamespace
from . import lm2, runtime as rt, interface as abi, lm2_a_contract as a
from . import lm2_a_v41 as v, lm2_a_binding as b, lm2_a_ppo as ppo
from . import lm2_a_preflight as pre, lm2_a_v3_fit as orig
from . import lm2_a_v3_r1_fit as oldfit, lm2_a_v3_r1_control as kl
from . import lm2_a_train as train, lm2_binding as edit
from research.active_recovery import terrain_runtime as terrain
need=lm2.need
S=v.stage("C1")
DIAG=("v4_left_wrist_tracking2","v4_right_wrist_tracking2","v4_left_wrist_force",
      "v4_right_wrist_force","v4_joint_excess","v4_ctrl_excess","v4_ankle_roll_excess",
      "v4_tracking_x2","v4_tracking_y2","v4_tracking_yaw2","v4_slip")
EXTRAS=v.EXTRAS+DIAG
AUDIT_KEYS=EXTRAS+("discount","reward")
# 8 float32 arrays x 8192 x 32 = 8 MiB before compression, below file cap.
GROUPS=tuple(AUDIT_KEYS[i:i+8] for i in range(0,len(AUDIT_KEYS),8))


from . import lm2_a_v4_fit as original
from .lm2_a_v4_fit import gae_probe,gae_ok,shape_for,physical_summary,reset,fit_authority

# Preserve the R2 kernels and dispatch gates, bind only private V4.1 globals.
for _name in ("physical_fields","bound_environment","make_kernels","reduce","probe_ok","audit","replay_collection"):
    globals()[_name]=v.clone(getattr(original,_name),globals())

_original_audit=audit
def audit(api,k,data,slot,idx,kind,boundary=None,init=True,probe=None):
    # Independent check against the actual sampled action, never the policy mean.
    extra=data.extras["state_extras"]
    mask=(np.asarray(extra["lm2_v4_preclock"])==0)&(np.asarray(extra["lm2_pose_seed"])==1)
    u=np.asarray(data.action)[...,15:]
    departure=np.where(mask,np.mean((np.asarray(v.DEFAULT)+.5*u-v.IK)**2,axis=-1),0.)
    need(np.allclose(departure,np.asarray(extra["lm2_v4_raw_departure"]),atol=2e-6,rtol=0),"V41_DEPARTURE")
    return _original_audit(api,k,data,slot,idx,kind,boundary,init,probe)

def loss_data(data):
    slim=original.loss_data(data)
    ex=slim.extras["state_extras"]
    return slim._replace(extras={**slim.extras,"state_extras":{**ex,**{
        k:data.extras["state_extras"][k] for k in v.PRE}}})

def fk_probe(api,slot):
    jax,jp=api["jax"],api["jp"]
    def loss(xp,u):
        return v.task_loss(xp,u,xp.asarray([[.03,-.02,.073]],u.dtype),
                           xp.asarray([[0.,0.,1.]],u.dtype),xp.ones((1,),u.dtype))
    x=np.linspace(-.2,.25,29)[None,:]
    g=np.array([float((loss(np,x+1e-5*u)-loss(np,x-1e-5*u))/2e-5) for u in np.eye(29)])
    val,grad=jax.jit(jax.value_and_grad(lambda u:loss(jp,u)))(jp.asarray(x,jp.float32))
    actual=np.asarray(grad)[0]
    need(abs(float(val)-loss(np,x))<2e-5 and np.allclose(actual,g,rtol=.003,atol=3e-5)
         and np.all(actual[:15]==0) and np.linalg.norm(actual[15:])>1e-5,"V41_FK_GRAD")
    terrain.record(slot/"fk_probe.json",dict(loss=float(val),max_error=float(np.max(np.abs(g-actual))),
                  grad_norm=float(np.linalg.norm(actual)),optimizer_updates=0))

def fit(api,plan,slot,ledger):
    from . import lm2_a_v41_run as route
    fit_authority(plan,route.contract())
    jax,jp,ox=api["jax"],api["jp"],api["optax"];host=jax.device_get
    fk_probe(api,slot)
    nets,(norm,actor,critic)=pre.typed_parent(api,plan)
    params=api["losses"].PPONetworkParams(policy=actor,value=critic)
    parent_norm,parent_params=norm,params
    cfg=api["locomotion"].get_default_config(api["ENV"])
    need(cfg.reward_config.to_dict()==plan["checkpoints"]["parent_reward"] and cfg.push_config.enable
         and float(cfg.action_scale)==.5 and int(cfg.episode_length)==a.HORIZON,"V4_CONFIG")
    native,env,ns=bound_environment(api,cfg,plan["geometry"])
    inv=abi.compiled_inventory(native.mj_model,plan["mechanics"])
    abi.exact_array(np.asarray(native._default_pose),np.asarray(plan["geometry"]["base_default_pose"],np.float32),"V4_DEFAULT")
    need(terrain.sha(terrain.canonical(inv))==plan["prior_r2"]["pins"]["compiled_inventory.json"]["sha256"],"V4_INVENTORY")
    terrain.record(slot/"compiled_inventory.json",inv)
    need(terrain.sha(v.collector_source(api["ppo_raw"]).encode())==plan["collector_sha256"],"V4_PROJECTION")
    k=make_kernels(api,nets,env,ns,norm,actor)
    terrain.write(slot/"collector.py",k["collector"].encode())
    opt=k["tx"].init(params)
    need(int(host(ppo.adam_counter(api,opt)))==0,"V4_FRESH_ADAM")
    target=jp.asarray(plan["arm_target_action"],jp.float32)
    policy=lambda:(norm,params.policy,params.value)
    gae=gae_probe(api);need(gae_ok(gae),"V4_GAE")
    # Preflight lifecycle: no updates, observed timeout and cache restoration.
    key=jax.random.PRNGKey(2602113);key,sub=jax.random.split(key)
    idx=ledger.begin("lifecycle",0)
    data,bd,init=k["lifecycle"](policy(),sub)
    good,rec=audit(api,k,data,slot,idx,"lifecycle",bd,bool(host(init)))
    ledger.end(idx,good,rec);need(good,"V4_LIFECYCLE");del data,bd
    key,sub,collect_key,perm_key,loss_key=jax.random.split(key,5)
    state=reset(api,k,sub);anchor,pose=state.obs,state.info["lm2_pose_seed"]
    idx=ledger.begin("preflight",0)
    state,data=k["collect"](policy(),state,collect_key)
    need(all(bool(host(jp.all(data.observation[name][:,0]==anchor[name]))) for name in abi.OBS)
         and bool(host(jp.all(data.extras["state_extras"]["lm2_pose_seed"][:,0]==pose))),"V4_PREFLIGHT_PRESTATE")
    # Before running any gradient, check actual native transition masks/reward.
    finite,reward_ok=map(bool,host(k["summary"](data)));need(finite and reward_ok,"V4_PREFLIGHT_REWARD")
    slim=loss_data(data)
    ids=jax.random.permutation(perm_key,jp.arange(ppo.N,dtype=jp.int32))[:ppo.B]
    batch=jax.tree_util.tree_map(lambda x:x[ids],slim)
    ref=jax.tree_util.tree_map(lambda x:x[ids],anchor);mask=pose[ids].astype(jp.float32)
    grads,metrics,gn,finite=k["gradient"](params,norm,batch,ref,mask,target,loss_key)
    norms,cos,recon,ok=host(k["probe"](params,norm,batch,ref,mask,target,loss_key))
    probe=dict(metrics={n:float(x) for n,x in host(metrics).items()},grad_norm=float(host(gn)),
               finite=bool(host(finite)),actor_norms=norms.tolist(),dynamic_cosines=cos.tolist(),
               gradient_reconstruction_error=float(recon),finite_components=bool(ok),
               adam=int(host(ppo.adam_counter(api,opt))),normalizer_count=int(host(norm.count)),gae=gae,
               sample=orig.archive(slot,"preflight_indices.npz",indices=np.asarray(host(ids),np.int32)))
    good,rec=audit(api,k,data,slot,idx,"preflight",probe=probe)
    ledger.end(idx,good,rec);need(good,"V4_PREFLIGHT_GATE")
    # Replay every preflight receipt BEFORE any pilot rollout or Adam.
    for row in route.schedule()[:2]:
        d=train.evpath(slot,row["index"],"dispatch");res=json.loads(train.evpath(slot,row["index"],"result").read_bytes())
        need(json.loads(d.read_bytes())==row and res["dispatch"]==terrain.receipt(d)
             and res["ok"] is True and replay_collection(slot,row,res["report"]),"V4_PREFLIGHT_REPLAY")
    terrain.exact(jax,np,(norm,params),(parent_norm,parent_params),"V4_PREFLIGHT_PARENT")
    terrain.record(slot/"preflight_pass.json",dict(status="PASS",controls=262400,optimizer_updates=0,
               receipts=[terrain.receipt(train.evpath(slot,i,"result")) for i in range(2)]))
    print("LM2_V4_PREFLIGHT_PASS",flush=True)
    del state,data,slim,batch,grads,anchor,pose,ref,mask
    # Fresh pilot key and authentic reset; do not train on preflight data.
    _,local_key=jax.random.split(jax.random.PRNGKey(a.TRAIN_SEED))
    local_key=jax.random.fold_in(local_key,0)
    local_key,key_env,eval_key=jax.random.split(local_key,3)
    reset_keys=jax.random.split(key_env,ppo.N);state=k["reset"](reset_keys)
    h=host(state.info["lm2_valid"]);need(np.all(h==1) and np.all(host(state.info["steps"])==0) and
         np.all(host(state.info["lm2_command_id"])==0) and np.all(host(state.info["truncation"])==0),"V4_PILOT_RESET")
    anchor,pose=state.obs,state.info["lm2_pose_seed"]
    bank=orig.anchor_bank(slot,host(anchor),np.asarray(host(pose)),np.asarray(host(state.info["command"])),np.asarray(host(target)))
    terrain.record(slot/"anchor_bank.json",bank)
    def save_anchor(r):
        terrain.record(slot/f"anchor_review_{r:02d}.json",orig.anchor_review(slot,r,
            np.asarray(host(k["mode"](norm,params.policy,anchor))),np.asarray(host(pose)),np.asarray(host(target))))
    def evaluate(r,key):
        key,sub=jax.random.split(key);i=ledger.begin("eval",r)
        data,bd,init=k["eval"](policy(),sub)
        good,rec=audit(api,k,data,slot,i,"eval",bd,bool(host(init)));ledger.end(i,good,rec)
        need(good,"V4_EVAL");return key
    save_anchor(0);eval_key=evaluate(0,eval_key)
    epoch_key,local_key=jax.random.split(local_key);key=jax.random.split(epoch_key,1)[0]
    lr=kl.INITIAL_LR;adam=0
    for r in range(1,5):
        key_sgd,key_collect,key=jax.random.split(key,3)
        idx=ledger.begin("collect",r);state,data=k["collect"](policy(),state,key_collect)
        good,report=audit(api,k,data,slot,idx,"collect")
        if r==1:
            need(all(bool(host(jp.all(data.observation[n][:,0]==anchor[n]))) for n in abi.OBS)
                 and bool(host(jp.all(data.extras["state_extras"]["lm2_pose_seed"][:,0]==pose))),"V4_PILOT_PRESTATE")
        ledger.end(idx,good,report);need(good,"V4_COLLECTION")
        norm_new,ok=k["normalize"](norm,data.observation)
        need(bool(host(ok)) and int(host(norm_new.count))==a.R38_NORMALIZER_COUNT+r*ppo.CAP,"V4_NORMALIZER")
        norm=norm_new;data=loss_data(data);soft=False
        for p in range(3):
            key_sgd,key_perm,key_grad=jax.random.split(key_sgd,3)
            shuffled,ids=k["permute"](data,key_perm)
            hi=np.asarray(host(ids));need(orig.permutation_ok(hi),"V4_PERM")
            terrain.record(slot/f"permutation_{r:02d}_{p}.json",orig.archive(slot,f"permutation_{r:02d}_{p}.npz",indices=hi))
            vals=[]
            for m in range(ppo.M):
                batch=jax.tree_util.tree_map(lambda x:x[m],shuffled)
                ref=jax.tree_util.tree_map(lambda x:x[ids[m]],anchor);mask=pose[ids[m]].astype(jp.float32)
                key_grad,key_loss=jax.random.split(key_grad)
                grads,metrics,gn,finite=k["gradient"](params,norm,batch,ref,mask,target,key_loss)
                metrics={n:float(x) for n,x in host(metrics).items()};gn=float(host(gn));finite=bool(host(finite))
                finite &= metrics["anchor_rows"]==int(np.asarray(host(mask)).sum())
                finite &= metrics["dynamic_rows"]==int(np.asarray(host(batch.extras["state_extras"]["lm2_v4_preclock"]>0)).sum())
                if p==0 and m==0:
                    ns_,cos_,err_,ok_=host(k["probe"](params,norm,batch,ref,mask,target,key_loss))
                    finite &= bool(ok_) and bool(err_<=1e-4*max(1.,ns_[4]))
                    terrain.record(slot/f"gradient_{r:02d}.json",dict(actor_norms=ns_.tolist(),
                        dynamic_cosines=cos_.tolist(),reconstruction_error=float(err_)))
                action,used=v.gradient_admission(metrics,gn,finite,lr)
                if action.startswith("HARD"):
                    ledger.hard_stop(metrics,gn,finite,lr);raise RuntimeError("V4_"+action)
                if action=="SOFT_STOP":
                    lr=ledger.soft_stop(metrics,gn,finite,lr);soft=True;break
                vals.append(metrics["diagnostic_approx_kl"]);nxt,mean=kl.after_update(used,vals,m==ppo.M-1)
                idx=ledger.begin("sgd",r,pass_id=p,minibatch=m)
                new_p,new_opt,count,ok=k["update"](params,opt,grads,jp.asarray(used,jp.float32))
                count=int(host(count));good=bool(host(ok)) and count==adam+1
                ledger.end(idx,good,dict(adam=count,grad_norm=gn,loss=metrics,gradient_finite=True,
                     learning_rate_before=lr,learning_rate=used,next_learning_rate=nxt,pass_mean_kl=mean))
                need(good,"V4_UPDATE");params,opt,adam,lr=new_p,new_opt,count,nxt
            del shuffled,batch,grads
            if soft:break
        del data;save_anchor(r)
        print("LM2_A_V41_C1_ROLLOUT",r,"/4","adam",adam,"lr",lr,flush=True)
    need(adam>0,"V4_NO_UPDATES")
    reset_keys=jax.random.split(reset_keys[0],ppo.N);state=k["reset"](reset_keys)
    need(np.all(host(state.info["lm2_valid"])==1) and np.all(host(state.info["steps"])==0)
         and np.all(host(state.info["lm2_command_id"])==0),"V4_FINAL_RESET")
    eval_key=evaluate(4,eval_key)
    write=v.clone(oldfit.write_checkpoint,dict(vars(oldfit),ctrl=SimpleNamespace(LABEL=route.LABEL,ATTEMPTS=96)))
    return [write(api,slot,norm,params,opt,local_key,reset_keys,eval_key,lr,adam)]
