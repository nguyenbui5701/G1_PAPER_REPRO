"""C1 native kernels and bounded conditional training; historical sources untouched."""
from __future__ import annotations
import functools
import io
import math
import json
import numpy as np
from types import SimpleNamespace
from . import lm2, runtime as rt, interface as abi, lm2_a_contract as a
from . import lm2_a_v4 as v, lm2_a_binding as b, lm2_a_ppo as ppo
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

def physical_fields(jax,xp,e,state,action=None,command=None,source_step=None,source_clock=None):
    post=v.private_fields(S,jax,xp,e,state,action,command,source_step,source_clock)
    d=post.data;m=post.metrics
    err=(d.qpos[7:]-d.ctrl)**2
    f=d.qfrc_actuator[6:35]
    frac=xp.abs(f)/xp.where(f>=0,e._lm2_caps[:,1],-e._lm2_caps[:,0])
    model=e.mjx_model
    excess=xp.where(model.actuator_ctrllimited,xp.maximum(xp.maximum(
        model.actuator_ctrlrange[:,0]-d.ctrl,d.ctrl-model.actuator_ctrlrange[:,1]),0.),0.)
    # G1 lower joints: 6 per leg; exact joint/actuator mapping pinned by ABI.
    vals=(xp.mean(err[19:22]),xp.mean(err[26:29]),xp.max(frac[19:22]),xp.max(frac[26:29]),
          m["terrain_joint_excess"],m["terrain_ctrl_excess"],xp.max(excess[xp.asarray([5,11])]),
          m["terrain_tracking_x2"],m["terrain_tracking_y2"],m["terrain_tracking_yaw2"],m["terrain_slip"])
    out={k:xp.asarray(z,xp.float32) for k,z in zip(DIAG,vals)}
    finite=b.finite_tree(jax,xp,out)
    out["lm2_valid"]=post.info["lm2_valid"]*finite
    out["lm2_finite"]=post.info["lm2_finite"]*finite
    return post.replace(info={**post.info,**out},metrics={**post.metrics,**out})

def bound_environment(api,cfg,geometry):
    need(rt.NATIVE_AUTHORIZED,"V4_NATIVE")
    # Open only a private clone after worker claim. Frozen V4 design stays held.
    vs=dict(vars(v),NATIVE_GO=True,FIELDS=v.FIELDS+DIAG,
            private_fields=lambda s,*args,**kwargs:physical_fields(*args,**kwargs))
    ns=v.clone(v.binding_namespace,vs)("C1")
    # The R38 CoverageJoystick constructor pins episode_length=1000.
    # Preserve that native config; only the outer EpisodeWrapper has the
    # C1 horizon. Both namespaces still share V4 seed, command and telemetry.
    # Do not mutate the stage proxy or any historical module.
    need(int(cfg.episode_length)==a.HORIZON==1000 and ns["a"].HORIZON==S["horizon"]==64,
         "V4_R2_HORIZON_CONTRACT")
    native_a=SimpleNamespace(**vars(ns["a"]))
    native_a.HORIZON=a.HORIZON
    native_ns=dict(ns,a=native_a)
    native_build=v.clone(b.build,native_ns)
    native_build.__kwdefaults__=b.build.__kwdefaults__
    cfg.push_config.enable=False
    native=native_build(rt.ROOT,cfg,geometry,reward_profile=a.REWARD_PROFILE_HELD)
    need(int(native._config.episode_length)==1000 and int(cfg.episode_length)==1000
         and ns["a"].HORIZON==64,"V4_R2_HORIZON_POST")
    return native,ns["wrap_environment"](api["jax"],api["jp"],native),ns

def make_kernels(api,nets,env,ns,teacher_norm,teacher_actor):
    jax,jp,ox=api["jax"],api["jp"],api["optax"]
    ppo.verify_stock(api["ppo_raw"])
    text=v.collector_source(api["ppo_raw"])
    text=edit.replace(text,repr(v.EXTRAS),repr(EXTRAS))
    glob=dict(jax=jax,jnp=jp,acting=api["acting"])
    exec(compile(text,"<V4 diagnostic collector>","exec"),glob)
    collect=glob["lm2_collect"]
    inference=api["networks"].make_inference_fn(nets)
    stock=functools.partial(api["losses"].compute_ppo_loss,ppo_network=nets,
                           **{k:a.ppo_kwargs()[k] for k in ppo.LOSS_ARGS})
    vs=dict(vars(v),NATIVE_GO=True)
    grad=v.clone(v.make_gradient_only,vs)(api,nets,stock,teacher_norm,teacher_actor)
    tx=ox.chain(ox.clip_by_global_norm(1.),ox.scale_by_adam())
    boundary=v.clone(ppo.boundary_audit,dict(vars(ppo),b=SimpleNamespace(
        CACHE=b.CACHE,TERMINAL_FIELDS=ns["TERMINAL_FIELDS"])))
    @jax.jit
    def train_collect(policy,state,key):
        return collect(env,state,inference(policy,deterministic=False),key,ppo.T,ppo.B,ppo.M,ppo.N)
    def evaluation(n):
        @jax.jit
        def go(policy,key):
            state=env.reset(jax.random.split(key,n));act=inference(policy,deterministic=False)
            init=jp.all(state.info["lm2_valid"]==1)&jp.all(state.info["steps"]==0)
            def step(carry,_):
                prev,k=carry;k,sub=jax.random.split(k)
                post,row=api["acting"].actor_step(env,prev,act,sub,extra_fields=EXTRAS)
                return (post,k),(row,boundary(jax,jp,prev,post))
            _,(data,ok)=jax.lax.scan(step,(state,key),(),length=S["horizon"])
            return jax.tree_util.tree_map(lambda x:jp.swapaxes(x,0,1),data),jp.swapaxes(ok,0,1),init
        return go
    @jax.jit
    def normalize(norm,obs):
        nxt=api["running_statistics"].update(norm,obs,pmap_axis_name=None)
        ok=b.finite_tree(jax,jp,nxt)
        for x in jax.tree_util.tree_leaves(nxt.std):ok &= jp.all(x>0)
        for x in jax.tree_util.tree_leaves(nxt.summed_variance):ok &= jp.all(x>=0)
        return nxt,ok
    @jax.jit
    def update(params,opt,grads,lr):
        delta,nxt=tx.update(grads,opt)
        delta=jax.tree_util.tree_map(lambda x:-lr*x,delta)
        p=ox.apply_updates(params,delta)
        return p,nxt,ppo.adam_counter(api,nxt),b.finite_tree(jax,jp,(delta,p,nxt))
    @jax.jit
    def summarize(data):
        return b.finite_tree(jax,jp,data),v.transition_audit(S,jp,data.extras["state_extras"],data.reward,data.discount)
    @jax.jit
    def permute(data,key):
        ids=jax.random.permutation(key,jp.arange(ppo.N,dtype=jp.int32)).reshape(ppo.M,ppo.B)
        return jax.tree_util.tree_map(lambda x:x[ids],data),ids
    @jax.jit
    def mode(norm,actor,obs):
        return nets.parametric_action_distribution.mode(nets.policy_network.apply(norm,actor,obs))
    # Separate actor gradients on the same minibatch; no Adam or statistics update.
    @jax.jit
    def probe(params,norm,batch,anchor,pose,target,key):
        def calc(actor):
            p=params.replace(policy=actor) if hasattr(params,"replace") else type(params)(policy=actor,value=params.value)
            _,m=v.objective(api,nets,stock,p,norm,batch,anchor,pose,target,key,teacher_norm,teacher_actor)
            return tuple(m[n] for n in ("ppo_loss","anchor_loss","dynamic_loss","retention_loss","combined_loss"))
        # One reverse pass per objective; report geometry of actual actor gradients.
        gs=[jax.grad(lambda actor,i=i:calc(actor)[i])(params.policy) for i in range(5)]
        def dot(x,y):
            return sum(jp.sum(u*w) for u,w in zip(jax.tree_util.tree_leaves(x),jax.tree_util.tree_leaves(y)))
        norms=jp.stack([jp.sqrt(dot(g,g)) for g in gs])
        cos=jp.stack([dot(gs[2],g)/jp.maximum(norms[2]*norms[i],1e-12) for i,g in enumerate(gs)])
        recon=jax.tree_util.tree_map(lambda p,an,dy,ret,all_:p+.25*an+.5*dy+ret-all_,*gs)
        return norms,cos,ox.global_norm(recon),b.finite_tree(jax,jp,(gs,norms,cos,recon))
    return dict(collect=train_collect,eval=evaluation(2),lifecycle=evaluation(4),reset=jax.jit(env.reset),
                gradient=grad,tx=tx,update=update,normalize=normalize,summary=summarize,
                permute=permute,mode=mode,probe=probe,collector=text)

def gae_probe(api):
    # Verify the pinned stock GAE masks at a one-step timeout, terminal and
    # continuing row with identical rewards/value/bootstrap inputs.
    jax,jp=api["jax"],api["jp"]
    f=api["losses"].compute_gae
    tr=jp.asarray([[1.,0.,0.]],jp.float32);term=jp.asarray([[0.,1.,0.]],jp.float32)
    val,adv=f(truncation=tr,termination=term,rewards=jp.ones((1,3)),values=jp.full((1,3),.25),
              bootstrap_value=jp.full((3,),.5),lambda_=.95,discount=.98)
    q=v.masks(S,jp,jp.asarray([False,True,False]),jp.asarray([64,64,63]))
    return dict(values=np.asarray(jax.device_get(val)).tolist(),advantages=np.asarray(jax.device_get(adv)).tolist(),
                priority={k:np.asarray(jax.device_get(z)).tolist() for k,z in q.items()})

def gae_ok(g):
    return (g["priority"]==dict(done=[True,True,False],truncation=[True,False,False],discount=[0.,0.,1.])
       and np.allclose(g["advantages"],[[0.,.75,1.24]],atol=2e-6,rtol=0)
       and np.allclose(g["values"],[[.25,1.,1.49]],atol=2e-6,rtol=0))

def shape_for(kind):
    return (4,64) if kind=="lifecycle" else ((2,64) if kind=="eval" else (8192,32))

def physical_summary(m):
    err=np.stack([m["lm2_left_error"],m["lm2_right_error"]],-1)
    tilt=np.stack([m["lm2_left_tilt"],m["lm2_right_tilt"]],-1)
    gate=(err<=S["position_m"]).all(-1)&(tilt<=math.radians(S["tilt_deg"])).all(-1)&(m["lm2_terminal"]==0)
    return dict(holder_rmse=np.sqrt(np.mean(err**2,axis=(0,1),dtype=np.float64)).tolist(),
        world_tilt_p95_deg=np.rad2deg(np.percentile(tilt,95,axis=(0,1))).tolist(),
        bilateral_gate_controls=int(gate.sum()),settled_gate_controls=int((gate&(m["lm2_v4_preclock"]>=32)).sum()),
        max_streak=int(m["lm2_v4_streak"].max()),
        diagnostics={k:dict(mean=float(np.mean(m[k],dtype=np.float64)),maximum=float(m[k].max()),
                            p95=float(np.percentile(m[k],95))) for k in DIAG})

def reduce(m,kind,boundary=None):
    n,t=shape_for(kind)
    need(set(m)==set(AUDIT_KEYS) and all(x.shape==(n,t) and x.dtype==np.float32 and np.isfinite(x).all()
                for x in m.values()),"V4_AUDIT_SHAPE")
    summary=ppo.mask_summary({k:m[k] for k in pre.MASKS},n,t)
    ok=summary["all_valid"] and bool(v.transition_audit(S,np,m,m["reward"],m["discount"]))
    ok &= bool(np.all(m["lm2_command_id"]==0) and all(np.all(m[k]>=0) for k in DIAG))
    # Existing force/contact/penetration/target gates stay mandatory. Range
    # excess is diagnostic, not a new hard joint restriction.
    if kind in ("lifecycle","eval"):
        need(boundary is not None and boundary.shape==(n,t) and np.all((boundary==0)|(boundary==1)),"V4_BOUNDARY")
        ok &= bool(np.all(boundary==1) and np.all(np.any(m["discount"]==0,axis=1)))
    if kind=="lifecycle":
        ok &= bool(np.any((m["truncation"]==1)&(m["lm2_v4_preclock"]==63)))
    return bool(ok),summary,physical_summary(m)

def probe_ok(p):
    metrics=p["metrics"];gn=p["grad_norm"]
    norms=np.asarray(p["actor_norms"]);cos=np.asarray(p["dynamic_cosines"])
    return bool(v.gradient_admission(metrics,gn,p["finite"],kl.INITIAL_LR)[0]=="UPDATE"
        and p["finite_components"] is True and norms.shape==cos.shape==(5,)
        and np.isfinite(norms).all() and np.isfinite(cos).all()
        and np.all(norms>=0) and np.all(np.abs(cos)<=1.00001)
        and min(norms[0],norms[1],norms[2],norms[4])>1e-8 and cos[4]>0
        and metrics["retention_loss"]<=1e-8 and metrics["diagnostic_approx_kl"]<=.005
        and 0<=p["gradient_reconstruction_error"]<=1e-4*max(1.,norms[4])
        and p["adam"]==0 and p["normalizer_count"]==a.R38_NORMALIZER_COUNT
        and gae_ok(p["gae"]))

def audit(api,k,data,slot,idx,kind,boundary=None,init=True,probe=None):
    n,t=shape_for(kind)
    extra=data.extras["state_extras"]
    need(set(extra)==set(EXTRAS) and data.action.shape==(n,t,29)
         and all(set(obs)==set(abi.OBS) and all(obs[k].shape==(n,t,d) for k,d in abi.OBS.items())
                 for obs in (data.observation,data.next_observation))
         and data.extras["policy_extras"]["raw_action"].shape==(n,t,29)
         and data.extras["policy_extras"]["log_prob"].shape==(n,t),"V4_TRANSITION_ABI")
    finite,reward_ok=map(bool,api["jax"].device_get(k["summary"](data)))
    m={key:np.asarray(extra[key],dtype=np.float32) for key in EXTRAS}
    m.update(discount=np.asarray(data.discount,np.float32),reward=np.asarray(data.reward,np.float32))
    bd=None if boundary is None else np.asarray(boundary,np.uint8)
    ok,summary,physical=reduce(m,kind,bd)
    pins=[]
    for i,keys in enumerate(GROUPS):
        pins.append(orig.archive(slot,f"trace_{idx:04d}_{i:02d}.npz",**{key:m[key] for key in keys}))
    bp=None if bd is None else orig.archive(slot,f"boundary_{idx:04d}.npz",boundary=bd)
    report=dict(pins=pins,boundary=bp,summary=summary,physical=physical,finite=finite,
                reward_identity=reward_ok,init_ok=bool(init))
    if probe is not None:report["probe"]=probe
    return bool(ok and finite and reward_ok and init and (probe is None or probe_ok(probe))),report

def replay_collection(slot,row,report):
    idx=row["index"];kind=row["kind"];m={}
    need(len(report["pins"])==len(GROUPS),"V4_TRACE_GROUPS")
    for i,(pin,keys) in enumerate(zip(report["pins"],GROUPS)):
        need(pin["name"]==f"trace_{idx:04d}_{i:02d}.npz" and pin["bytes"]<=rt.LOG_CAP,"V4_TRACE_NAME")
        with np.load(io.BytesIO(terrain.read_pinned(slot/pin["name"],pin)),allow_pickle=False) as z:
            need(set(z.files)==set(keys),"V4_TRACE_KEYS");m.update({k:z[k] for k in keys})
    bd=None
    if kind in ("lifecycle","eval"):
        pin=report["boundary"];need(pin["name"]==f"boundary_{idx:04d}.npz","V4_BOUNDARY_NAME")
        with np.load(io.BytesIO(terrain.read_pinned(slot/pin["name"],pin)),allow_pickle=False) as z:
            need(z.files==["boundary"],"V4_BOUNDARY_KEYS");bd=z["boundary"]
    else:need(report["boundary"] is None,"V4_EXTRA_BOUNDARY")
    ok,summary,physical=reduce(m,kind,bd)
    need(summary==report["summary"] and physical==report["physical"] and
         all(type(report[k])==bool for k in ("finite","reward_identity","init_ok")),"V4_TRACE_REPLAY")
    if kind=="preflight":
        probe=report["probe"];pin=probe["sample"]
        need(pin["name"]=="preflight_indices.npz" and pin["bytes"]<=rt.LOG_CAP,"V4_PROBE_SAMPLE")
        with np.load(io.BytesIO(terrain.read_pinned(slot/pin["name"],pin)),allow_pickle=False) as z:
            need(z.files==["indices"],"V4_PROBE_SAMPLE_KEYS");ids=z["indices"]
        need(ids.shape==(ppo.B,) and ids.dtype==np.int32 and len(np.unique(ids))==ppo.B
             and np.all((ids>=0)&(ids<ppo.N)),"V4_PROBE_SAMPLE_DOMAIN")
        need(probe["metrics"]["anchor_rows"]==int(m["lm2_pose_seed"][ids,0].sum())
             and probe["metrics"]["dynamic_rows"]==int((m["lm2_v4_preclock"][ids]>0).sum()),
             "V4_PROBE_SAMPLE_ROWS")
        ok &= probe_ok(probe)
    else:need("probe" not in report,"V4_EXTRA_PROBE")
    return bool(ok and report["finite"] and report["reward_identity"] and report["init_ok"])

def loss_data(data):
    small=ppo.loss_only_data(data)
    extra=data.extras["state_extras"]
    return type(small)(observation=small.observation,action=small.action,reward=small.reward,
        discount=small.discount,next_observation=small.next_observation,
        extras={**small.extras,"state_extras":{**small.extras["state_extras"],
        "lm2_valid":extra["lm2_valid"],"lm2_v4_preclock":extra["lm2_v4_preclock"]}})

def reset(api,k,key):
    state=k["reset"](api["jax"].random.split(key,ppo.N))
    h=api["jax"].device_get
    pose=np.asarray(h(state.info["lm2_pose_seed"]));cmd=np.asarray(h(state.info["lm2_command_id"]))
    need(pose.shape==(ppo.N,) and np.all((pose==0)|(pose==1)) and 0<pose.sum()<ppo.N
         and cmd.shape==(ppo.N,) and np.all(cmd==0)
         and np.all(np.asarray(h(state.info["lm2_valid"]))==1)
         and np.all(np.asarray(h(state.info["steps"]))==0)
         and np.all(np.asarray(h(state.info["truncation"]))==0),"V4_RESET")
    abi.check_observation(h(state.obs),np.asarray(h(state.info["command"])))
    return state

def fit_authority(plan,expected):
    # The worker loads plan.json, in which every tuple is a JSON list. Exact
    # canonical bytes preserve all signed contract values without Python
    # container-type artifacts. No gate is weakened or skipped.
    need(rt.NATIVE_AUTHORIZED is True
         and terrain.canonical(plan["training"])==terrain.canonical(expected)
         and plan["training_authorized"] is True and plan["runtime_authorized"] is True
         and plan["matched_eval_authorized"] is False,"V4_FIT_AUTH")

def fit(api,plan,slot,ledger):
    from . import lm2_a_v4_run as route
    fit_authority(plan,route.contract())
    jax,jp,ox=api["jax"],api["jp"],api["optax"];host=jax.device_get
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
        print("LM2_A_V4_C1_ROLLOUT",r,"/4","adam",adam,"lr",lr,flush=True)
    need(adam>0,"V4_NO_UPDATES")
    reset_keys=jax.random.split(reset_keys[0],ppo.N);state=k["reset"](reset_keys)
    need(np.all(host(state.info["lm2_valid"])==1) and np.all(host(state.info["steps"])==0)
         and np.all(host(state.info["lm2_command_id"])==0),"V4_FINAL_RESET")
    eval_key=evaluate(4,eval_key)
    write=v.clone(oldfit.write_checkpoint,dict(vars(oldfit),ctrl=SimpleNamespace(LABEL=route.LABEL,ATTEMPTS=96)))
    return [write(api,slot,norm,params,opt,local_key,reset_keys,eval_key,lr,adam)]
