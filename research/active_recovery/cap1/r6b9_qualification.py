"""Held R6B9 same-state intervention, never a production or runtime entrypoint."""
from hashlib import sha256
import inspect
from pathlib import Path
import numpy as np

ID = 'H4IARL_CAP1_R6B9_NATIVE_GO'
PREFIX, TAIL, LANES = 96, 100, 128
FORK_TICKS = PREFIX + TAIL
SCOPE = dict(prefix_ticks=PREFIX, tail_ticks=TAIL, duplicate_ticks=1,
             lanes=LANES, native_steps_max=(PREFIX+2*TAIL+1)*LANES,
             constructor_calls=1, abstract_reset_traces=1, actual_resets=1,
             probe_optimizer_updates=0, ppo_optimizer_updates=0,
             normalizer_updates=0, production_committed_rollouts=0,
             watchdog_seconds=3600)
DENIALS = dict(fit_authorized=False, training_authorized=False,
               promotion_authorized=False, learning_verified=False,
               production_release_ready=False, causal_effect_verified=False)
HEAD_PIN = '0cfecfc3552a624c21c2cdc5dc8a17a10a3071d272e113fad5d7ac0f49321a37'
SCALE_PIN = 'e9b884f9a0c30d4d73c85fe437e1bc9a5855c8827de465f9e6e94a671415e02e'
FEATURES = {'velocity':(0,3),'gyro':(3,6),'gravity':(6,9),
            'joint_position':(9,38),'joint_velocity':(38,67)}


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_R6B9_'+key)


def exact(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()


def stack(rows):
    require(bool(rows) and all(set(r)==set(rows[0]) for r in rows),'ROWS')
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def unsafe(trace):
    return trace['joint']|trace['ctrl']|trace['force']|trace['foot']|trace['terminal']


def anchors(trace):
    """Fixed fork, selected from PRE-intervention history only; no future success filter."""
    n=trace['episode'].shape[1]
    require(trace['episode'].shape==(PREFIX,n),'PREFIX')
    stable=~(trace['timeout']|trace['changed']|trace['truncation']|trace['terminal']|
              (trace['motion']!=trace['actor_motion'])|(trace['motion']!=trace['motion'][0]))
    clean=stable.all(0)&~trace['boundary'][1:].any(0)
    ordinary=clean&trace['nominal'].all(0)&~trace['event'].any(0)&~unsafe(trace).any(0)
    recovery=np.zeros(n,bool)
    for i in range(n):
        events=np.flatnonzero(trace['event'][:,i])
        if not clean[i] or not trace['assigned'][0,i] or len(events)!=1:
            continue
        t=int(events[0]); elapsed=PREFIX-1-t
        recovery[i]=(0<=elapsed<100 and not trace['repeat'][t,i]
            and not unsafe(trace)[t:,i].any() and not np.any(trace['attain'][t:,i]&4)
            and (elapsed==0 or bool(trace['eligible'][t+1,i])))
    require(not np.any(ordinary&recovery),'ANCHOR_OVERLAP')
    return ordinary,recovery


def contrast(pre,post,actions,z,scale,head,predict,valid):
    """Frozen head vs measured standardized observation deltas; not physical truth/utility."""
    n=len(pre)
    for a,shape in ((pre,(n,103)),(post,(2,n,103)),(actions,(2,n,29)),(z,(n,64)),(scale,(67,))):
        require(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),'ARRAY')
    require(valid.shape==(n,) and valid.dtype==np.bool_ and np.all(scale>=1e-6)
            and np.all(np.abs(actions)<=1),'MASK_SCALE')
    require(np.array_equal(post[:,valid,9:12],np.broadcast_to(pre[valid,9:12],(2,int(valid.sum()),3))), 'COMMAND')
    d=post[:,valid]-pre[None,valid]
    t=np.concatenate((d[...,:9],d[...,12:70]),axis=-1)/scale
    p=np.stack([predict(z[valid],a[valid],head) for a in actions])
    require(p.shape==t.shape and np.isfinite(p).all() and np.isfinite(t).all(),'PREDICTION')
    out={}
    for name,(i,j) in FEATURES.items():
        measured=(t[1]-t[0])[:,i:j].astype(np.float64)
        predicted=(p[1]-p[0])[:,i:j].astype(np.float64)
        m=lambda x:float(np.mean(x)) if x.size else None
        out[name]=dict(n=int(valid.sum()),actual_rms=None if not measured.size else float(np.sqrt(np.mean(measured**2))),
            predicted_rms=None if not predicted.size else float(np.sqrt(np.mean(predicted**2))),
            zero_contrast_mse=m(measured**2),prediction_contrast_mse=m((predicted-measured)**2),
            dot_mean=m(predicted*measured))
    return out


def summarize(prefix,arms,pre,post,actions,z,scale,head,predict,read_trace,roles):
    ordinary,recovery=anchors(prefix); n=len(pre)
    require(len(arms)==2 and roles.shape==(n,) and roles.dtype==np.bool_,'ROLE')
    full=[{k:np.concatenate((prefix[k],a[k])) for k in prefix} for a in arms]
    outcomes=[read_trace(t)['lanes'] for t in full]
    require(all(len(o)==n for o in outcomes),'OUTCOME_COUNT')
    valid=np.ones(n,bool)
    for a in arms:
        require(a['episode'].shape==(TAIL,n),'TAIL')
        valid&=~(a['boundary'][0]|a['terminal'][0]|a['truncation'][0]|a['timeout'][0]|a['changed'][0]|a['event'][0])
        valid&=(a['episode'][0]==prefix['episode'][-1])&(a['motion'][0]==prefix['motion'][-1])&(a['actor_motion'][0]==a['motion'][0])
    valid&=np.all(post[:,:,9:12]==pre[None,:,9:12],axis=(0,2))
    groups={}
    for kind,mask in (('ordinary',ordinary),('recovery',recovery)):
        for motion in range(6):
            for role in (False,True):
                take=mask&(prefix['motion'][-1]==motion)&(roles==role)
                indices=np.flatnonzero(take)
                g=dict(attempted=int(take.sum()),valid_one_step=int((take&valid).sum()),
                       invalid_one_step=int((take&~valid).sum()),pairs={},nominal_full_window=[0,0],first_unsafe=[{},{}],matched_nominal_tracking=[])
                for i in indices:
                    for j,a in enumerate(arms):
                        for k in range(TAIL):
                            if a['episode'][k,i]!=prefix['episode'][-1,i] or a['boundary'][k,i]: break
                            if unsafe(a)[k,i]:
                                label='+'.join(f for f in ('joint','ctrl','force','foot','terminal') if a[f][k,i])
                                g['first_unsafe'][j][label]=g['first_unsafe'][j].get(label,0)+1; break
                            if a['timeout'][k,i] or a['changed'][k,i] or a['event'][k,i]: break
                    if kind=='recovery':
                        key=':'.join(o[i]['first_status'] for o in outcomes)
                    else:
                        statuses=[]
                        for a in arms:
                            same=a['episode'][:,i]==prefix['episode'][-1,i]
                            censored=~same|a['boundary'][:,i]|a['changed'][:,i]|a['timeout'][:,i]|a['truncation'][:,i]|a['event'][:,i]|(a['motion'][:,i]!=motion)|(a['actor_motion'][:,i]!=motion)
                            status='SAFE_WINDOW'
                            for k in range(TAIL):
                                if not same[k] or a['boundary'][k,i]: status='CENSORED'; break
                                if unsafe(a)[k,i]: status='UNSAFE'; break
                                if censored[k]: status='CENSORED'; break
                            statuses.append(status)
                        key=':'.join(statuses)
                        for j,s in enumerate(statuses): g['nominal_full_window'][j]+=int(s=='SAFE_WINDOW')
                        if all(s=='SAFE_WINDOW' for s in statuses):
                            g['matched_nominal_tracking'].append([float(np.sqrt(np.mean(a[f][:,i].astype(np.float64)**2))) for a in arms for f in ('linear_error','yaw_error')])
                    g['pairs'][key]=g['pairs'].get(key,0)+1
                tracking=g.pop('matched_nominal_tracking')
                g['matched_nominal_tracking']=dict(n=len(tracking),rms_means=np.mean(tracking,axis=0).tolist() if tracking else None)
                g['effects']=contrast(pre,post,actions,z,scale,head,predict,take&valid)
                g['action_rms']=float(np.sqrt(np.mean((actions[1,take].astype(np.float64)-actions[0,take])**2))) if take.any() else None
                require(sum(g['pairs'].values())==g['attempted'],'PAIR_CONSERVATION')
                groups[f'{kind}:{motion}:{int(role)}']=g
    return dict(status='PAIRED_DIAGNOSTIC_HOLD',groups=groups,anchor_count=int((ordinary|recovery).sum()),
                excluded_lanes=int((~(ordinary|recovery)).sum()),D01=False,D02=False,D03=False,D04=False,**DENIALS)


def tree_digest(jax, tree):
    """Exact byte witness including shapes, dtypes, paths and pytree structure."""
    leaves,structure=jax.tree_util.tree_flatten_with_path(tree)
    h=sha256(str(structure).encode())
    for path,leaf in leaves:
        a=np.asarray(jax.device_get(leaf));require(not a.dtype.hasobject,'TREE_LEAF')
        h.update(repr((jax.tree_util.keystr(path),a.shape,a.dtype.str)).encode()+b'\0')
        h.update(a.tobytes())
    return h.hexdigest()


def runtime(*args,**kwargs):
    raise RuntimeError('CAP1_R6B9_NATIVE_ADMISSION_HOLD')


def native_callback(root,ctx,network,payload,wrapped,initial,scale):
    """Held integration callback. No existing admission can authorize this ID.

    A future exact bootstrap/launcher must bind this callback and the approved
    scope before dispatch. Never build a context from caller-supplied JSON.
    """
    from . import production as p, r6b4_diagnostic as d, r6b5_qualification as prev
    from . import actor, probe, r6b7_fit as fit
    from .qualification import blob
    require(p.r5f_require_context(root) is ctx and ctx.get('authorization',{}).get('id')==ID
            and ctx['authorization'].get('scope')==SCOPE and ctx.get('r6b9_callback') is native_callback
            and ctx.get('r5f_attempted') is False and ctx.get('training_authorized') is False
            and ctx.get('r5f_typed_parent_verified') is True and ctx.get('r6b9_payload') is payload
            and ctx.get('r6b9_network') is network and ctx.get('r5f_wrapper') is wrapped
            and ctx.get('r5f_reset_state') is initial and tuple(ctx.get('r5f_ids',()))==d.online_identity()[0]
            and ctx['authorization'].get('parent_sha256')==d.PARENT_SHA
            and ctx['authorization'].get('numeric')==dict(band=.02,sha256=d.numeric_digest(.02))
            and ctx['authorization'].get('heads_sha256')==HEAD_PIN
            and ctx['authorization'].get('scale_sha256')==SCALE_PIN,'CONTEXT')
    ctx['r5f_attempted']=True
    for mod,pin in ((d,'2bc94ed575a6e3f9af1e42d19386aa9c573bbe63'),
                    (prev,'d0a1141d79b19cf2b6f8dcdb1f67ca646c0033b9'),
                    (actor,'ea7aec575fcc2b20478150108a6f4aa2c2d91d58'),(probe,'b1677522065203a1db5885222499cce8cbc6dcd7'),
                    (fit,'23939d83eed9e253abe84fce89bd36c3684a7e32')):
        prev.pin(mod,pin)
    import jax
    import jax.numpy as jp
    from brax.training import distribution, networks
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.acme import running_statistics as statistics
    from flax import linen,serialization
    from mujoco_playground._src import wrapper
    from brax.envs.wrappers import training
    from ..lc.integration import transition
    from m462_ppo_warmstart_run import sample_gpu
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu'
            and jax.local_device_count()==jax.process_count()==1,'DEVICE')
    require(blob(Path(inspect.getfile(wrapper)).read_bytes())=='62e2823b80b692befe29e4640d0b7a816e52271c'
            and blob(Path(inspect.getfile(training)).read_bytes())=='2c09c8268a29d14c832dd07050575e4541ee98af','WRAPPER_PIN')
    env=ctx['environment']; ep=wrapped.env; dr=ep.env
    require(type(wrapped) is wrapper.BraxAutoResetWrapper and type(ep) is training.EpisodeWrapper
            and type(dr) is wrapper.BraxDomainRandomizationVmapWrapper and dr.env is env
            and wrapped.unwrapped is env and ep.episode_length==1000 and ep.action_repeat==1
            and ctx['r5f_dr_model'] is dr._mjx_model_v and ctx['r5f_dr_axes'] is dr._in_axes,'WRAPPER')
    p.r5f_require_concrete(jax,initial,'R6B9 reset')
    require(initial.obs['state'].shape==(LANES,103) and initial.obs['privileged_state'].shape==(LANES,216),'RESET')
    scale=np.asarray(scale); require(fit.array_pin(scale)==fit.EXPECTED_DATA_PINS['scale'],'SCALE_PIN')
    heads=fit.read_artifact(Path(root)/fit.OUT/'heads.npz',HEAD_PIN)
    (_, _),(head,_)=fit.unpack_arrays(heads)
    frozen=sha256(serialization.to_bytes(payload)).hexdigest()
    ts=payload['training_state']; params=(ts.normalizer_params,ts.params.policy)
    layout,_=d.native_layout(env,dr)
    _,net,_,policy,_,_,cal=d.bind_pair(jax,network,params,distribution,ppo_networks,layout,band=.02)
    require(d.transport_target_bound(layout,cal)<=d.numeric_contract(.02)['target_delta_rad'],'LAYOUT')
    dist=net.parametric_action_distribution
    latent=actor.bind_latent(networks,ppo_networks,statistics,linen,normalize_observations=True)
    def act(obs,key):
        # Actor receives only actual causal obs; unused privileged leaf is fixed.
        obs=actor.native_policy_observation(params[0],obs['state'])
        a,x=policy(obs,key); z=x['raw_action']; lp=x['log_prob']
        logits,projected=actor.logits_witness(ts.params,params[0],obs,net.policy_network.apply,latent,linen)
        def same(u,v): return jp.all(jp.isfinite(u)&jp.isfinite(v)&(u==v)&(jp.signbit(u)==jp.signbit(v)))
        return a,z,lp,logits,same(a,dist.postprocess(z))&same(lp,dist.log_prob(logits,z))&same(logits,projected)
    infer=jax.jit(act)
    clone=lambda x:jax.tree_util.tree_map(lambda y:y,x)
    state=d.attach_online(jp,clone(initial),d.online_identity()[0]); roles=d.online_identity()[1]
    step=jax.jit(lambda s,a:wrapped.step(clone(s),a))
    lc=d.make_lc_row_replay(jax,jp,transition())
    local=payload['local_key']; require(local.shape==(2,) and local.dtype==jp.uint32,'KEY')
    key=jax.random.fold_in(local,6909)
    charge=0
    def dispatch(s,a,tick,arm):
        nonlocal charge
        require(charge+LANES<=SCOPE['native_steps_max'] and p.r5f_require_context(root) is ctx,'BUDGET')
        p.r5f_check_gpu(sample_gpu()); charge+=LANES; ctx['charged_steps']=charge
        after=p.r5f_model_call(jax,env,dr,lambda:jax.block_until_ready(step(s,a)),'R6B9 native step')
        p.r5f_check_gpu(sample_gpu())
        row,w,raw=d.project_tick(jax,s,after,a,layout,env.mjx_model,lc_replay=lc,
                failure_path=ctx['out']/'r6b9_lc_failure.npz',tick=tick,arm=arm)
        require(not np.any(row['ctrl']),'NATIVE_CTRL')
        return after,row
    def sample(s,k):
        a,z,lp,logits,ok=infer(s.obs,k); require(bool(ok),'ACTUAL_INFERENCE')
        return a,dict(action=np.asarray(a),raw_action=np.asarray(z),logprob=np.asarray(lp),logits=np.asarray(logits),key=np.asarray(k))
    prefix=[]
    for t in range(PREFIX):
        a,_=sample(state,jax.random.fold_in(key,t)); state,row=dispatch(state,a,t,0); prefix.append(row)
    prefix=stack(prefix); anchor=clone(state); stamp=tree_digest(jax,anchor)
    modelstamp=tree_digest(jax,dr._mjx_model_v)
    pre=np.asarray(anchor.obs['state']); z=np.asarray(latent(actor.shared_get(ts.params),params[0],anchor.obs['state']))
    keys=[jax.random.fold_in(jax.random.fold_in(key,PREFIX),i) for i in range(2)]
    require(not exact(keys[0],keys[1]),'FORK_KEYS')
    a0,c0=sample(anchor,keys[0]); a1,c1=sample(anchor,keys[1]); captures=[c0,c1]
    require(tree_digest(jax,anchor)==stamp,'ANCHOR_MUTATION')
    s0,r0=dispatch(clone(anchor),a0,PREFIX,0)
    first_stamp=tree_digest(jax,s0)
    require(tree_digest(jax,anchor)==stamp,'ANCHOR_MUTATION')
    duplicate,rd=dispatch(clone(anchor),a0,PREFIX,2)
    require(tree_digest(jax,s0)==tree_digest(jax,duplicate) and all(exact(r0[k],rd[k]) for k in r0),'DUPLICATE')
    duplicate_stamp=tree_digest(jax,duplicate)
    del duplicate
    require(tree_digest(jax,anchor)==stamp and tree_digest(jax,dr._mjx_model_v)==modelstamp,'FORK_IDENTITY')
    s1,r1=dispatch(clone(anchor),a1,PREFIX,1)
    require(tree_digest(jax,anchor)==stamp,'ANCHOR_MUTATION')
    states=[s0,s1]; rows=[[r0],[r1]]; post=np.stack([np.asarray(s.obs['state']) for s in states])
    for t in range(1,TAIL):
        k=jax.random.fold_in(key,PREFIX+t)
        for arm in range(2):
            a,_=sample(states[arm],k); states[arm],row=dispatch(states[arm],a,PREFIX+t,arm); rows[arm].append(row)
    require(charge==SCOPE['native_steps_max'] and tree_digest(jax,dr._mjx_model_v)==modelstamp
            and sha256(serialization.to_bytes(payload)).hexdigest()==frozen,'FROZEN')
    arms=[stack(r) for r in rows]
    # Exact historical outcome reader, scoped only to the actual trace length.
    scope=dict(vars(d),TICKS=FORK_TICKS)
    exec(compile(inspect.getsource(d.read_trace),'<R6B9 outcome reader>','exec'),scope)
    exec(compile(inspect.getsource(d._validate_trace),'<R6B9 trace validator>','exec'),scope)
    actions=np.stack([c['action'] for c in captures])
    result=summarize(prefix,arms,pre,post,actions,z,scale,head,probe.predict_host,scope['read_trace'],roles)
    # Preserve auditable numeric inputs, actual LC-derived traces and the sampled fork keys.
    arrays=dict(pre=pre,post=post,z=z,scale=scale,roles=roles,**{k:np.stack([c[k] for c in captures]) for k in c0})
    arrays.update({'duplicate_'+k:v for k,v in rd.items()})
    for name,trace in zip(('prefix','a','b'),(prefix,*arms)):
        arrays.update({name+'_'+k:v for k,v in trace.items()})
    path=ctx['out']/'r6b9_pairs.npz'; require(sum(v.nbytes+1024 for v in arrays.values())<=16*1024**2,'ARTIFACT_CAP')
    pin=prev.write_capture(path,arrays,16*1024**2)
    with np.load(path,allow_pickle=False) as saved:
        require(set(saved.files)==set(arrays) and all(exact(saved[k],v) for k,v in arrays.items()),'ARTIFACT_REPLAY')
        read=lambda name:{k:saved[name+'_'+k] for k in prefix}
        check=summarize(read('prefix'),[read('a'),read('b')],saved['pre'],saved['post'],saved['action'],saved['z'],saved['scale'],head,probe.predict_host,scope['read_trace'],saved['roles'])
    require(check==result and d.file_digest(path)==pin,'REPORT_REPLAY')
    return dict(result,artifact_sha256=pin,full_state_sha256=stamp,dr_sha256=modelstamp,duplicate_exact=True,
                physical_transitions=charge,typed_parent_unchanged=True,scope=SCOPE.copy(),
                first_state_sha256=first_stamp,duplicate_state_sha256=duplicate_stamp,
                actual_resets=1,probe_optimizer_updates=0,ppo_optimizer_updates=0,
                normalizer_updates=0,production_committed_rollouts=0)
