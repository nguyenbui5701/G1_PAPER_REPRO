"""Held R6B10 native binding. Not admitted by any existing bootstrap or launcher."""
from hashlib import sha256
from pathlib import Path
import inspect
import numpy as np
from . import r6b10_qualification as q
from . import r6b9_qualification as prior
from .r6b10_qualification import SCOPE, DENIALS, LANES, TAIL, INTERVENTION, CHECKPOINTS, require, exact
from .r6b9_qualification import HEAD_PIN, SCALE_PIN, tree_digest, stack

ID = 'H4IARL_CAP1_R6B10_NATIVE_GO'
CAP = 64*1024**2
D_PIN = '2bc94ed575a6e3f9af1e42d19386aa9c573bbe63'


def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_R6B10_NATIVE_ADMISSION_HOLD')


def project_bootstrap(source):
    """Source projection only; not an authorization, constructor or runtime."""
    from . import r6b9_admission as old
    code = old.project_bootstrap(source)
    for a,b in (
        ("H4IARL_CAP1_R6B9_NATIVE_GO","H4IARL_CAP1_R6B10_NATIVE_GO"),
        ("ctx.update(r6b9_payload=payload,r6b9_network=net,r6b9_callback=r6b9_callback)",
         "ctx.update(r6b10_payload=payload,r6b10_network=net,r6b10_callback=r6b10_callback)"),
        ("result=r6b9_callback(root,ctx,net,payload,wrapped,initial,ctx['r6b9_scale'])",
         "result=r6b10_callback(root,ctx,net,payload,wrapped,initial,ctx['r6b10_scale'])")):
        require(code.count(a)==1,'BOOTSTRAP_ANCHOR')
        code=code.replace(a,b,1)
    compile(code,'<R6B10 held bootstrap>','exec')
    return code


def readers(ticks):
    from . import r6b4_diagnostic as d, r6b5_qualification as prev
    prev.pin(d,D_PIN)
    scope=dict(vars(d),TICKS=ticks)
    for fn in (d.read_trace,d._validate_trace):
        exec(compile(inspect.getsource(fn),'<R6B10 strict reader>','exec'),scope)
    return scope['_validate_trace'],scope['read_trace']


def replay_capture(arrays,scale,head):
    """Recompute selection, pair outcomes, and first-step predictor contrasts."""
    from . import r6b4_diagnostic as d, probe, r6b7_fit as fit
    from . import r6b5_qualification as prev
    prev.pin(probe,'b1677522065203a1db5885222499cce8cbc6dcd7')
    prev.pin(fit,'23939d83eed9e253abe84fce89bd36c3684a7e32')
    require(exact(arrays['roles'],d.online_identity()[1]) and exact(arrays['scale'],scale)
            and fit.array_pin(scale)==fit.EXPECTED_DATA_PINS['scale'],'ROLE_SCALE')
    expected={'roles','scale'}|{'prefix_'+k for k in d.TRACE_FIELDS}
    trace=lambda name:{k:arrays[name+'_'+k] for k in d.TRACE_FIELDS}
    full=trace('prefix')
    readers(CHECKPOINTS[-1])[0](full)
    used=np.zeros(LANES,bool); rows=[]; effects={}; slots=[]; keys_seen=set()
    for slot,tick in enumerate(CHECKPOINTS):
        name=f'f{slot}_'
        prefix={k:v[:tick] for k,v in full.items()}
        kind,event=q.select(prefix,used,readers(tick)[0])
        require(exact(kind,arrays[name+'kind']) and exact(event,arrays[name+'event']),'SELECTION_REPLAY')
        expected|={name+'kind',name+'event'}
        take=kind>=0
        risk=[]
        for motion in range(6):
            for role in (0,1):
                m=(prefix['motion'][-1]==motion)&(arrays['roles']==bool(role))
                risk.append(dict(motion=motion,role=role,lanes=int(m.sum()),
                    remaining=int((m&~used).sum()),event_seen=int((m&~used&prefix['event'].any(0)).sum()),
                    nominal_selected=int((m&(kind==0)).sum()),recovery_selected=int((m&(kind==1)).sum())))
        slots.append(dict(tick=tick,nominal=int((kind==0).sum()),recovery=int((kind==1).sum()),riskset=risk))
        if not take.any():
            continue
        used|=take
        arms=[trace(name+'a'),trace(name+'b')]
        expected|={name+a+'_'+k for a in ('a','b','duplicate') for k in d.TRACE_FIELDS}
        require(all(exact(arrays[name+'duplicate_'+k],arms[0][k][0]) for k in d.TRACE_FIELDS),'DUPLICATE_TRACE')
        for k,shape,dtype in (
            ('pre',(LANES,103),np.float32),('post',(2,LANES,103),np.float32),('z',(LANES,64),np.float32),
            ('action',(2,TAIL,LANES,29),np.float32),('raw_action',(2,TAIL,LANES,29),np.float32),
            ('logprob',(2,TAIL,LANES),np.float32),('logits',(2,INTERVENTION,LANES,58),np.float32),
            ('key',(2,TAIL,2),np.uint32)):
            a=arrays[name+k]; expected.add(name+k)
            require(a.shape==shape and a.dtype==dtype and np.isfinite(a).all(),'CAPTURE_'+k)
        action=arrays[name+'action']; keys=arrays[name+'key']
        require(np.all(np.abs(action)<=1) and exact(arrays[name+'logits'][0,0],arrays[name+'logits'][1,0]),'ACTION_LOGITS')
        for t in range(TAIL):
            same=exact(keys[0,t],keys[1,t])
            require(same==(t>=INTERVENTION),'KEY_PAIR')
            unique={keys[0,t].tobytes(),keys[1,t].tobytes()}
            require(not unique&keys_seen,'KEY_REUSE')
            keys_seen|=unique
        new=q.summarize(prefix,arms,kind,event,readers(tick+TAIL)[1])
        for row in new:
            i=row['lane']
            delta=action[1,:INTERVENTION,i].astype(np.float64)-action[0,:INTERVENTION,i]
            row['sequence_action_rms']=float(np.sqrt(np.mean(delta**2)))
            row['safe_attain_bits']=[]
            for arm,tail in zip(arms,row['tails']):
                # Diagnostic counts of raw LC attain bits only; no new credit.
                window=arm['attain'][:tail[1],i]
                row['safe_attain_bits'].append([int(np.count_nonzero(window&bit)) for bit in (1,2,4)])
        rows.extend(new)
        pre,post,z=(arrays[name+k] for k in ('pre','post','z'))
        valid=take.copy()
        for arm in arms:
            valid&=~(arm['boundary'][0]|arm['terminal'][0]|arm['truncation'][0]|arm['timeout'][0]|arm['changed'][0]|arm['event'][0])
            valid&=(arm['episode'][0]==prefix['episode'][-1])&(arm['motion'][0]==prefix['motion'][-1])&(arm['actor_motion'][0]==arm['motion'][0])
        valid&=np.all(post[:,:,9:12]==pre[None,:,9:12],axis=(0,2))
        bad=q.unsafe(arms[0])[0]|q.unsafe(arms[1])[0]
        effects[str(tick)]={}
        for k in (0,1):
            m=valid&(kind==k)
            effects[str(tick)][str(k)]=dict(attempted=int((kind==k).sum()),valid=int(m.sum()),
                unsafe_either=int((m&bad).sum()),
                all_valid=prior.contrast(pre,post,action[:,0],z,scale,head,probe.predict_host,m),
                both_safe=prior.contrast(pre,post,action[:,0],z,scale,head,probe.predict_host,m&~bad))
    require(set(arrays)==expected,'CAPTURE_INVENTORY')
    require(int(used.sum())==len(rows),'ANCHOR_CONSERVATION')
    return dict(q.census(rows),rows=rows,slots=slots,first_step_effects=effects,
                physical_transitions=LANES*(CHECKPOINTS[-1]+len(effects)*(2*TAIL+1)))


def read_capture(path,pin,scale,head):
    from . import r6b9_admission as old
    import zipfile
    from io import BytesIO
    raw=old.read_pin(path,pin,CAP)
    with zipfile.ZipFile(BytesIO(raw)) as z:
        entries=z.infolist()
        require(len(entries)==len({v.filename for v in entries}) and all(v.filename.endswith('.npy') and '/' not in v.filename for v in entries)
                and sum(v.file_size for v in entries)<=CAP and z.testzip() is None,'CAPTURE_ZIP')
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        return replay_capture({k:f[k] for k in f.files},scale,head)


def native_callback(root,ctx,network,payload,wrapped,initial,scale):
    """Held integration callback. No existing admission can authorize this ID.

    A future exact bootstrap/launcher must bind this callback and the approved
    scope before dispatch. Never build a context from caller-supplied JSON.
    """
    from . import production as p, r6b4_diagnostic as d, r6b5_qualification as prev
    from . import actor, probe, r6b7_fit as fit
    from .qualification import blob
    require(p.r5f_require_context(root) is ctx and ctx.get('authorization',{}).get('id')==ID
            and ctx.get('r6b10_admitted') is True and ctx['authorization'].get('scope')==SCOPE and ctx.get('r6b10_callback') is native_callback
            and ctx.get('r5f_attempted') is False and ctx.get('training_authorized') is False
            and ctx.get('r5f_typed_parent_verified') is True and ctx.get('r6b10_payload') is payload
            and ctx.get('r6b10_network') is network and ctx.get('r5f_wrapper') is wrapped
            and ctx.get('r5f_reset_state') is initial and tuple(ctx.get('r5f_ids',()))==d.online_identity()[0]
            and ctx['authorization'].get('parent_sha256')==d.PARENT_SHA
            and ctx['authorization'].get('numeric')==dict(band=.02,sha256=d.numeric_digest(.02))
            and ctx['authorization'].get('heads_sha256')==HEAD_PIN
            and ctx['authorization'].get('scale_sha256')==SCALE_PIN
            and all(ctx['authorization'].get(k) is False for k in DENIALS),'CONTEXT')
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
    p.r5f_require_concrete(jax,initial,'R6B10 reset')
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
    key=jax.random.fold_in(local,6910)
    charge=0
    def dispatch(s,a,tick,arm):
        nonlocal charge
        require(charge+LANES<=SCOPE['native_steps_max'] and p.r5f_require_context(root) is ctx,'BUDGET')
        p.r5f_check_gpu(sample_gpu()); charge+=LANES; ctx['charged_steps']=charge
        after=p.r5f_model_call(jax,env,dr,lambda:jax.block_until_ready(step(s,a)),'R6B10 native step')
        p.r5f_check_gpu(sample_gpu())
        row,w,raw=d.project_tick(jax,s,after,a,layout,env.mjx_model,lc_replay=lc,
                failure_path=ctx['out']/'r6b10_lc_failure.npz',tick=tick,arm=arm)
        require(not np.any(row['ctrl']),'NATIVE_CTRL')
        return after,row
    def sample(s,k):
        a,z,lp,logits,ok=infer(s.obs,k); require(bool(ok),'ACTUAL_INFERENCE')
        return a,dict(action=np.asarray(a),raw_action=np.asarray(z),logprob=np.asarray(lp),logits=np.asarray(logits),key=np.asarray(k))
    prefix=[]; used=np.zeros(LANES,bool); arrays=dict(scale=scale,roles=roles)
    witnesses=[]; forks=0
    modelstamp=tree_digest(jax,dr._mjx_model_v)
    prefix_key=jax.random.fold_in(key,1); fork_key=jax.random.fold_in(key,2)
    require(not exact(prefix_key,fork_key),'KEY_STREAM')
    for t in range(CHECKPOINTS[-1]):
        a,_=sample(state,jax.random.fold_in(prefix_key,t))
        state,row=dispatch(state,a,t,0); prefix.append(row)
        tick=t+1
        if tick not in CHECKPOINTS:
            continue
        slot=CHECKPOINTS.index(tick); name=f'f{slot}_'; prefix_trace=stack(prefix)
        kind,event=q.select(prefix_trace,used,readers(tick)[0])
        arrays[name+'kind']=kind; arrays[name+'event']=event
        if not np.any(kind>=0):
            continue
        used|=kind>=0; forks+=1
        anchor=clone(state); stamp=tree_digest(jax,anchor)
        require(tree_digest(jax,dr._mjx_model_v)==modelstamp,'FORK_DR')
        pre=np.asarray(anchor.obs['state']); z=np.asarray(latent(actor.shared_get(ts.params),params[0],anchor.obs['state']))
        states=[clone(anchor),clone(anchor)]; rows=[[],[]]; captures=[[],[]]
        duplicate_stamp=None; first_stamp=None; post=None
        for j in range(TAIL):
            tags=q.key_tags(slot,j)
            keys=[jax.random.fold_in(fork_key,tag) for tag in tags]
            require(exact(keys[0],keys[1])==(j>=INTERVENTION),'FORK_KEYS')
            for arm in range(2):
                a,capture=sample(states[arm],keys[arm]); captures[arm].append(capture)
                states[arm],row=dispatch(states[arm],a,tick+j,arm+1); rows[arm].append(row)
                if j==0 and arm==0:
                    first_stamp=tree_digest(jax,states[0])
                    duplicate,rd=dispatch(clone(anchor),a,tick,3)
                    duplicate_stamp=tree_digest(jax,duplicate)
                    require(first_stamp==duplicate_stamp and all(exact(row[k],rd[k]) for k in row),'DUPLICATE')
                    arrays.update({name+'duplicate_'+k:v for k,v in rd.items()})
                    del duplicate
            if j==0:
                post=np.stack([np.asarray(s.obs['state']) for s in states])
                require(exact(captures[0][0]['logits'],captures[1][0]['logits']),'ANCHOR_LOGITS')
        require(tree_digest(jax,anchor)==stamp and tree_digest(jax,state)==stamp
                and tree_digest(jax,dr._mjx_model_v)==modelstamp,'FORK_IDENTITY')
        witnesses.append(dict(tick=tick,full_state_sha256=stamp,first_state_sha256=first_stamp,duplicate_state_sha256=duplicate_stamp))
        arrays.update({name+'pre':pre,name+'post':post,name+'z':z})
        for k in ('action','raw_action','logprob','logits','key'):
            arrays[name+k]=np.stack([np.stack([c[k] for c in arm[:INTERVENTION if k=='logits' else TAIL]]) for arm in captures])
        for arm,trace_rows in zip(('a','b'),rows):
            arrays.update({name+arm+'_'+k:v for k,v in stack(trace_rows).items()})
        require(sum(v.nbytes+1024 for v in arrays.values())<=CAP,'CAPTURE_BUDGET')
    arrays.update({'prefix_'+k:v for k,v in stack(prefix).items()})
    require(charge==LANES*(CHECKPOINTS[-1]+forks*(2*TAIL+1)) and charge<=SCOPE['native_steps_max']
            and tree_digest(jax,dr._mjx_model_v)==modelstamp and sha256(serialization.to_bytes(payload)).hexdigest()==frozen,'FROZEN')
    require(sum(v.nbytes+1024 for v in arrays.values())<=CAP,'CAPTURE_BUDGET')
    result=replay_capture(arrays,scale,head)
    require(result['physical_transitions']==charge,'CHARGE_REPLAY')
    path=ctx['out']/'r6b10_sequences.npz'; pin=prev.write_capture(path,arrays,CAP)
    require(read_capture(path,pin,scale,head)==result,'REPORT_REPLAY')
    return dict(result,artifact_sha256=pin,dr_sha256=modelstamp,fork_witnesses=witnesses,
                duplicate_exact=True,typed_parent_unchanged=True,scope=SCOPE.copy(),
                actual_resets=1,probe_optimizer_updates=0,ppo_optimizer_updates=0,
                normalizer_updates=0,production_committed_rollouts=0)
