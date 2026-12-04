"""Held focused CAP1 qualification: accepted-source delta and disposable Adam.

No CLI, rollout, training dispatch, or authority. Native template and learning
paths remain hard held pending distinct one-use admission.
"""
import hashlib
import json
import re
from pathlib import Path
import subprocess

BASE='668c4bc9d45e8bb5c6b6aedbbaaf0deba7e03fde'
EVIDENCE='docs/research_rules/evidence/M42_SOURCE_QUAL/m470_h4_m42_cap1_source_qual.json'
REPORT_SHA='edcf6affd243c7781e445835425020d3fd6434cc3eaf76a7d1018e1b7c90fc91'
PREFIX='research/active_recovery/cap1/'
DELTA={
 'adapters.py':'616184bc93f09943e48518491157a1778bc1b681',
 'test_adapters.py':'d3a5cb66fc16733399c1bef66e21ac012b4c17f0',
 'actor.py':'40b6bd952af98d02c0a238f33be0a0808482feec',
 'test_actor.py':'1115a5cc45adec34fbfdccf6ebe9940bfcce87f3',
 'diagnostics.py':'2e4dab0bfafbbffd9bc5559adb9b8773a87adeb8',
 'learning.py':'12da984a289a8b59d3518d8ea84fde2412c9edcb',
 'production.py':'13b6c3c389fde48283328f43cf8efbf33676c43a',
 'projection.py':'ab3f421ecc17d4c19978e0e84b6a497111f4781e',
 'receipt.py':'a3cf3dffe5bc56dd10a8285d7bc6b1777f6a44de',
 'rollout_binding.py':'dbcd1089a33b9646c007d5bf6823f7b7906d6cab',
 'storage.py':'b2c982a051f944b4d94adcd7c9cba46c9fd07a85',
 'test_binding.py':'a3629c51de4b5e82a26ab2da9494fdc1e58cebb7',
 'test_diagnostics.py':'b8514bc694a809611bc543b17ef23f63d5524874',
 'test_learning.py':'7d1fc3ff21a877cbb96e69ecfd48065cabed9f3a',
 'test_receipt.py':'6467261595513171ec22669df3ef60b471c45dee',
 'test_storage.py':'d7fec46359a23aacf7f8c2a038b7e3c7a2f44ed1',
 'test_transaction.py':'cba420f2ebdd1753c6ea485dfaac56d0c319cd5f',
 'transaction.py':'520155c9b4854c49014c0259da4ce3d5ee879464',
}
NEW=('qualification.py','test_qualification.py','qualification_admission.py','test_qualification_admission.py')
EXTRA=('m463_iarl_cap1_pretrain_qual_launcher.sh','m463_iarl_cap1_pretrain_qual_r1_launcher.sh','m463_iarl_cap1_pretrain_qual_r2_launcher.sh','m463_iarl_cap1_pretrain_qual_r3_launcher.sh','m463_iarl_cap1_pretrain_qual_r4_launcher.sh')
DOCS=tuple('docs/research_rules/'+n+'.md' for n in ('ACTIVE_EXPERIMENT','CHANGELOG','CURRENT_STATE','EVIDENCE_INDEX','M41_IARL_RAC','TASK_LEDGER'))
R1_STOP_PINS={
    'docs/research_rules/evidence/M42_PRETRAIN_QUAL_R1_STOP/attempt.json':'d64b3b403f9e5d25ddcc363b770bd754da3333c801eb0e27f664d0216c364728',
    'docs/research_rules/evidence/M42_PRETRAIN_QUAL_R1_STOP/stop.json':'baeeceade31b8d87859491fb92b57dad2e4f77d68a2b3273e01a58124d92916e',
    'docs/research_rules/evidence/M42_PRETRAIN_QUAL_R1_STOP/m470_h4_m42_cap1_pretrain_qual_r1_outer.receipt.json':'04a8c07740a844224905832258ea528d284adfca277e7966a68590cd646760bd',
    'docs/research_rules/evidence/M42_PRETRAIN_QUAL_R1_STOP/m470_h4_m42_cap1_pretrain_qual_r1_outer.log':'9533e93e990fd85ea5842b72e6478a6b685818799688d0cbe5c3ab0bcece2d8c',
}
R2_STOP_PINS={
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R2_STOP/stop.json": "333a2415c329d06ff1c5ca591d4de5d1fdc519f66f501cb2ba7e4e87a9a73ae2",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R2_STOP/attempt.json": "7244dab05cefa2d0cd12ec726baea1af3250290ae6b50848f8fec59d6d658ee8",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R2_STOP/m470_h4_m42_cap1_pretrain_qual_r2_outer.receipt.json": "f9c3b428425fccae9fcddf2d68bbce9ed627c600ff4fec3fb3a5425ebc7408b8",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R2_STOP/m470_h4_m42_cap1_pretrain_qual_r2_outer.log": "a77df84b56deff0c6a625d1c892bf9d7b45dcd1b3fb3a0aac4f7b8c5283a3926"
}
R3_STOP_PINS={
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R3_STOP/attempt.json": "ad5cab50fcdd2e1047a58b02153c63bcac3d87473d3a6cc479ba335113ccb677",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R3_STOP/stop.json": "cabe6e4c787579469ecef6dc7f028b1fe783c246886ea375adbff65cf976ff61",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R3_STOP/m470_h4_m42_cap1_pretrain_qual_r3_outer.log": "2ce940bc7ce8a91b5a2952ad9735ea6f79ea82c18a6cc6cc772f545a0db0b292",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_R3_STOP/m470_h4_m42_cap1_pretrain_qual_r3_outer.receipt.json": "87f9b4c0a2ed1728f3d28c65bd5ac53c5dd6da539d4064d7aa9bfb89e4ea0649"
}
STOP_PINS={
    **R3_STOP_PINS,
    **R2_STOP_PINS,
    **R1_STOP_PINS,
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_STOP/stop.json": "546d7b212487e1b6a8b634e7c34d9144267fec0b0e6bfc04c57f98eec169b8e8",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_STOP/attempt.json": "c631fd17623b40cd2c7ab86797e288d7968536f3da89007589a4da9b3a6c27eb",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_STOP/m470_h4_m42_cap1_pretrain_qual_outer.receipt.json": "64b63bfe6fdbff7fb0d1424c5ab80b53a8582ca85eda1b5763edd72f34f86fa0",
    "docs/research_rules/evidence/M42_PRETRAIN_QUAL_STOP/m470_h4_m42_cap1_pretrain_qual_outer.log": "bee413aaf63f4aa0206be2da6c6cc110dbb5a180c6f07ff91420f47a5f30a17a"
}
ARCHIVE=(EVIDENCE,EVIDENCE.replace('.json','_outer.log'),EVIDENCE.replace('.json','_outer.receipt.json'))+tuple(STOP_PINS)
ROOT_PATH='G1_RESEARCH_RULES.md'
ROOT_BLOB='e119d796d0980b7bfe008851e64074fb0750fd87'
REPAIR_BASE='63ee43fceba4c0ac73a6126c4455d0c3daf8c67b'
REPAIR_PATHS={PREFIX+n for n in NEW}|{EXTRA[-1]}|set(DOCS)|set(R3_STOP_PINS)
LC_SOURCE='research/active_recovery/lc/production.py'
LC_RAW_BLOB='a72cf60275110a5553e912b6640d6cad7b2e77d0'


def require(ok,label):
    if not bool(ok):raise RuntimeError('CAP1_QUAL_'+label)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def blob(raw):return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()


def historical_sha(name,raw):
    """Replay the accepted LC manifest domain, never normalize arbitrary source."""
    if name==LC_SOURCE:
        require(blob(raw)==LC_RAW_BLOB,'LC_RAW_PIN '+name)
        normalized,n=re.subn(rb'(?m)^BINDING_ACCEPTANCE=[^\n]+\n',b'BINDING_ACCEPTANCE=None\n',raw)
        require(n==1,'LC_ACCEPTANCE_LINE')
        return sha(normalized)
    return sha(raw)


def verify_sources(old,changed,read,tracked):
    """Check every historical source byte or exact reviewed replacement."""
    delta={PREFIX+k:v for k,v in DELTA.items()}
    new={PREFIX+k for k in NEW}|set(EXTRA)
    require(set(changed)==set(delta)|new|set(DOCS)|set(ARCHIVE)|{ROOT_PATH},'DELTA_INVENTORY')
    pins={}
    for name in sorted(set(old)|set(delta)|new):
        raw=read(name)
        if name in delta:require(blob(raw)==delta[name],'DELTA_PIN '+name)
        elif name not in new:require(historical_sha(name,raw)==old[name],'OLD_PIN '+name)
        require(blob(raw)==tracked(name),'TRACKED_PIN '+name)
        if name in set(delta)|new and name.endswith('.py'):compile(raw,name,'exec')
        pins[name]=sha(raw)
    return pins


def qualify_delta(root,expected_head):
    """Static delta only; no replay of the accepted host qualification."""
    import re
    import sys
    from importlib.machinery import PathFinder
    from . import production,projection
    import m463_push_ppo_train as legacy
    root=Path(root).resolve()
    git=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45).decode().strip()
    require(re.fullmatch('[0-9a-f]{40}',expected_head) and git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and not git('status','--porcelain','--untracked-files=no'),'HEAD')
    current=git('rev-parse','HEAD')
    if current!=expected_head:
        from .qualification_admission import validate_release
        require(validate_release(root,current)['source_head']==expected_head,'RELEASE_SOURCE')
    require(git('rev-parse',expected_head+':'+ROOT_PATH)==ROOT_BLOB,'ROOT')
    require(git('rev-list','--parents','-n','1',expected_head).split()==[expected_head,REPAIR_BASE],'REPAIR_PARENT')
    require(set(git('diff','--name-only',REPAIR_BASE,expected_head).splitlines())==REPAIR_PATHS,'REPAIR_INVENTORY')
    require(legacy.ssrpc_static_no_native() and not (root/production.OUT).exists() and not (root/production.OUT).is_symlink(),'HOLD')
    def read(name):
        p=root/name;require(p.is_file() and not p.is_symlink(),'FILE '+name);return p.read_bytes()
    for name,pin in STOP_PINS.items():require(sha(read(name))==pin,'STOP_ARCHIVE '+name)
    report=read(EVIDENCE);require(sha(report)==REPORT_SHA,'ACCEPTED_REPORT')
    old=json.loads(report);require(old['source_head']==BASE and old['runtime_held'] is True and old['training_authorized'] is False,'ACCEPTED_SCOPE')
    pins=verify_sources(old['source'],git('diff','--name-only',BASE,expected_head).splitlines(),read,lambda n:git('rev-parse',expected_head+':'+n))
    # Exercise the actual pinned mixed-indentation method before native imports.
    from .adapters import project_step
    scheduler=project_step(read('m463_coverage_env.py'))
    dep=dict(old['dependency_blobs'],**{'training/distribution.py':'971a4a9abd0a9145eecec387a203ab7be8261a98'})
    spec=PathFinder.find_spec('brax',sys.path);require(spec is not None and spec.origin is not None,'BRAX_SPEC')
    brax=Path(spec.origin).resolve().parent
    for name,pin in dep.items():require(blob((brax/name).read_bytes())==pin,'DEPENDENCY '+name)
    generated,original=projection.generated_source((brax/'training/agents/ppo/train.py').read_bytes())
    require(original==old['original_train_sha256'] and generated.count(projection.HOLD)==1 and projection.OLD_HOLD not in generated,'GENERATED')
    require(all(generated.count("'cap1_mb_"+n+"':")==1 for n in ('grad_cosine','policy_kl','kl_rows')),'DIAGNOSTIC_BINDING')
    ns,adapters=production.build(root)
    require(adapters==old['adapters'] and ns['ptr_clear_lat_authorization'] is production.held and ns['ptr_clear_lat_prepare_environment'] is production.held and legacy.ssrpc_static_no_native(),'NAMESPACE_HOLD')
    return dict(status='DELTA_SOURCE_PASS',head=expected_head,source=pins,dependencies=dep,generated_sha256=sha(generated.encode()),scheduler_projection_sha256=sha(scheduler.encode()),adapters=adapters,zero_native_execution=True,training_authorized=False)


def compare_with_diagnostic(jax,np,a,b,label,compare):
    """Preserve the existing strict byte gate; report only bounded mismatch metadata."""
    try:
        return compare(jax,np,a,b,label)
    except RuntimeError:
        la,ta=jax.tree_util.tree_flatten_with_path(a)
        lb,tb=jax.tree_util.tree_flatten_with_path(b)
        info=dict(label=label,tree_equal=ta==tb,actual_leaves=len(la),reference_leaves=len(lb))
        if ta==tb and len(la)==len(lb):
            for i,((path,x),(_,y)) in enumerate(zip(la,lb)):
                x=np.asarray(jax.device_get(x));y=np.asarray(jax.device_get(y))
                same=x.shape==y.shape and x.dtype==y.dtype
                finite_x=bool(np.isfinite(x).all());finite_y=bool(np.isfinite(y).all())
                if not (same and finite_x and finite_y and x.tobytes()==y.tobytes()):
                    info.update(index=i,path=jax.tree_util.keystr(path),actual_shape=list(x.shape),reference_shape=list(y.shape),actual_dtype=str(x.dtype),reference_dtype=str(y.dtype),actual_finite=finite_x,reference_finite=finite_y)
                    if same and finite_x and finite_y:
                        info['different_bytes']=int(np.count_nonzero(np.frombuffer(x.tobytes(),np.uint8)!=np.frombuffer(y.tobytes(),np.uint8)))
                        info['max_abs_difference']=float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64)))) if x.size else 0.
                    break
        print('CAP1_BITWISE_DIAGNOSTIC '+json.dumps(info,sort_keys=True,allow_nan=False),flush=True)
        raise


def qualify_learning(root,template):
    """One bounded actual loss/Adam differential on a disposable M30 copy.

    Requires a separately admitted actual typed template and context. Until
    the new qualification admission is implemented, this fails before imports.
    Exactly one reference disabled update, one reference active update and
    three CAP1 proposals (disabled, active, invalid provenance). No PPO rollout.
    """
    from .production import require_context
    ctx=require_context(root)
    require(ctx.get('qualification_role')=='CAP1_DISPOSABLE_LEARNING' and ctx.get('training_authorized') is False and ctx.get('learning_qualification_attempted') is False,'QUAL_CONTEXT')
    require(ctx.get('template_attempted') is True and template is not None and ctx.get('template') is template,'LEARNING_TEMPLATE_IDENTITY')
    ctx['learning_qualification_attempted']=True
    import functools
    import jax
    import jax.numpy as jp
    import numpy as np
    import optax
    from flax import serialization,linen
    from brax.training import gradients,types,networks as base_networks
    from brax.training.acme import running_statistics as rs
    from brax.training.agents.ppo import networks,losses
    from ..lc import held,integration
    from ..lc.qualify import compare_tree
    from . import actor,learning,rollout_binding,checkpoint
    from .diagnostics import cosine
    from brax.training import distribution
    import m463_push_ppo_train as legacy
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1,'CUDA')
    for mod,pin in ((gradients,'185419fb4ea35d232be50ebf3561e850f74ea692'),(losses,held.BRAX_LOSSES_BLOB)):
        require(blob(Path(mod.__file__).read_bytes())==pin,'MODULE '+mod.__name__)
    raw=(Path(root)/legacy.PTR_CLEAR_LAT_PARENT/legacy.PTR_CLEAR_FULL).read_bytes()
    require(sha(raw)==checkpoint.PARENT_SHA,'PARENT_BYTES')
    payload=serialization.from_bytes(template,raw)
    parent=checkpoint.verify_m30(root,jax,np,optax,serialization,template,payload)
    ts=payload['training_state'];cfg=parent['config']
    require(cfg['batch_size']==1024 and cfg['unroll_length']==32 and cfg['normalize_observations'] is True,'CONFIG')
    sizes={k:v.shape for k,v in ts.normalizer_params.mean.items()}
    require(sizes['state']==(103,) and set(sizes)=={'state','privileged_state'},'OBS')
    net=networks.make_ppo_networks(sizes,29,preprocess_observations_fn=rs.normalize,**cfg['network_factory'])
    optim=optax.adam(cfg['learning_rate'])
    if cfg.get('max_grad_norm') is not None:optim=optax.chain(optax.clip_by_global_norm(cfg['max_grad_norm']),optim)
    kw={k:cfg[k] for k in ('entropy_cost','discounting','reward_scaling','clipping_epsilon')}
    kw.update(gae_lambda=cfg.get('gae_lambda',.95),normalize_advantage=cfg.get('normalize_advantage',True),ppo_network=net)
    loss=functools.partial(integration.build_shadow_loss(),**kw)
    axis='cap1_qual'
    head_opt,mb=rollout_binding.callbacks(loss_fn=loss,optimizer=optim,gradients=gradients,optax=optax,axis=axis,networks=base_networks,ppo_networks=networks,statistics=rs,linen=linen,normalize_observations=True)
    B,T=1024,32
    keys=jax.random.split(jax.random.PRNGKey(4202),8)
    norm=ts.normalizer_params;params=ts.params
    obs={k:jp.broadcast_to(norm.mean[k],(B,T)+s)+jax.random.normal(keys[i],(B,T)+s,dtype=jp.float32)*jp.maximum(norm.std[k],1e-3)*.1 for i,(k,s) in enumerate(sizes.items())}
    nxt={k:jp.roll(v,-1,axis=1) for k,v in obs.items()}
    lat=actor.bind_latent(base_networks,networks,rs,linen,normalize_observations=True)
    witness={k:v[:2,0] for k,v in obs.items()}
    p,q=actor.logits_witness(params,norm,witness,net.policy_network.apply,lat,linen)
    neutral=actor.native_policy_observation(norm,witness['state'])
    compare_tree(jax,np,p,net.policy_network.apply(norm,params.policy,neutral),'CAP1_NATIVE_KL_LOGITS')
    perturbed=dict(witness,privileged_state=witness['privileged_state']+jp.maximum(norm.std['privileged_state'],1e-3))
    compare_tree(jax,np,p,net.policy_network.apply(norm,params.policy,perturbed),'CAP1_PRIVILEGED_INVARIANCE')
    compare_tree(jax,np,p,q,'CAP1_LOGITS')
    dist=net.parametric_action_distribution;logits=net.policy_network.apply(norm,params.policy,obs)
    action=dist.sample_no_postprocessing(logits,keys[2]);logp=dist.log_prob(logits,action)
    base=jp.broadcast_to(jp.linspace(-.03,.03,T,dtype=jp.float32),(B,T))
    delta=jp.broadcast_to(jp.where(jp.arange(T)%2==0,.001,-.001).astype(jp.float32),(B,T))
    tag=jp.where(delta>0,jp.int32(held.BITS['eligible']|held.BITS['safe']|held.BITS['progress_pos']),jp.int32(held.BITS['eligible']|held.BITS['safe']|held.BITS['progress_neg']))
    data=types.Transition(observation=obs,action=dist.postprocess(action),reward=base+delta,discount=jp.ones((B,T),jp.float32),next_observation=nxt,extras={'state_extras':{'truncation':jp.zeros((B,T),jp.float32),'ptr_clear_delivered':base,held.CREDIT_KEY:tag},'policy_extras':{'raw_action':action,'log_prob':logp}})
    selected=jp.arange(B)<128;valid=jp.broadcast_to(jp.arange(T)<T-1,(B,T));scale=jp.ones(67,jp.float32)
    head=learning.init_head(head_opt);carry=(ts.optimizer_state,params,keys[3],head)
    replicate=lambda x:jax.device_put_replicated(x,jax.local_devices())
    args=tuple(map(replicate,(carry,data,norm,valid,selected,scale)))
    def proposal(c,d,n,v,s,z,enabled,provenance):return mb(c,d,n,row_valid=v,selected=s,scale=z,enabled=enabled,provenance_ok=provenance)
    step=jax.pmap(proposal,axis_name=axis,in_axes=(0,0,0,0,0,0,None,None))
    original=gradients.gradient_update_fn(loss,optim,pmap_axis_name=axis,has_aux=True)
    def reference_disabled(c,d,n,v,s,z):
        o,p,k,h=c;kn,kl=jax.random.split(k)
        (_,m),p1,o1=original(p,n,d,kl,optimizer_state=o)
        return (o1,p1,kn,h),m
    policy_kl=actor.bind_policy_kl(net,distribution)
    pgrad=gradients.loss_and_pgrad(loss,axis,has_aux=True)
    def reference_active(c,d,n,v,s,z,enabled,provenance):
        # Independent orchestration of the same reviewed arithmetic, with
        # dynamic staging boundaries matching the production transaction.
        # A straight-line reference can be compiled into a different fused
        # float32 graph. Do not change production or the byte comparator.
        o,p,k,h=c;kn,kl=jax.random.split(k)
        (raw,m),g=pgrad(p,n,d,kl)
        loss_ok=(m['lc_loss_nonfinite_visits']==0)&(m['lc_loss_shadow_nonfinite_visits']==0)
        raw=jp.where(loss_ok,raw,jp.nan)
        x,a,y,mask,gather_ok=learning.gather_rows(d.observation['state'],d.action,d.next_observation['state'],v,s)
        shared=actor.shared_get(p)
        active=enabled&jp.any(mask)
        def derivative(_):
            (al,(count,ok)),(sg,hg)=jax.value_and_grad(lambda sh,hp:learning.auxiliary(sh,hp,x,a,y,mask,z,lambda sh,ob:lat(sh,n,ob)),argnums=(0,1),has_aux=True)(shared,h.params)
            return al,count,ok,sg,hg
        def skip(_):
            return (jp.asarray(0.,jp.float32),jp.asarray(0,jp.int32),jp.asarray(True),
                    jax.tree_util.tree_map(jp.zeros_like,shared),jax.tree_util.tree_map(jp.zeros_like,h.params))
        al,count,aux_ok,sg,hg=jax.lax.cond(active,derivative,skip,None)
        mixed,(pn,an,alpha,contribution,cap_ok)=learning.combine(actor.shared_get(g),sg,active)
        _,direction_ok=cosine(actor.shared_get(g),sg,pn,an)
        combined=actor.shared_put(g,mixed)
        # Compare forbidden raw gradient leaves before global clipping.
        forbidden=(g.policy['params']['hidden_3'],g.value,combined.policy['params']['hidden_3'],combined.value)
        good=(provenance&gather_ok&jp.isfinite(raw))&aux_ok&cap_ok&direction_ok&learning.finite((p,o,h,g,m,hg,combined,al))
        def propose(_):
            u,o1=optim.update(combined,o)
            p1=optax.apply_updates(p,u)
            def head_step(_):
                hu,ho=head_opt.update(hg,h.optimizer,h.params)
                return learning.HeadState(optax.apply_updates(h.params,hu),ho,h.count+1)
            h1=jax.lax.cond(active,head_step,lambda _:h,None)
            kl_value,kl_rows,kl_ok=jax.lax.cond(active,lambda _:policy_kl(p,p1,n,x,mask),
                lambda _:(jp.float32(0),jp.int32(0),jp.asarray(True)),None)
            return p1,o1,h1,learning.finite((p1,o1,h1))&kl_ok,kl_value,kl_rows
        p1,o1,h1,post_ok,kl_value,kl_rows=jax.lax.cond(good,propose,
            lambda _:(p,o,h,jp.asarray(False),jp.float32(0),jp.int32(0)),None)
        commit=good&post_ok
        p1,o1,h1=jax.lax.cond(commit,lambda _:(p1,o1,h1),lambda _:(p,o,h),None)
        key=jax.lax.cond(commit,lambda _:kn,lambda _:k,None)
        return (o1,p1,key,h1),forbidden,commit
    ref0=jax.pmap(reference_disabled,axis_name=axis)(*args)
    got0,met0=step(*args,False,True)
    require(bool(np.asarray(met0['cap1_commit']).all()),'DISABLED_COMMIT')
    n0=compare_tree(jax,np,got0,ref0[0],'CAP1_DISABLED_STATE')
    compare_tree(jax,np,{k:met0[k] for k in ref0[1]},ref0[1],'CAP1_DISABLED_METRICS')
    ref1=jax.pmap(reference_active,axis_name=axis,in_axes=(0,0,0,0,0,0,None,None))(*args,True,True)
    require(bool(np.asarray(ref1[2]).all()),'ACTIVE_REFERENCE_COMMIT')
    got1,met1=step(*args,True,True)
    require(bool(np.asarray(met1['cap1_commit']&met1['cap1_aux_active']&met1['cap1_head_update']).all()),'ACTIVE_COMMIT')
    n1=compare_with_diagnostic(jax,np,got1,ref1[0],'CAP1_ACTIVE_STATE',compare_tree)
    forbidden=compare_tree(jax,np,ref1[1][:2],ref1[1][2:],'CAP1_FORBIDDEN_RAW_GRADIENT')
    require(int(np.asarray(met1['cap1_valid_rows']).item())==128*31 and int(np.asarray(met1['cap1_kl_rows']).item())==128,'ACTIVE_SUPPORT')
    bad,mbad=step(*args,True,False)
    require(not bool(np.asarray(mbad['cap1_commit']).any()),'REJECT_COMMIT')
    nbad=compare_tree(jax,np,bad,args[0],'CAP1_REJECT_STATE')
    require(sha((Path(root)/legacy.PTR_CLEAR_LAT_PARENT/legacy.PTR_CLEAR_FULL).read_bytes())==checkpoint.PARENT_SHA,'PARENT_UNCHANGED')
    return dict(status='DISPOSABLE_LEARNING_PASS',shape=[B,T],typed_parent_verified=True,native_kl_logits_verified=True,privileged_invariance_verified=True,disabled_state_leaves=n0,active_state_leaves=n1,forbidden_raw_gradient_leaves=forbidden,reject_state_leaves=nbad,reference_updates=2,cap1_proposals=3,physical_transitions=0,training_optimizer_updates=0,peak_vram_verified=False,native_scheduler_verified=False,training_authorized=False)


TRAIN_BLOB='66ee2308cc015f51d6f3fc3d98fc1830b89cfe53'


def template_source(raw):
    """Project only the original Brax initialization blocks; never call train."""
    import ast
    require(blob(raw)==TRAIN_BLOB,'TEMPLATE_TRAIN_PIN')
    s=raw.decode('utf8')
    def block(a,b):
        require(s.count(a)==s.count(b)==1 and s.index(a)<s.index(b),'TEMPLATE_ANCHOR')
        return s[s.index(a):s.index(b)]
    start=block('  key = jax.random.PRNGKey(seed)\n','  loss_fn = functools.partial(\n')
    init=block('  # Initialize model params and training state.\n','  if (\n      restore_checkpoint_path is not None\n')
    old='  env_state = reset_fn(key_envs)\n'
    new='  env_state = jax.eval_shape(reset_fn,key_envs)\n'
    require(start.count(old)==1,'TEMPLATE_RESET_ANCHOR')
    projected=start.replace(old,new)
    require(projected.replace(new,old)==start,'TEMPLATE_REVERSE')
    header='''def native_template(environment,network_factory,randomization_fn,wrap_env_fn,learning_rate,max_grad_norm,normalize_observations,episode_length,action_repeat):
  seed=1
  num_envs=8192
  process_id=0
  process_count=local_device_count=local_devices_to_use=device_count=1
  wrap_env=True
'''
    tail='''  return dict(training_state=training_state.replace(env_steps=jnp.asarray(training_state.env_steps)),local_key=local_key,key_envs=key_envs,eval_key=eval_key),env_state
'''
    out=header+projected+init+tail
    tree=ast.parse(out)
    require(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef),'TEMPLATE_AST')
    compile(out,'<CAP1 native template>','exec')
    return out


def validate_reset_schema(state):
    """Check the abstract native reset, not fabricated observation widths."""
    require(state.done.shape==(1,8192) and set(state.obs)=={'state','privileged_state'},'TEMPLATE_RESET')
    require(not any(k.startswith('cap1_') for k in state.info),'TEMPLATE_PREMATURE_LANES')
    sizes={}
    for name,v in state.obs.items():
        require(len(v.shape)==3 and v.shape[:2]==(1,8192) and v.shape[2]>0 and str(v.dtype)=='float32','TEMPLATE_OBS '+name)
        sizes[name]=v.shape[2]
    require(sizes['state']==103,'TEMPLATE_STATE_WIDTH')
    return sizes


def native_environment_bootstrap(root,args,ctx):
    """Shared exact R4 source/config/constructor admission; no reset or SGD."""
    from . import production
    require(production.require_context(root) is ctx and ctx.get('args') is args
            and ctx.get('training_authorized') is False
            and ctx.get('qualification_role') in ('CAP1_DISPOSABLE_LEARNING','CAP1_NATIVE_EDGE','CAP1_WRAPPED_DIFFERENTIAL')
            and ctx.get('constructor_attempted') is False and ctx.get('environment') is None
            and ctx.get('env_type') is None,'BOOTSTRAP_CONTEXT')
    import copy
    import functools
    import inspect
    import sys
    import m463_push_ppo_train as legacy
    from ..v3.admission import parent_evidence
    from m462_ppo_warmstart_run import read_restore_gate,check_source_and_config
    root=Path(root).resolve()
    parent=parent_evidence(root)
    legacy.h4ffe_mode(False,False,True,False)
    for path,pin in ((args.checkpoint,legacy.SEED1_SHA),(args.restore_report,legacy.H3_CAUSAL_RESTORE_SHA),(args.reward_report,legacy.H4R_REWARD_SHA)):
        legacy.h4x_file_pin(path,pin)
    pins=legacy.ptr_clear_bootstrap(args)
    old=json.loads((root/legacy.H4M12_PARENT/'report.json').read_bytes())
    for name,pin in old['h4_common_contract']['source_digests'].items():
        if name not in ('m463_coverage_env.py','m463_instrument_brax.py','m463_push_ppo_train.py'):
            legacy.h4x_file_pin(root/name,pin)
    gate,_=read_restore_gate(args.restore_report,args.checkpoint)
    require(gate['orbax_dir_sha256']==legacy.H4_ORBAX_SHA,'RESTORE_GATE')
    api=check_source_and_config('A');jax=api['jax']
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1,'CUDA')
    from brax.envs.wrappers import training as brax_wrapper
    import m463_coverage_env  # same module admission as the original worker
    require(blob(Path(inspect.getfile(brax_wrapper)).read_bytes())=='2c09c8268a29d14c832dd07050575e4541ee98af','WRAPPER')
    require(legacy.h4c_dependency_pins(api)==old['h4x_brax_dependencies']==parent['dependencies'],'DEPENDENCIES')
    for name,path in pins.items():
        mod=sys.modules.get(name)
        require(mod is not None and Path(mod.__file__).resolve()==Path(path),'MODULE '+name)
    source_cfg=api['source_cfg'];train_cfg=copy.deepcopy(source_cfg)
    require(bool(source_cfg.push_config.enable),'SOURCE_PUSH')
    train_cfg.push_config.enable=False
    require(train_cfg.to_dict()['reward_config']==old['train_reward_config']==json.loads(args.reward_report.read_bytes())['train_reward_config']==parent['reward'],'REWARD')
    scaled=api['scaled'];scaled.num_timesteps=9961472;scaled.num_evals=3
    cfg=scaled.to_dict();expected=dict(parent['config'],num_timesteps=9961472,num_evals=3)
    require(json.loads(json.dumps(cfg))==expected and legacy.m470_fingerprint(cfg)==legacy.H3_FP,'CONFIG')
    ctx['config']=train_cfg
    environment=production.make_environment(root,train_cfg)
    require(environment is ctx['environment'] and environment.action_size==29 and float(environment.dt)==.02,'ENV')
    return api,cfg,environment


def qualify_native_template(root,args):
    """Held one constructor and one abstract wrapped reset; no physical step.

    The future distinct one-use admission must bind args and exact source HEAD.
    No training, policy restore fallback, generated train call or output writes.
    """
    from . import production
    ctx=production.require_context(root)
    require(ctx.get('qualification_role')=='CAP1_DISPOSABLE_LEARNING' and ctx.get('training_authorized') is False and ctx.get('template_attempted') is False and ctx.get('args') is args and ctx.get('template') is None and ctx.get('constructor_attempted') is False and ctx.get('environment') is None and ctx.get('env_type') is None,'TEMPLATE_CONTEXT')
    ctx['template_attempted']=True
    delta=qualify_delta(root,ctx['source_head'])
    api,cfg,environment=native_environment_bootstrap(root,args,ctx)
    import functools
    import inspect
    ppo=api['ppo'];raw=Path(inspect.getfile(ppo.train)).read_bytes()
    source=template_source(raw);scope=dict(vars(ppo))
    exec(compile(source,'<CAP1 native template>','exec'),scope)
    template,state=scope['native_template'](environment,functools.partial(api['networks'].make_ppo_networks,**cfg['network_factory']),api['randomizer'],api['wrapper'].wrap_for_brax_training,cfg['learning_rate'],cfg.get('max_grad_norm'),cfg['normalize_observations'],cfg['episode_length'],cfg['action_repeat'])
    sizes=validate_reset_schema(state)
    ts=template['training_state']
    require({k:v.shape for k,v in ts.normalizer_params.mean.items()}=={k:(v,) for k,v in sizes.items()},'TEMPLATE_NORM_SHAPE')
    require(template['local_key'].shape==template['eval_key'].shape==(2,) and template['key_envs'].shape==(1,8192,2) and all(str(template[k].dtype)=='uint32' for k in ('local_key','eval_key','key_envs')),'TEMPLATE_KEYS')
    require(ctx['constructor_attempted'] is True and ctx['template'] is None,'TEMPLATE_ONCE')
    ctx['template']=template
    return template,dict(status='NATIVE_TEMPLATE_PASS',source_delta=delta,template_source_sha256=sha(source.encode()),observation_widths=sizes,constructor_calls=1,abstract_reset_traces=1,physical_transitions=0,training_optimizer_updates=0,typed_restore_verified=False,native_scheduler_verified=False,training_authorized=False)


def qualify_pretraining(root,args):
    """Consolidated held template + disposable learning, not a PPO entrypoint."""
    from .production import require_context
    ctx=require_context(root)
    require(ctx.get('qualification_role')=='CAP1_DISPOSABLE_LEARNING' and ctx.get('training_authorized') is False and ctx.get('pretraining_attempted') is False and ctx.get('args') is args,'PRETRAIN_CONTEXT')
    ctx['pretraining_attempted']=True
    from m462_ppo_warmstart_run import GPUMonitor,sample_gpu
    def check_gpu(v):
        require(v['total_mib']==12288 and 0<=v['used_mib']<.95*12288,'GPU_BUDGET')
        return v
    before=check_gpu(sample_gpu())
    with GPUMonitor() as monitor:
        template,native=qualify_native_template(root,args)
        middle=check_gpu(sample_gpu())
        learning=qualify_learning(root,template)
        after=check_gpu(sample_gpu())
    gpu=monitor.snapshot()
    require(gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors'] and gpu['peak_used_mib'] is not None and 0<=gpu['peak_used_mib']<.95*12288,'GPU_MONITOR')
    return dict(status='FOCUSED_TEMPLATE_LEARNING_PASS',native=native,learning=learning,gpu=dict(before=before,after_template=middle,after_learning=after,sampled=gpu),production_peak_vram_verified=False,native_scheduler_verified=False,training_authorized=False,promotion_authorized=False)
