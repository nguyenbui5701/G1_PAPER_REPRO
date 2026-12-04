"""Held focused CAP1 qualification: accepted-source delta and disposable Adam.

No CLI, native constructor, rollout, training dispatch, or authority. The
future admitted caller must supply the actual typed production template.
"""
import hashlib
import json
from pathlib import Path
import subprocess

BASE='668c4bc9d45e8bb5c6b6aedbbaaf0deba7e03fde'
EVIDENCE='docs/research_rules/evidence/M42_SOURCE_QUAL/m470_h4_m42_cap1_source_qual.json'
REPORT_SHA='edcf6affd243c7781e445835425020d3fd6434cc3eaf76a7d1018e1b7c90fc91'
PREFIX='research/active_recovery/cap1/'
DELTA={
 'actor.py':'41b701abc6eadeefa27b8c93c889d9b3d033ac26',
 'diagnostics.py':'2e4dab0bfafbbffd9bc5559adb9b8773a87adeb8',
 'learning.py':'12da984a289a8b59d3518d8ea84fde2412c9edcb',
 'production.py':'549b2948f7ae918174a8e9023393b4f63a6a06fc',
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
NEW=('qualification.py','test_qualification.py')
DOCS=tuple('docs/research_rules/'+n+'.md' for n in ('ACTIVE_EXPERIMENT','CHANGELOG','CURRENT_STATE','EVIDENCE_INDEX','M41_IARL_RAC','TASK_LEDGER'))
ARCHIVE=(EVIDENCE,EVIDENCE.replace('.json','_outer.log'),EVIDENCE.replace('.json','_outer.receipt.json'))


def require(ok,label):
    if not bool(ok):raise RuntimeError('CAP1_QUAL_'+label)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def blob(raw):return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()


def verify_sources(old,changed,read,tracked):
    """Check every historical source byte or exact reviewed replacement."""
    delta={PREFIX+k:v for k,v in DELTA.items()}
    new={PREFIX+k for k in NEW}
    require(set(changed)==set(delta)|new|set(DOCS)|set(ARCHIVE),'DELTA_INVENTORY')
    pins={}
    for name in sorted(set(old)|set(delta)|new):
        raw=read(name)
        if name in delta:require(blob(raw)==delta[name],'DELTA_PIN '+name)
        elif name not in new:require(sha(raw)==old[name],'OLD_PIN '+name)
        require(blob(raw)==tracked(name),'TRACKED_PIN '+name)
        if name in set(delta)|new:compile(raw,name,'exec')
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
    require(re.fullmatch('[0-9a-f]{40}',expected_head) and git('rev-parse','HEAD')==expected_head and git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and not git('status','--porcelain','--untracked-files=no'),'HEAD')
    require(git('rev-parse','HEAD:G1_RESEARCH_RULES.md')=='0b0cdb98fec91a1723274f8861305cdd9e7c1168','ROOT')
    require(legacy.ssrpc_static_no_native() and not (root/production.OUT).exists() and not (root/production.OUT).is_symlink(),'HOLD')
    def read(name):
        p=root/name;require(p.is_file() and not p.is_symlink(),'FILE '+name);return p.read_bytes()
    report=read(EVIDENCE);require(sha(report)==REPORT_SHA,'ACCEPTED_REPORT')
    old=json.loads(report);require(old['source_head']==BASE and old['runtime_held'] is True and old['training_authorized'] is False,'ACCEPTED_SCOPE')
    pins=verify_sources(old['source'],git('diff','--name-only',BASE,expected_head).splitlines(),read,lambda n:git('rev-parse','HEAD:'+n))
    dep=dict(old['dependency_blobs'],**{'training/distribution.py':'971a4a9abd0a9145eecec387a203ab7be8261a98'})
    spec=PathFinder.find_spec('brax',sys.path);require(spec is not None and spec.origin is not None,'BRAX_SPEC')
    brax=Path(spec.origin).resolve().parent
    for name,pin in dep.items():require(blob((brax/name).read_bytes())==pin,'DEPENDENCY '+name)
    generated,original=projection.generated_source((brax/'training/agents/ppo/train.py').read_bytes())
    require(original==old['original_train_sha256'] and generated.count(projection.HOLD)==1 and projection.OLD_HOLD not in generated,'GENERATED')
    require(all(generated.count("'cap1_mb_"+n+"':")==1 for n in ('grad_cosine','policy_kl','kl_rows')),'DIAGNOSTIC_BINDING')
    ns,adapters=production.build(root)
    require(adapters==old['adapters'] and ns['ptr_clear_lat_authorization'] is production.held and ns['ptr_clear_lat_prepare_environment'] is production.held and legacy.ssrpc_static_no_native(),'NAMESPACE_HOLD')
    return dict(status='DELTA_SOURCE_PASS',head=expected_head,source=pins,dependencies=dep,generated_sha256=sha(generated.encode()),adapters=adapters,zero_native_execution=True,training_authorized=False)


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
    p,q=actor.logits_witness(params,norm,{'state':obs['state'][:2,0]},net.policy_network.apply,lat,linen)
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
    def reference(c,d,n,v,s,z,active):
        o,p,k,h=c;kn,kl=jax.random.split(k)
        if not active:
            (_,m),p1,o1=original(p,n,d,kl,optimizer_state=o)
            return (o1,p1,kn,h),m
        (_,m),g=gradients.loss_and_pgrad(loss,axis,has_aux=True)(p,n,d,kl)
        x,a,y,mask,_=learning.gather_rows(d.observation['state'],d.action,d.next_observation['state'],v,s)
        (_,(_,_)),(sg,hg)=jax.value_and_grad(lambda sh,hp:learning.auxiliary(sh,hp,x,a,y,mask,z,lambda sh,ob:lat(sh,n,ob)),argnums=(0,1),has_aux=True)(actor.shared_get(p),h.params)
        mixed,_=learning.combine(actor.shared_get(g),sg,jp.asarray(True));combined=actor.shared_put(g,mixed)
        # This is checked before global clipping, not on the final Adam delta.
        forbidden=(g.policy['params']['hidden_3'],g.value,combined.policy['params']['hidden_3'],combined.value)
        u,o1=optim.update(combined,o);hu,ho=head_opt.update(hg,h.optimizer,h.params)
        return (o1,optax.apply_updates(p,u),kn,learning.HeadState(optax.apply_updates(h.params,hu),ho,h.count+1)),forbidden
    ref0=jax.pmap(lambda *a:reference(*a,False),axis_name=axis)(*args)
    got0,met0=step(*args,False,True)
    require(bool(np.asarray(met0['cap1_commit']).all()),'DISABLED_COMMIT')
    n0=compare_tree(jax,np,got0,ref0[0],'CAP1_DISABLED_STATE')
    compare_tree(jax,np,{k:met0[k] for k in ref0[1]},ref0[1],'CAP1_DISABLED_METRICS')
    ref1=jax.pmap(lambda *a:reference(*a,True),axis_name=axis)(*args)
    got1,met1=step(*args,True,True)
    require(bool(np.asarray(met1['cap1_commit']&met1['cap1_aux_active']&met1['cap1_head_update']).all()),'ACTIVE_COMMIT')
    n1=compare_tree(jax,np,got1,ref1[0],'CAP1_ACTIVE_STATE')
    forbidden=compare_tree(jax,np,ref1[1][:2],ref1[1][2:],'CAP1_FORBIDDEN_RAW_GRADIENT')
    require(int(np.asarray(met1['cap1_valid_rows']).item())==128*31 and int(np.asarray(met1['cap1_kl_rows']).item())==128,'ACTIVE_SUPPORT')
    bad,mbad=step(*args,True,False)
    require(not bool(np.asarray(mbad['cap1_commit']).any()),'REJECT_COMMIT')
    nbad=compare_tree(jax,np,bad,args[0],'CAP1_REJECT_STATE')
    require(sha((Path(root)/legacy.PTR_CLEAR_LAT_PARENT/legacy.PTR_CLEAR_FULL).read_bytes())==checkpoint.PARENT_SHA,'PARENT_UNCHANGED')
    return dict(status='DISPOSABLE_LEARNING_PASS',shape=[B,T],typed_parent_verified=True,disabled_state_leaves=n0,active_state_leaves=n1,forbidden_raw_gradient_leaves=forbidden,reject_state_leaves=nbad,reference_updates=2,cap1_proposals=3,physical_transitions=0,training_optimizer_updates=0,peak_vram_verified=False,native_scheduler_verified=False,training_authorized=False)
