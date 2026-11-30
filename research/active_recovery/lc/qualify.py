"""Focused M40-R5C qualification: real pinned PPO loss on synthetic CUDA arrays.

No native environment construction, rollout, checkpoint restore or training dispatch.
The optimizer tests modify only disposable synthetic parameters.
"""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from importlib.machinery import PathFinder
from . import held as h, integration as lc, binding

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'m463_runs/m470_h4_m40_lc_r5c_qual.json'
ROOT_BLOB='e09c35a82f06a97fe5406ba36bb3fd9664913583'
V3_QUAL_BLOB='3bcd6d9742eb5d7c2800987403bba8664a97f6e8'
DEPS={
 'training/acting.py':'ec6f81d3e3c48e96a22f7df292fb1a98b63f938d',
 'training/agents/ppo/losses.py':h.BRAX_LOSSES_BLOB,
 'training/gradients.py':'185419fb4ea35d232be50ebf3561e850f74ea692',
 'training/acme/running_statistics.py':'4361e185b49917543dfa759feb521be14aeaa487',
 'training/agents/ppo/networks.py':'1922bad3499988bc664c3024f9640332d66982d5',
}
def req(ok,label):
    if not bool(ok):
        raise RuntimeError('LC_QUAL_'+label)

def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],timeout=30).strip().decode()

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def fixture_metrics(np, row):
    out={k:0 for k in lc.lc_schema()}
    cross=dict(all=lc.ROWS, eligible=row['iarl3_eligible'],
               safe=row['iarl3_eligible']-row['iarl3_unsafe_eligible'],
               unsafe=row['iarl3_unsafe_eligible'],pending=row['iarl3_cycle_pending_rows'])
    req(cross['unsafe']==0 and all(row['iarl3_'+k]==0 for k in
        ('net','progress_marginal_pos','progress_marginal_neg','reserve_marginal_pos',
         'reserve_marginal_neg','positive_transfer','final_marginal_pos','cycle_safe')), 'CALLBACK_FIXTURE_SCOPE')
    for g,n in cross.items():
        out['lc_tag_'+g+'_rows']=int(n)
        out['lc_loss_'+g+'_visits']=int(n)*5
    out['lc_safety_eligible_0']=int(cross['eligible'])
    out['lc_safety_pending_0']=int(cross['pending'])
    for p in range(6):
        out[f'lc_safety_phase_{p}_0']=int(row[f'iarl3_phase_{p}'])
    lc.validate_lc(out,row,1)
    return out

def callback_qualification():
    from ..v3 import binding as v3b, qualify as q
    ns,adapters=v3b.build(ROOT)
    ns=dict(ns,ptr_clear_lat_read_ledgers=lc.exposure)
    pairs=(
      ("    fn=types.FunctionType(ns['ptr_clear_lat_chunk_callback'].__code__,private)\n",
       "    fn=lc_callback_factory(ns,private)\n"),
      ("        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n",
       "        lc_rolls=[lc_fixture_metrics(np,z) for z in rolls]\n"
       "        metrics.update({k:np.asarray([z[k] for z in lc_rolls],np.float64) for k in lc_schema()})\n"
       "        metrics['r12_chunk_failed']=np.asarray(0.,np.float64)\n"),
      ("len(result['checks'])==86", "len(result['checks'])==90"),
      ("exposure_checks=86,", "exposure_checks=90,"),
      ("    mutations.append('scalar_collapse')\n",
       "    mutations.append('scalar_collapse')\n"
       "    bad=dict(first_metrics);del bad['lc_loss_all_visits']\n"
       "    reject(lambda:fresh(1,object(),first_env,bad),'LC_CALLBACK_METRICS');mutations.append('missing_lc')\n"
       "    bad=dict(first_metrics);bad['lc_loss_all_visits']=np.asarray(1.,np.float64)\n"
       "    reject(lambda:fresh(1,object(),first_env,bad),'LC_CALLBACK_METRICS');mutations.append('scalar_lc')\n"
       "    bad=dict(first_metrics);bad['lc_loss_all_visits']=bad['lc_loss_all_visits'].copy();bad['lc_loss_all_visits'][0]+=1\n"
       "    reject(lambda:fresh(1,object(),first_env,bad),'LC_COUNT lc_loss_all_visits');mutations.append('lc_visit_count')\n"
       "    a.req(not fresh_report.get('clear_chunks') and not fresh_persists,'LC_CALLBACK_REJECT_SIDE_EFFECT')\n"),
    )
    fixture=h._build(q,'callback_fixture',V3_QUAL_BLOB,pairs,
                     {'lc_callback_factory':binding.callback_factory,'lc_fixture_metrics':fixture_metrics,
                      'lc_schema':lc.lc_schema})
    result=fixture(ROOT,ns)
    req(result['chunks']==8 and result['epochs']==2 and result['exposure_checks']==90
        and len(result['mutations'])==9,'CALLBACK_RESULT')
    return result,adapters

def compare_tree(jax,np,a,b,label):
    la,ta=jax.tree_util.tree_flatten(a);lb,tb=jax.tree_util.tree_flatten(b)
    req(ta==tb and len(la)==len(lb),'TREE_'+label)
    for i,(x,y) in enumerate(zip(la,lb)):
        x=np.asarray(jax.device_get(x));y=np.asarray(jax.device_get(y))
        req(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all() and np.isfinite(y).all()
            and x.tobytes()==y.tobytes(),f'BITWISE_{label}_{i}')
    return len(la)

def loss_qualification():
    # Match existing historical nvcc bootstrap path; fail if missing, never fall back.
    sys.path.insert(0,str(ROOT.parent/'G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1'))
    from nvcc_compat import apply
    print('LC_NVCC_COMPAT',apply(),flush=True)
    import jax
    import jax.numpy as jp
    import numpy as np
    import optax
    from brax.training import acting,gradients,types
    from brax.training.acme import running_statistics as rs
    from brax.training.agents.ppo import losses,networks
    imported=(acting,losses,gradients,rs,networks)
    for module,blob in zip(imported,DEPS.values()):
        req(h.git_blob(Path(module.__file__).read_bytes())==blob,'IMPORTED_DEPENDENCY_'+module.__name__)
    req(jax.__version__=='0.4.35' and jax.default_backend() in ('gpu','cuda')
        and len(jax.local_devices())==1 and jax.local_devices()[0].platform in ('gpu','cuda'),'CUDA')
    # Full historical network widths, synthetic privileged width (not native schema).
    B,T,A=8,32,29
    obs_size={'state':(103,), 'privileged_state':(200,)}
    net=networks.make_ppo_networks(obs_size,A,preprocess_observations_fn=rs.normalize,
           policy_hidden_layer_sizes=(512,256,64),value_hidden_layer_sizes=(256,256,256,256),
           policy_obs_key='state',value_obs_key='privileged_state')
    keys=jax.random.split(jax.random.PRNGKey(8401),8)
    obs={k:jax.random.normal(keys[j],(B,T)+s,dtype=jp.float32)*.1 for j,(k,s) in enumerate(obs_size.items())}
    nxt={k:jp.roll(x,-1,axis=1) for k,x in obs.items()}
    norm=rs.init_state({k:jp.zeros(s,jp.float32) for k,s in obs_size.items()})
    norm=rs.update(norm,obs)
    params=losses.PPONetworkParams(policy=net.policy_network.init(keys[2]),value=net.value_network.init(keys[3]))
    dist=net.parametric_action_distribution
    logits=net.policy_network.apply(norm,params.policy,obs)
    action=dist.sample_no_postprocessing(logits,keys[4])
    logp=dist.log_prob(logits,action)+jp.where(jp.arange(T)[None,:]%2==0,.4,-.4)
    base=jp.broadcast_to(jp.linspace(-.03,.03,T,dtype=jp.float32),(B,T))
    delta=jp.broadcast_to(jp.where(jp.arange(T)%2==0,.001,-.001).astype(jp.float32),(B,T))
    trunc=jp.zeros((B,T),jp.float32).at[0,11].set(1)
    discount=jp.ones((B,T),jp.float32).at[1,17].set(0).at[0,11].set(0)
    tag=jp.where(delta>0,jp.int32(h.BITS['eligible']|h.BITS['safe']|h.BITS['progress_pos']),
                jp.int32(h.BITS['eligible']|h.BITS['safe']|h.BITS['progress_neg']))
    data=types.Transition(observation=obs,action=dist.postprocess(action),reward=base+delta,discount=discount,
        next_observation=nxt,extras={'state_extras':{'truncation':trunc,'ptr_clear_delivered':base,h.CREDIT_KEY:tag},
                                    'policy_extras':{'raw_action':action,'log_prob':logp}})
    results=[]
    shadow=lc.build_shadow_loss()
    for label,normalize,zero in (('normalized',True,False),('zero_delta',True,True),('unnormalized',False,False)):
        d=data
        if zero:
            d=d._replace(reward=base,extras={**d.extras,'state_extras':{**d.extras['state_extras'],h.CREDIT_KEY:
                jp.full((B,T),h.BITS['eligible']|h.BITS['safe'],jp.int32)}})
        kw=dict(ppo_network=net,entropy_cost=0.,discounting=.98,reward_scaling=.1,gae_lambda=.95,
                clipping_epsilon=.2,normalize_advantage=normalize)
        old=functools.partial(losses.compute_ppo_loss,**kw)
        new=functools.partial(shadow,**kw)
        old_grad=jax.jit(jax.value_and_grad(old,has_aux=True))
        new_grad=jax.jit(jax.value_and_grad(new,has_aux=True))
        (lo,mo),go=old_grad(params,norm,d,keys[5])
        (ln,mn),gn=new_grad(params,norm,d,keys[5])
        loss_count=compare_tree(jax,np,(lo,mo),(ln,{k:mn[k] for k in mo}),label+'_loss')
        grad_count=compare_tree(jax,np,go,gn,label+'_grad')
        req(int(mn['lc_loss_all_visits'])==B*T and int(mn['lc_loss_nonfinite_visits'])==0
            and int(mn['lc_loss_shadow_nonfinite_visits'])==0,'LOSS_VISITS')
        if zero:
            req(all(float(v)==0 for k,v in mn.items() if k.endswith(('_difference_sum','_positive_switch'))),'ZERO_DELTA_SHADOW')
        else:
            req(float(mn['lc_loss_progress_pos_raw_difference_sum'])!=0 and
                float(mn['lc_loss_progress_neg_raw_difference_sum'])!=0,'MATERIAL_SHADOW')
        optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(learning_rate=.0001))
        axis='lc_fixture'
        def step(fn):
            upd=gradients.gradient_update_fn(fn,optimizer,pmap_axis_name=axis,has_aux=True)
            return jax.pmap(lambda p,n,d,k,o:upd(p,n,d,k,optimizer_state=o),axis_name=axis)
        old_step,new_step=step(old),step(new)
        replicate=lambda v:jax.device_put_replicated(v,jax.local_devices())
        p0=p1=replicate(params);s0=s1=replicate(optimizer.init(params))
        nr,dr=replicate(norm),replicate(d)
        checks=[]
        for k in (keys[6],keys[7]):
            kr=replicate(k)
            (v0,m0),p0,s0=old_step(p0,nr,dr,kr,s0)
            (v1,m1),p1,s1=new_step(p1,nr,dr,kr,s1)
            compare_tree(jax,np,(v0,m0),(v1,{key:m1[key] for key in m0}),label+'_update_loss')
            checks.append(dict(params=compare_tree(jax,np,p0,p1,label+'_params'),
                               adam=compare_tree(jax,np,s0,s1,label+'_adam')))
        results.append(dict(case=label,loss_leaves=loss_count,gradient_leaves=grad_count,
                            synthetic_update_pairs=checks,visits=int(mn['lc_loss_all_visits'])))
        print('LC_LOSS_CASE_PASS',label,flush=True)
    from importlib.metadata import version
    return dict(cases=results,backend=jax.default_backend(),device=str(jax.local_devices()[0]),
                package_versions={k:version(k) for k in ('jax','jaxlib','optax','flax')},
                synthetic_batch=[B,T],synthetic_action=A,synthetic_privileged_width=200,
                bitwise=True,actual_training=False,disposable_update_pairs=6)

def main():
    from ..v3 import runtime as v3rt
    import m463_push_ppo_train as legacy
    p=argparse.ArgumentParser();p.add_argument('--expected-head',required=True);args=p.parse_args()
    req(git('rev-parse','HEAD')==args.expected_head and git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
        and not git('status','--porcelain','--untracked-files=no'),'HEAD')
    req(git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==ROOT_BLOB and legacy.ssrpc_static_no_native()
        and v3rt._CONTEXT is None,'HOLD')
    req(OUT.parent.is_dir() and not OUT.parent.is_symlink() and not OUT.exists() and not OUT.is_symlink(),'OUTPUT')
    spec=PathFinder.find_spec('brax',sys.path);req(spec is not None and spec.origin is not None,'BRAX_SPEC')
    brax=Path(spec.origin).resolve().parent
    for rel,blob in DEPS.items():
        req(h.git_blob((brax/rel).read_bytes())==blob,'DEPENDENCY_'+rel)
    raw=(brax/'training/agents/ppo/train.py').read_bytes()
    generated,original=v3rt.generated_source(raw)
    held=lc.make_held_source(generated)
    req(digest(held.encode())=='50805c2f4ad077aea94effc4467303103a9c2baea23e4f8d437d62de9aa08e75','GENERATED_PIN')
    req(held.index('data,lc_bad,lc_tag,lc_reason=bind_credit(')<held.index('r12_valid=~jnp.any(r12_bad)')<
        held.index('jax.lax.cond(r12_valid,r12_update,r12_reject,None)'),'PRE_SGD')
    cb,adapters=callback_qualification()
    req(legacy.ssrpc_static_no_native() and v3rt._CONTEXT is None,'STATIC_CALLBACK_END')
    print('LC_CALLBACK_PASS',json.dumps(cb,sort_keys=True),flush=True)
    loss=loss_qualification()
    names=['research/active_recovery/lc/'+n+'.py' for n in ('__init__','held','integration','binding','qualify')]
    names.append('m463_iarl_lc_qual_launcher.sh')
    source={}
    for n in names:
        raw=(ROOT/n).read_bytes()
        req(h.git_blob(raw)==git('rev-parse','HEAD:'+n),'SOURCE_'+n)
        source[n]=digest(raw)
    report=dict(status='LC_FOCUSED_QUALIFICATION_PASS',source_head=args.expected_head,source=source,
        dependency_blobs=DEPS,generated_v3_sha256=lc.V3_GENERATED_SHA,generated_lc_sha256=digest(held.encode()),
        original_train_sha256=original,adapter=adapters,callback=cb,loss=loss,raw_extra_bytes=125*1024**2,
        zero_native_execution=True,zero_physical_transitions=True,zero_training_optimizer_updates=True,
        runtime_held=True,typed_restore_verified=False,production_worker_verified=False,peak_vram_verified=False,
        promotion_authorized=False)
    payload=(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n').encode()
    req(len(payload)<=65536,'REPORT_CAP')
    with OUT.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    print('LC_FOCUSED_QUALIFICATION_PASS '+digest(payload),flush=True)
if __name__=='__main__':
    main()
