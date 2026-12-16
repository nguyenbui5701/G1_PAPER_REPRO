"""Held P1 pinned PPO loss witness and exact minibatch schedule.

Source preparation only. No optimizer update, native loader, dispatch or commit.
"""
import ast
import hashlib
import inspect
from pathlib import Path
from .lf1_p0 import need, LANES, UNROLL
from .scratch_ppo import BATCH, MINIBATCHES, UPDATES, PPO

LOSS_BLOB='93d0b1e39a610d55a5a8ed5d5027fc8684945417'

def git_blob(raw):
    return hashlib.sha1(('blob %d\0'%len(raw)).encode()+raw).hexdigest()

def project_loss(losses):
    """Compile the exact installed pinned loss with one auxiliary return change.
    No monkeypatch or replacement objective. Verify actual callable code before
    constructing the projection. Auxiliary arrays retain actual time-first values.
    """
    fn=losses.compute_ppo_loss
    path=Path(inspect.getfile(losses))
    raw=path.read_bytes()
    need(git_blob(raw)==LOSS_BLOB,'pinned PPO loss source')
    source=raw.decode('utf-8')
    tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_ppo_loss']
    need(len(nodes)==1 and not nodes[0].decorator_list,'loss source inventory')
    node=nodes[0]
    text=ast.get_source_segment(source,node)
    # Compile the same whole module source without executing its imports.
    # Compare callable bytecode/constants/names to the installed function,
    # including compute_gae, before using its existing global namespace.
    import types
    compiled=compile(source,str(path),'exec',dont_inherit=True)
    def code(name):
        found=[c for c in compiled.co_consts if isinstance(c,types.CodeType) and c.co_name==name]
        need(len(found)==1,'pinned function inventory '+name)
        return found[0]
    def signature(c):
        return (c.co_code,c.co_names,c.co_varnames,c.co_argcount,c.co_kwonlyargcount,
                tuple(signature(x) if isinstance(x,types.CodeType) else x for x in c.co_consts))
    need(fn.__globals__ is losses.__dict__ and
         signature(fn.__code__)==signature(code('compute_ppo_loss')) and
         losses.compute_gae.__globals__ is losses.__dict__ and
         signature(losses.compute_gae.__code__)==signature(code('compute_gae')),
         'actual PPO callable identity')
    old="  if normalize_advantage:\n"
    new="  raw_advantages = advantages\n"+old
    need(text.count(old)==1,'advantage witness insertion')
    text=text.replace(old,new)
    old="  return total_loss, {"
    new="  metrics = {"
    need(text.count(old)==1 and text.endswith("  }"),'loss return insertion')
    text=text.replace(old,new)+"""
  witness = dict(logits=policy_logits, baseline=baseline, bootstrap=bootstrap_value,
                 target_logp=target_action_log_probs, behavior_logp=behaviour_action_log_probs,
                 vs=vs, raw_advantages=raw_advantages, advantages=advantages, ratio=rho_s,
                 rewards=rewards, truncation=truncation, termination=termination)
  return total_loss, (metrics, witness)
"""
    namespace=dict(losses.__dict__)
    exec(compile(text,str(path)+'::LF1_HELD_AUX','exec',dont_inherit=True),namespace)
    return namespace['compute_ppo_loss']

def schedule(jax,np,key,*,pilot_held=False):
    """Exact R15 split/permutation order. Pure RNG arithmetic, no learner call."""
    need(type(pilot_held) is bool,'SGD held pilot schedule scope')
    lanes=256 if pilot_held else LANES
    batch=lanes//MINIBATCHES
    need(lanes==MINIBATCHES*batch and (pilot_held or batch==BATCH),'SGD schedule shape')
    k=np.asarray(key)
    need(k.shape==(2,) and k.dtype==np.uint32,'SGD key schema')
    order_rows=[]
    for epoch in range(UPDATES):
        key,kp=jax.random.split(key)
        order=jax.random.permutation(kp,lanes)
        ids=np.asarray(order)
        need(ids.shape==(lanes,) and ids.dtype.kind in 'iu' and
             np.array_equal(np.sort(ids),np.arange(lanes)),'epoch permutation')
        for mb in range(MINIBATCHES):
            key,kl=jax.random.split(key)
            idx=ids[mb*batch:(mb+1)*batch]
            order_rows.append(dict(epoch=epoch,minibatch=mb,indices=idx.copy(),
                                   loss_key=np.asarray(kl).copy(),next_key=np.asarray(key).copy()))
    return order_rows,np.asarray(key).copy()

def replay_schedule(jax,np,initial,rows,final,*,pilot_held=False):
    expected,key=schedule(jax,np,initial,pilot_held=pilot_held)
    need(type(rows) is list and len(rows)==len(expected),'minibatch inventory')
    for a,b in zip(rows,expected):
        need(type(a) is dict and set(a)==set(b),'minibatch schema')
        for k in ('epoch','minibatch'):
            need(type(a[k]) is int and a[k]==b[k],'minibatch order')
        for k in ('indices','loss_key','next_key'):
            x=a[k];y=b[k]
            need(isinstance(x,np.ndarray) and x.dtype==y.dtype and x.shape==y.shape and
                 np.array_equal(x,y),'minibatch '+k)
    need(isinstance(final,np.ndarray) and final.dtype==key.dtype and
         final.shape==key.shape and np.array_equal(final,key),'final SGD key')
    return dict(updates_planned=len(rows),rng_schedule_replayed=True,
                optimizer_updates=0,committed=False,runtime_authorized=False)

def check_witness(np,w,*,lanes,unroll):
    """Finite, shape and boundary checks; diagnostics, not new loss tolerances."""
    need(type(lanes) is int and 1<=lanes<=BATCH and type(unroll) is int and
         1<=unroll<=UNROLL,'minibatch dimensions')
    shape=(unroll,lanes)
    fields={'logits':shape+(58,),'bootstrap':(lanes,)}
    fields.update({k:shape for k in ('baseline','target_logp','behavior_logp','vs',
        'raw_advantages','advantages','ratio','rewards','truncation','termination')})
    need(set(w)==set(fields),'loss witness inventory')
    for k,s in fields.items():
        a=np.asarray(w[k])
        need(a.shape==s and a.dtype==np.float32 and np.isfinite(a).all(),'loss witness '+k)
    tr=np.asarray(w['truncation']);te=np.asarray(w['termination'])
    need(np.all((tr==0)|(tr==1)) and np.all((te==0)|(te==1)) and
         not np.any((tr!=0)&(te!=0)),'loss boundary')
    ratio=np.asarray(w['ratio'])
    need(np.all(ratio>=0),'ratio domain')
    with np.errstate(over='ignore',under='ignore'):
        ref=np.exp(np.asarray(w['target_logp'],np.float64)-np.asarray(w['behavior_logp'],np.float64))
    need(np.isfinite(ref).all(),'reference ratio nonfinite')
    return dict(rows=lanes*unroll,ratio_min=float(ratio.min()),ratio_max=float(ratio.max()),
                ratio_zero=int((ratio==0).sum()),
                ratio_abs_error=float(np.max(np.abs(ref-ratio))),
                ratio_reference_diagnostic_only=True,optimizer_updates=0,
                runtime_authorized=False)

def prepare_loss_witness(jax,jp,np,losses,network,params,normalizer,data,key):
    """Actual production-shape forward-only loss projection, not SGD.
    Caller must separately bind the post-update normalizer and selected lanes.
    """
    need(data.reward.shape==(BATCH,UNROLL) and
         all(x.shape[:2]==(BATCH,UNROLL) for x in jax.tree_util.tree_leaves(data)),
         'production minibatch shape')
    loss=project_loss(losses)
    value,(metrics,witness)=loss(params,normalizer,data,key,network,**PPO)
    jax.block_until_ready((value,metrics,witness))
    need(all(x.dtype==jp.float32 and bool(jp.all(jp.isfinite(x)))
             for x in jax.tree_util.tree_leaves((value,metrics))),'loss finite')
    report=check_witness(np,witness,lanes=BATCH,unroll=UNROLL)
    return value,metrics,witness,report


def compiled_gradient(jax,losses,network):
    """Exact SAME JIT auxiliary objective for production and feasibility."""
    projected=project_loss(losses)
    def objective(p,n,d,k):
        return projected(p,n,d,k,network,**PPO)
    return jax.jit(jax.value_and_grad(objective,has_aux=True))


def gradient_witness(jax,jp,np,losses,network,params,normalizer,data,key):
    """Held production gradient-only preparation with aux from SAME loss call.
    Never invokes optimizer.update or applies parameter updates.
    Actual execution requires separate qualification/authorization.
    """
    need(data.reward.shape==(BATCH,UNROLL) and
         all(x.shape[:2]==(BATCH,UNROLL) for x in jax.tree_util.tree_leaves(data)),
         'production gradient shape')
    grad_fn=compiled_gradient(jax,losses,network)
    (value,(metrics,witness)),grad=grad_fn(params,normalizer,data,key)
    jax.block_until_ready((value,metrics,witness,grad))
    need(jax.tree_util.tree_structure(grad)==jax.tree_util.tree_structure(params),
         'gradient structure')
    need(all(a.shape==b.shape and a.dtype==b.dtype
             for a,b in zip(jax.tree_util.tree_leaves(grad),jax.tree_util.tree_leaves(params))),
         'gradient leaf schema')
    need(all(x.dtype==jp.float32 and bool(jp.all(jp.isfinite(x)))
             for x in jax.tree_util.tree_leaves((value,metrics,grad))),'gradient finite')
    report=check_witness(np,witness,lanes=BATCH,unroll=UNROLL)
    return value,metrics,witness,grad,report


def replay_minibatch(np,w,weights,behavior,gae,indices,limits,*,unroll=UNROLL,gradient=None,
                     pilot_held=False,scale_aware_ratio=False,continuation=False):
    """Independent current-weight Actor/Critic/GAE replay from selected rollout rows.
    Source packets must be independently verified and current weights bound by
    caller. This does not establish actual stats.update, RNG or Adam arithmetic.
    No extra loss/ratio tolerance or new acceptance threshold.
    """
    import math
    from .lf1_p1 import array,exact_limits,replay_gae
    exact_limits(limits)
    need(isinstance(indices,np.ndarray) and indices.ndim==1 and indices.dtype.kind in 'iu'
         and 1<=len(indices)<=BATCH,'selected lane schema')
    n=len(indices);shape=(n,unroll)
    total=behavior['obs'].shape[0]
    need(type(pilot_held) is bool,'WP5 minibatch pilot scope')
    need(type(continuation) is bool and (not continuation or
         (not pilot_held and (total,n,unroll)==(LANES,BATCH,UNROLL) and gradient is not None)),
         'WP5 continuation minibatch scope')
    need(type(scale_aware_ratio) is bool and (not scale_aware_ratio or
         ((pilot_held or continuation) and gradient is not None)),
         'WP5 scale-aware minibatch scope')
    full_batch=BATCH
    if pilot_held:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract(pilot_held=True)
        full_batch=proposal['minibatch_lanes']
        need((total,n,unroll)==(proposal['lanes'],full_batch,proposal['unroll']) and
             (total,full_batch,unroll)==(256,32,UNROLL),'WP5 pilot minibatch shape')
    need(1<=total<=LANES and np.all((indices>=0)&(indices<total)) and
         len(np.unique(indices))==n,'selected lane identity')
    report=check_witness(np,w,lanes=n,unroll=unroll)
    obs=array(np,behavior['obs'],(total,unroll,103),np.float32)[indices]
    raw=array(np,behavior['raw'],(total,unroll,29),np.float32)[indices]
    old=array(np,behavior['delivered'],(total,unroll),np.float32)[indices]
    reward=array(np,gae['reward'],(total,unroll),np.float32)[indices]
    discount=array(np,gae['discount'],(total,unroll),np.float32)[indices]
    tr=array(np,gae['truncation'],(total,unroll),np.float32)[indices]
    need(np.array_equal(w['behavior_logp'],old.T) and
         np.array_equal(w['rewards'],(reward*np.float32(.1)).T) and
         np.array_equal(w['truncation'],tr.T) and
         np.array_equal(w['termination'],((1-discount)*(1-tr)).T),'loss/rollout inputs')
    g=dict(obs=array(np,gae['obs'],(total,unroll,216),np.float32)[indices],
           last_obs=array(np,gae['last_obs'],(total,216),np.float32)[indices],
           reward=reward,discount=discount,truncation=tr,
           values=np.asarray(w['baseline']).T,bootstrap=np.asarray(w['bootstrap']),
           vs=np.asarray(w['vs']).T,advantages=np.asarray(w['raw_advantages']).T)
    comparison=critic_values=None
    if gradient is not None:
        # Cold replay: the same independent FP64 forward supplies log-prob
        # and critic values. No result is accepted until frozen GAE gates pass.
        need((n,unroll)==(full_batch,UNROLL),'WP5 gradient reference needs full minibatch')
        from .lf1_r4_solver_exit_witness import wp4_gradient_reference
        P="['learner']['params']";N="['learner']['normalizer']";D="['data']"
        E=D+".extras['policy_extras']"
        a={P+k[len("['params']"):]:v for k,v in weights.items() if k.startswith("['params']")}
        a.update({N+k[len("['normalizer']"):]:v for k,v in weights.items() if k.startswith("['normalizer']")})
        a.update({D+".observation['state']":obs,D+".observation['privileged_state']":g['obs'],
                  E+"['raw_action']":raw,E+"['log_prob']":old})
        need(type(gradient) is dict and all(k.startswith("['params']") for k in gradient),
             'WP5 gradient packet inventory')
        actual={"['gradient']"+k[len("['params']"):]:v for k,v in gradient.items()}
        critic_values=np.empty(shape,np.float64)
        comparison,_=wp4_gradient_reference(np,a,actual,detached={
            k:w[k] for k in ('vs','raw_advantages','advantages','ratio','target_logp')},
            critic_out=critic_values,scale_aware_ratio=scale_aware_ratio)
        need(comparison['comparison']['comparison_complete'] and comparison['gradient_leaves']==18 and
             comparison['gradient_elements']==457979 and comparison['rows']==full_batch*UNROLL,
             'WP5 all-row gradient reference inventory')
    # Current minibatch normalizer and params, not old behavior weights.
    if gradient is None:
        mean=array(np,weights["['normalizer'].mean['state']"],(103,),np.float32)
        std=array(np,weights["['normalizer'].std['state']"],(103,),np.float32)
        need(np.all(std>0),'actor normalizer')
        layers=[];sizes=(103,512,256,64,58)
        for i,(a,b) in enumerate(zip(sizes,sizes[1:])):
            prefix="['params'].policy['params']['hidden_"+str(i)+"']"
            layers.append((array(np,weights[prefix+"['kernel']"],(a,b),np.float32).astype(np.float64),
                           array(np,weights[prefix+"['bias']"],(b,),np.float32).astype(np.float64)))
    x=obs.reshape(-1,103);z=raw.reshape(-1,29).astype(np.float64)
    actual=np.asarray(w['logits']).transpose(1,0,2).reshape(-1,58)
    target=np.asarray(w['target_logp']).T.reshape(-1)
    def density(logits,z):
        mu,s=np.split(logits,2,axis=-1)
        s=np.logaddexp(0.,s)+.001
        return np.sum(-.5*((z-mu)/s)**2-.5*math.log(2*math.pi)-np.log(s)
                      -2*(math.log(2)-z-np.logaddexp(0.,-2*z)),axis=-1)
    maximum=0. if comparison is None else comparison['logprob_max_error'];density_max=0.
    for begin in range(0,len(x),8192):
        sl=slice(begin,min(begin+8192,len(x)))
        if gradient is None:
            y=(x[sl].astype(np.float64)-mean)/std
            for i,(a,b) in enumerate(layers):
                y=y@a+b
                if i!=3:y=y*np.exp(-np.logaddexp(0.,-y))
            ref=density(y,z[sl])
            need(np.isfinite(ref).all(),'current actor reference')
            maximum=max(maximum,float(np.max(np.abs(ref-target[sl]))))
        actual_ref=density(actual[sl].astype(np.float64),z[sl])
        need(np.isfinite(actual_ref).all(),'current actor reference')
        density_max=max(density_max,float(np.max(np.abs(actual_ref-target[sl]))))
    result=replay_gae(np,weights,g,n,unroll,limits,_reference_values=critic_values)
    report=dict(report,actor_max_error=maximum,actual_logits_density_max_error=density_max,
                gae=result,existing_numerical_limits_pass=bool(maximum<=limits['logprob_abs']
                and density_max<=limits['logprob_abs'] and result['pass_gate']),
                current_weights_bound=False,optimizer_evidence_verified=False,committed=False)
    if comparison is not None:
        need(report['existing_numerical_limits_pass'],'WP5 fused Actor/Critic/GAE gates')
        report['gradient_reference']=comparison
    return report
