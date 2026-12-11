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

def schedule(jax,np,key):
    """Exact R15 split/permutation order. Pure RNG arithmetic, no learner call."""
    k=np.asarray(key)
    need(k.shape==(2,) and k.dtype==np.uint32,'SGD key schema')
    order_rows=[]
    for epoch in range(UPDATES):
        key,kp=jax.random.split(key)
        order=jax.random.permutation(kp,LANES)
        ids=np.asarray(order)
        need(ids.shape==(LANES,) and ids.dtype.kind in 'iu' and
             np.array_equal(np.sort(ids),np.arange(LANES)),'epoch permutation')
        for mb in range(MINIBATCHES):
            key,kl=jax.random.split(key)
            idx=ids[mb*BATCH:(mb+1)*BATCH]
            order_rows.append(dict(epoch=epoch,minibatch=mb,indices=idx.copy(),
                                   loss_key=np.asarray(kl).copy(),next_key=np.asarray(key).copy()))
    return order_rows,np.asarray(key).copy()

def replay_schedule(jax,np,initial,rows,final):
    expected,key=schedule(jax,np,initial)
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
