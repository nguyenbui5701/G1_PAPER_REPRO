"""LF1-P1 held rollout optimizer transaction. No runtime authority.

The entry remains hard-locked until a distinct reviewed production loader and
supervisor exist. Static tests exercise only host evidence and normalization.
"""
import inspect
from pathlib import Path
from .lf1_p0 import LANES, UNROLL, ROWS, UPDATES, need, canonical
from .lf1_p1 import read_pre_sgd
from .lf1_p1_chain import (read_packet, write_packet, manifest, directory,
                          PACKET_CAP, MANIFEST_CAP, write_state, bind_anchor)
from .lf1_p1_state import CAP, read_state, exact, sha
from .lf1_p1_ppo_witness import (git_blob, schedule, replay_minibatch, project_loss,
                                 check_witness, PPO, BATCH)
from .fullstate import leaf_packet, decode_leaf_packet

STATS_BLOB='4361e185b49917543dfa759feb521be14aeaa487'
OBS={'state':103,'privileged_state':216}

def require_production_authority():
    # Deliberately no caller-supplied boolean or environment-variable bypass.
    raise RuntimeError('LF1 production transaction HELD: no reviewed supervisor/authority')

def flat(np,raw):
    return decode_leaf_packet(np,raw)[1]

def pack(jax,np,value,cap=PACKET_CAP):
    return leaf_packet(jax,np,value,cap)

def norm_leaves(np,a):
    names={"['normalizer'].count"}
    for kind in ('mean','std','summed_variance'):
        names.update("['normalizer']."+kind+"['"+k+"']" for k in OBS)
    need(set(a)==names,'normalizer inventory')
    count=a["['normalizer'].count"]
    need(count.shape==() and count.dtype==np.float32 and np.isfinite(count)
         and float(count)>=0,'normalizer count')
    for k,d in OBS.items():
        for kind in ('mean','std','summed_variance'):
            x=a["['normalizer']."+kind+"['"+k+"']"]
            need(x.shape==(d,) and x.dtype==np.float32 and np.isfinite(x).all(),'normalizer leaf '+k)
            if kind=='std':need(np.all(x>0),'normalizer std')
    return float(count)

def normalizer_reference(np,before,after,obs,*,rows=ROWS,previous_count=None):
    """Independent float64 Welford diagnostics; no new numeric acceptance limit.

    The frozen algorithm is unweighted, single-device, with the pinned std
    clamp. Count and inventory are exact; cross-backend reduction errors are
    reported, not silently accepted as an approved normalizer tolerance.
    """
    old=norm_leaves(np,before);new=norm_leaves(np,after)
    need(type(rows) is int and 0<rows<=ROWS and set(obs)==set(OBS),'normalizer input inventory')
    if previous_count is not None:need(old==previous_count,'previous normalizer count')
    need(new==old+rows,'normalizer sample count')
    out={}
    for k,d in OBS.items():
        x=np.asarray(obs[k])
        need(x.ndim==3 and x.shape[-1]==d and x.shape[0]*x.shape[1]==rows
             and x.dtype==np.float32 and np.isfinite(x).all(),'observation '+k)
        pre="['normalizer']."
        key=lambda kind:pre+kind+"['"+k+"']"
        mu=before[key('mean')].astype(np.float64)
        sv=before[key('summed_variance')].astype(np.float64)
        # Bounded independent reference, no full float64 rollout copy.
        x=x.reshape(-1,d)
        total=np.zeros(d,np.float64)
        for i in range(0,rows,8192):total+=(x[i:i+8192].astype(np.float64)-mu).sum(axis=0)
        mean=mu+total/new
        for i in range(0,rows,8192):
            y=x[i:i+8192].astype(np.float64)
            sv+=((y-mu)*(y-mean)).sum(axis=0)
        std=np.clip(np.sqrt(np.maximum(sv,0)/new),1e-6,1e6)
        out[k]={kind:float(np.max(np.abs(ref-after[key(kind)])))
                for kind,ref in [('mean',mean),('summed_variance',sv),('std',std)]}
    return dict(count_before=old,count_after=new,rows=rows,errors=out,
                independent_numeric_gate=None,exact_count=True)

def bind_loss_inputs(np,data,behavior,gae,*,lanes=LANES,unroll=UNROLL):
    """Bind actual inputs used by stats.update and loss to persisted rollout."""
    need(set(data.observation)==set(OBS),'observation inventory')
    p=data.extras['policy_extras'];s=data.extras['state_extras']
    pairs=[('actor obs',data.observation['state'],behavior['obs'],(lanes,unroll,103)),
           ('critic obs',data.observation['privileged_state'],gae['obs'],(lanes,unroll,216)),
           ('bootstrap obs',data.next_observation['privileged_state'][:,-1],gae['last_obs'],(lanes,216)),
           ('raw action',p['raw_action'],behavior['raw'],(lanes,unroll,29)),
           ('action',data.action,behavior['action'],(lanes,unroll,29)),
           ('old logp',p['log_prob'],behavior['delivered'],(lanes,unroll)),
           ('reward',data.reward,gae['reward'],(lanes,unroll)),
           ('discount',data.discount,gae['discount'],(lanes,unroll)),
           ('truncation',s['truncation'],gae['truncation'],(lanes,unroll))]
    for name,x,y,shape in pairs:
        x=np.asarray(x);y=np.asarray(y)
        need(x.shape==y.shape==shape and x.dtype==y.dtype==np.float32 and
             np.isfinite(x).all(),'loss input schema '+name)
        exact({name:x},{name:y},'actual loss input')
    return True

def bind_normalizer(jax,np,stats,old,obs,rollout):
    """Actual pinned normalizer call, once per rollout; no parameter update."""
    raw=Path(inspect.getfile(stats)).read_bytes()
    need(git_blob(raw)==STATS_BLOB,'pinned statistics source')
    before=flat(np,pack(jax,np,dict(normalizer=old)))
    need(type(rollout) is int and rollout>=0 and norm_leaves(np,before)==rollout*ROWS,
         'normalizer lineage')
    need(set(obs)==set(OBS) and all(obs[k].shape==(LANES,UNROLL,d) for k,d in OBS.items()),
         'production normalizer input')
    new=stats.update(old,obs)
    jax.block_until_ready(new)
    after=flat(np,pack(jax,np,dict(normalizer=new)))
    report=normalizer_reference(np,before,after,obs,previous_count=rollout*ROWS)
    return new,report

def bind_optimizer_edge(np,before,after,grad,updates):
    """Exact schema and finite arrays plus count and parameter-add diagnostics.

    Does NOT prove Adam moment arithmetic, gradient origin or bit-exact
    cross-backend application. Those must be separately qualified.
    """
    def params(a):return {k:v for k,v in a.items() if k.startswith("['params']")}
    def opt(a):return {k:v for k,v in a.items() if k.startswith("['optimizer']")}
    p=params(before);q=params(after);o=opt(before);n=opt(after)
    need(p and o and set(p)|set(o)==set(before) and set(q)|set(n)==set(after)
         and set(p)==set(q)==set(grad)==set(updates) and set(o)==set(n),'optimizer inventory')
    err=0.
    for k in p:
        a,b,g,u=p[k],q[k],grad[k],updates[k]
        need(a.shape==b.shape==g.shape==u.shape and a.dtype==b.dtype==g.dtype==u.dtype==np.float32
             and all(np.isfinite(x).all() for x in (a,b,g,u)),'parameter schema '+k)
        err=max(err,float(np.max(np.abs(a.astype(np.float64)+u.astype(np.float64)-b))))
    counts=[k for k in o if k.endswith('.count')]
    need(len(counts)==1,'Adam counter inventory')
    for k in o:
        a,b=o[k],n[k]
        need(a.shape==b.shape and a.dtype==b.dtype and np.isfinite(a).all() and np.isfinite(b).all(),
             'optimizer leaf '+k)
        if k in counts:need(a.shape==() and a.dtype.kind in 'iu' and int(b)==int(a)+1,'Adam counter')
        else:need(a.dtype==np.float32,'Adam moment dtype')
    return dict(adam_count=int(n[counts[0]]),parameter_add_max_error=err,
                adam_arithmetic_verified=False,committed=False)

def _candidate_rollout(jax,jp,np,optax,stats,losses,network,state,audited,
                       *,root,rollout_path,manifest_receipt,model,limits,journal,local_rollout):
    """Prepared actual transaction body, hard-held at entry.

    The eventual supervisor must provide admitted device/network, actual
    collector and counters; no callable or self-reported PASS grants authority.
    """
    require_production_authority()
    root=directory(root);path=directory(rollout_path)
    need(audited['pre_sgd_measurements_pass'] is True,'audit status')
    report=read_pre_sgd(np,path,manifest_receipt,model,limits)
    need(report['pre_sgd_measurements_pass'] is True,'persisted pre-SGD gate')
    m=manifest(path/'manifest.json',manifest_receipt,PACKET_CAP);a=m['artifacts']
    def get(name):return read_packet(path/name,a[name],PACKET_CAP)
    def fields(name):return {k[2:-2]:v for k,v in flat(np,get(name)).items()}
    behavior=fields('behavior.leaf');gae=fields('gae.leaf')
    data=audited['data'];bind_loss_inputs(np,data,behavior,gae)
    r=state['rollouts'];before=pack(jax,np,state,CAP)
    _,_,groups=read_state(np,before,sha(before),r)
    exact(dict(groups['params'],**groups['normalizer']),flat(np,get('weights.leaf')),'pre-SGD state')
    bind_anchor(np,before,sha(before),r,get('start.leaf'))
    collected=dict(state,environment=audited['environment'],collector_key=audited['collector_key'])
    c=pack(jax,np,collected,CAP)
    bind_anchor(np,c,sha(c),r,get('end.leaf'))
    journal.append(dict(kind='pre_sgd',rollout=local_rollout,controls=ROWS,
                        behavior_packet=a['behavior.leaf']['sha256'],gae_packet=a['gae.leaf']['sha256'],
                        physical_packet=manifest_receipt['sha256']))
    # Exclusive evidence directory separate from fixed P1 measurement inventory.
    states=directory(root/'states')
    boundary=states/('boundary_%02d.leaf'%local_rollout)
    need(read_packet(boundary,dict(bytes=len(before),sha256=sha(before)),CAP)==before,'initial boundary packet')
    work=root/('optimizer_%02d'%local_rollout);work.mkdir(exist_ok=False)
    collected_receipt=write_packet(states/('collected_%02d.leaf'%local_rollout),c,CAP)
    normalizer,norm_report=bind_normalizer(jax,np,stats,state['normalizer'],data.observation,r)
    norm=write_packet(work/'normalizer.leaf',pack(jax,np,dict(normalizer=normalizer)),PACKET_CAP)
    params=state['params'];os=state['optimizer']
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(1e-4))
    rows,final=schedule(jax,np,state['sgd_key'])
    # Build one compiled projected objective, not forty distinct JIT functions.
    projected=project_loss(losses)
    def objective(p,n,d,k):return projected(p,n,d,k,network,**PPO)
    grad_fn=jax.jit(jax.value_and_grad(objective,has_aux=True))
    @jax.jit
    def apply(p,o,g):
        u,n=optimizer.update(g,o,p)
        return optax.apply_updates(p,u),n,u
    previous=pack(jax,np,dict(params=params,optimizer=os))
    initial_optimizer=write_packet(work/'initial_optimizer.leaf',previous,PACKET_CAP)
    receipts=[]
    for i,row in enumerate(rows):
        directory_name=work/('update_%02d'%i);directory_name.mkdir(exist_ok=False)
        def put(name,value):
            return write_packet(directory_name/name,pack(jax,np,value),PACKET_CAP)
        inputs=put('schedule.leaf',row)
        weights=put('weights.leaf',dict(params=params,normalizer=normalizer))
        mb=jax.tree_util.tree_map(lambda x:x[row['indices']],data)
        key=jp.asarray(row['loss_key'])
        # Charge the update attempt before backward, even if Adam never runs.
        journal.append(dict(kind='sgd_begin',rollout=local_rollout,update=i))
        (loss,(metrics,witness)),grad=grad_fn(params,normalizer,mb,key)
        jax.block_until_ready((loss,metrics,witness,grad))
        check_witness(np,witness,lanes=BATCH,unroll=UNROLL)
        need(jax.tree_util.tree_structure(grad)==jax.tree_util.tree_structure(params)
             and all(x.dtype==jp.float32 and bool(jp.all(jp.isfinite(x)))
                     for x in jax.tree_util.tree_leaves((loss,metrics,grad))),'gradient finite/schema')
        replay=replay_minibatch(np,witness,flat(np,pack(jax,np,dict(params=params,normalizer=normalizer))),
                              behavior,gae,row['indices'],limits)
        need(replay['existing_numerical_limits_pass'],'actual minibatch numeric gate')
        w=put('witness.leaf',witness);g=put('gradient.leaf',dict(params=grad))
        # Separate durable Adam invocation witness; no retry on STOP.
        adam_begin=write_packet(directory_name/'adam_begin.json',canonical(dict(update=i,gradient=g['sha256'])),MANIFEST_CAP)
        p2,o2,u=apply(params,os,grad)
        jax.block_until_ready((p2,o2,u))
        after=pack(jax,np,dict(params=p2,optimizer=o2))
        update=put('updates.leaf',dict(params=u))
        edge=bind_optimizer_edge(np,flat(np,previous),flat(np,after),
                                 flat(np,pack(jax,np,dict(params=grad))),
                                 flat(np,pack(jax,np,dict(params=u))))
        need(edge['adam_count']==r*UPDATES+i+1,'global Adam count')
        post=write_packet(directory_name/'after.leaf',after,PACKET_CAP)
        metric=put('metrics.leaf',dict(loss=loss,metrics=metrics))
        receipt=write_packet(directory_name/'manifest.json',canonical(dict(
            update=i,previous=sha(previous),schedule=inputs,weights=weights,
            witness=w,gradient=g,adam_begin=adam_begin,updates=update,after=post,metrics=metric)),MANIFEST_CAP)
        journal.append(dict(kind='sgd_end',rollout=local_rollout,update=i,metrics=receipt['sha256']))
        receipts.append(receipt);params,os,previous=p2,o2,after
    candidate=dict(collected,params=params,optimizer=os,normalizer=normalizer,
                   sgd_key=jp.asarray(final),env_steps=state['env_steps']+ROWS,
                   optimizer_updates=state['optimizer_updates']+UPDATES,rollouts=r+1)
    candidate_receipt=write_state(states/('boundary_%02d.leaf'%(local_rollout+1)),jax,np,candidate,r+1)
    transaction_receipt=write_packet(work/'manifest.json',canonical(dict(schema='LF1_P1_OPTIMIZER_1',
        rollout=r,normalizer=norm,initial_optimizer=initial_optimizer,updates=receipts,before=sha(before),collected=collected_receipt,
        candidate=candidate_receipt,pre_sgd=manifest_receipt['sha256'])),MANIFEST_CAP)
    journal.append(dict(kind='rollout_end',rollout=local_rollout,after=candidate_receipt['sha256']))
    return candidate,dict(normalizer=norm,normalizer_diagnostic=norm_report,
                          updates=receipts,transaction=transaction_receipt,collected=collected_receipt,
                          candidate=candidate_receipt,committed=False,runtime_authorized=False)


def subset(a,name):
    return {k:v for k,v in a.items() if k.startswith("['"+name+"']")}

def read_update_edge(np,path,receipt,*,previous,normalizer,expected_row,event,global_update,
                     behavior,gae,limits):
    """Re-open an actual update edge; never trust producer metrics/booleans."""
    path=directory(path)
    u=manifest(path/'manifest.json',receipt,MANIFEST_CAP)
    need(set(u)=={'update','previous','schedule','weights','witness','gradient','adam_begin',
                  'updates','after','metrics'} and type(u['update']) is int
         and u['update']==event['update'] and u['previous']==sha(previous)
         and event['metrics']==receipt['sha256'],'update manifest/journal identity')
    names={'manifest.json','adam_begin.json'}|{k+'.leaf' for k in
        ('schedule','weights','witness','gradient','updates','after','metrics')}
    need({p.name for p in path.iterdir()}==names,'update artifact inventory')
    def read(k):return read_packet(path/(k+'.leaf'),u[k],PACKET_CAP)
    def fields(k):return {a[2:-2]:v for a,v in flat(np,read(k)).items()}
    actual=fields('schedule')
    expected={k:np.asarray(v) for k,v in expected_row.items()}
    exact(actual,expected,'actual minibatch schedule')
    before=flat(np,previous)
    weights=flat(np,read('weights'))
    exact(dict(subset(before,'params'),**normalizer),weights,'current weights and normalizer')
    witness=fields('witness')
    report=replay_minibatch(np,witness,weights,behavior,gae,expected_row['indices'],limits)
    need(report['existing_numerical_limits_pass'],'independent minibatch replay')
    grad=flat(np,read('gradient'))
    marker=manifest(path/'adam_begin.json',u['adam_begin'],MANIFEST_CAP)
    need(marker==dict(update=event['update'],gradient=u['gradient']['sha256']),'Adam begin witness')
    after=read('after')
    edge=bind_optimizer_edge(np,before,flat(np,after),grad,flat(np,read('updates')))
    need(edge['adam_count']==global_update,'global Adam update identity')
    metrics=flat(np,read('metrics'))
    names={"['loss']"}|{"['metrics']['"+k+"']" for k in ('total_loss','policy_loss','v_loss','entropy_loss')}
    need(set(metrics)==names and all(v.shape==() and v.dtype==np.float32 and np.isfinite(v)
                                    for v in metrics.values()),'actual loss metrics')
    exact({'loss':metrics["['loss']"]},{'loss':metrics["['metrics']['total_loss']"]},'total loss')
    return after,dict(edge=edge,numerical=report,manifest=receipt['sha256'])

def read_transaction(jax,np,root,local_rollout,header,journal,receipt,chain_receipts,
                     model,limits):
    """Held independent one-rollout transaction replay and final state binding.

    Still does not replay Adam moment arithmetic or prove gradient origin.
    Does not establish a committed/trained parent.
    """
    from .lf1_p0 import replay
    from .lf1_p1_state import bind_rollout
    root=directory(root);states=directory(root/'states')
    need(type(local_rollout) is int and 0<=local_rollout<38,'local rollout')
    status=replay(header,journal)
    need(status['completed_rollouts']>local_rollout,'incomplete rollout journal')
    r=(header['block']-1)*38+local_rollout
    work=directory(root/('optimizer_%02d'%local_rollout))
    tx=manifest(work/'manifest.json',receipt,MANIFEST_CAP)
    need(set(tx)=={'schema','rollout','normalizer','initial_optimizer','updates','before','collected','candidate','pre_sgd'}
         and tx['schema']=='LF1_P1_OPTIMIZER_1' and type(tx['rollout']) is int and tx['rollout']==r,
         'transaction manifest')
    def state(name):return read_packet(states/name,chain_receipts[name],CAP)
    a='boundary_%02d.leaf'%local_rollout;b='boundary_%02d.leaf'%(local_rollout+1)
    c='collected_%02d.leaf'%local_rollout
    need(tx['before']==chain_receipts[a]['sha256'] and tx['collected']==chain_receipts[c]
         and tx['candidate']==chain_receipts[b],'transaction state manifest binding')
    before,collected,final=state(a),state(c),state(b)
    events=[x['event'] for x in journal if x['event'].get('rollout')==local_rollout]
    starts=[x for x in events if x['kind']=='collect_begin'];ends=[x for x in events if x['kind']=='rollout_end']
    pre=[x for x in events if x['kind']=='pre_sgd'];updates=[x for x in events if x['kind']=='sgd_end']
    need(len(starts)==len(ends)==len(pre)==1 and len(updates)==UPDATES
         and starts[0]['before']==sha(before) and ends[0]['after']==sha(final)
         and pre[0]['physical_packet']==tx['pre_sgd'],'transaction journal state identity')
    path=directory(root/('rollout_%02d'%local_rollout))
    mp=path/'manifest.json'
    mr=dict(bytes=mp.stat().st_size,sha256=tx['pre_sgd'])
    report=read_pre_sgd(np,path,mr,model,limits)
    need(report['pre_sgd_measurements_pass'] is True,'actual pre-SGD measurements')
    a=manifest(mp,mr,PACKET_CAP)['artifacts']
    need(a['behavior.leaf']['sha256']==pre[0]['behavior_packet'] and
         a['gae.leaf']['sha256']==pre[0]['gae_packet'],'pre-SGD evidence identity')
    def get(k):return read_packet(path/k,a[k],PACKET_CAP)
    def fields(k):return {x[2:-2]:v for x,v in flat(np,get(k)).items()}
    behavior=fields('behavior.leaf');gae=fields('gae.leaf')
    edge=bind_rollout(np,before,collected,final,get('weights.leaf'),rollout=r,
                      expected=dict(before=sha(before),collected=sha(collected),
                                    after=sha(final),weights=a['weights.leaf']['sha256']))
    bind_anchor(np,before,sha(before),r,get('start.leaf'))
    bind_anchor(np,collected,sha(collected),r,get('end.leaf'))
    _,_,bg=read_state(np,before,sha(before),r);_,_,fg=read_state(np,final,sha(final),r+1)
    normalizer=flat(np,read_packet(work/'normalizer.leaf',tx['normalizer'],PACKET_CAP))
    exact(normalizer,fg['normalizer'],'final normalizer identity')
    norm=normalizer_reference(np,bg['normalizer'],normalizer,
                               {'state':behavior['obs'],'privileged_state':gae['obs']},
                               previous_count=r*ROWS)
    rows,key=schedule(jax,np,bg['sgd_key']["['sgd_key']"])
    exact({"['sgd_key']":key},fg['sgd_key'],'final SGD key')
    # Initial optimizer/params packet is reconstructed via trusted structure
    # only by the producer; reader compares first before hash via a persisted
    # packet whose leaves MUST equal actual before state.
    first=read_packet(work/'initial_optimizer.leaf',tx['initial_optimizer'],PACKET_CAP)
    exact(dict(bg['params'],**bg['optimizer']),flat(np,first),'initial optimizer state')
    need(type(tx['updates']) is list and len(tx['updates'])==UPDATES,'update receipt count')
    previous=first;reports=[]
    for i,row in enumerate(rows):
        previous,rep=read_update_edge(np,work/('update_%02d'%i),tx['updates'][i],
            previous=previous,normalizer=normalizer,expected_row=row,event=updates[i],
            global_update=r*UPDATES+i+1,behavior=behavior,gae=gae,limits=limits)
        reports.append(rep)
    exact(dict(fg['params'],**fg['optimizer']),flat(np,previous),'final optimizer state')
    return dict(state_edge=edge,normalizer=norm,updates=reports,typed_optimizer_chain_verified=True,
                adam_arithmetic_verified=False,gradient_origin_verified=False,
                fullstate_parent_bound=False,committed=False,runtime_authorized=False)
