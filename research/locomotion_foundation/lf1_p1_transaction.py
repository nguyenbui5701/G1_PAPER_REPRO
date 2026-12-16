"""LF1-P1 held rollout optimizer transaction. No runtime authority.

The entry remains hard-locked until a distinct reviewed production loader and
supervisor exist. Static tests exercise only host evidence and normalization.
"""
import hashlib
import inspect
import json
import os
import stat
from pathlib import Path
from .lf1_p0 import LANES, UNROLL, ROWS, UPDATES, ROLLOUTS, PILOT_JOURNALS, need, canonical
from .lf1_p1 import read_pre_sgd
from .lf1_p1_chain import (read_packet, write_packet, manifest, directory,
                          PACKET_CAP, MANIFEST_CAP, write_state, bind_anchor)
from .lf1_p1_state import CAP, read_state, exact, sha
from .lf1_p1_ppo_witness import (git_blob, schedule, replay_minibatch, project_loss,
                                 check_witness, PPO, BATCH, MINIBATCHES, compiled_gradient, gradient_witness)
from .fullstate import leaf_packet, decode_leaf_packet

STATS_BLOB='4361e185b49917543dfa759feb521be14aeaa487'
OBS={'state':103,'privileged_state':216}

def require_production_authority():
    # Deliberately no caller-supplied boolean or environment-variable bypass.
    raise RuntimeError('LF1 production transaction HELD: no reviewed supervisor/authority')

def flat(np,raw,*,jax=None,expected=None,cap=PACKET_CAP):
    if jax is None:
        need(expected is None,'WP5 identity requires tree API')
        return decode_leaf_packet(np,raw)[1]
    # Reuse the pinned decoder. The existing read-only view avoids leaf copies.
    need(type(raw) is bytes and 0<len(raw)<=cap<=PACKET_CAP,'WP5 identity packet cap')
    from .lf1_r4_solver_exit_witness import _WP5PacketView
    header,arrays=decode_leaf_packet(np,_WP5PacketView(raw))
    pairs,structure=jax.tree_util.tree_flatten_with_path(expected)
    need(header['structure_sha256']==hashlib.sha256(str(structure).encode()).hexdigest()
         and len(pairs)==len(header['leaves']),'WP5 live tree identity')
    for (path,value),row in zip(pairs,header['leaves']):
        name=jax.tree_util.keystr(path)
        a=np.asarray(value)
        need(name==row['path'] and a.dtype.str==row['dtype'] and list(a.shape)==row['shape'],
             'WP5 live leaf schema '+name)
        # Exact byte identity, including signed zero; decoded finite values
        # imply the matching live leaf is finite. No second packet or hash.
        need(np.array_equal(np.ascontiguousarray(a).reshape(-1).view(np.uint8),
                            arrays[name].reshape(-1).view(np.uint8)),
             'WP5 live leaf bytes '+name)
    return arrays

def pack(jax,np,value,cap=PACKET_CAP):
    # Start all device-to-host copies before the canonical serializer waits on
    # individual leaves. Do not device_get the tree: Python scalar leaves and
    # its static treedef are part of the existing typed packet ABI.
    for leaf in jax.tree_util.tree_leaves(value):
        copy=getattr(leaf,'copy_to_host_async',None)
        if callable(copy):copy()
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

def bind_normalizer(jax,np,stats,old,obs,rollout,*,pilot_held=False,continuation=False):
    """Actual pinned normalizer call, once per rollout; no parameter update."""
    raw=Path(inspect.getfile(stats)).read_bytes()
    need(git_blob(raw)==STATS_BLOB,'pinned statistics source')
    need(type(pilot_held) is bool and type(continuation) is bool and not (pilot_held and continuation),
         'WP5 normalizer counter scope')
    lanes,unroll=LANES,UNROLL
    if pilot_held:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract(pilot_held=True)
        lanes,unroll=proposal['lanes'],proposal['unroll']
        need((lanes,unroll)==(256,UNROLL),'WP5 normalizer pilot contract')
    rows=lanes*unroll
    before=flat(np,pack(jax,np,dict(normalizer=old)))
    need(type(rollout) is int and rollout>=0,'normalizer rollout')
    if continuation:
        from .lf1_p1_state import continuation_counters
        previous_count=continuation_counters(rollout)['env_steps']
    else:previous_count=rollout*rows
    need(norm_leaves(np,before)==previous_count,'normalizer lineage')
    need(set(obs)==set(OBS) and all(obs[k].shape==(lanes,unroll,d) for k,d in OBS.items()),
         'production normalizer input')
    new=stats.update(old,obs)
    jax.block_until_ready(new)
    after=flat(np,pack(jax,np,dict(normalizer=new)))
    report=normalizer_reference(np,before,after,obs,rows=rows,previous_count=previous_count)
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

def bind_pre_sgd_fullstate(np,before,collected,weights,start,end,*,rollout,pilot_held=False,continuation=False):
    """Frozen learner/counters and exact anchor binding BEFORE any SGD.
    
    This is a typed collection-edge check, not a native substep or RNG proof.
    """
    from .lf1_p1_state import FROZEN
    from .lf1_p1_chain import anchor_from_state
    b=read_state(np,before,sha(before),rollout,pilot_held=pilot_held,continuation=continuation)
    c=read_state(np,collected,sha(collected),rollout,pilot_held=pilot_held,continuation=continuation)
    need(b[:2]==c[:2],'pre-SGD fullstate schema')
    for name in FROZEN:exact(b[2][name],c[2][name],'pre-SGD frozen '+name)
    exact(dict(b[2]['params'],**b[2]['normalizer']),flat(np,weights),'pre-SGD state')
    # Both state packets have already passed typed digest and schema checks.
    # Reuse those decoded leaves instead of decoding the fullstate twice.
    exact(anchor_from_state(b[2]),flat(np,start),'actual environment anchor')
    exact(anchor_from_state(c[2]),flat(np,end),'actual environment anchor')
    return dict(before=sha(before),collected=sha(collected),weights=sha(weights),
                typed_collection_edge_verified=True,optimizer_updates=0,
                rng_replay_verified=False,committed=False,runtime_authorized=False)


def _candidate_rollout(jax,jp,np,optax,stats,losses,network,state,audited,
                       *,root,rollout_path,manifest_receipt,model,limits,journal,local_rollout,
                       operation_events=None,wp5=None):
    """Prepared actual transaction body, hard-held at entry.

    The eventual supervisor must provide admitted device/network, actual
    collector and counters; no callable or self-reported PASS grants authority.
    """
    from .lf1_p0 import CONTINUATION_JOURNAL
    header=journal.records[0]['event']['value']
    continuation=header.get('schema')==CONTINUATION_JOURNAL
    recovered=getattr(wp5,'recovery',None)
    if wp5 is None:
        require_production_authority()
        need(not continuation,'continuation requires native WP5 scope')
    else:
        from .lf1_r4_candidate import wp5_live_worker,WP5_CONTINUATION_SCOPE
        context=wp5_live_worker()
        source_plan=header['contract']
        need('hardware_profile' not in context[3],'WP5 hardware profile prohibits optimizer dispatch')
        if continuation:
            need(getattr(wp5,'continuation_held',False) is True and recovered is None and
                 context[4]['scope']==WP5_CONTINUATION_SCOPE and context[2]==Path(root) and
                 context[4]['plan_sha256']==source_plan==wp5.plan and
                 wp5.parts[0][0].out.parent==Path(root)/('physical_%02d'%local_rollout),
                 'WP5 distinct continuation optimizer scope')
        else:
            need((wp5.parts[0][0].out.parent==Path(root) and wp5.plan==source_plan) if recovered is None else
                 (context[2]==Path(root) and context[3] is recovered and context[4]['plan_sha256']==source_plan and
                  recovered['original_plan_sha256']==wp5.plan),
                 'WP5 optimizer transaction scope')
    pilot_held=bool(getattr(wp5,'pilot_held',False))
    scale_aware_ratio=(continuation and 'ratio_rel' in wp5.budget['learner_acceptance']) or (
        recovered is not None and 'ratio_rel' in recovered['contract']['learner_acceptance'])
    lanes=wp5.lanes if pilot_held else LANES
    rows_count=lanes*UNROLL
    batch=lanes//8 if pilot_held else BATCH
    need((not pilot_held or (lanes,batch)==(256,32)) and
         pilot_held==(journal.records[0]['event']['value'].get('schema') in PILOT_JOURNALS) and
         (recovered is not None)==(journal.records[0]['event']['value'].get('schema')==PILOT_JOURNALS[1]),
         'WP5 optimizer pilot scope')
    if pilot_held:
        from .lf1_r4_candidate import WP5_PILOT_SCOPE
        if recovered is None:context=wp5_live_worker(capture=wp5.parts[0][0],plan_sha256=wp5.plan)
        need((wp5.pilot_native or recovered is not None) and context[4]['scope']==WP5_PILOT_SCOPE,
             'WP5 pilot optimizer claim')
    root=directory(root);path=directory(rollout_path)
    need(audited['pre_sgd_measurements_pass'] is True,'audit status')
    if wp5 is None:
        report=read_pre_sgd(np,path,manifest_receipt,model,limits)
    elif recovered is not None:
        report=wp5.recovered_measurements(path,manifest_receipt)
    else:
        from .lf1_r4_solver_exit_witness import _wp5_live
        ledger=_wp5_live.get()
        need(ledger is not None and ledger['pending'] is None and ledger['writing'] is None and
             len(ledger['edges'])==rows_count//wp5.size and
             all(n==1 for _,n in ledger['edges'].values()),'WP5 captured live replay inventory')
        report=read_pre_sgd(np,path,manifest_receipt,model,limits,lanes=lanes,research_projection=True,wp5=wp5)
        need(all(n==2 for _,n in ledger['edges'].values()),'WP5 persisted replay inventory')
        wp5.check_resources()
    need(report['pre_sgd_measurements_pass'] is True,'persisted pre-SGD gate')
    if pilot_held:
        import time
        available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()
                       if x.startswith('MemAvailable:'))
        need(available>=wp5.budget['minimum_available_ram_bytes'],'WP5 pilot pre-SGD RAM STOP')
        elapsed=time.monotonic()-(wp5.deadline-wp5.budget['deadline_seconds'])
        wp5.check_resources()
        gpu=production_gpu_sample(context[1])
        write_packet(root/'pilot_pre_sgd.json',canonical(dict(plan_sha256=context[4]['plan_sha256'],rows=rows_count,
            elapsed_seconds=elapsed,physical_storage=wp5.resource_report(),available_ram_bytes=available,
            gpu=gpu,pre_sgd_manifest_sha256=manifest_receipt['sha256'],optimizer_updates=0)),MANIFEST_CAP)
    if wp5 is None:
        need(type(operation_events) is OperationJournal,'actual operation journal required')
        operation_events.verify_rollout(local_rollout,[x['reset_count'] for x in report['physical']])
    else:
        # WP5 uses durable per-shard forward/Euler journals, not the historical
        # full-width operation order (fresh lanes can close within each shard).
        expected_rollout=(1+(header['block']-1)*ROLLOUTS+local_rollout) if continuation else 0
        need(operation_events is None and state['rollouts']==expected_rollout and
             (continuation or local_rollout==0) and
             report['same_solve_viability_verified'] and report['physical_plan_sha256']==wp5.plan,
             'WP5 exact physical rollout binding')
    m=manifest(path/'manifest.json',manifest_receipt,PACKET_CAP);a=m['artifacts']
    def get(name):return read_packet(path/name,a[name],PACKET_CAP)
    def fields(name):return {k[2:-2]:v for k,v in flat(np,get(name)).items()}
    behavior=fields('behavior.leaf');gae=fields('gae.leaf')
    data=audited['data'];bind_loss_inputs(np,data,behavior,gae,lanes=lanes)
    r=state['rollouts']
    collected=dict(state,environment=audited['environment'],collector_key=audited['collector_key'])
    before=pack(jax,np,state if wp5 is None else wp5.boundary(state,False),CAP)
    c=pack(jax,np,collected if wp5 is None else wp5.boundary(collected,True),CAP)
    bind_pre_sgd_fullstate(np,before,c,get('weights.leaf'),get('start.leaf'),
                           get('end.leaf'),rollout=r,pilot_held=pilot_held,continuation=continuation)
    journal.append(dict(kind='pre_sgd',rollout=local_rollout,controls=rows_count,
                        behavior_packet=a['behavior.leaf']['sha256'],gae_packet=a['gae.leaf']['sha256'],
                        physical_packet=manifest_receipt['sha256']))
    # Exclusive evidence directory separate from fixed P1 measurement inventory.
    states=directory(root/'states')
    boundary=states/('boundary_%02d.leaf'%local_rollout)
    need(read_packet(boundary,dict(bytes=len(before),sha256=sha(before)),CAP)==before,'initial boundary packet')
    work=root/('optimizer_%02d'%local_rollout);work.mkdir(exist_ok=False)
    collected_receipt=write_packet(states/('collected_%02d.leaf'%local_rollout),c,CAP)
    if wp5 is not None:
        # Physical and auxiliary evidence already verified and retained.
        data=data._replace(extras=dict(policy_extras=data.extras['policy_extras'],
            state_extras=dict(truncation=data.extras['state_extras']['truncation'])))
    normalizer,norm_report=bind_normalizer(jax,np,stats,state['normalizer'],data.observation,r,
                                            pilot_held=pilot_held,continuation=continuation)
    norm=write_packet(work/'normalizer.leaf',pack(jax,np,dict(normalizer=normalizer)),PACKET_CAP)
    params=state['params'];os=state['optimizer']
    from .lf1_p1_learner import make_production_optimizer
    optimizer=make_production_optimizer(optax)
    rows,final=schedule(jax,np,state['sgd_key'],pilot_held=pilot_held)
    # Reuse only kernels owned by the exact existing bound network. Recovery
    # and legacy callers without this lifetime binding retain their old path.
    owner=getattr(wp5,'_learner',None)
    cache_owner=owner[1] if owner is not None and owner[2] is network else None
    kernels=getattr(cache_owner,'_wp5_optimizer_kernels',None)
    if kernels is not None:
        grad_fn,apply=kernels
    else:
        grad_fn=compiled_gradient(jax,losses,network)
        @jax.jit
        def apply(p,o,g):
            u,n=optimizer.update(g,o,p)
            return optax.apply_updates(p,u),n,u
        if cache_owner is not None:
            cache_owner._wp5_optimizer_kernels=(grad_fn,apply)
    previous=pack(jax,np,dict(params=params,optimizer=os))
    initial_optimizer=write_packet(work/'initial_optimizer.leaf',previous,PACKET_CAP)
    receipts=[]
    for i,row in enumerate(rows):
        directory_name=work/('update_%02d'%i);directory_name.mkdir(exist_ok=False)
        def put(name,value):
            raw=pack(jax,np,value)
            if wp5 is not None and name=='witness.leaf':
                # Existing lossless WP5 envelope; receipts bind stored bytes.
                # The optimizer state/previous logical hash remains raw.
                from .lf1_p1_chain import encode_wp5_packet
                raw=encode_wp5_packet(raw,PACKET_CAP)
            return write_packet(directory_name/name,raw,PACKET_CAP)
        inputs=put('schedule.leaf',row)
        weights=put('weights.leaf',dict(params=params,normalizer=normalizer))
        mb=jax.tree_util.tree_map(lambda x:x[row['indices']],data)
        key=jp.asarray(row['loss_key'])
        if wp5 is not None:wp5.check_resources(auxiliary_only=True)
        # Charge the update attempt before backward, even if Adam never runs.
        journal.append(dict(kind='sgd_begin',rollout=local_rollout,update=i))
        if wp5 is not None:wp5.check_deadline()
        (loss,(metrics,witness)),grad=grad_fn(params,normalizer,mb,key)
        jax.block_until_ready((loss,metrics,witness,grad))
        check_witness(np,witness,lanes=batch,unroll=UNROLL)
        checked=jax.tree_util.tree_leaves((loss,metrics,grad))
        need(jax.tree_util.tree_structure(grad)==jax.tree_util.tree_structure(params)
             and all(x.dtype==jp.float32 for x in checked)
             and all(bool(x) for x in jax.device_get(tuple(jp.all(jp.isfinite(x)) for x in checked))),
             'gradient finite/schema')
        if wp5 is None:
            replay=replay_minibatch(np,witness,flat(np,pack(jax,np,dict(params=params,normalizer=normalizer))),
                                  behavior,gae,row['indices'],limits)
            need(replay['existing_numerical_limits_pass'],'actual minibatch numeric gate')
            w=put('witness.leaf',witness);g=put('gradient.leaf',dict(params=grad))
        else:
            # Persist actual backward evidence even if independent acceptance stops before Adam.
            w=put('witness.leaf',witness);g=put('gradient.leaf',dict(params=grad))
            actual_gradient=flat(np,read_packet(directory_name/'gradient.leaf',g,PACKET_CAP))
            actual_weights=flat(np,read_packet(directory_name/'weights.leaf',weights,PACKET_CAP))
            replay=replay_minibatch(np,witness,actual_weights,behavior,gae,row['indices'],limits,
                                    gradient=actual_gradient,pilot_held=pilot_held,scale_aware_ratio=scale_aware_ratio,continuation=continuation)
            metric=put('metrics.leaf',dict(loss=loss,metrics=metrics))
            loss_report=loss_reference(np,witness,flat(np,read_packet(directory_name/'metrics.leaf',metric,PACKET_CAP)),
                                       scale_aware_ratio=scale_aware_ratio)
            proposal=wp5_learning_gate(np,replay['gradient_reference'],loss=loss_report,pilot_held=pilot_held,
                                       scale_aware_ratio=scale_aware_ratio,continuation=continuation)
            need(replay['existing_numerical_limits_pass'] and proposal['gradient_proposal_pass']
                 and proposal['loss_proposal_pass'],'WP5 independent gradient/loss proposal STOP before Adam')
        if wp5 is not None:wp5.check_resources(auxiliary_only=True)
        # Separate durable Adam invocation witness; no retry on STOP.
        adam_begin=write_packet(directory_name/'adam_begin.json',canonical(dict(update=i,gradient=g['sha256'])),MANIFEST_CAP)
        if wp5 is not None:wp5.check_deadline()
        p2,o2,u=apply(params,os,grad)
        jax.block_until_ready((p2,o2,u))
        after=pack(jax,np,dict(params=p2,optimizer=o2))
        update=put('updates.leaf',dict(params=u))
        # The same immutable persisted gradient/update bytes feed both the
        # typed edge and independent arithmetic; no second GPU serialization.
        if wp5 is None:
            actual_gradient=flat(np,pack(jax,np,dict(params=grad)))
            actual_updates=flat(np,pack(jax,np,dict(params=u)))
        else:
            actual_updates=flat(np,read_packet(directory_name/'updates.leaf',update,PACKET_CAP))
        before_leaves=flat(np,previous)
        after_leaves=flat(np,after)
        edge=bind_optimizer_edge(np,before_leaves,after_leaves,actual_gradient,actual_updates)
        need(edge['adam_count']==r*UPDATES+i+1,'global Adam count')
        post=write_packet(directory_name/'after.leaf',after,PACKET_CAP)
        if wp5 is None:metric=put('metrics.leaf',dict(loss=loss,metrics=metrics))
        else:
            # Reject the candidate optimizer edge before exposing its successor.
            # Authenticate persisted bytes independently, then reuse the
            # decoded leaves of precisely those bytes within this live edge.
            need(read_packet(directory_name/'after.leaf',post,PACKET_CAP)==after,
                 'WP5 persisted Adam successor identity')
            adam=adam_reference(np,before_leaves,after_leaves,actual_gradient,actual_updates,wp5=True)
            gate=wp5_learning_gate(np,replay['gradient_reference'],adam=adam,pilot_held=pilot_held,
                                   scale_aware_ratio=scale_aware_ratio,continuation=continuation)
            need(gate['adam_proposal_pass'],
                 'WP5 independent Adam proposal STOP before next update')
        receipt=write_packet(directory_name/'manifest.json',canonical(dict(
            update=i,previous=sha(previous),schedule=inputs,weights=weights,
            witness=w,gradient=g,adam_begin=adam_begin,updates=update,after=post,metrics=metric)),MANIFEST_CAP)
        journal.append(dict(kind='sgd_end',rollout=local_rollout,update=i,metrics=receipt['sha256']))
        receipts.append(receipt);params,os,previous=p2,o2,after
        if wp5 is not None:wp5.check_deadline()
    candidate=dict(collected,params=params,optimizer=os,normalizer=normalizer,
                   sgd_key=jp.asarray(final),env_steps=state['env_steps']+rows_count,
                   optimizer_updates=state['optimizer_updates']+UPDATES,rollouts=r+1)
    persisted=candidate if wp5 is None else wp5.boundary(candidate,True)
    candidate_receipt=write_state(states/('boundary_%02d.leaf'%(local_rollout+1)),jax,np,persisted,r+1,
                                  pilot_held=pilot_held,continuation=continuation)
    schema='LF1_P1_OPTIMIZER_1' if wp5 is None else 'LF1_WP5_SHARDED_OPTIMIZER_1'
    transaction_receipt=write_packet(work/'manifest.json',canonical(dict(schema=schema,
        rollout=r,normalizer=norm,initial_optimizer=initial_optimizer,updates=receipts,before=sha(before),collected=collected_receipt,
        candidate=candidate_receipt,pre_sgd=manifest_receipt['sha256'])),MANIFEST_CAP)
    journal.append(dict(kind='rollout_end',rollout=local_rollout,after=candidate_receipt['sha256']))
    return candidate,dict(normalizer=norm,normalizer_diagnostic=norm_report,
                          updates=receipts,transaction=transaction_receipt,collected=collected_receipt,
                          candidate=candidate_receipt,committed=False,runtime_authorized=False)


def subset(a,name):
    return {k:v for k,v in a.items() if k.startswith("['"+name+"']")}

def read_update_edge(np,path,receipt,*,previous,normalizer,expected_row,event,global_update,
                     behavior,gae,limits,wp5=False,pilot_held=False,scale_aware_ratio=False,continuation=False):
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
    def read(k):
        if wp5 and k=='witness':
            from .lf1_p1_chain import read_wp5_packet
            # Backward-compatible: accepts raw historical and compact new packets.
            return read_wp5_packet(path/(k+'.leaf'),u[k],PACKET_CAP)
        return read_packet(path/(k+'.leaf'),u[k],PACKET_CAP)
    def fields(k):return {a[2:-2]:v for a,v in flat(np,read(k)).items()}
    actual=fields('schedule')
    expected={k:np.asarray(v) for k,v in expected_row.items()}
    exact(actual,expected,'actual minibatch schedule')
    before=flat(np,previous)
    weights=flat(np,read('weights'))
    exact(dict(subset(before,'params'),**normalizer),weights,'current weights and normalizer')
    witness=fields('witness')
    need(type(wp5) is bool,'WP5 update reader scope')
    grad=flat(np,read('gradient'))
    report=replay_minibatch(np,witness,weights,behavior,gae,expected_row['indices'],limits,
                            gradient=grad if wp5 else None,pilot_held=pilot_held,scale_aware_ratio=scale_aware_ratio,continuation=continuation)
    need(report['existing_numerical_limits_pass'],'independent minibatch replay')
    marker=manifest(path/'adam_begin.json',u['adam_begin'],MANIFEST_CAP)
    need(marker==dict(update=event['update'],gradient=u['gradient']['sha256']),'Adam begin witness')
    after=read('after')
    after_leaves=flat(np,after);update_leaves=flat(np,read('updates'))
    edge=bind_optimizer_edge(np,before,after_leaves,grad,update_leaves)
    need(edge['adam_count']==global_update,'global Adam update identity')
    metrics=flat(np,read('metrics'))
    names={"['loss']"}|{"['metrics']['"+k+"']" for k in ('total_loss','policy_loss','v_loss','entropy_loss')}
    need(set(metrics)==names and all(v.shape==() and v.dtype==np.float32 and np.isfinite(v)
                                    for v in metrics.values()),'actual loss metrics')
    exact({'loss':metrics["['loss']"]},{'loss':metrics["['metrics']['total_loss']"]},'total loss')
    adam=adam_reference(np,before,after_leaves,grad,update_leaves,wp5=wp5)
    loss_report=loss_reference(np,witness,metrics,scale_aware_ratio=scale_aware_ratio)
    gate={}
    if wp5:
        proposal=wp5_learning_gate(np,report['gradient_reference'],adam=adam,loss=loss_report,pilot_held=pilot_held,
                                   scale_aware_ratio=scale_aware_ratio,continuation=continuation)
        need(all(proposal[k] is True for k in ('gradient_proposal_pass','adam_proposal_pass','loss_proposal_pass')),
             'WP5 cold learner numerical proposal STOP')
        gate['learner_proposal']=proposal
    return after,dict(edge=edge,adam=adam,loss_reference=loss_report,numerical=report,manifest=receipt['sha256'],**gate)

def read_transaction(jax,np,root,local_rollout,header,journal,receipt,chain_receipts,
                     model,limits,*,wp5=None):
    """Held independent one-rollout transaction replay and final state binding.

    Still does not replay Adam moment arithmetic or prove gradient origin.
    Does not establish a committed/trained parent.
    """
    from .lf1_p0 import replay,CONTINUATION_JOURNAL
    from .lf1_p1_state import bind_rollout,continuation_counters
    continuation=header.get('schema')==CONTINUATION_JOURNAL
    need(not continuation or (getattr(wp5,'continuation_held',False) is True and
         wp5.plan==header['contract'] and wp5.lanes==LANES and
         wp5.parts[0][0].out.parent==Path(root)/('physical_%02d'%local_rollout)),
         'WP5 continuation independent transaction scope')
    pilot_held=bool(getattr(wp5,'pilot_held',False))
    lanes=wp5.lanes if pilot_held else LANES
    rows_count=lanes*UNROLL
    batch=lanes//8 if pilot_held else BATCH
    recovered=getattr(wp5,'recovery',None)
    scale_aware_ratio=(continuation and 'ratio_rel' in wp5.budget['learner_acceptance']) or (
        recovered is not None and 'ratio_rel' in recovered['contract']['learner_acceptance'])
    need((not pilot_held or (lanes,batch)==(256,32)) and
         pilot_held==(header.get('schema') in PILOT_JOURNALS) and
         (recovered is not None)==(header.get('schema')==PILOT_JOURNALS[1]),'WP5 reader pilot scope')
    root=directory(root);states=directory(root/'states')
    need(type(local_rollout) is int and 0<=local_rollout<(1 if pilot_held else 38),'local rollout')
    status=replay(header,journal)
    need(status['completed_rollouts']>local_rollout,'incomplete rollout journal')
    r=(header['block']-1)*ROLLOUTS+local_rollout+int(continuation)
    work=directory(root/('optimizer_%02d'%local_rollout))
    tx=manifest(work/'manifest.json',receipt,MANIFEST_CAP)
    need(set(tx)=={'schema','rollout','normalizer','initial_optimizer','updates','before','collected','candidate','pre_sgd'}
         and tx['schema']==('LF1_P1_OPTIMIZER_1' if wp5 is None else 'LF1_WP5_SHARDED_OPTIMIZER_1')
         and type(tx['rollout']) is int and tx['rollout']==r,
         'transaction manifest')
    def state(name):return read_packet(states/name,chain_receipts[name],CAP)
    a='boundary_%02d.leaf'%local_rollout;b='boundary_%02d.leaf'%(local_rollout+1)
    c='collected_%02d.leaf'%local_rollout
    need(tx['before']==chain_receipts[a]['sha256'] and tx['collected']==chain_receipts[c]
         and tx['candidate']==chain_receipts[b],'transaction state manifest binding')
    before,collected,final=state(a),state(c),state(b)
    events=[x['event'] for x in journal if x['event'].get('rollout')==local_rollout]
    starts=[x for x in events if x['kind']==('recover_begin' if recovered is not None else 'collect_begin')]
    ends=[x for x in events if x['kind']=='rollout_end']
    pre=[x for x in events if x['kind']=='pre_sgd'];updates=[x for x in events if x['kind']=='sgd_end']
    need(len(starts)==len(ends)==len(pre)==1 and len(updates)==UPDATES
         and starts[0]['before']==sha(before) and ends[0]['after']==sha(final)
         and pre[0]['physical_packet']==tx['pre_sgd'],'transaction journal state identity')
    path=directory((wp5.parts[0][0].out.parent if recovered is not None else root)/('rollout_%02d'%local_rollout))
    mp=path/'manifest.json'
    mr=dict(bytes=mp.stat().st_size,sha256=tx['pre_sgd'])
    need(wp5 is None or continuation or (local_rollout==r==0 and header['block']==1),
         'WP5 transaction scope')
    if wp5 is None:
        report=read_pre_sgd(np,path,mr,model,limits)
    elif recovered is not None:
        report=wp5.recovered_measurements(path,mr)
    else:
        from .lf1_r4_solver_exit_witness import wp5_reader_group
        with wp5_reader_group():
            report=read_pre_sgd(np,path,mr,model,limits,lanes=lanes,research_projection=True,wp5=wp5)
    need(report['pre_sgd_measurements_pass'] is True,'actual pre-SGD measurements')
    a=manifest(mp,mr,PACKET_CAP)['artifacts']
    need(a['behavior.leaf']['sha256']==pre[0]['behavior_packet'] and
         a['gae.leaf']['sha256']==pre[0]['gae_packet'],'pre-SGD evidence identity')
    def get(k):return read_packet(path/k,a[k],PACKET_CAP)
    def fields(k):return {x[2:-2]:v for x,v in flat(np,get(k)).items()}
    behavior=fields('behavior.leaf');gae=fields('gae.leaf')
    edge,decoded=bind_rollout(np,before,collected,final,get('weights.leaf'),rollout=r,
                      expected=dict(before=sha(before),collected=sha(collected),
                                    after=sha(final),weights=a['weights.leaf']['sha256']),
                      pilot_held=pilot_held,continuation=continuation,return_groups=True)
    bg,cg,fg=decoded
    from .lf1_p1_chain import anchor_from_state
    exact(anchor_from_state(bg),flat(np,get('start.leaf')),'actual environment anchor')
    exact(anchor_from_state(cg),flat(np,get('end.leaf')),'actual environment anchor')
    del cg,decoded
    if pilot_held:
        need((wp5.pilot_native or recovered is not None) and set(bg['params'])==set(fg['params']),'WP5 pilot parameter inventory')
    if wp5 is not None:
        # bind_rollout has already compared collected and final carries bytewise.
        for end,groups in ((False,bg),(True,fg)):
            index=wp5.boundary_index(end)
            exact(groups['environment'],flat(np,pack(jax,np,dict(environment=index))),
                  'WP5 persisted shard inventory')
    normalizer=flat(np,read_packet(work/'normalizer.leaf',tx['normalizer'],PACKET_CAP))
    exact(normalizer,fg['normalizer'],'final normalizer identity')
    norm=normalizer_reference(np,bg['normalizer'],normalizer,
                               {'state':behavior['obs'],'privileged_state':gae['obs']},
                               rows=rows_count,previous_count=(
                                   continuation_counters(r)['env_steps'] if continuation else r*rows_count))
    rows,key=schedule(jax,np,bg['sgd_key']["['sgd_key']"],pilot_held=pilot_held)
    exact({"['sgd_key']":key},fg['sgd_key'],'final SGD key')
    # Initial optimizer/params packet is reconstructed via trusted structure
    # only by the producer; reader compares first before hash via a persisted
    # packet whose leaves MUST equal actual before state.
    first=read_packet(work/'initial_optimizer.leaf',tx['initial_optimizer'],PACKET_CAP)
    exact(dict(bg['params'],**bg['optimizer']),flat(np,first),'initial optimizer state')
    need(type(tx['updates']) is list and len(tx['updates'])==UPDATES,'update receipt count')
    need({p.name for p in work.iterdir()}=={'manifest.json','normalizer.leaf','initial_optimizer.leaf'} |
         {'update_%02d'%i for i in range(UPDATES)},'optimizer rollout inventory')
    previous=first;reports=[]
    for i,row in enumerate(rows):
        if wp5 is not None:wp5.check_deadline()
        previous,rep=read_update_edge(np,work/('update_%02d'%i),tx['updates'][i],
            previous=previous,normalizer=normalizer,expected_row=row,event=updates[i],
            global_update=r*UPDATES+i+1,behavior=behavior,gae=gae,limits=limits,wp5=wp5 is not None,
            pilot_held=pilot_held,scale_aware_ratio=scale_aware_ratio,continuation=continuation)
        reports.append(rep)
    exact(dict(fg['params'],**fg['optimizer']),flat(np,previous),'final optimizer state')
    learning={}
    if wp5 is not None:
        refs=[x['numerical']['gradient_reference'] for x in reports]
        need(len(refs)==UPDATES and all(x['comparison']['comparison_complete'] and
             x['rows']==batch*UNROLL and x['gradient_elements']==457979 for x in refs),
             'WP5 complete independent gradient diagnostic coverage')
        learning['learning_reference']=dict(gradient_comparisons=len(refs),adam_references=len(reports),
            gradient_max_abs_error=max(x['comparison']['max_abs_error'] for x in refs),
            clip_tie_rows=sum(x['clip_tie_rows'] for x in refs),
            clip_branch_mismatch_rows=sum(x['clip_branch_mismatch_rows'] for x in refs),
            adam_max_abs_errors={k:max(x['adam']['max_abs_errors'][k] for x in reports)
                                 for k in ('mu','nu','update','param')},
            gradient_proposal_pass=all(x['learner_proposal']['gradient_proposal_pass'] is True for x in reports),
            adam_proposal_pass=all(x['learner_proposal']['adam_proposal_pass'] is True for x in reports),
            loss_proposal_pass=all(x['learner_proposal']['loss_proposal_pass'] is True for x in reports),
            gradient_numerical_gate=None,adam_numerical_gate=None,accepted=False)
        wp5.check_deadline()
    if continuation:
        learning['continuation_training_metrics']=report['continuation_training_metrics']
    if pilot_held:
        delta=[fg['params'][k].astype(np.float64)-v for k,v in bg['params'].items()]
        changed=sum(int(np.count_nonzero(x)) for x in delta)
        need(changed>0,'WP5 pilot parameters never changed')
        learning['pilot_metrics']=dict(report['pilot_metrics'],changed_parameter_elements=changed,
            parameter_max_abs_delta=max(float(np.max(np.abs(x))) for x in delta),
            adam_count=reports[-1]['edge']['adam_count'],checkpoint_sha256=sha(final))
    return dict(state_edge=edge,normalizer=norm,updates=reports,**learning,
                reset_counts=[x['reset_count'] for x in report['physical']],
                typed_optimizer_chain_verified=True,
                adam_arithmetic_verified=False,gradient_origin_verified=False,
                fullstate_parent_bound=False,committed=False,runtime_authorized=False)


def adam_reference(np,before,after,grad,updates,*,wp5=False):
    """Independent real-number reference for clip-global-norm(1) then Adam.

    Expected Optax chain layout is checked, not guessed from a single counter.
    Default b1=.9,b2=.999,eps=1e-8,eps_root=0; installed Optax source/default
    binding and CPU/GPU rounding qualification remain required. No new gate.
    """
    edge=bind_optimizer_edge(np,before,after,grad,updates)
    p=subset(before,'params');o=subset(before,'optimizer')
    prefix="['optimizer'][1][0]"
    count=prefix+'.count'
    expected={count}
    for k in p:
        suffix=k[len("['params']"):]
        expected.update((prefix+'.mu'+suffix,prefix+'.nu'+suffix))
    need(set(o)==expected,'Adam exact moment inventory')
    need(before[count].dtype==np.int32 and int(before[count])>=0,'Adam count dtype')
    norm2=sum(float(np.sum(x.astype(np.float64)**2)) for x in grad.values())
    need(np.isfinite(norm2),'gradient norm reference')
    norm=np.sqrt(norm2)
    scale=1. if norm<=1. else 1./norm
    step=edge['adam_count']
    errors=dict(mu=0.,nu=0.,update=0.,param=0.)
    scaled={}
    if wp5:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract()['learner_acceptance']
        scaled=dict.fromkeys(errors,0.)
    for k,x in p.items():
        suffix=k[len("['params']"):]
        mk=prefix+'.mu'+suffix;vk=prefix+'.nu'+suffix
        m0,v0=before[mk],before[vk]
        m1,v1=after[mk],after[vk]
        need(all(a.shape==x.shape and a.dtype==np.float32 for a in (m0,v0,m1,v1))
             and np.all(v0>=0) and np.all(v1>=0),'Adam moment shape/domain')
        g=grad[k].astype(np.float64)*scale
        mr=.9*m0.astype(np.float64)+.1*g
        vr=.999*v0.astype(np.float64)+.001*g*g
        ur=-1e-4*(mr/(1.-.9**step))/(np.sqrt(vr/(1.-.999**step))+1e-8)
        for name,a,b in [('mu',mr,m1),('nu',vr,v1),('update',ur,updates[k]),
                         ('param',x.astype(np.float64)+ur,after[k])]:
            need(np.isfinite(a).all(),'Adam reference finite')
            errors[name]=max(errors[name],float(np.max(np.abs(a-b))))
            if wp5:
                scale_error=np.abs(a-b)/(proposal['adam_atol'][name]+proposal['adam_rtol'][name]*np.abs(a))
                need(np.isfinite(scale_error).all(),'WP5 Adam mixed error finite')
                scaled[name]=max(scaled[name],float(np.max(scale_error)))
    return dict(global_norm=float(norm),clip_scale=float(scale),count=step,
                **(dict(proposal_scaled_errors=scaled) if wp5 else {}),
                max_abs_errors=errors,installed_optimizer_binding=False,
                independent_numeric_gate=None,adam_arithmetic_verified=False)

def wp5_learning_gate(np,gradient,*,adam=None,loss=None,pilot_held=False,scale_aware_ratio=False,continuation=False):
    """Evaluate the prospective WP5-only numerical proposal, never grant authority.

    No fitted tolerance, no changes to frozen R15 forward/GAE thresholds.
    All comparisons must be independent, finite, complete and from the same
    bound current-weight edge. A relevant clipping kink or branch mismatch
    is STOP rather than guessing the native subgradient.
    """
    from .lf1_r4_candidate import wp5_contract
    need(type(continuation) is bool and (not continuation or (not pilot_held and scale_aware_ratio)),
         'WP5 continuation numerical gate scope')
    contract=(wp5_contract(continuation=True) if continuation else
              wp5_contract(pilot_held=pilot_held,scale_aware_ratio=scale_aware_ratio))
    a=contract['learner_acceptance']
    rows=contract['minibatch_rows'] if pilot_held else contract['controls']//MINIBATCHES
    cmp=gradient['comparison'];leaves=cmp['leaves']
    need(type(gradient['rows']) is int and gradient['rows']==rows and gradient['gradient_leaves']==18
         and gradient['gradient_elements']==457979 and cmp['comparison_complete'] is True
         and len(leaves)==18 and sum(x['elements'] for x in leaves.values())==457979,
         'WP5 gradient gate inventory')
    def bounded(x,limit):
        return type(x) in (int,float) and np.isfinite(x) and 0<=x<=limit
    def ratio_ok(report):
        if scale_aware_ratio:
            return (bounded(report['ratio_max_error'],float('inf')) and
                    bounded(report.get('ratio_scaled_max_error'),1.))
        return bounded(report['ratio_max_error'],a['ratio_abs'])
    gradient_ok=(gradient['clip_relevant_tie_rows']==0 and gradient['clip_branch_mismatch_rows']==0
        and bounded(gradient['advantage_normalization_max_error'],a['advantage_abs'])
        and ratio_ok(gradient)
        and all(bounded(x['max_abs_error'],a['gradient_abs']) and
                bounded(x['reference_l2'],float('inf')) and
                bounded(x['error_l2'],a['gradient_l2_atol']*np.sqrt(x['elements'])+
                        a['gradient_l2_rtol']*x['reference_l2']) for x in leaves.values()))
    adam_ok=None
    if adam is not None:
        scaled=adam['proposal_scaled_errors']
        need(set(scaled)==set(a['adam_atol']),'WP5 Adam gate inventory')
        adam_ok=all(bounded(x,1.) for x in scaled.values())
    loss_ok=None
    if loss is not None:
        metrics=loss['metric_errors']
        need(set(metrics)=={'policy_loss','v_loss','entropy_loss','total_loss'},'WP5 loss gate inventory')
        loss_ok=(bounded(loss['advantage_max_error'],a['advantage_abs']) and
                 ratio_ok(loss) and
                 all(bounded(x,a['loss_abs']) for x in metrics.values()))
    return dict(rule=a['rule'],gradient_proposal_pass=bool(gradient_ok),
                adam_proposal_pass=adam_ok,loss_proposal_pass=loss_ok,
                accepted=False,numerical_approved=False,runtime_authorized=False)


def wp5_ratio_error(np,actual,reference,*,scale_aware_ratio=False):
    """Reduce per-row errors only after each error is scaled by its own bound."""
    from .lf1_r4_candidate import wp5_contract
    actual,reference=(np.asarray(x,dtype=np.float64) for x in (actual,reference))
    need(actual.shape==reference.shape and actual.size and
         np.isfinite(actual).all() and np.isfinite(reference).all() and
         np.all(actual>=0.) and np.all(reference>=0.),'WP5 ratio reference schema')
    error=np.abs(actual-reference)
    report=dict(ratio_max_error=float(np.max(error)))
    if scale_aware_ratio:
        a=wp5_contract(pilot_held=True,scale_aware_ratio=True)['learner_acceptance']
        bound=a['ratio_abs']+a['ratio_rel']*np.abs(reference)
        report['ratio_scaled_max_error']=float(np.max(error/bound))
    return report


def loss_reference(np,w,metrics,*,scale_aware_ratio=False):
    """Independent scalar PPO loss diagnostics from persisted actual aux.

    Recompute normalized advantage, ratio and clipped objective independently;
    not a gradient proof and not a newly approved tolerance.
    """
    raw=np.asarray(w['raw_advantages'],np.float64)
    adv=(raw-raw.mean())/(raw.std()+1e-8)
    with np.errstate(over='ignore',under='ignore'):
        ratio=np.exp(np.asarray(w['target_logp'],np.float64)-np.asarray(w['behavior_logp'],np.float64))
    need(np.isfinite(ratio).all(),'loss reference ratio finite')
    policy=-float(np.minimum(ratio*adv,np.clip(ratio,.8,1.2)*adv).mean())
    value=.25*float(np.mean((np.asarray(w['vs'],np.float64)-w['baseline'])**2))
    reference={'policy_loss':policy,'v_loss':value,'entropy_loss':0.,'total_loss':policy+value}
    need(all(np.isfinite(x) for x in reference.values()),'loss reference finite')
    return dict(advantage_max_error=float(np.max(np.abs(adv-w['advantages']))),
                **wp5_ratio_error(np,w['ratio'],ratio,scale_aware_ratio=scale_aware_ratio),
                metric_errors={k:abs(v-float(metrics["['metrics']['"+k+"']"])) for k,v in reference.items()},
                independent_numeric_gate=None)

def block_inventory():
    return {'journal.jsonl','states','operations.jsonl','candidate_manifest.json'} | {
        prefix+'_%02d'%i for prefix in ('rollout','optimizer') for i in range(ROLLOUTS)}

def read_block_candidate(jax,np,root,header,receipt,model,limits):
    """One read-only block entrypoint, all 38 x 40 updates, held candidate only."""
    from .lf1_p0 import replay
    from .lf1_p1 import operation_report
    from .lf1_p1_chain import state_names
    import json
    root=directory(root)
    need({p.name for p in root.iterdir()}==block_inventory(),'block artifact inventory')
    b=manifest(root/'candidate_manifest.json',receipt,MANIFEST_CAP)
    need(set(b)=={'schema','header','journal','states','transactions','operations'}
         and b['schema']=='LF1_P1_BLOCK_CANDIDATE_1' and canonical(b['header'])==canonical(header),
         'block manifest identity')
    raw=read_packet(root/'journal.jsonl',b['journal'],MANIFEST_CAP)
    need(raw.endswith(b'\n') and b'\r' not in raw,'journal truncation')
    journal=[]
    for line in raw.splitlines():
        row=json.loads(line)
        need(canonical(row)==line,'journal canonical')
        journal.append(row)
    status=replay(header,journal)
    need(status['structural_complete'] and status['completed_rollouts']==ROLLOUTS and
         status['attempted_updates']==status['completed_updates']==ROLLOUTS*UPDATES,
         'block journal completion')
    states=directory(root/'states')
    sm=manifest(states/'manifest.json',b['states'],MANIFEST_CAP)
    need(set(sm)=={'schema','header','artifacts'} and sm['schema']=='LF1_P1_STATE_CHAIN_1'
         and canonical(sm['header'])==canonical(header) and set(sm['artifacts'])==state_names()
         and {p.name for p in states.iterdir()}==state_names()|{'manifest.json'},'state inventory')
    a=sm['artifacts']
    need(a['boundary_00.leaf']['sha256']==header['initial'] and
         a['boundary_%02d.leaf'%ROLLOUTS]['sha256']==status['candidate'],'block boundary identity')
    tx=b['transactions']
    need(type(tx) is list and len(tx)==ROLLOUTS,'transaction inventory')
    resets=[];reports=[]
    for i,r in enumerate(tx):
        result=read_transaction(jax,np,root,i,header,journal,r,a,model,limits)
        need(result['typed_optimizer_chain_verified'] is True and len(result['updates'])==UPDATES,
             'transaction replay incomplete')
        resets.extend(result['reset_counts'])
        reports.append(result)
    raw=read_packet(root/'operations.jsonl',b['operations'],MANIFEST_CAP)
    events=decode_operations(raw)
    account_operation_prefix(header['block'],events)
    operations=operation_report(header['block'],events,resets,complete=True)
    need(operations['completed']['control']==status['completed_collection_controls'],
         'block control identity')
    return dict(journal=status,operations=operations,rollouts=reports,
                typed_optimizer_chain_verified=True,adam_arithmetic_verified=False,
                gradient_origin_verified=False,fullstate_parent_bound=False,
                independent_substep_reconstruction=False,committed=False,runtime_authorized=False)

def _candidate_block(jax,jp,np,optax,stats,losses,network,state,*,root,header,
                     audit_rollout,collect,model,limits,operation_events):
    """Prepared block orchestration. Hard hold BEFORE mkdir, reset or collection.

    The future admitted supervisor must provide durable operation producer,
    authorized initial/restore state, exact model/network, and scoped guards.
    """
    require_production_authority()
    from .lf1_p0 import JournalWriter
    from .lf1_p1 import PreSGDCapture
    from .lf1_p1_chain import write_manifest
    # The supervisor reserves root and creates the durable operation journal
    # BEFORE initial reset. No caller-supplied operation list is accepted.
    root=directory(root)
    need(type(operation_events) is OperationJournal and operation_events.path==root/'operations.jsonl'
         and operation_events.block==header['block'] and not operation_events.closed,
         'operation producer identity')
    need({p.name for p in root.iterdir()}=={'operations.jsonl'},'reserved block namespace')
    operation_events.verify_initial()
    states=root/'states';states.mkdir()
    base=(header['block']-1)*ROLLOUTS
    initial=write_state(states/'boundary_00.leaf',jax,np,state,base)
    need(initial['sha256']==header['initial'],'block initial snapshot')
    state_receipts={'boundary_00.leaf':initial};transactions=[]
    journal=JournalWriter(root/'journal.jsonl',header)
    try:
        prior=initial
        for i in range(ROLLOUTS):
            journal.append(dict(kind='collect_begin',rollout=i,before=prior['sha256']))
            path=root/('rollout_%02d'%i)
            capture=PreSGDCapture(path,jax,np,model,limits)
            audited=audit_rollout(state,collect,capture=capture)
            raw=(path/'manifest.json').read_bytes()
            mr=dict(bytes=len(raw),sha256=sha(raw))
            state,result=_candidate_rollout(jax,jp,np,optax,stats,losses,network,state,audited,
                root=root,rollout_path=path,manifest_receipt=mr,model=model,limits=limits,
                journal=journal,local_rollout=i,operation_events=operation_events)
            prior=result['candidate']
            state_receipts['collected_%02d.leaf'%i]=result['collected']
            state_receipts['boundary_%02d.leaf'%(i+1)]=prior
            transactions.append(result['transaction'])
            del audited
        journal.append(dict(kind='snapshot',sha256=prior['sha256'],env_steps=state['env_steps'],
                            optimizer_updates=state['optimizer_updates']))
    finally:
        journal.close()
        operation_events.close()
    sm=write_manifest(states/'manifest.json',header,state_receipts)
    raw=(root/'journal.jsonl').read_bytes()
    jr=dict(bytes=len(raw),sha256=sha(raw))
    op=operation_events.receipt()
    need(operation_events.verified_rollouts==ROLLOUTS,'operation qualification count')
    receipt=write_packet(root/'candidate_manifest.json',canonical(dict(schema='LF1_P1_BLOCK_CANDIDATE_1',
        header=header,journal=jr,states=sm,transactions=transactions,operations=op)),MANIFEST_CAP)
    report=read_block_candidate(jax,np,root,header,receipt,model,limits)
    return state,receipt,report


def decode_operations(raw):
    """Strict bounded canonical JSONL; incomplete trailing writes are STOP."""
    need(type(raw) is bytes and len(raw)<=MANIFEST_CAP,'operation log bound')
    if not raw:return []
    need(raw.endswith(b'\n') and b'\r' not in raw,'operation log truncation')
    events=[]
    for line in raw.splitlines():
        event=json.loads(line)
        need(type(event) is dict and canonical(event)==line,'operation log canonical')
        events.append(event)
    return events

def _operation_start(block):
    from .lf1_p0 import budget
    budget(block)
    return dict(initial=block!=1,pending=None,can_reset=False,charged={'control':0,'reset':0},
                completed={'control':0,'reset':0})

def _operation_edge(block,s,event):
    """Provisional sequence, before independent closure counts are available.

    No reset except initial or at most once immediately after a control.
    Actual closure count must be independently bound before SGD.
    """
    from .lf1_p0 import budget
    need(type(event) is dict and set(event)=={'edge','kind','n'} and
         type(event['n']) is int and 0<event['n']<=LANES,'operation row')
    edge,k,n=event['edge'],event['kind'],event['n']
    need(k in ('control','reset') and edge in ('begin','end'),'operation identity')
    cap=budget(block)['train']
    if edge=='begin':
        need(s['pending'] is None,'nested operation')
        if not s['initial']:
            need(k=='reset' and n==LANES,'initial reset identity')
        elif k=='control':
            need(n==LANES,'control lanes')
        else:
            need(s['can_reset'],'fresh reset order')
        limit=cap['control_transitions'] if k=='control' else cap['reset_cap']
        need(s['charged'][k]+n<=limit,'operation cap')
        s['charged'][k]+=n
        s['pending']=(k,n)
        s['can_reset']=False
    else:
        need(s['pending']==(k,n),'operation completion identity')
        s['completed'][k]+=n
        s['pending']=None
        if not s['initial']:
            s['initial']=True
        else:
            s['can_reset']=k=='control'
    return s

def account_operation_prefix(block,events):
    """Independent provisional accounting, including incomplete charged BEGIN.

    Integration/forward charges are conservative logical envelopes, not actual
    substep completion measurements for an interrupted native call.
    """
    need(type(events) is list and len(events)<=2+4*ROLLOUTS*UNROLL,'operation event cap')
    s=_operation_start(block)
    for e in events:_operation_edge(block,s,e)
    c=s['charged'];d=s['completed']
    return dict(charged=c,completed=d,pending=s['pending'],initial_complete=s['initial'],
                integration_charged=10*c['control'],forward_charged=11*c['control']+c['reset'],
                integration_completed=10*d['control'],forward_completed=11*d['control']+d['reset'],
                closure_counts_verified=False,committed=False,runtime_authorized=False)

class OperationJournal:
    """Exclusive fsynced native callback ledger, created before any reset.

    Callback matches the existing R15 collector's (kind,n,edge) signature.
    A failed callback poisons this instance; never retry an attempted operation.
    Does not grant runtime authority or claim a hardware substep counter.
    """
    def __init__(self,path,block,*,max_rollouts=ROLLOUTS):
        need(type(max_rollouts) is int and 1<=max_rollouts<=ROLLOUTS,'operation rollout budget')
        self.path=Path(path)
        directory(self.path.parent)
        self.block=block
        self.max_rollouts=max_rollouts
        self._state=_operation_start(block)
        self._out=self.path.open('xb')
        self._size=0
        self._digest=hashlib.sha256()
        self._events=0
        self._closed=False
        self._failed=False
        self._resets=[]
        fd=os.open(self.path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:os.fsync(fd)
        except BaseException:
            self.close()
            raise
        finally:os.close(fd)

    @property
    def closed(self):return self._closed

    @property
    def verified_rollouts(self):return len(self._resets)//UNROLL

    def __call__(self,kind,n,edge):
        need(not self.closed and not self._failed,'operation journal closed')
        e=dict(edge=edge,kind=kind,n=n)
        try:
            # Bound the diagnostic before dispatch, not just after collection.
            if edge=='begin' and kind in ('control','reset'):
                cap=self.max_rollouts*ROWS+(LANES if kind=='reset' and self.block==1 else 0)
                need(type(n) is int and self._state['charged'][kind]+n<=cap,'scoped operation cap')
            # Validate before fsync; no native call may follow a failed BEGIN.
            _operation_edge(self.block,self._state,e)
            raw=canonical(e)+b'\n'
            need(self._size+len(raw)<=MANIFEST_CAP and self._events<2+4*ROLLOUTS*UNROLL,
                 'operation journal cap')
            need(self._out.write(raw)==len(raw),'operation journal write')
            self._out.flush()
            os.fsync(self._out.fileno())
            self._digest.update(raw)
            self._size+=len(raw)
            self._events+=1
        except BaseException:
            self._failed=True
            self.close()
            raise

    def close(self):
        if not self._closed:
            self._closed=True
            self._out.close()

    def _raw(self):
        fd=os.open(self.path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,'rb') as f:
            st=os.fstat(f.fileno())
            need(stat.S_ISREG(st.st_mode) and st.st_size<=MANIFEST_CAP,'operation log file')
            raw=f.read(MANIFEST_CAP+1)
            end=os.fstat(f.fileno())
            need(len(raw)==st.st_size==end.st_size and st.st_mtime_ns==end.st_mtime_ns
                 and st.st_ctime_ns==end.st_ctime_ns,'operation log changed')
        return raw

    def _verified_events(self,raw):
        need(not self._failed,'failed operation producer')
        need(sha(raw)==self._digest.hexdigest(),'operation writer/readback digest')
        events=decode_operations(raw)
        need(len(raw)==self._size and len(events)==self._events,'operation writer/readback count')
        s=account_operation_prefix(self.block,events)
        need(s['charged']==self._state['charged'] and s['completed']==self._state['completed']
             and s['pending']==self._state['pending'],'operation writer/readback identity')
        return events

    def events(self):
        return self._verified_events(self._raw())

    def verify_initial(self):
        from .lf1_p1 import operation_report
        events=self.events()
        expected=2 if self.block==1 else 0
        need(len(events)==expected and not self._resets,'initial operation inventory')
        result=operation_report(self.block,events,[],complete=False)
        need(result['pending'] is None and result['completed']['control']==0 and
             result['completed']['reset']==(LANES if self.block==1 else 0),'initial operation binding')
        return result

    def verify_rollout(self,rollout,reset_counts):
        from .lf1_p1 import operation_report
        try:
            need(not self.closed and type(rollout) is int and rollout==self.verified_rollouts
                 and 0<=rollout<self.max_rollouts and type(reset_counts) is list and len(reset_counts)==UNROLL,
                 'operation rollout identity')
            counts=self._resets+reset_counts
            result=operation_report(self.block,self.events(),counts,complete=rollout==ROLLOUTS-1)
            expected=(rollout+1)*ROWS
            reset_total=(LANES if self.block==1 else 0)+sum(counts)
            need(result['pending'] is None and result['completed']['control']==expected and
                 result['charged']['control']==expected and
                 result['charged']['reset']==result['completed']['reset']==reset_total,
                 'operation rollout conservation')
            self._resets=counts
            return result
        except BaseException:
            self._failed=True
            self.close()
            raise

    def receipt(self):
        need(self.closed and not self._failed and self.verified_rollouts==self.max_rollouts,
             'operation receipt incomplete')
        raw=self._raw()
        self._verified_events(raw)
        return dict(bytes=len(raw),sha256=sha(raw))

def read_partial_operations(block,path,receipt):
    """Conservative STOP accounting from a separately sealed partial log.

    No completed rollout/physical or committed-training credit is granted.
    """
    from .lf1_p0 import digest
    need(type(receipt) is dict and set(receipt)=={'bytes','sha256'}
         and type(receipt['bytes']) is int and 0<=receipt['bytes']<=MANIFEST_CAP
         and digest(receipt['sha256']),'partial operation receipt')
    raw=_stop_log_bytes(path)
    need(len(raw)==receipt['bytes'] and sha(raw)==receipt['sha256'],'partial operation digest')
    result=account_operation_prefix(block,decode_operations(raw))
    return dict(result,partial_only=True)

def make_bound_collector(jax,jp,types,env,ledger,*,reset_failure=None,contact_failure=None):
    """Prepared exact native collector binding. Still source-only HELD."""
    require_production_authority()
    from .native_binding import collector_factory
    need(type(ledger) is OperationJournal and not ledger.closed,'operation journal binding')
    return collector_factory(jax,jp,types,env,LANES,UNROLL,qualification_only=False,
                             operation=ledger,reset_failure=reset_failure,contact_failure=contact_failure)


def _stop_log_bytes(path,*,cap=MANIFEST_CAP):
    """Bounded regular-file read including zero-byte journals; no repair."""
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        a=os.fstat(f.fileno())
        need(type(cap) is int and 0<cap<=128<<20 and stat.S_ISREG(a.st_mode) and 0<=a.st_size<=cap,'STOP log type/bound')
        raw=f.read(cap+1)
        b=os.fstat(f.fileno())
        need(len(raw)==a.st_size and
             (a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)==
             (b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns,b.st_ctime_ns),'STOP log changed')
    return raw


def stop_accounting(root,header):
    """Post-exit diagnostic only; invalid/missing evidence reserves full cap.

    Call only on a quiescent attempt after the worker exits. Persisted prefix
    and reserved budget are distinct; neither grants committed training credit.
    """
    from .lf1_p0 import budget,header as make_header,replay
    need(type(header) is dict and header==make_header(
         header['block'],header['lineage'],header['initial'],header['source'],
         header['contract'],header['seed_sha']),'STOP header identity')
    root=directory(root)
    block=header['block'];cap=budget(block)['train']
    artifacts={};parsed={};errors={}
    for name in ('operations.jsonl','journal.jsonl'):
        try:
            raw=_stop_log_bytes(root/name)
        except (OSError,ValueError) as e:
            errors[name]=type(e).__name__
            artifacts[name]=None
            continue
        artifacts[name]=dict(bytes=len(raw),sha256=sha(raw))
        try:
            if name=='operations.jsonl':
                parsed[name]=account_operation_prefix(block,decode_operations(raw))
            else:
                parsed[name]=replay(header,decode_operations(raw))
        except (ValueError,KeyError,TypeError,UnicodeError,RecursionError) as e:
            errors[name]=type(e).__name__
    op=parsed.get('operations.jsonl')
    j=parsed.get('journal.jsonl')
    if op is not None and j is not None:
        if not (j['completed_collection_controls']<=op['completed']['control']
                <=op['charged']['control']<=j['charged_control_cap']
                and (not j['charged_control_cap'] or op['initial_complete'])):
            errors['cross_journal']='control or initial reset conservation'
    if errors:
        reserved=dict(control=cap['control_transitions'],reset=cap['reset_cap'],
                      integration=cap['integration_cap'],forward=cap['forward_cap'],
                      optimizer=cap['optimizer_updates'])
    else:
        controls=j['charged_control_cap']
        resets=cap['initial_resets']+controls
        reserved=dict(control=controls,reset=resets,integration=10*controls,
                      forward=11*controls+resets,optimizer=j['attempted_updates'])
    return dict(schema='LF1_P1_STOP_ACCOUNTING_1',header=header,artifacts=artifacts,
                errors=errors,operation_prefix=op,training_prefix=j,
                reserved_train_budget=reserved,committed_training_transitions=0,
                committed_optimizer_updates=0,committed=False,retry_allowed=False,
                runtime_authorized=False)


def seal_stop_accounting(root,header):
    """Exclusive post-exit receipt; I/O failure must remain STOP externally."""
    root=directory(root)
    receipt=write_packet(root/'stop_accounting.json',canonical(stop_accounting(root,header)),MANIFEST_CAP)
    read_stop_accounting(root,header,receipt)
    return receipt


def read_stop_accounting(root,header,receipt):
    """Recompute against original bytes, not producer PASS flags."""
    root=directory(root)
    actual=manifest(root/'stop_accounting.json',receipt,MANIFEST_CAP)
    need(canonical(actual)==canonical(stop_accounting(root,header)),'STOP accounting identity')
    return actual


# Stage-level held reservation, separate from candidate block artifact inventory.
STAGE_PLAN_SHA='b755389fe85d3ec4597ff46d1a3f798b5282b73dd535c981ba8117455e505f35'

def stage_plan(lineage,source,tree,static_receipt,initial):
    """Prospective identity only. A digest is not an Owner authorization."""
    from .lf1_p0 import digest,LF0_CONTRACT
    need(all(digest(x) for x in (lineage,static_receipt,initial))
         and digest(source,40) and digest(tree,40),'stage identity')
    return dict(schema='LF1_P1_HELD_STAGE_1',lineage=lineage,source=source,
                tree=tree,static_receipt=static_receipt,initial=initial,
                contract=LF0_CONTRACT,seed_sha=STAGE_PLAN_SHA,
                runtime_authorized=False)


def _stage_plan_identity(plan):
    need(type(plan) is dict and plan==stage_plan(plan['lineage'],plan['source'],
         plan['tree'],plan['static_receipt'],plan['initial']),'stage plan identity')


def _sync_directory(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)


def _exclusive_directory(path):
    """A created directory consumes the namespace even on subsequent I/O STOP."""
    p=Path(path)
    directory(p.parent)
    p.mkdir(exist_ok=False)
    _sync_directory(p.parent)
    return p


def _stage_caps(block):
    from .lf1_p0 import budget
    b=budget(block);t=b['train'];e=b['evaluation']
    return dict(train=dict(control=t['control_transitions'],reset=t['reset_cap'],
                           integration=t['integration_cap'],forward=t['forward_cap'],
                           optimizer=t['optimizer_updates']),
                evaluation=dict(control=e['control_cap'],reset=e['reset_cap'],
                                integration=e['integration_cap'],forward=e['forward_cap'],
                                optimizer=e['optimizer_updates'],trials=e['trials']))


def _stage_sum(blocks):
    total={phase:{k:0 for k in group} for phase,group in _stage_caps(1).items()}
    for b in blocks:
        for phase,group in _stage_caps(b).items():
            for k,v in group.items():total[phase][k]+=v
    return total


def prepare_held_stage(parent,plan):
    """Host-only fixed namespace. No worker launch or native authority."""
    _stage_plan_identity(plan)
    # Fixed stage path under the designated evidence parent; no random attempt ID.
    root=_exclusive_directory(directory(parent)/('lf1_stage_'+plan['lineage']))
    receipt=write_packet(root/'stage.json',canonical(plan),MANIFEST_CAP)
    need(manifest(root/'stage.json',receipt,MANIFEST_CAP)==plan,'stage readback')
    return root,receipt


def _read_stage_identity(root,plan,receipt):
    _stage_plan_identity(plan)
    root=directory(root)
    need(root.name=='lf1_stage_'+plan['lineage'],'stage namespace identity')
    need(manifest(root/'stage.json',receipt,MANIFEST_CAP)==plan,'stage plan binding')
    return root


def _block_claim(plan,block):
    from .lf1_p0 import header
    # Later block initial state must come from an independently committed
    # predecessor. No such reader/admission currently exists.
    need(type(block) is int and block==1,'later block requires committed parent')
    h=header(block,plan['lineage'],plan['initial'],plan['source'],
             plan['contract'],plan['seed_sha'])
    return dict(schema='LF1_P1_HELD_BLOCK_CLAIM_1',stage_sha256=sha(canonical(plan)),
                header=h,reserved=_stage_caps(block),runtime_authorized=False)


def reserve_held_block(root,plan,receipt,block):
    """Consume the fixed block namespace BEFORE any initial reset.

    This source-only function deliberately cannot reserve continuation blocks.
    Do not remove an incomplete reservation or use another evidence root to retry.
    """
    root=_read_stage_identity(root,plan,receipt)
    claim=_block_claim(plan,block)
    need({p.name for p in root.iterdir()}=={'stage.json'},'stage already consumed')
    slot=_exclusive_directory(root/('block_%02d'%block))
    cr=write_packet(slot/'claim.json',canonical(claim),MANIFEST_CAP)
    need(manifest(slot/'claim.json',cr,MANIFEST_CAP)==claim,'block claim readback')
    _exclusive_directory(slot/'candidate')
    return slot/'candidate',cr


def read_held_stage(root,plan,receipt):
    """Conservative lifetime inventory; no committed or runtime credit.

    A block directory itself consumes the full frozen budget even if its
    claim or STOP receipt is missing. Never release unused reservation here.
    Unknown paths or unsupported continuation claims are technical STOP.
    """
    from .lf1_p0 import MAX_BLOCKS
    root=_read_stage_identity(root,plan,receipt)
    slots={p.name:p for p in root.iterdir() if p.name!='stage.json'}
    names={'block_%02d'%b:b for b in range(1,MAX_BLOCKS+1)}
    need(set(slots)<=set(names),'unknown stage artifact')
    blocks=sorted(names[n] for n in slots)
    errors={}
    if blocks!=list(range(1,len(blocks)+1)):
        errors['sequence']='nonconsecutive blocks'
    for name,p in slots.items():
        b=names[name]
        try:
            slot=directory(p)
            need(b==1,'continuation not admitted')
            need({q.name for q in slot.iterdir()}=={'claim.json','candidate'},
                 'incomplete claim inventory')
            raw=_stop_log_bytes(slot/'claim.json')
            need(raw==canonical(_block_claim(plan,b)),'block claim identity')
            candidate=directory(slot/'candidate')
            # Do not interpret candidate manifests or STOP as a commit.
        except (OSError,ValueError,KeyError,TypeError) as e:
            errors[name]=type(e).__name__
    total=_stage_sum(range(1,MAX_BLOCKS+1))
    reserved=_stage_sum(blocks)
    remaining={phase:{k:total[phase][k]-v for k,v in group.items()}
               for phase,group in reserved.items()}
    return dict(schema='LF1_P1_HELD_STAGE_INVENTORY_1',
                stage_sha256=sha(canonical(plan)),consumed_blocks=blocks,
                reserved=reserved,stage_cap=total,unreserved=remaining,
                errors=errors,committed_training_transitions=0,
                committed_optimizer_updates=0,continuation_allowed=False,
                retry_allowed=False,runtime_authorized=False)


# Fresh production admission: reserve before reset, bind actual fullstate after.
# The old held stage primitive remains a historical host fixture; it cannot
# supply the fresh-production initial digest before native reset.
R15_LOADER_BLOB='44b121c8de96db29abc26fb0835e1c802e472a01'
FRESH_TRAIN_ROOT=3128693107
FRESH_INITIAL_OPS=[dict(edge=edge,kind='reset',n=LANES) for edge in ('begin','end')]


def fresh_stage_plan(source,tree,static_receipt):
    """Stable fresh lineage across source revisions; no speculative state SHA."""
    from .lf1_p0 import digest,LF0_CONTRACT
    need(digest(source,40) and digest(tree,40) and digest(static_receipt),'fresh source identity')
    lineage=sha(canonical(dict(domain='LF1/fresh/1',contract=LF0_CONTRACT,
                               seed_sha=STAGE_PLAN_SHA,train_root=FRESH_TRAIN_ROOT)))
    return dict(schema='LF1_P1_FRESH_STAGE_HELD_1',lineage=lineage,source=source,tree=tree,
                static_receipt=static_receipt,contract=LF0_CONTRACT,seed_sha=STAGE_PLAN_SHA,
                train_root=FRESH_TRAIN_ROOT,runtime_authorized=False)


def _fresh_claim(plan):
    need(type(plan) is dict and plan==fresh_stage_plan(
         plan['source'],plan['tree'],plan['static_receipt']),'fresh plan identity')
    return dict(schema='LF1_P1_FRESH_CLAIM_HELD_1',plan_sha256=sha(canonical(plan)),
                block=1,reserved=_stage_caps(1),runtime_authorized=False)


def reserve_fresh_stage(parent,plan):
    """Host reservation primitive. Not an authorized entrypoint.

    Future supervisor must authenticate exact Git/static/Owner identity and
    bind parent to the canonical repository evidence root before calling.
    A failed mkdir/write sequence is not retried; existence consumes the
    lineage even when stage.json or claim.json is missing.
    """
    claim=_fresh_claim(plan)
    root=_exclusive_directory(directory(parent)/('lf1_stage_'+plan['lineage']))
    pr=write_packet(root/'stage.json',canonical(plan),MANIFEST_CAP)
    slot=_exclusive_directory(root/'block_01')
    cr=write_packet(slot/'claim.json',canonical(claim),MANIFEST_CAP)
    candidate=_exclusive_directory(slot/'candidate')
    read_fresh_claim(candidate,plan,pr,cr)
    return candidate,pr,cr


def read_fresh_claim(candidate,plan,plan_receipt,claim_receipt,*,stop_read=False):
    """Read exact claim independently; no initial state or authority asserted."""
    expected=_fresh_claim(plan)
    candidate=directory(candidate);slot=directory(candidate.parent);root=directory(slot.parent)
    need(candidate.name=='candidate' and slot.name=='block_01' and
         root.name=='lf1_stage_'+plan['lineage'],'fresh namespace identity')
    names={p.name for p in root.iterdir()}
    if stop_read:names.discard('fresh_stop.json')
    need(names=={'stage.json','block_01'},'fresh stage inventory')
    need(manifest(root/'stage.json',plan_receipt,MANIFEST_CAP)==plan,'fresh plan binding')
    need(manifest(slot/'claim.json',claim_receipt,MANIFEST_CAP)==expected,'fresh claim binding')
    return expected


def _fresh_initial_header(np,raw,plan):
    from .lf1_p0 import header
    from .lf1_p1_chain import anchor_from_state
    _,_,groups=read_state(np,raw,sha(raw),0)
    anchor=anchor_from_state(groups)
    for k in ('kind','slot','tick','episode'):
        a=anchor["['"+k+"']"]
        need(a.shape==(LANES,) and a.dtype.kind in 'iu','fresh anchor '+k)
        if k in ('tick','episode'):need(not np.any(a),'fresh anchor nonzero '+k)
    command=anchor["['command']"]
    need(command.shape==(LANES,3) and command.dtype==np.float32 and
         np.isfinite(command).all(),'fresh command schema')
    return header(1,plan['lineage'],sha(raw),plan['source'],plan['contract'],plan['seed_sha'])


def bind_fresh_initial(np,candidate,plan,plan_receipt,claim_receipt,ledger,raw):
    """After exactly one initial reset, before any control or PPO.

    Typed packet and operation prefix only; actual model/RNG/device identity
    remains an independent future loader/initializer requirement.
    """
    read_fresh_claim(candidate,plan,plan_receipt,claim_receipt)
    candidate=directory(candidate);slot=candidate.parent
    need(type(ledger) is OperationJournal and ledger.path==candidate/'operations.jsonl'
         and ledger.block==1 and not ledger.closed,'fresh operation writer identity')
    need({p.name for p in candidate.iterdir()}=={'operations.jsonl'}
         and {p.name for p in slot.iterdir()}=={'candidate','claim.json'},'fresh initial inventory')
    ledger.verify_initial()
    need(ledger.events()==FRESH_INITIAL_OPS,'fresh initial operation identity')
    h=_fresh_initial_header(np,raw,plan)
    sr=write_packet(slot/'initial.leaf',raw,CAP)
    value=dict(schema='LF1_P1_FRESH_INITIAL_HELD_1',header=h,
               claim_sha256=claim_receipt['sha256'],snapshot=sr,
               initial_operation_sha256=sha(canonical(FRESH_INITIAL_OPS)),
               runtime_authorized=False)
    ir=write_packet(slot/'initial.json',canonical(value),MANIFEST_CAP)
    read_fresh_initial(np,candidate,plan,plan_receipt,claim_receipt,ir)
    return h,ir


def read_fresh_initial(np,candidate,plan,plan_receipt,claim_receipt,initial_receipt,*,stop_read=False):
    read_fresh_claim(candidate,plan,plan_receipt,claim_receipt,stop_read=stop_read)
    candidate=directory(candidate);slot=candidate.parent
    v=manifest(slot/'initial.json',initial_receipt,MANIFEST_CAP)
    need(set(v)=={'schema','header','claim_sha256','snapshot','initial_operation_sha256','runtime_authorized'}
         and v['schema']=='LF1_P1_FRESH_INITIAL_HELD_1'
         and v['claim_sha256']==claim_receipt['sha256'] and v['runtime_authorized'] is False,
         'fresh initial receipt identity')
    raw=read_packet(slot/'initial.leaf',v['snapshot'],CAP)
    need(v['header']==_fresh_initial_header(np,raw,plan),'fresh header binding')
    events=decode_operations(_stop_log_bytes(candidate/'operations.jsonl'))
    account_operation_prefix(1,events)
    need(events[:2]==FRESH_INITIAL_OPS and
         v['initial_operation_sha256']==sha(canonical(events[:2])),'fresh reset prefix binding')
    return v


def project_production_loader(raw):
    """Exact source-only R15 loader projection; returned text remains hard-held.

    No native imports, execution, authorization, or dependency substitution.
    Production uses compact evidence, not R15 qualification-only raw traces.
    """
    import ast
    need(type(raw) is bytes and git_blob(raw)==R15_LOADER_BLOB,'R15 loader source pin')
    source=raw.decode('utf-8')
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='load_native']
    need(len(nodes)==1 and not nodes[0].decorator_list,'R15 loader function inventory')
    body=ast.get_source_segment(source,nodes[0])
    start=body.index('    from .source_projection import ')
    prefix=body[:start]
    need("authorize(root)" in prefix and "LF0_NATIVE_ROLE" in prefix and "dispatch.json" in prefix,
         'R15 loader authority boundary')
    body=body[start:]
    old='qualification_only=True,raw_trace=True,reset_limits=c[\'limits\']'
    new='qualification_only=False,raw_trace=False,reset_limits=c[\'limits\']'
    need(body.count(old)==1,'R15 evidence mode boundary')
    body=body.replace(old,new)
    projected=('def load_production_native(root,c,out):\n'
               '    require_production_authority()\n'+body+'\n')
    compile(projected,'<LF1-held-production-loader>','exec',dont_inherit=True)
    return projected


def load_production_native(root,c,out):
    """Distinct production entrypoint. Never reuse the consumed LF0 authority."""
    require_production_authority()
    api=prepare_production_loader()(root,c,out)
    api['optimizer_source_binding']=bind_installed_optimizer(api['optax'])
    return api


def verify_static_identity(log,receipt,plan,expected_count):
    """Read-only exact static receipt/log binding. Not an Owner authorization.

    plan.static_receipt must be supplied by a separately reviewed static seal.
    This checker does not replace the original full test/archived replay reader.
    """
    import re
    _fresh_claim(plan)
    need(type(log) is bytes and 0<len(log)<=MANIFEST_CAP and
         type(receipt) is bytes and 0<len(receipt)<=65536 and
         sha(receipt)==plan['static_receipt'],'static evidence digest/bound')
    need(type(expected_count) is int and expected_count>0,'static count')
    lines=receipt.decode('ascii').splitlines()
    need(all('=' in x for x in lines),'static receipt format')
    pairs=[x.split('=',1) for x in lines]
    fields=dict(pairs)
    need(len(fields)==len(pairs),'static receipt duplicate')
    expected=dict(SOURCE_HEAD=plan['source'],SOURCE_TREE=plan['tree'],
                  CONTRACT_SHA256=plan['contract'],BODY_RC='0',TEE_RC='0',
                  FOCUSED_EXPECTED=str(expected_count),FOCUSED_UNIQUE_PASS=str(expected_count),
                  STRUCTURED_STATIC_PASS='1',ARCHIVED_CPU_REPLAY_PASS='1',
                  P0_HELD_PLAN_PASS='1',P1_HELD_PLAN_PASS='1',
                  LOG_BYTES=str(len(log)),LOG_SHA256=sha(log),
                  ZERO_NATIVE='1',ZERO_GPU_RESET='1',ZERO_INTEGRATION='1',
                  ZERO_FIT='1',ZERO_PPO_SGD='1',LF1_AUTHORIZED='0',
                  PRODUCTION_ADMISSION='0',STATUS='COMPLETE',REASONS='none')
    need(set(fields)==set(expected)|{'P0_PLAN_SHA256'} and
         all(fields[k]==v for k,v in expected.items()),'static receipt identity')
    text=log.decode('utf-8')
    need(text.splitlines()[-1]=='===== LF1-P1 STATIC RETURNED ZERO =====','static terminal marker')
    def one(tag):
        rows=[x[len(tag):] for x in text.splitlines() if x.startswith(tag)]
        need(len(rows)==1,'static log marker '+tag)
        value=json.loads(rows[0])
        need(type(value) is dict and canonical(value)==rows[0].encode(),'static log marker canonical')
        return value
    need(one('LF0_STATIC_ADMISSION_PASS ')==dict(source_head=plan['source'],
         source_tree=plan['tree'],contract_sha256=plan['contract'],focused_count=expected_count),
         'static structured identity')
    from .lf1_static_log_parser import passed_tests
    rows=passed_tests(text)
    need(len(rows)==len(set(rows))==expected_count and
         len(re.findall(r'^Ran '+str(expected_count)+r' tests? in [0-9.]+s$',text,re.M))==1
         and text.splitlines().count('OK')==1,'static test inventory')
    archived=one('LF0_R15_ARCHIVED_CPU_REPLAY ')
    need(set(archived)=={'N4','N5'},'archived replay inventory')
    for k,n in [('N4',512),('N5',262144)]:
        row=archived[k]
        need(row['rows']==n and row['pass'] is True and row['invalid_flat_ids']==[]
             and row['action_domain'] is True and 0<=row['action_max_error']<=1e-6,
             'archived action evidence')
        for key in ('independent','matched','stacked'):
            v=row[key]
            need(v['violations']==v['nonfinite']==0 and v['first_failures']==[]
                 and 0<=v['max_error']<=1e-4,'archived numerical evidence')
    p0=one('LF1_P0_HELD_PLAN ')
    from .lf1_p0 import budget,LF0_AUTH
    need(sha(canonical(p0))==fields['P0_PLAN_SHA256']=='260be2be99abf00ad44f16c7aac4c620c97d0f94b1f4b2654ca44d19f1d2670f' and
         p0['lf0_contract']==plan['contract'] and p0['lf0_authority']==LF0_AUTH and
         p0['seed_plan_sha256']==plan['seed_sha']==sha(canonical(p0['seed_plan'])) and
         p0['seed_plan']['train_root']==plan['train_root'] and
         p0['budgets']==[budget(b) for b in range(1,17)] and
         p0['runtime_authorized'] is False and p0['numerical_approved'] is False,
         'static P0 plan')
    from .lf1_p1 import held_admission
    need(one('LF1_P1_HELD_PLAN ')==held_admission(),'static P1 plan')
    return dict(source=plan['source'],tree=plan['tree'],tests=expected_count,
                static_receipt=sha(receipt),static_log=sha(log),
                archived_rows=262656,runtime_authorized=False)


def canonical_evidence_parent(root,plan):
    """Verify exact clean checkout; never accept a caller-selected attempt root."""
    import subprocess
    _fresh_claim(plan)
    root=Path(root)
    need(root.is_absolute() and root.resolve()==root and root.is_dir(),'repository root identity')
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],timeout=30)
    need(Path(os.fsdecode(git('rev-parse','--show-toplevel')).strip())==root
         and git('symbolic-ref','--short','HEAD').strip()==b'research/iarl-foundation-first'
         and git('rev-parse','HEAD').decode().strip()==plan['source']
         and git('rev-parse','HEAD^{tree}').decode().strip()==plan['tree']
         and not git('status','--porcelain','--untracked-files=no'),'exact clean source')
    contract='docs/research_rules/LF0_NATIVE_CONTRACT.json'
    need(sha(git('show','HEAD:'+contract))==plan['contract']
         and sha((root/contract).read_bytes())==plan['contract'],'contract source identity')
    parent=directory(root/'m463_runs')
    need(parent.resolve()==parent,'canonical evidence parent')
    return parent


def fresh_stop_accounting(np,parent,plan):
    """Post-exit fresh lifetime reconciliation, including pre-header STOP.

    No invented initial SHA. Presence of the stable stage namespace consumes
    the first block cap even when reservation/initial artifacts are incomplete.
    Read-only; full reservations are not measurements or committed credit.
    """
    _fresh_claim(plan)
    parent=directory(parent)
    root=parent/('lf1_stage_'+plan['lineage'])
    directory(root)
    slot=root/'block_01';candidate=slot/'candidate'
    artifacts={};errors={};op=None;transaction=None
    def get(path,name):
        try:
            raw=_stop_log_bytes(path)
            artifacts[name]=dict(bytes=len(raw),sha256=sha(raw))
            return raw
        except (OSError,ValueError) as e:
            errors[name]=type(e).__name__
            artifacts[name]=None
            return None
    # Check each directory before opening descendants; reject symlink paths.
    try:
        directory(slot);directory(candidate)
        need({x.name for x in root.iterdir()}<={'stage.json','block_01','fresh_stop.json'},
             'fresh stage inventory')
    except (OSError,ValueError) as e:
        errors['namespace']=type(e).__name__
        return dict(schema='LF1_P1_FRESH_STOP_1',plan_sha256=sha(canonical(plan)),
                    artifacts=artifacts,errors=errors,operation_prefix=None,transaction=None,
                    reserved=_stage_caps(1),committed_training_transitions=0,
                    committed_optimizer_updates=0,retry_allowed=False,runtime_authorized=False)
    stage=get(root/'stage.json','stage')
    claim=get(slot/'claim.json','claim')
    if stage!=canonical(plan):errors['stage']='identity'
    if claim!=canonical(_fresh_claim(plan)):errors['claim']='identity'
    operations=get(candidate/'operations.jsonl','operations')
    if operations is not None:
        try:op=account_operation_prefix(1,decode_operations(operations))
        except (ValueError,KeyError,TypeError,UnicodeError,RecursionError) as e:
            errors['operations']=type(e).__name__
    initial=get(slot/'initial.json','initial')
    if initial is not None and stage==canonical(plan) and claim==canonical(_fresh_claim(plan)):
        try:
            verified=read_fresh_initial(np,candidate,plan,artifacts['stage'],artifacts['claim'],artifacts['initial'],stop_read=True)
            transaction=stop_accounting(candidate,verified['header'])
            artifacts['snapshot']=verified['snapshot']
            errors.update({'transaction/'+k:v for k,v in transaction['errors'].items()})
        except (OSError,ValueError,KeyError,TypeError,UnicodeError,RecursionError) as e:
            errors['initial']=type(e).__name__
    if transaction is None:
        if op is not None and op['charged']['control']:
            errors['pre_header_control']='control before initial binding'
        if os.path.lexists(candidate/'journal.jsonl'):
            get(candidate/'journal.jsonl','unbound_training_journal')
            errors['pre_header_journal']='training journal without verified initial header'
    return dict(schema='LF1_P1_FRESH_STOP_1',plan_sha256=sha(canonical(plan)),
                artifacts=artifacts,errors=errors,operation_prefix=op,transaction=transaction,
                reserved=_stage_caps(1),committed_training_transitions=0,
                committed_optimizer_updates=0,retry_allowed=False,runtime_authorized=False)


def seal_fresh_stop(np,parent,plan):
    root=directory(directory(parent)/('lf1_stage_'+plan['lineage']))
    result=fresh_stop_accounting(np,parent,plan)
    receipt=write_packet(root/'fresh_stop.json',canonical(result),MANIFEST_CAP)
    read_fresh_stop(np,parent,plan,receipt)
    return receipt


def read_fresh_stop(np,parent,plan,receipt):
    root=directory(directory(parent)/('lf1_stage_'+plan['lineage']))
    result=manifest(root/'fresh_stop.json',receipt,MANIFEST_CAP)
    need(canonical(result)==canonical(fresh_stop_accounting(np,parent,plan)),
         'fresh STOP readback identity')
    return result


def prepare_production_loader():
    """Materialize a callable from the exact R15 source, without executing it."""
    from . import native_qualification as nq
    raw=Path(nq.__file__).read_bytes()
    projected=project_production_loader(raw)
    scope=dict(vars(nq),require_production_authority=require_production_authority)
    exec(compile(projected,'<LF1-held-production-loader>','exec',dont_inherit=True),scope)
    return scope['load_production_native']


def wp5_evidence_parent(*,attempt_bytes,reserve_bytes):
    """Read-only prospective external root check; no reservation or authority."""
    need(type(attempt_bytes) is int and attempt_bytes>0 and
         type(reserve_bytes) is int and reserve_bytes>0,'WP5 prospective resource caps')
    p=Path('/data/nguyenbui/iarl')
    need(p.resolve()==p and p.is_dir() and not p.is_symlink(),'WP5 external root identity')
    rows=[]
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left,right=line.split(' - ',1);a=left.split();b=right.split()
        if a[4]=='/data':rows.append((a,b))
    need(len(rows)==1,'WP5 exact data mount')
    a,b=rows[0]
    need(a[3]=='/' and 'rw' in a[5].split(',') and b[:2]==['ext4','/dev/sda2']
         and 'rw' in b[2].split(','),'WP5 pinned external filesystem')
    st=p.stat();mount=Path('/data').stat()
    need(st.st_dev==mount.st_dev and a[2]=='%d:%d'%(os.major(st.st_dev),os.minor(st.st_dev))
         and st.st_uid==os.geteuid() and stat.S_IMODE(st.st_mode)==0o750
         and os.access(p,os.W_OK|os.X_OK),'WP5 external ownership/device')
    v=os.statvfs(p);free=v.f_bavail*v.f_frsize
    need(free>=attempt_bytes+reserve_bytes,'WP5 external capacity and reserve')
    return dict(path=str(p),device=a[2],free_bytes=free,attempt_bytes=attempt_bytes,
                reserve_bytes=reserve_bytes,resource_qualified=False,runtime_authorized=False)


def wp5_c2_compact_observation(np,observed,anchor):
    """Lossless wire delta, against the final same-step observation only."""
    import hashlib,json
    width=np.asarray(anchor['qpos']).shape[0]
    need(1<=width<=64,'WP5 C2 compact width')
    changed=np.zeros(width,np.bool_);digest=hashlib.sha256()
    def visit(a,b,path):
        if type(a) is dict:
            need(type(b) is dict and set(a)==set(b),'WP5 C2 compact inventory')
            return {k:v for k in sorted(a) if (v:=visit(a[k],b[k],path+'['+repr(k)+']')) is not None}
        a,b=np.asarray(a),np.asarray(b)
        need(a.shape==b.shape and a.dtype==b.dtype and a.ndim>0 and a.shape[0]==width and
             a.dtype.kind in 'biuf' and np.isfinite(a).all() and np.isfinite(b).all(),'WP5 C2 compact leaf')
        raw=a.tobytes()
        digest.update(json.dumps([path,a.dtype.str,list(a.shape)],separators=(',',':')).encode())
        digest.update(hashlib.sha256(raw).digest())
        different=np.any(np.frombuffer(raw,np.uint8).reshape(width,len(raw)//width)!=
                         np.frombuffer(b.tobytes(),np.uint8).reshape(width,len(raw)//width),axis=1)
        changed[:]|=different
        return a if different.any() else None
    leaves=visit(observed,anchor,'')
    ids=np.flatnonzero(changed).astype(np.int32)
    def gather(x):
        if type(x) is dict:return {k:gather(v) for k,v in x.items() if type(v) is not dict or v}
        return x[ids]
    return dict(wire=np.asarray(1,np.int32),lane_ids=ids,dense_sha256=np.frombuffer(digest.digest(),np.uint8).copy(),
                delta=gather(leaves))


class WP5EvidenceCapture:
    """Held bounded event sink using the existing exclusive fsync writer.

    Requires an already reserved empty directory. No model calls, no
    authorization, no automatic retry. Each durable leaf has a separate
    durable receipt; a missing receipt is an incomplete/unknown event.
    Byte caps count serialized payload, not filesystem allocation or VRAM.
    """
    def __init__(self,out,jax,np,*,attempt_bytes,reserve_bytes,packet_cap,external=False,compact=False,c2_segmented=False,c2_budget=None):
        self.out=directory(out)
        need(type(external) is bool and self.out.is_absolute() and self.out.resolve()==self.out,
             'WP5 evidence path scope')
        self.external=external
        need(type(compact) is bool,'WP5 compact storage scope')
        self.compact=compact
        need(type(c2_segmented) is bool and (not c2_segmented or (compact and packet_cap==PACKET_CAP)),
             'WP5 C2 segmented held transport scope')
        if c2_segmented and external:
            from .lf1_r4_candidate import wp5_c2_physical_live
            wp5_c2_physical_live(out=self.out)
        need(c2_budget is None or (c2_segmented and type(c2_budget) is dict and
             set(c2_budget)=={'limit','charged','pending'} and type(c2_budget['limit']) is int and
             type(c2_budget['charged']) is int and 0<=c2_budget['charged']<=c2_budget['limit'] and
             c2_budget['limit']<=40*ROWS and c2_budget['pending'] is None),
             'WP5 C2 held correction resource ledger')
        self.c2_segmented=c2_segmented;self.c2_reserved=None;self.c2_budget=c2_budget
        self.logical_bytes=0;self.stored_bytes=0
        if external:
            report=wp5_evidence_parent(attempt_bytes=attempt_bytes,reserve_bytes=reserve_bytes)
            from .lf1_p0 import digest
            from .lf1_r4_candidate import _wp5_continuation_active,wp5_c2_physical_live
            slot=self.out.parent
            if _wp5_continuation_active():
                ctx=wp5_c2_physical_live(out=self.out)
                need(ctx['slot']==slot.parent and slot.parent.parent==Path(report['path'])
                     and c2_segmented,'WP5 continuation external reserved child')
            else:
                need(slot.parent==Path(report['path']) and slot.name.startswith('lf1_wp5_once_')
                     and digest(slot.name[len('lf1_wp5_once_'):]),'WP5 external reserved child')
        else:
            need(Path('/data/nguyenbui/iarl') not in self.out.parents,
                 'WP5 external path requires explicit resource binding')
        need(not any(self.out.iterdir()) and type(attempt_bytes) is int and attempt_bytes>0
             and type(reserve_bytes) is int and reserve_bytes>0 and type(packet_cap) is int
             and 0<packet_cap<=PACKET_CAP,'WP5 evidence reservation/caps')
        self.jax=jax;self.np=np;self.cap=packet_cap
        self.attempt=attempt_bytes;self.reserve=reserve_bytes;self.used=0
        self.receipts={};self.failed=False
        self.pending=None

    def lifecycle(self,kind,n,edge):
        from .lf1_r4_candidate import WP5_SHARD
        need(not self.failed and kind in ('reset','control') and type(n) is int and 0<n<=WP5_SHARD,
             'WP5 operation scope')
        if edge=='begin' and self.pending is None:self.pending=(kind,n)
        elif edge=='end' and self.pending==(kind,n):self.pending=None
        else:
            self.failed=True
            raise ValueError('WP5 lifecycle order')

    @staticmethod
    def allocation(path,exclude=()):
        """Measure a namespace once, excluding only separately charged shards."""
        files=directories=allocated=serialized=0
        def fail(exc):raise exc
        device=path.stat().st_dev
        for root,dirs,names in os.walk(path,followlinks=False,onerror=fail):
            if Path(root)==path:
                need(set(exclude)<=set(dirs),'WP5 missing allocation root')
                dirs[:]=[d for d in dirs if d not in exclude]
            for p in [Path(root)]+[Path(root)/n for n in names]:
                st=p.lstat()
                need(st.st_dev==device and
                     ((stat.S_ISREG(st.st_mode) and st.st_nlink==1) or stat.S_ISDIR(st.st_mode)),
                     'WP5 allocation inventory')
                allocated+=st.st_blocks*512
                if stat.S_ISDIR(st.st_mode):directories+=1
                else:files+=1;serialized+=st.st_size
            need(all(not (Path(root)/n).is_symlink() for n in dirs),'WP5 directory inventory')
        return files,directories,allocated,serialized

    @staticmethod
    def continuation_allocation(root,cache):
        """Sample only mutable trees after a worker-reviewed boundary.

        Completed raw trees are written exclusively by the single worker
        and never modified by this no-pruning contract. Cache their measured
        allocation for intermediate resource barriers, not acceptance.
        The transaction boundary and final supervisor cold-review measure
        the entire root again. Live FS reserve is checked independently.
        """
        root=directory(root)
        need(type(cache) is dict,'WP5 continuation allocation cache')
        for i in range(ROLLOUTS):
            receipt=root/'checkpoints'/('reviewed_%02d.json'%(i+1))
            if not receipt.is_file():break
            need(not receipt.is_symlink(),'WP5 continuation allocation receipt link')
            for kind in ('physical','rollout','optimizer'):
                name='%s_%02d'%(kind,i)
                path=directory(root/name)
                if name not in cache:cache[name]=WP5EvidenceCapture.allocation(path)
        need(all((root/n).is_dir() and not (root/n).is_symlink() for n in cache),
             'WP5 continuation cached namespace missing')
        active=WP5EvidenceCapture.allocation(root,cache)
        return tuple(active[i]+sum(v[i] for v in cache.values()) for i in range(4))

    def resource_report(self):
        files,directories,allocated,serialized=self.allocation(self.out)
        v=os.statvfs(self.out)
        return dict(logical_leaf_bytes=self.logical_bytes,stored_leaf_bytes=self.stored_bytes,
                    charged_serialized_bytes=self.used,serialized_bytes=serialized,allocated_bytes=allocated,
                    within_budget=max(self.used,serialized,allocated)<=self.attempt and
                        v.f_bavail*v.f_frsize>=self.reserve,
                    files=files,directories=directories,free_bytes=v.f_bavail*v.f_frsize,
                    reserve_bytes=self.reserve,resource_qualified=False,runtime_authorized=False)

    def operation_journal(self,index,plan_sha256,lanes,*,reset_only=False,c2_held=False,scan_held=False,lane_local=False):
        """Reserve bounded held journal storage in the same evidence namespace.

        Charge every possible event before dispatch; this is a serialized
        byte allowance, not a measured filesystem allocation ceiling.
        The journal cannot grant native authority.
        """
        from .lf1_r4_candidate import WP2OperationJournal,WP5_SHARD
        from .lf1_p0 import digest
        need(not self.failed,'WP5 evidence sink failed; no retry')
        try:
            need(type(reset_only) is bool and type(index) is int and
                 0<=index<(48 if reset_only else UNROLL) and digest(plan_sha256) and
                 type(lanes) is int and 1<=lanes<=WP5_SHARD,
                 'WP5 evidence journal scope')
            pre_phase='reset_pre' if reset_only else 'physical_pre'
            need(('%s_%02d.leaf'%(pre_phase,index)) in self.receipts,
                 'WP5 journal requires persisted physical input')
            need(type(c2_held) is bool and (not c2_held or (not reset_only and self.compact and
                 (not self.external or self.c2_segmented))), 'WP5 C2 held journal evidence scope')
            need(type(scan_held) is bool and (not scan_held or (c2_held and
                 self.external==self.c2_segmented)),'WP5 scan held evidence scope')
            if self.external and self.c2_segmented:
                from .lf1_r4_candidate import wp5_c2_physical_live,WP5_C2_SCAN_PHYSICAL_SCOPE,WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE
                live=wp5_c2_physical_live(out=self.out,plan_sha256=plan_sha256)
                need(scan_held==(live['claim']['plan']['schema'] in
                     (WP5_C2_SCAN_PHYSICAL_SCOPE,WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE) and not reset_only),
                     'WP5 scan journal live scope')
            need(type(lane_local) is bool and (not lane_local or c2_held),
                 'WP5 lane-local evidence journal scope')
            if self.external:
                admitted=bool(self.c2_segmented and not reset_only and
                    live['claim']['plan']['schema'] in (WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE) and
                    live['claim']['plan'].get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1')
                need(lane_local==admitted,'WP5 external lane-local plan binding')
            horizon=0 if reset_only else 10
            allowance=2*(((7 if lane_local else 6)*horizon+1) if c2_held else (2*horizon+1))*4096
            if scan_held:allowance+=2*(horizon+1)*4096
            if self.external:
                wp5_evidence_parent(attempt_bytes=self.attempt-self.used,reserve_bytes=self.reserve)
            v=os.statvfs(self.out)
            need(self.used+allowance<=self.attempt and v.f_bavail*v.f_frsize>=allowance+self.reserve,
                 'WP5 journal payload cap/reserve')
            if self.c2_segmented and c2_held:
                # Charge the full uncompressed STOP envelope before any BEGIN.
                # This is one in-flight control, not a reservation for 32 controls.
                need(self.c2_reserved is None,'WP5 C2 outstanding reservation')
                self._c2_check_reserve(extra=allowance)
                budget=self.c2_budget
                need(budget is not None and budget['pending'] is None and
                     budget['charged']+40*lanes<=budget['limit'],
                     'WP5 C2 correction resource reservation STOP')
                # Reserve the full control correction count; only a durable
                # packet and journal can release unused quota. A failed write
                # retains the charge and poisons this one-use sink.
                budget['charged']+=40*lanes
                budget['pending']=(str(self.out),plan_sha256,index,lanes)
                self.c2_reserved=index
            path=self.out/('%s_%02d.operations'%('reset' if reset_only else 'control',index))
            journal=WP2OperationJournal(_exclusive_directory(path),plan_sha256,index,horizon=horizon,
                full_control=not reset_only,wp5_lanes=lanes,wp5_reset=reset_only,compact=self.compact,
                c2_held=c2_held,scan_held=scan_held,lane_local=lane_local)
            self.used+=allowance
            return journal
        except BaseException:
            self.failed=True
            raise

    def __call__(self,phase,tick,value):
        need(not self.failed,'WP5 evidence sink failed; no retry')
        try:
            initial=phase in ('initial_reset_pre','initial_reset_post','initial_restore_post')
            if phase=='initial_restore_post' and self.external:
                from .lf1_r4_candidate import wp5_live_worker,WP5_CONTINUATION_SCOPE
                ctx=wp5_live_worker(capture=self,plan_sha256=wp5_live_worker()[4]['plan_sha256'])
                need(ctx[4]['scope']==WP5_CONTINUATION_SCOPE,
                     'WP5 restored carry live sink scope')
            reset=phase in ('reset_key','reset_pre','reset_packet','reset_post','reset_delivery')
            need(type(tick) is int and ((initial and tick==-1) or (reset and 0<=tick<48) or
                 (phase in ('pre','physical_pre','physical_packet','physical_post','terminal',
                            'fresh_reset_pre','fresh_reset_post','post','transition') and 0<=tick<UNROLL)),
                 'WP5 held evidence event')
            name='%s_%02d.leaf'%(phase,tick)
            need(name not in self.receipts,'WP5 duplicate evidence event')
            need(self.c2_reserved is None or (phase=='physical_packet' and tick==self.c2_reserved),
                 'WP5 C2 reserved packet order')
            from .lf1_r4_solver_exit_witness import _wp5_live
            ledger=_wp5_live.get()
            need(ledger is None or ledger.get('writing') is None,'WP5 durable write still pending')
            if phase=='physical_packet' and 'c2_attempts' in value:
                # The accepted prefix is the immutable same-step anchor.
                # Incomplete STOP groups stay dense: no invented anchor.
                from .lf1_r4_solver_exit_witness import wp5_c2_accepted_observation
                groups=[]
                for j,g in enumerate(value['c2_attempts']):
                    attempts=g['attempts']
                    life=value.get('lane_local')
                    same_width=(life is None or self.np.array_equal(
                        life['step_active'][j],life['step_integrated'][j]))
                    if not same_width:
                        need(all('wire' not in a['observation'] for a in attempts),
                             'WP5 C2 ragged step requires dense rejected observations')
                    if j<len(value['prefix']) and same_width:
                        anchor=wp5_c2_accepted_observation(value['prefix'][j])
                        attempts=tuple(dict(a,observation=wp5_c2_compact_observation(self.np,a['observation'],anchor))
                            if int(a['source'])==0 and 'wire' not in a['observation'] else a for a in attempts)
                    groups.append(dict(g,attempts=attempts))
                value=dict(value,c2_attempts=tuple(groups))
                if self.c2_segmented:
                    self._persist_c2_segments(name,tick,value)
                    if self.c2_reserved is not None:
                        self._c2_settle(tick,value)
                    self.c2_reserved=None
                    return
            need(self.c2_reserved is None,'WP5 C2 reserved packet missing groups')
            raw=pack(self.jax,self.np,value,self.cap)
            if phase=='physical_packet' and ledger is not None and 'writer' in ledger:
                need(ledger['pending'] is None,'WP5 prior edge not finalized')
                future=ledger['writer'].submit(self._persist,name,raw)
                ledger['writing']=((self.out.resolve(),tick),self,raw,future)
            else:self._persist(name,raw)
        except BaseException:
            self.failed=True
            raise

    def _c2_check_reserve(self,*,extra=0):
        """Held pre-dispatch storage charge; no compression ratio assumption."""
        from .lf1_r4_candidate import wp5_contract
        c=wp5_contract(c2_held=True)
        v=os.statvfs(self.out)
        files=2*(c['segment_max_groups']+1)
        # Include one sidecar per segment/root, file allocation rounding and
        # the journal namespace allowance. The actual FS reserve is rechecked.
        charge=c['segmented_control_cap']+(files//2)*c['segment_sidecar_cap']+(files+2)*v.f_frsize+extra
        _,_,allocated,serialized=self.allocation(self.out)
        need(max(self.used,allocated,serialized)+charge<=self.attempt and
             v.f_bavail*v.f_frsize>=charge+self.reserve,'WP5 C2 full-control STOP reservation')
        return charge

    def _c2_settle(self,tick,value):
        """Release only unused quota, after root and journal are durable."""
        from .lf1_r4_solver_exit_witness import read_wp2_operations
        budget=self.c2_budget
        owner,plan,index,width=budget['pending']
        need(owner==str(self.out) and index==tick==self.c2_reserved,
             'WP5 C2 correction reservation identity')
        scan=False
        if self.external:
            from .lf1_r4_candidate import wp5_c2_physical_live,WP5_C2_SCAN_PHYSICAL_SCOPE,WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE
            context=wp5_c2_physical_live(out=self.out,plan_sha256=plan)
            scan=context['claim']['plan']['schema'] in (WP5_C2_SCAN_PHYSICAL_SCOPE,WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE)
        lane_local='lane_local' in value
        ops=read_wp2_operations(self.out/('control_%02d.operations'%tick),plan,tick,
                                full_control=True,wp5_lanes=width,c2_held=True,scan_held=scan,lane_local=lane_local)
        if lane_local:extra=ops['correction_lane_forwards']
        else:
            first=len(ops['forwards_per_step'])+int(ops['open_step_forwards']>0)
            extra=ops['lane_forwards']-width*first
        need(ops['pending'] is None and ops['host_forwards']==int(value['forwards']) and
             ops['host_integrations']==int(value['integrations']) and 0<=extra<=40*width,
             'WP5 C2 correction settlement identity')
        # STOP cannot release budget or permit another control.
        if int(value['stage'])==0:
            need(ops['operation_sequence_complete'] is True,'WP5 C2 correction settlement complete')
            budget['charged']-=40*width-extra
            budget['pending']=None
        else:self.failed=True

    def _persist_c2_segments(self,name,tick,value):
        """One root plus bounded ordered group packets; root is the commit point.

        Failure before the root leaves exclusive segment receipts for cold STOP.
        No successor is implied by this transport. The held provider must still
        replay every solve and authorize each physical edge independently.
        """
        from .lf1_r4_candidate import wp5_contract
        c=wp5_contract(c2_held=True);np=self.np
        groups=value['c2_attempts']
        need(1<=len(groups)<=c['segment_max_groups'],'WP5 C2 segment group inventory')
        if self.c2_reserved is None:
            # Retained/fixture transport has no dispatch; nevertheless require
            # the same reservation before the first exclusive write.
            self._c2_check_reserve()
        base={k:v for k,v in value.items() if k!='c2_attempts'}
        count=len(groups)
        index=dict(stored_bytes=np.zeros(count,np.int64),logical_bytes=np.zeros(count,np.int64),
                   stored_sha256=np.zeros((count,32),np.uint8),logical_sha256=np.zeros((count,32),np.uint8))
        root_size=len(pack(self.jax,np,dict(base,c2_segment_index=index),self.cap))
        total=root_size
        # Serialize one group at a time. Charge the uncompressed aggregate
        # before each durable write, even if all of the data compresses well.
        for i,g in enumerate(groups):
            raw=pack(self.jax,np,dict(c2_attempts={i:g}),c['segment_group_cap'])
            total+=len(raw)
            need(total<=c['segmented_control_cap'],'WP5 C2 segmented logical cap')
            segment='c2_group_%02d_%02d.leaf'%(tick,i)
            need(segment not in self.receipts,'WP5 C2 duplicate segment')
            receipt=self._persist(segment,raw)
            index['stored_bytes'][i]=receipt['bytes'];index['logical_bytes'][i]=len(raw)
            index['stored_sha256'][i]=np.frombuffer(bytes.fromhex(receipt['sha256']),np.uint8)
            index['logical_sha256'][i]=np.frombuffer(hashlib.sha256(raw).digest(),np.uint8)
        root=pack(self.jax,np,dict(base,c2_segment_index=index),self.cap)
        need(len(root)==root_size,'WP5 C2 segment index size identity')
        self._persist(name,root)

    def _persist(self,name,raw):
        """One immutable input, exclusive write, checked readback and durable sidecar."""
        from .lf1_p1_chain import (encode_wp5_packet,read_wp5_packet,
                                    wp5_predecessor,encode_wp5_pre_alias)
        try:
            stored=None
            carry=getattr(self,'_carry_identity',None)
            restored=bool(carry is not None and carry[0]=='initial_restore_post_-1.leaf')
            predecessor=wp5_predecessor(name,restored=restored)
            if self.compact and predecessor is not None and carry is not None and carry[0]==predecessor:
                stored=encode_wp5_pre_alias(name,raw,self.receipts[predecessor],carry[1],self.cap,restored=restored)
            if stored is None:
                stored=encode_wp5_packet(raw,self.cap) if self.compact else raw
            receipt=dict(bytes=len(stored),sha256=sha(stored))
            meta=canonical(receipt)
            total=len(stored)+len(meta)
            if self.external:
                wp5_evidence_parent(attempt_bytes=self.attempt-self.used,reserve_bytes=self.reserve)
            v=os.statvfs(self.out)
            need(self.used+total<=self.attempt and v.f_bavail*v.f_frsize>=total+self.reserve,
                 'WP5 evidence payload cap/reserve')
            actual=write_packet(self.out/name,stored,self.cap)
            need(actual==receipt,'WP5 evidence write identity')
            need(read_wp5_packet(self.out/name,receipt,self.cap,expected=raw) is raw,'WP5 evidence durable readback')
            write_packet(self.out/(name+'.receipt'),meta,4096)
            # Check the real filesystem reserve after the durable write;
            # serialized accounting is not a bound on block allocation.
            v=os.statvfs(self.out)
            need(v.f_bavail*v.f_frsize>=self.reserve,'WP5 filesystem reserve after write')
            self.used+=total;self.receipts[name]=receipt
            self.logical_bytes+=len(raw);self.stored_bytes+=len(stored)
            if self.compact and (name in ('initial_reset_post_-1.leaf','initial_restore_post_-1.leaf') or name.startswith('post_')):
                # Keep only the last independently read-back carry identity.
                # The actual alias readback above also authenticates its target.
                self._carry_identity=(name,dict(bytes=len(raw),sha256=sha(raw)))
            return receipt
        except BaseException:
            self.failed=True
            raise


class WP5Rollout:
    """Single-use, lockstep host coordinator. No dispatch authority.

    One actor call per tick over all lanes. Bound individual M1 packets and
    keep the wide carry on host between dispatches. No shard draws a policy.
    Durable operation counts come from each physical journal, including STOP.
    """
    def __init__(self,api,bound,projected,prepared,limits,inputs,metadata,plan_sha256,captures,*,c2_held=False,pilot_held=False,continuation_held=False):
        from .lf1_r4_candidate import WP5_SHARD,WP5_PILOT_SCOPE,WP5_CONTINUATION_SCOPE,wp5_contract,wp5_live_worker
        from .lf1_p0 import digest
        self.continuation_native=bool(continuation_held and captures and captures[0].external)
        need(type(continuation_held) is bool and (not continuation_held or
             (not pilot_held and c2_held and captures and
              ((not self.continuation_native and all(not x.external for x in captures) and
                api['jax'].default_backend()=='cpu') or
               (self.continuation_native and all(x.external for x in captures) and
                api['jax'].default_backend()=='gpu')))),
             'WP5 continuation rollout scope')
        self.continuation_held=continuation_held
        self._allocation_cache=bound.setdefault('_continuation_allocation_cache',{}) if self.continuation_native else {}
        self.restored_hashes=()
        self.pilot_native=bool(pilot_held and captures and captures[0].external)
        self.budget=wp5_contract(pilot_native=self.pilot_native,continuation=self.continuation_native)
        self._profile_contract=None
        if self.continuation_native:
            context=wp5_live_worker(capture=captures[0],plan_sha256=plan_sha256)
            need(context[4]['scope']==WP5_CONTINUATION_SCOPE and context[3]['contract']==self.budget,
                 'WP5 continuation exact live budget')
            self._profile_contract=context[3].get('hardware_profile')
        self.geometry_reference=bound.get('c2_geometry_reference')
        self.seed=None
        if self.pilot_native:
            context=wp5_live_worker(capture=captures[0],plan_sha256=plan_sha256)
            need(context[4]['scope']==WP5_PILOT_SCOPE and context[3]['contract']==self.budget
                 and callable(self.geometry_reference) and api['jax'].default_backend()=='gpu',
                 'WP5 pilot rollout live contract')
            self.seed=context[3]['seed']
        need(type(pilot_held) is bool and (not pilot_held or (c2_held and
             (self.pilot_native or (api['jax'].default_backend()=='cpu' and all(not x.external for x in captures))))),
             'WP5 pilot rollout scope')
        self.pilot_held=pilot_held
        self.lanes=wp5_contract(pilot_held=True)['lanes'] if pilot_held else LANES
        need(digest(plan_sha256) and len(captures)*WP5_SHARD==self.lanes and
             all(type(x) is WP5EvidenceCapture and x.compact and not x.failed and not x.receipts
                 for x in captures) and len({x.out for x in captures})==len(captures),'WP5 fresh shard inventory')
        self.jax,self.jp,self.np=api['jax'],api['jp'],api['np']
        self.plan=plan_sha256
        need(type(c2_held) is bool and
             (not c2_held or self.pilot_native or self.continuation_native or all(not x.external for x in captures)),
             'WP5 C2 held rollout scope')
        self.c2_held=c2_held
        # The private projection declares the ABI; never infer it from a
        # particular tick's count (full-duration ticks use the same schema).
        self.lane_local='lf1_elapsed_terminal_rule="ACCEPTED_PREFIX_EVENT_V1"' in projected['binding']
        need(not self.lane_local or ((pilot_held or continuation_held) and c2_held),
             'WP5 lane-local rollout scope')
        need(not continuation_held or self.lane_local,'WP5 continuation lane-local projection required')
        if self.pilot_native:
            need(self.lane_local==(context[3].get('lane_local_rule')=='ACCEPTED_PREFIX_EVENT_V1'),
                 'WP5 native rollout lane-local projection binding')
        if any(x.c2_segmented for x in captures):
            need(c2_held and all(x.c2_segmented and x.c2_budget is captures[0].c2_budget
                                 and x.c2_budget is not None for x in captures),
                 'WP5 C2 shared rollout resource ledger')
        self.search_rule=bound.get('search_rule')
        if c2_held:
            from .lf1_r4_candidate import WP5_R5_SEARCH_RULE
            need(self.search_rule==WP5_R5_SEARCH_RULE,'WP5 C2 held rollout rule')
        if self.search_rule is not None and not c2_held:
            from .lf1_r4_candidate import WP5_R5_SEARCH_RULE,wp5_live_worker
            need(self.search_rule==WP5_R5_SEARCH_RULE and all(x.external for x in captures),'WP5 R5 rollout authority HELD')
            context=wp5_live_worker(capture=captures[0],plan_sha256=plan_sha256)
            need(context[4].get('search_rule')==self.search_rule,'WP5 R5 rollout sealed rule')
        self.inputs,self.metadata,self.limits=inputs,metadata,limits
        self.size=WP5_SHARD
        self.parts=[]
        self.initial_acceptors=[]
        self.current=None
        self.phase='fresh'
        need(len({x.out.parent for x in captures})==len({x.reserve for x in captures})==
             len({x.external for x in captures})==1,'WP5 common shard storage')
        if captures[0].external:
            budget=self.budget
            need((self.continuation_native or captures[0].out.parent.name=='lf1_wp5_once_'+plan_sha256) and
                 all(x.out.name=='shard_%03d'%i and x.attempt==budget['shard_bytes'] and
                     x.reserve==budget['reserve_bytes'] and x.cap==budget['packet_cap']
                     for i,x in enumerate(captures)),'WP5 ordered external reservations')
            # Full block capacity is reserved once by the supervisor. Each
            # active shard checks actual reserve and its own payload cap.
            if not self.continuation_native:
                wp5_evidence_parent(attempt_bytes=budget['attempt_bytes'],reserve_bytes=budget['reserve_bytes'])
        def held(*args):raise ValueError('WP5 scalar reset prohibited')
        if self.continuation_native and '_continuation_environment' in bound:
            env,factory=bound['_continuation_environment']
        else:
            env,factory=bound['bind_dynamic_environment'](projected,prepared,limits,canonical_reset=held)
            if self.continuation_native:bound['_continuation_environment']=(env,factory)
        self._bound_environment=env
        scope=dict(c2_held=True) if c2_held else {}
        if pilot_held:scope['pilot_held']=True
        if continuation_held:scope['continuation_held']=True
        for i,sink in enumerate(captures):
            provider=bound['dynamic_provider'](sink.out,plan_sha256,limits,wp5_capture=sink,
                **dict(scope,**({'lane_local':True} if self.lane_local else {})))
            init,step=factory(self.jax,self.jp,api['types'],env,lanes=self.size,unroll=UNROLL,
                offset=i*self.size,qualification_only=True,limits=limits,operation=sink.lifecycle,batch_reset=provider['reset'],
                canonical_control=provider['control'],physical_accept=provider['physical_accept'],
                physical_finalize=provider['physical_finalize'],**scope)
            self.parts.append((sink,init,step))
            if self.search_rule is not None:self.initial_acceptors.append(provider['initial_accept'])

    def _join(self,rows,axis):
        return self.jax.tree_util.tree_map(lambda *xs:self.np.concatenate(xs,axis=axis),*rows)

    def initialize(self,key,*,restored=(),restored_hashes=()):
        need(self.phase=='fresh','WP5 initial phase')
        continuation=getattr(self,'continuation_held',False)
        need(type(restored) is tuple and type(restored_hashes) is tuple and
             len(restored)==len(restored_hashes) and
             (len(restored) in (4,self.lanes//self.size) if continuation else not restored),
             'WP5 continuation restored shard inventory')
        if continuation:
            from .lf1_p0 import digest
            need(all(digest(x) for x in restored_hashes),'WP5 restored shard parent pins')
        self.restored_hashes=restored_hashes
        self.phase='initializing'
        import time
        from .lf1_r4_candidate import wp5_contract
        local_deadline=time.monotonic()+wp5_contract()['deadline_seconds']
        if self.pilot_held:key=self.jax.random.fold_in(key,0xC2000002)
        if self.parts[0][0].external:
            from .lf1_r4_candidate import wp5_live_worker
            wp5_live_worker(capture=self.parts[0][0],plan_sha256=self.plan)
            self.check_deadline()
            self.deadline=min(self.deadline,local_deadline)
        else:self.deadline=local_deadline
        initial=[]
        try:
            for i,(sink,init,_) in enumerate(self.parts):
                self.current=(i,-1)
                self.check_deadline()
                if i<len(restored):
                    value=restored[i];expected=restored_hashes[i]
                    need(sha(pack(self.jax,self.np,value,sink.cap))==expected,
                         'WP5 actual restored lane bytes')
                    sink('initial_restore_post',-1,value)
                    self.initial_acceptors[i](self.size,restored_sha256=expected)
                    initial.append(self.jax.device_get(value))
                else:
                    initial.append(self.jax.device_get(init(key,evidence=sink)))
                    if self.search_rule is not None:self.initial_acceptors[i](self.size)
            if continuation:
                from .lf1_p1_state import expand_continuation_carry,continuation_shard_keys
                if len(restored)==4:
                    expand_continuation_carry(self.jax,self.np,tuple(initial[:4]),tuple(initial[4:]))
                else:
                    keys=[x for part in initial for x in continuation_shard_keys(self.np,part)]
                    need(len(keys)==len(set(keys))==self.lanes,'WP5 restored full-width reset keys')
            carry=self._join(initial,0)
            self.check_resources()
            if continuation:
                print('WP5_CONTINUATION_INITIAL_GATE_PASS restored=%d fresh=%d'%
                      (len(restored)*self.size,self.lanes-len(restored)*self.size),flush=True)
            elif self.search_rule is not None and (not getattr(self,'c2_held',False) or self.pilot_native):
                print('WP5_R5_INITIAL_RESET_GATE_PASS lanes='+str(len(self.parts)*self.size),flush=True)
        except BaseException as exc:
            self.stop(exc)
            raise
        self.phase='ready'
        return carry

    def initialize_continuation_parent(self,api,model_data,reset_key):
        """Restore the exact trained pilot before allocating new lanes.

        The model_data argument is the original scalar MJX template from the
        verified bound model. No checkpoint-derived schema or scratch init.
        The current constructor still holds actual GPU continuation dispatch.
        """
        from .lf1_p1_learner import make_production_audit,training_fullstate_template
        from .lf1_p1_state import load_continuation_parent
        need(self.continuation_held and self.phase=='fresh' and not hasattr(self,'_learner')
             and reset_key.shape==(2,) and reset_key.dtype==self.jp.uint32,
             'WP5 trained parent initializer scope')
        jax,jp,np=self.jax,self.jp,self.np
        self._learner=make_production_audit(jax,jp,api['optax'],api['networks'],
            api['losses'],api['stats'],api['specs'],return_network=True,wp5=True,continuation=True)
        template=training_fullstate_template(jax,jp,api['optax'],self._learner[2],
            api['losses'],api['stats'],api['specs'],self._bound_environment,
            lanes=256,wp5_parent_data=model_data)
        learner,original=load_continuation_parent(jax,np,template,jax.devices()[0])
        pins=tuple(sha(pack(jax,np,part)) for part in original)
        carry=self.initialize(reset_key,restored=original,restored_hashes=pins)
        return dict(learner,environment=carry)

    def initialize_state(self,api,seed):
        """Reuse exactly one scratch network/audit instance for this rollout."""
        need(not self.pilot_held or self.pilot_native,'WP5 pilot learner initialization HOLD')
        from .lf1_p1_learner import make_production_audit
        from .lf1_r4_candidate import wp5_live_worker
        wp5_live_worker(capture=self.parts[0][0],plan_sha256=self.plan)
        need(self.phase=='fresh' and not hasattr(self,'_learner') and
             seed==(self.seed if self.pilot_native else FRESH_TRAIN_ROOT),
             'WP5 fresh learner scope')
        self._learner=make_production_audit(self.jax,self.jp,api['optax'],api['networks'],
            api['losses'],api['stats'],api['specs'],return_network=True,wp5=True,pilot_held=self.pilot_held)
        return self._learner[0](seed,self.initialize)

    def collect(self,carry,policy,key):
        need(self.phase=='ready','WP5 rollout phase')
        if self.pilot_held:key=self.jax.random.fold_in(key,0xC2000003)
        self.phase='collecting'
        try:
            return self._collect(carry,policy,key)
        except BaseException as exc:
            self.stop(exc)
            raise

    def _collect(self,carry,policy,key):
        import time
        from .lf1_p1 import META,RESET_FIELDS
        jax=self.jax
        ticks=[]
        # The existing native pilot has a persistent executable and fixed
        # shard width. Keep its actual carry resident between controls; the
        # legacy held path remains host-joined. A future wider native contract
        # must explicitly admit this same resident mode and measure VRAM.
        resident=bool(getattr(self,'pilot_native',False) or getattr(self,'continuation_native',False))
        profile=getattr(self,'_hardware_profile',None)
        window=profile['resident_shards'] if profile is not None else 0
        n_ticks=profile['controls'] if profile is not None else UNROLL
        need(profile is None or (resident and self.continuation_native and n_ticks==2 and window in (0,1,2,4,8)),
             'WP5 hardware profile collector scope')
        shard_carry=None
        learner_buffer=None;learner_structure=None;learner_leaves=None
        if resident:
            shard_carry=[jax.tree_util.tree_map(lambda x:x[i*self.size:(i+1)*self.size],carry)
                         for i in range(len(self.parts))]
            if not window:shard_carry=[jax.device_put(x) for x in shard_carry]
            else:shard_carry=list(jax.device_get(tuple(shard_carry)))
            del carry
        for tick in range(n_ticks):
            if profile is not None:
                jax.block_until_ready(tuple(shard_carry))
                started=time.monotonic()
            self.current=(None,tick)
            self.check_deadline()
            source=key
            key,draw=jax.random.split(key)
            if window:
                obs=jax.device_put(self._join([part['state'].obs for part in shard_carry],0))
            else:
                obs=(jax.tree_util.tree_map(lambda *xs:self.jp.concatenate(xs,axis=0),
                          *(part['state'].obs for part in shard_carry)) if resident else
                     jax.device_put(carry['state'].obs))
            action,extra=policy(obs,draw)
            need(action.shape==(self.lanes,29) and action.dtype==self.jp.float32,'WP5 full policy shape')
            rows=[]
            for i,(sink,_,step) in enumerate(self.parts):
                self.current=(i,tick)
                self.check_deadline()
                sl=slice(i*self.size,(i+1)*self.size)
                take=lambda tree:jax.tree_util.tree_map(lambda x:x[sl],tree)
                def sampled(obs,k):
                    need(bool(self.jp.array_equal(k,draw)),'WP5 shard policy key')
                    return take(action),take(extra)
                if window and i%window==0:
                    end=min(i+window,len(self.parts))
                    shard_carry[i:end]=[jax.device_put(x) for x in shard_carry[i:end]]
                incoming=shard_carry[i] if resident else jax.device_put(take(carry))
                successor,data,valid=step(incoming,sampled,source,
                    evidence=sink,stream_tick=tick)
                need(not sink.failed and sink.pending is None and bool(self.jp.all(valid)),
                     'WP5 unfinished physical shard')
                # Raw substeps, reset certificates and wide rewards remain in
                # the independently accepted transition on disk.
                ex=data.extras['state_extras']
                keep={k:ex[k] for k in set(META)|set(RESET_FIELDS.values())|
                      {'lf0_physical','lf0_slip_by_foot','lf0_wp5_target'}}
                keep['lf0_substeps']={k:v for k,v in ex['lf0_substeps'].items() if k!='trace'}
                data=data._replace(extras=dict(data.extras,state_extras=keep))
                if resident:
                    # Only learner samples move to host here. Preserve the
                    # exact accepted/reset successor and its RNG on device.
                    shard_carry[i]=jax.device_put(successor)
                    host=jax.device_get((data,valid))
                    leaves,structure=jax.tree_util.tree_flatten(host)
                    if learner_buffer is None:
                        need(all(x.ndim>=2 and x.shape[:2]==(self.size,1) for x in leaves),
                             'WP5 resident learner shard layout')
                        learner_structure=structure
                        learner_leaves=[self.np.empty((self.lanes,n_ticks)+x.shape[2:],dtype=x.dtype)
                                        for x in leaves]
                        learner_buffer=jax.tree_util.tree_unflatten(structure,learner_leaves)
                    need(structure==learner_structure and len(leaves)==len(learner_leaves),
                         'WP5 resident learner schema drift')
                    for dst,src in zip(learner_leaves,leaves):
                        need(src.dtype==dst.dtype and src.shape==(self.size,1)+dst.shape[2:],
                             'WP5 resident learner slice layout')
                        # One direct write to final lane-major/time-major
                        # buffer. No concatenate of shard rows and no second
                        # full-rollout copy from a list of tick buffers.
                        dst[sl,tick:tick+1]=src
                    if window and ((i+1)%window==0 or i+1==len(self.parts)):
                        start=i-i%window
                        shard_carry[start:i+1]=list(jax.device_get(tuple(shard_carry[start:i+1])))
                        del successor,incoming
                else:
                    rows.append(jax.device_get((successor,data,valid)))
            self.check_resources()
            if profile is not None:
                jax.block_until_ready(tuple(shard_carry))
                elapsed=time.monotonic()-started
                ms=jax.devices()[0].memory_stats() or {}
                self._hardware_ticks.append(dict(tick=tick,logical_steps=self.lanes,elapsed_seconds=elapsed,
                    allocator_bytes_in_use=ms.get('bytes_in_use'),
                    allocator_peak_bytes_in_use=ms.get('peak_bytes_in_use')))
            if not resident:
                carry,data,valid=self._join(rows,0)
                ticks.append((data,valid))
        if resident:
            carry=self._join(jax.device_get(tuple(shard_carry)),0)
            need(learner_buffer is not None,'WP5 resident empty rollout')
            data,valid=learner_buffer
        else:
            data,valid=self._join(ticks,1)
        self.phase='collected'
        return carry,data,valid

    def hardware_profile(self,api,state):
        """Exact parent, full logical policy, two physical controls, no SGD.

        Each separately claimed window starts from the same trained parent
        and reset root. The 64-lane C2 kernel and evidence format are unchanged.
        The second control is a screening measurement, not production SPS.
        """
        from .lf1_r4_candidate import wp5_live_worker
        from .lf1_p1_state import continuation_learner_identity
        from .lf1_p1_chain import read_wp5_packet
        from .lf1_r4_solver_exit_witness import _wp5_live
        ctx=wp5_live_worker(capture=self.parts[0][0],plan_sha256=self.plan)
        profile=ctx[3].get('hardware_profile')
        need(self.continuation_native and ctx[4].get('hardware_profile') is True
             and profile is not None and self.phase=='ready','WP5 hardware profile scope')
        jax,np=self.jax,self.np
        before={k:v for k,v in state.items() if k!='environment'}
        continuation_learner_identity(jax,np,before)
        identity=sha(pack(jax,np,before))
        initial_hashes=self.boundary_index(False,state['environment'])['shard_sha256']
        network=self._learner[2]
        policy=api['networks'].make_inference_fn(network)(
            (state['normalizer'],state['params'].policy,state['params'].value))
        _,draw=jax.random.split(state['collector_key'])
        self._hardware_profile=profile;self._hardware_ticks=[]
        try:
            carry,data,valid=self.collect(state['environment'],policy,draw)
            need(valid.shape==(self.lanes,profile['controls']) and np.all(valid),
                 'WP5 profile actual control inventory')
            need(sha(pack(jax,np,before))==identity,'WP5 profile learner mutated')
            ledger=_wp5_live.get()
            expected_edges={(sink.out.resolve(),tick) for sink,_,_ in self.parts
                            for tick in range(profile['controls'])}
            need(ledger is not None and ledger['pending'] is None and ledger['writing'] is None
                 and ledger['edges'].keys()==expected_edges,
                 'WP5 hardware profile finalized physical edges')
            end=[];transitions=[]
            for i,(sink,_,_) in enumerate(self.parts):
                sl=slice(i*self.size,(i+1)*self.size)
                end.append(sha(pack(jax,np,jax.tree_util.tree_map(lambda x:x[sl],carry))))
                # These stored transitions were checked during live edge acceptance.
                transitions.extend(sink.receipts['transition_%02d.leaf'%tick]['sha256']
                                   for tick in range(profile['controls']))
                raw=read_wp5_packet(sink.out/'post_01.leaf',sink.receipts['post_01.leaf'],sink.cap)
                need(sha(raw)==end[i],'WP5 profile successor carry hash')
            self.check_resources()
            # Production minibatch shape only: compile the identical backward
            # executable without invoking it or constructing synthetic rows.
            import time
            begin=time.monotonic()
            projected=data._replace(extras=dict(policy_extras=data.extras['policy_extras'],
                state_extras=dict(truncation=data.extras['state_extras']['truncation'])))
            mb=jax.tree_util.tree_map(lambda x:jax.ShapeDtypeStruct((BATCH,UNROLL)+x.shape[2:],x.dtype),projected)
            executable=compiled_gradient(jax,api['losses'],network).lower(
                state['params'],state['normalizer'],mb,jax.ShapeDtypeStruct((2,),self.jp.uint32)).compile()
            analysis=executable.memory_analysis()
            memory={k:int(getattr(analysis,k)) for k in ('argument_size_in_bytes','output_size_in_bytes',
                'temp_size_in_bytes','alias_size_in_bytes','generated_code_size_in_bytes')
                if analysis is not None and getattr(analysis,k,None) is not None}
            del executable
            self.check_resources()
            return dict(schema='LF1_HARDWARE_PROFILE_RESULT_1',profile=profile,
                backward_compile=dict(minibatch_rows=BATCH*UNROLL,compile_seconds=time.monotonic()-begin,
                    memory_analysis=memory,executed=False,adam_executed=False),
                initial_carry_sha256=[bytes(row).hex() for row in initial_hashes],
                successor_carry_sha256=end,transition_artifact_sha256=transitions,
                shared_learner_sha256=identity,ticks=self._hardware_ticks,
                optimizer_updates=0,backward_attempts=0,training_rows=0,
                actual_physical_controls=self.lanes*profile['controls'],
                production_sps_measured=False,training_authorized=False)
        finally:
            del self._hardware_profile

    def resource_report(self):
        if getattr(self,'recovery',None) is not None:
            files,dirs,allocated,serialized=WP5EvidenceCapture.allocation(self.recovery_slot)
            fs=os.statvfs(self.recovery_slot);free=fs.f_bavail*fs.f_frsize
            return dict(files=files,directories=dirs,allocated_bytes=allocated,serialized_bytes=serialized,
                free_bytes=free,reserve_bytes=self.budget['reserve_bytes'],
                within_budget=max(allocated,serialized)+self.budget['stop_bytes']<=self.budget['auxiliary_bytes'] and
                    free>=self.budget['reserve_bytes']+self.budget['stop_bytes'],
                recovered_training_rows=self.budget['controls'],new_physics_controls=0,resource_qualified=False)
        rows=[sink.resource_report() for sink,_,_ in self.parts]
        totals={k:sum(x[k] for x in rows) for k in ('logical_leaf_bytes','stored_leaf_bytes',
                'charged_serialized_bytes','serialized_bytes','allocated_bytes','files','directories')}
        return dict(totals,phase=self.phase,within_budget=all(x['within_budget'] for x in rows),free_bytes=min(x['free_bytes'] for x in rows),
                    reserve_bytes=rows[0]['reserve_bytes'],resource_qualified=False,runtime_authorized=False)

    def check_deadline(self):
        if self.parts[0][0].external or getattr(self,'recovery',None) is not None:
            import time,math
            deadline=getattr(self,'deadline',None)
            need(type(deadline) in (int,float) and math.isfinite(deadline) and
                 time.monotonic()<deadline,'WP5 rollout deadline STOP')

    def check_resources(self,*,auxiliary_only=False):
        """Keep room for STOP. Shards are immutable during optimizer work."""
        if getattr(self,'recovery',None) is not None:
            self.check_deadline()
            need(self.resource_report()['within_budget'],'WP5 recovery auxiliary allocation STOP')
            return
        if self.parts[0][0].external:
            budget=self.budget
            self.check_deadline()
            if not auxiliary_only:
                need(self.resource_report()['within_budget'],'WP5 physical shard allocation STOP')
            root=self.parts[0][0].out.parent
            if getattr(self,'continuation_native',False):
                # Charge the complete block namespace once per resource
                # barrier, including the current auxiliary transaction.
                _,_,allocated,serialized=WP5EvidenceCapture.continuation_allocation(root.parent,self._allocation_cache)
                profile=getattr(self,'_profile_contract',None)
                cap=profile['storage_cap'] if profile else budget['attempt_bytes']
            else:
                _,_,allocated,serialized=WP5EvidenceCapture.allocation(root,{s.out.name for s,_,_ in self.parts})
                cap=budget['auxiliary_bytes']
            fs=os.statvfs(root)
            need(max(allocated,serialized)+budget['stop_bytes']<=cap and
                 fs.f_bavail*fs.f_frsize>=budget['reserve_bytes']+budget['stop_bytes'],
                 'WP5 auxiliary/block allocation STOP')
            self.check_deadline()

    def stop(self,exc):
        """Best effort immediately on failure. A killed worker needs cold replay."""
        if self.phase=='stopped':return
        phase=self.phase
        self.phase='stopped'
        first=self.parts[0][0]
        if not first.external:return
        report=dict(schema='LF1_WP5_STOP_1',plan_sha256=self.plan,phase=phase,
                    current=self.current,error=type(exc).__name__,retry_allowed=False,
                    committed=False,runtime_authorized=False)
        try:
            write_packet(first.out.parent/'wp5_stop.json',canonical(report),4096)
        except (OSError,ValueError) as failure:
            if hasattr(exc,'add_note'):exc.add_note('WP5 STOP write failed '+str(failure)[:256])

    def boundary_index(self,end,carry=None):
        """Read every full shard. Keep ordered logical hashes and exact anchors.

        The index alone is never a recoverable fullstate or a parent checkpoint.
        """
        from .lf1_p1_chain import read_wp5_packet,anchor_from_state
        need(type(end) is bool and self.phase in (('collected',) if end else ('ready','collected'))
             and len(self.parts)*self.size==self.lanes,'WP5 boundary scope')
        np=self.np
        restored=getattr(self,'restored_hashes',())
        if carry is not None:
            need(all(x.shape[0]==self.lanes for x in self.jax.tree_util.tree_leaves(carry)),
                 'WP5 live carry width')
        anchors=[];hashes=[]
        for i,(sink,_,_) in enumerate(self.parts):
            self.check_deadline()
            need(not sink.failed and sink.pending is None,'WP5 boundary capture')
            if not end and i<len(restored):
                from .lf1_p1_chain import read_restored_carry
                raw=read_restored_carry(sink.out,sink.receipts,restored[i],cap=sink.cap)
            else:
                name='post_31.leaf' if end else 'initial_reset_post_-1.leaf'
                raw=read_wp5_packet(sink.out/name,sink.receipts[name],sink.cap)
            if carry is not None:
                sl=slice(i*self.size,(i+1)*self.size)
                live=self.jax.tree_util.tree_map(lambda x:x[sl],carry)
                leaves=flat(np,raw,jax=self.jax,expected=live,cap=sink.cap)
            else:leaves=flat(np,raw)
            need(all(x.ndim and len(x)==self.size for x in leaves.values()),'WP5 persisted carry width')
            anchors.append(anchor_from_state(dict(environment=leaves)))
            hashes.append(np.frombuffer(hashlib.sha256(raw).digest(),dtype=np.uint8))
        self.check_deadline()
        a={k[2:-2]:v for k,v in self._join(anchors,0).items()}
        return dict(lf0_assignment={k:a[k] for k in ('kind','slot','tick')},
                    episodes=a['episode'],command=a['command'],shard_sha256=np.stack(hashes),
                    plan_sha256=np.frombuffer(bytes.fromhex(self.plan),dtype=np.uint8))

    def boundary(self,state,end):
        """Use for initial write_state before collection and for both later edges."""
        return dict(state,environment=self.boundary_index(end,state['environment']))

    def audit(self,api,state,path,*,journal=None,local_rollout=0):
        """Connect the same candidate policy, actual capture and transaction inputs."""
        need(not self.pilot_held or (self.pilot_native and journal is not None),'WP5 pilot learning audit HOLD')
        from .lf1_p1 import PreSGDCapture
        from .lf1_p1_learner import make_production_audit
        if journal is not None:
            from .lf1_r4_candidate import wp5_live_worker
            wp5_live_worker(capture=self.parts[0][0],plan_sha256=self.plan)
            need(hasattr(self,'_learner'),'WP5 scratch learner initialization required')
        continuation=getattr(self,'continuation_held',False)
        need(type(local_rollout) is int and 0<=local_rollout<ROLLOUTS and
             (continuation or local_rollout==0),'WP5 audit local rollout')
        if continuation:
            from .lf1_p1_state import continuation_learner_identity
            continuation_learner_identity(self.jax,self.np,{k:v for k,v in state.items() if k!='environment'})
            need(journal is not None and hasattr(self,'_learner'),
                 'WP5 continuation requires bound persistent learner and journal')
            h=journal.expected_header
            need(state['rollouts']==1+(h['block']-1)*ROLLOUTS+local_rollout,
                 'WP5 continuation audit counters')
        else:need(state['rollouts']==0,'WP5 fresh audit only')
        need(self.phase=='ready','WP5 audit phase')
        from .lf1_r4_solver_exit_witness import wp5_reader_group
        try:
            with wp5_reader_group(live=True):
                learner=getattr(self,'_learner',None)
                if learner is None:
                    learner=make_production_audit(self.jax,self.jp,api['optax'],api['networks'],
                        api['losses'],api['stats'],api['specs'],return_network=True,wp5=True)
                _,audit,network=learner
                capture=PreSGDCapture(path,self.jax,self.np,self.inputs['model'],self.limits,
                                      lanes=self.lanes,research_projection=True,wp5=self)
                if self.parts[0][0].external:
                    expected=(self.parts[0][0].out.parent.parent/('rollout_%02d'%local_rollout)
                              if continuation else self.parts[0][0].out.parent/'rollout_00')
                    need(Path(path).resolve()==expected,'WP5 reserved pre-SGD output')
                result=audit(state,self.collect,capture=capture)
                self.check_resources()
                path=Path(path)
                raw=(path/'manifest.json').read_bytes()
                receipt=dict(bytes=len(raw),sha256=sha(raw))
                if journal is None:
                    # Audit-only callers have no downstream candidate binding.
                    files=manifest(path/'manifest.json',receipt,PACKET_CAP)['artifacts']
                    def get(name):return read_packet(path/name,files[name],PACKET_CAP)
                    collected=dict(state,environment=result['environment'],collector_key=result['collector_key'])
                    before=pack(self.jax,self.np,self.boundary(state,False),CAP)
                    after=pack(self.jax,self.np,self.boundary(collected,True),CAP)
                    bind_pre_sgd_fullstate(self.np,before,after,get('weights.leaf'),get('start.leaf'),
                                           get('end.leaf'),rollout=0,pilot_held=self.pilot_held)
                    return result,network,receipt
                # _candidate_rollout binds the very same fullstate/weight/anchor
                # receipts before any SGD BEGIN; do not serialize them twice.
                return _candidate_rollout(self.jax,self.jp,self.np,api['optax'],api['stats'],
                    api['losses'],network,state,result,root=path.parent,rollout_path=path,
                    manifest_receipt=receipt,model=self.inputs['model'],limits=self.limits,
                    journal=journal,local_rollout=local_rollout,wp5=self)
        except BaseException as exc:
            self.stop(exc)
            raise

    def transaction(self,api,state,header,*,journal=None,local_rollout=0,previous=None):
        """Reopen the journal and independently replay the candidate.

        Legacy single-rollout and distinct continuation scopes remain
        separate. Neither this method nor its candidate grants authority.
        """
        if getattr(self,'continuation_held',False):
            return self._continuation_transaction(api,state,header,journal,local_rollout,previous)
        need(journal is None and local_rollout==0 and previous is None,
             'WP5 legacy transaction arguments')
        need(not getattr(self,'pilot_held',False) or self.pilot_native,'WP5 pilot transaction HOLD')
        from .lf1_r4_candidate import wp5_live_worker
        wp5_live_worker()
        from .lf1_p0 import JournalWriter,read_journal
        sink=self.parts[0][0]
        wp5_live_worker(capture=sink,plan_sha256=self.plan)
        need(self.phase=='ready' and sink.external and header['block']==1 and
             header['contract']==self.plan,'WP5 fresh transaction scope')
        root=directory(sink.out.parent)
        try:
            self.check_resources()
            states=_exclusive_directory(root/'states')
            initial=write_state(states/'boundary_00.leaf',self.jax,self.np,self.boundary(state,False),0,
                                pilot_held=self.pilot_held)
            need(header['initial']==initial['sha256'],'WP5 initial snapshot identity')
            journal=JournalWriter(root/'journal.jsonl',header)
            try:
                journal.append(dict(kind='collect_begin',rollout=0,before=header['initial']))
                candidate,result=self.audit(api,state,root/'rollout_00',journal=journal)
            finally:journal.close()
            self.check_resources()
            records=read_journal(journal.path)
            need(records==journal.records,'WP5 persisted journal drift')
            chain={'boundary_00.leaf':initial,'collected_00.leaf':result['collected'],
                   'boundary_01.leaf':result['candidate']}
            review=read_transaction(self.jax,self.np,root,0,header,records,result['transaction'],
                                    chain,self.inputs['model'],self.limits,wp5=self)
            self.check_resources()
            self.phase='reviewed'
            return candidate,dict(result,independent_review=review,committed=False)
        except BaseException as exc:
            self.stop(exc)
            raise

    def _continuation_transaction(self,api,state,header,journal,local_rollout,previous):
        """One persistent-worker edge, using the existing audit and PPO body.

        Still held until the distinct native continuation context is implemented.
        A checkpoint sealed here is a reviewed worker boundary, not final
        monitored supervisor acceptance or a grant for another invocation.
        """
        import time
        from .lf1_p0 import (CONTINUATION_JOURNAL,JournalWriter,read_journal,replay,
                            continuation_retention_schedule)
        from .lf1_p1_state import continuation_counters,PILOT_PARENT_FULLSTATE
        from .lf1_p1_chain import write_continuation_state,restore_continuation_state
        from .lf1_r4_candidate import wp5_live_worker,WP5_CONTINUATION_SCOPE
        ctx=wp5_live_worker()
        need('hardware_profile' not in ctx[3],'WP5 hardware profile prohibits training transaction')
        root=directory(ctx[2]);contract=ctx[3]['contract']
        need(ctx[4]['scope']==WP5_CONTINUATION_SCOPE and
             self.continuation_held and self.phase=='ready' and
             self.plan==ctx[4]['plan_sha256']==header['contract'] and
             header['schema']==CONTINUATION_JOURNAL and
             type(journal) is JournalWriter and journal.expected_header==header and
             journal.path==root/'journal.jsonl' and not journal.out.closed and
             type(local_rollout) is int and 0<=local_rollout<ROLLOUTS and
             self.parts[0][0].out.parent==root/('physical_%02d'%local_rollout)
             and hasattr(self,'_learner'),'WP5 continuation live transaction')
        started=time.monotonic()
        try:
            jax,np=self.jax,self.np
            r=1+(header['block']-1)*ROLLOUTS+local_rollout
            need(state['rollouts']==r,'WP5 continuation parent count')
            before=pack(jax,np,self.boundary(state,False),CAP)
            status=replay(header,journal.records)
            need(status['completed_rollouts']==local_rollout and status['pending']=='collect'
                 and read_journal(journal.path)==journal.records,'WP5 continuation journal prefix')
            if local_rollout==0:
                need(previous is None and header['block']==1 and header['lineage']==PILOT_PARENT_FULLSTATE['sha256']
                     and header['initial']==sha(before),'WP5 exact initial continuation lineage')
                parent=header['lineage'];previous_seconds=0.;previous_storage=None
                states=_exclusive_directory(root/'states')
                checkpoints=_exclusive_directory(root/'checkpoints')
                first=write_state(states/'boundary_00.leaf',jax,np,self.boundary(state,False),r,continuation=True)
            else:
                states=directory(root/'states');checkpoints=directory(root/'checkpoints')
                prev=manifest(checkpoints/('reviewed_%02d.json'%local_rollout),previous,MANIFEST_CAP)
                need(prev['schema']=='LF1_CONTINUATION_REVIEWED_BOUNDARY_1' and prev['plan']==self.plan
                     and prev['local_rollout']==local_rollout and prev['counters']==continuation_counters(r)
                     and prev['journal_sha256']==status['journal_sha256'] and
                     prev['boundary']['sha256']==sha(before),
                     'WP5 preceding reviewed checkpoint continuity')
                first=prev['boundary'];parent=prev['checkpoint']['sha256']
                previous_storage=prev['storage']
                previous_seconds=prev['reviewed_transaction_seconds']
                need(type(previous_seconds) in (int,float) and np.isfinite(previous_seconds)
                     and previous_seconds>0,'WP5 previous transaction clock')
                need(read_packet(states/('boundary_%02d.leaf'%local_rollout),first,CAP)==before,
                     'WP5 previous accepted boundary bytes')
                manifest(checkpoints/('rollout_%02d'%local_rollout)/'manifest.json',prev['checkpoint'],MANIFEST_CAP)
            def space():
                _,_,allocated,serialized=WP5EvidenceCapture.allocation(root)
                fs=os.statvfs(root);free=fs.f_bavail*fs.f_frsize
                need(max(allocated,serialized)+contract['stop_bytes']<=contract['attempt_bytes'] and
                     free>=contract['reserve_bytes']+contract['stop_bytes'],
                     'WP5 continuation block allocation STOP')
                return dict(allocated_bytes=allocated,serialized_bytes=serialized,free_bytes=free)
            space();self.check_resources()
            journal.append(dict(kind='collect_begin',rollout=local_rollout,before=first['sha256']))
            candidate,result=self.audit(api,state,root/('rollout_%02d'%local_rollout),
                                        journal=journal,local_rollout=local_rollout)
            records=read_journal(journal.path)
            need(records==journal.records,'WP5 continuation durable journal drift')
            chain={'boundary_%02d.leaf'%local_rollout:first,
                   'collected_%02d.leaf'%local_rollout:result['collected'],
                   'boundary_%02d.leaf'%(local_rollout+1):result['candidate']}
            review=read_transaction(jax,np,root,local_rollout,header,records,result['transaction'],
                                    chain,self.inputs['model'],self.limits,wp5=self)
            counters=continuation_counters(r+1)
            need(all(candidate[k]==v for k,v in counters.items()),'WP5 continuation candidate counters')
            boundary=read_packet(states/('boundary_%02d.leaf'%(local_rollout+1)),result['candidate'],CAP)
            learner={k:v for k,v in candidate.items() if k!='environment'}
            shards=tuple(jax.tree_util.tree_map(lambda x:x[i:i+self.size],candidate['environment'])
                         for i in range(0,self.lanes,self.size))
            checkpoint_path=checkpoints/('rollout_%02d'%(local_rollout+1))
            checkpoint=write_continuation_state(checkpoint_path,jax,np,learner,shards,
                lanes=self.lanes,plan=self.plan,parent=parent,
                storage_cap=contract['checkpoint_bytes'],reserve_bytes=contract['reserve_bytes'])
            proof=restore_continuation_state(checkpoint_path,jax,np,checkpoint,None,None,None,
                lanes=self.lanes,rollout=r+1,plan=self.plan,parent=parent,
                boundary_raw=boundary,boundary_sha256=result['candidate']['sha256'],verify_only=True)
            storage=space();self.check_resources()
            prior_alloc=0 if previous_storage is None else previous_storage['allocated_bytes']
            incremental=storage['allocated_bytes']-prior_alloc
            need(incremental>=0,'WP5 continuation unexpected storage shrink')
            storage.update(incremental_allocated_bytes=incremental,
                projected_final_allocated_bytes=storage['allocated_bytes']+
                    (ROLLOUTS-local_rollout-1)*incremental,
                projection_is_estimate=True,raw_retention_enabled=True,
                raw_pruning_authorized=False)
            if local_rollout+1==ROLLOUTS:
                journal.append(dict(kind='snapshot',sha256=result['candidate']['sha256'],
                    env_steps=counters['env_steps'],optimizer_updates=counters['optimizer_updates']))
            status=replay(header,journal.records)
            elapsed=time.monotonic()-started
            need(elapsed>0,'WP5 continuation measured clock')
            completed=local_rollout+1
            total_seconds=previous_seconds+elapsed
            # Transaction timing starts after this rollout's carry setup.
            # Do not present this as supervisor end-to-end throughput.
            sps=completed*ROWS/total_seconds
            progress=dict(completed_rollouts=completed,target_rollouts=ROLLOUTS,
                fresh_training_steps=completed*ROWS,fresh_optimizer_updates=completed*UPDATES,
                reviewed_transaction_seconds=total_seconds,transaction_sps=sps,
                remaining_transaction_seconds_estimate=(ROLLOUTS-completed)*ROWS/sps,
                includes_initial_restore_and_reset=False,includes_separate_evaluation=False)
            # The receipt is published only after independent transaction and
            # lossless checkpoint verification; an interrupted edge has none.
            record=dict(schema='LF1_CONTINUATION_REVIEWED_BOUNDARY_1',plan=self.plan,
                local_rollout=local_rollout+1,counters=counters,parent=parent,
                transaction=result['transaction'],boundary=result['candidate'],
                checkpoint=checkpoint,checkpoint_proof=proof,journal_sha256=status['journal_sha256'],
                elapsed_seconds=elapsed,transaction_sps=ROWS/elapsed,storage=storage,
                reviewed_transaction_seconds=total_seconds,progress=progress,
                training_metrics=review['continuation_training_metrics'],
                retention=continuation_retention_schedule(completed),
                independent_transaction_review=True,committed=False,runtime_authorized=False)
            pin=write_packet(checkpoints/('reviewed_%02d.json'%(local_rollout+1)),canonical(record),MANIFEST_CAP)
            self.check_resources();space()
            self.phase='reviewed'
            print('LF1_CONTINUATION_REVIEWED_BOUNDARY '+canonical(dict(receipt=pin,**record)).decode(),flush=True)
            return candidate,dict(result,independent_review=review,reviewed_boundary=pin,
                                  checkpoint=checkpoint,committed=False)
        except BaseException as exc:
            self.stop(exc)
            raise

    @classmethod
    def consumed_reader(cls,jax,np,slot,digest,inputs,limits,metadata,geometry_reference):
        """Read-only CPU view for the original complete, pre-update STOP."""
        from types import SimpleNamespace
        from .lf1_p0 import read_journal,replay
        from .lf1_r4_candidate import WP5_PILOT_SCOPE,WP5_R5_SEARCH_RULE,WP5_SHARD,wp5_contract,wp5_live_worker
        from .native_qualification import exact_json
        slot=Path(slot)
        contract=wp5_contract(pilot_native=True)
        context=None if jax.default_backend()=='cpu' else wp5_live_worker()
        need((context is None or context[4].get('original_plan_sha256')==digest) and
             slot.parent==Path(contract['storage']) and
             slot.resolve()==slot and slot.name=='lf1_wp5_once_'+digest and
             (slot/'stop.json').is_file(),'WP5 consumed reader CPU STOP scope')
        raw=_stop_log_bytes(slot/'plan.json');plan=exact_json(raw)
        journal=read_journal(slot/'journal.jsonl')
        header=journal[0]['event']['value'];status=replay(header,journal)
        need(sha(raw)==digest and plan['schema']==WP5_PILOT_SCOPE and
             plan['contract']==contract and plan['lane_local_rule']=='ACCEPTED_PREFIX_EVENT_V1' and
             plan['search_rule']==WP5_R5_SEARCH_RULE and header['contract']==digest and
             status['charged_control_cap']==contract['controls'] and status['attempted_updates']==0 and
             status['completed_rollouts']==0 and status['pending']=='pre_sgd',
             'WP5 consumed reader original plan and journal')
        self=cls.__new__(cls)
        self.jax,self.jp,self.np=jax,jax.numpy,np
        self.inputs,self.limits,self.metadata=inputs,limits,metadata
        self.geometry_reference=geometry_reference
        self.plan,self.consumed_pilot=digest,plan
        if context is not None:
            self.recovery_slot,self.recovery=context[2:4]
            self.budget=contract
            self.deadline=exact_json(_stop_log_bytes(self.recovery_slot/'claim.json'))['deadline']
        self.pilot_held,self.c2_held,self.lane_local,self.pilot_native=True,True,True,False
        self.size,self.lanes,self.search_rule,self.phase=WP5_SHARD,contract['lanes'],WP5_R5_SEARCH_RULE,'collected'
        self.parts=[]
        for i in range(self.lanes//self.size):
            out=slot/('shard_%03d'%i)
            receipts={p.name.removesuffix('.receipt'):exact_json(_stop_log_bytes(p))
                      for p in out.glob('*.leaf.receipt')}
            self.parts.append((SimpleNamespace(out=out,receipts=receipts,cap=contract['packet_cap'],
                external=False,failed=False,pending=None),None,None))
        return self

    def restore_consumed(self,api,data_template):
        """Recover the two carries and the exact loss input from durable shards."""
        from .lf1_p0 import read_journal
        from .lf1_p1 import packet_read
        from .lf1_p1_chain import read_wp5_packet
        from .lf1_p1_learner import make_production_audit
        from .lf1_p1_state import restore_training_fullstate
        from .lf1_r4_solver_exit_witness import wp4_dictionary
        need(getattr(self,'consumed_pilot',None) is not None and self.phase=='collected' and
             (self.jax.default_backend()=='cpu' or getattr(self,'recovery',None) is not None),
             'WP5 consumed restore scope')
        jax,np=self.jax,self.np
        jp,types,env_state=api['jp'],api['types'],api['env_state']
        slot=self.parts[0][0].out.parent
        first=read_journal(slot/'journal.jsonl')[0]['event']['value']
        before_path=slot/'states'/'boundary_00.leaf'
        before=read_packet(before_path,dict(bytes=before_path.stat().st_size,sha256=first['initial']),CAP)
        _,_,groups=read_state(np,before,first['initial'],0,pilot_held=True)
        def read(sink,name):
            return read_wp5_packet(sink.out/name,sink.receipts[name],sink.cap)
        def carry(name):
            pairs,structure=jax.tree_util.tree_flatten_with_path(data_template)
            shards=[]
            for sink,_,_ in self.parts:
                raw=read(sink,name)
                _,a=decode_leaf_packet(np,raw)
                values=[]
                for path,leaf in pairs:
                    value=a["['state'].data"+jax.tree_util.keystr(path)]
                    need(value.shape==(self.size,)+leaf.shape,'WP5 consumed Data shape')
                    values.append(value)
                state=env_state(data=jax.tree_util.tree_unflatten(structure,values),
                    obs=wp4_dictionary(a,"['state'].obs"),metrics=wp4_dictionary(a,"['state'].metrics"),
                    info=wp4_dictionary(a,"['state'].info"),reward=a["['state'].reward"],done=a["['state'].done"])
                template=dict(state=state,reset_keys=a["['reset_keys']"],episodes=a["['episodes']"])
                restored=_gradient_typed_packet(jax,np,raw,template)
                need(pack(jax,np,restored)==raw,'WP5 consumed carry byte identity')
                shards.append(restored)
            return self._join(shards,0)
        start,end=(carry(n) for n in ('initial_reset_post_-1.leaf','post_31.leaf'))
        mp=slot/'rollout_00'/'manifest.json'
        manifest_raw=_stop_log_bytes(mp);receipts=json.loads(manifest_raw)['artifacts']
        def packet(name):return read_packet(mp.parent/name,receipts[name],PACKET_CAP)
        init,_,network=make_production_audit(jax,jp,api['optax'],api['networks'],api['losses'],
            api['stats'],api['specs'],return_network=True,wp5=True,pilot_held=True)
        initial=init(self.consumed_pilot['seed'],lambda _:start)
        boundary=self.boundary(initial,False)
        frozen=restore_training_fullstate(jax,np,before,first['initial'],0,boundary,jax.devices('cpu')[0])
        for k in ('normalizer','optimizer','collector_key','sgd_key','environment'):
            exact(groups[k],flat(np,pack(jax,np,{k:boundary[k]})),'WP5 consumed initial '+k)
        seeded_reset=jax.random.split(jax.random.PRNGKey(self.consumed_pilot['seed']),5)[2]
        reset_input=np.asarray(jax.random.fold_in(seeded_reset,self.consumed_pilot['seed_tags']['reset']))
        for i,(sink,_,_) in enumerate(self.parts):
            a=flat(np,read(sink,'initial_reset_pre_-1.leaf'))
            exact({'key':a["['input_key']"]},{'key':reset_input},'WP5 consumed reset seed')
            need(int(a["['width']"])==self.lanes and int(a["['offset']"])==i*self.size,
                 'WP5 consumed reset shard index')
        initial=dict(frozen,environment=start)
        next_key,_=jax.random.split(initial['collector_key'])
        collected=dict(initial,environment=end,collector_key=next_key)
        collected_boundary=pack(jax,np,self.boundary(collected,True),CAP)
        bind_pre_sgd_fullstate(np,before,collected_boundary,packet('weights.leaf'),
            packet('start.leaf'),packet('end.leaf'),rollout=0,pilot_held=True)
        ticks=[]
        for tick in range(UNROLL):
            shards=[]
            for sink,_,_ in self.parts:
                a=flat(np,read(sink,'transition_%02d.leaf'%tick))
                extra=".extras['policy_extras']"
                p=wp4_dictionary(a,extra)
                s=dict(truncation=a[".extras['state_extras']['truncation']"])
                shards.append(types.Transition(**{k:wp4_dictionary(a,'.'+k) for k in
                    ('observation','next_observation')},**{k:a['.'+k] for k in ('action','reward','discount')},
                    extras=dict(policy_extras=p,state_extras=s)))
            ticks.append(self._join(shards,0))
        data=jax.tree_util.tree_map(lambda *xs:np.stack(xs,axis=1),*ticks)
        behavior,gae=(packet_read(mp.parent/name,np,receipts[name]) for name in ('behavior.leaf','gae.leaf'))
        bind_loss_inputs(np,data,behavior,gae,lanes=self.lanes)
        return initial,collected,data,network,collected_boundary

    def recovered_measurements(self,path,receipt):
        """Use exactly the CPU audit bound by the active continuation digest."""
        from .lf1_p1 import packet_read
        from .lf1_r4_candidate import wp5_live_worker
        context=wp5_live_worker()
        plan=self.recovery;np=self.np
        need(context[3] is plan and Path(path)==self.parts[0][0].out.parent/'rollout_00' and
             receipt==plan['rollout_manifest'],'WP5 recovery pre-SGD manifest binding')
        proof=Path(plan['evidence'])
        report=manifest(proof/'pre_sgd_report.json',plan['audit'],PACKET_CAP)
        need(report['pre_sgd_measurements_pass'] is True and report['same_solve_viability_verified'] is True and
             report['rows']==self.lanes*UNROLL and report['physical_plan_sha256']==self.plan and
             len(report['physical'])==UNROLL and report['runtime_authorized'] is False,
             'WP5 recovery independent acceptance')
        a=manifest(path/'manifest.json',receipt,PACKET_CAP)['artifacts']
        gae=packet_read(path/'gae.leaf',np,a['gae.leaf'])
        observed=gae['obs'][...,[112,113,105]].astype(np.float64)
        command=gae['obs'][...,9:12].astype(np.float64)
        interventions=0
        for tick in range(UNROLL):
            name='tick_%02d.leaf'%tick
            p=packet_read(path/name,np,a[name])
            moved=np.any(p['wp5_applied_targets']!=p['lf0_target'][:,None,:],axis=-1)
            interventions+=int(np.count_nonzero(moved&p['accepted_mask']))
        counts=plan['physical_accounting']
        integrations=report['lane_integrations']
        need(integrations==counts['lane_integrations'] and
             report['partial_terminal_count']==counts['partial_terminal_count'] and
             0<=interventions<=integrations,'WP5 recovery physical accounting')
        metrics=dict(precontrol_tracking_rmse=np.sqrt(np.mean(np.square(observed-command),axis=(0,1))).tolist(),
            reward_mean=float(np.mean(gae['reward'],dtype=np.float64)),reset_lanes=report['fresh_resets'],
            intervened_lane_substeps=interventions,intervention_fraction=interventions/integrations,
            lane_integrations=integrations,partial_terminal_count=report['partial_terminal_count'])
        return dict(report,pilot_metrics=metrics)

    def continue_transaction(self,api,restored):
        """Resume only the learner transaction in its newly claimed slot."""
        from .lf1_p0 import JournalWriter,header,read_journal
        from .lf1_r4_candidate import wp5_live_worker
        jax,np=self.jax,self.np
        context=wp5_live_worker()
        plan=self.recovery;root=self.recovery_slot;digest=context[4]['plan_sha256']
        need(context[3] is plan and plan['original_plan_sha256']==self.plan and
             plan['optimizer_updates']==UPDATES and jax.default_backend()=='gpu','WP5 continuation claim')
        initial,collected,data,network,edge=restored
        receipt=plan['rollout_manifest']
        source=self.parts[0][0].out.parent/'rollout_00'
        restored_values=dict(initial=pack(jax,np,initial,CAP),recovered=pack(jax,np,collected,CAP),
                             indexed=edge,learner_inputs=pack(jax,np,data,PACKET_CAP))
        for name,raw in restored_values.items():
            need(plan['restored'][name]==dict(bytes=len(raw),sha256=sha(raw)),
                 'WP5 continuation restored '+name)
        del restored_values
        self.check_resources()
        audited=self.recovered_measurements(source,receipt)
        device=jax.devices('cuda')[0]
        audited.update(environment=collected['environment'],collector_key=collected['collector_key'],
                       data=jax.device_put(data,device))
        state=dict(initial,**jax.device_put(
            {k:initial[k] for k in ('params','normalizer','optimizer','sgd_key')},device))
        states=_exclusive_directory(root/'states')
        before=write_state(states/'boundary_00.leaf',jax,np,self.boundary(state,False),0,pilot_held=True)
        need(before==plan['original_boundary'],'WP5 continuation original boundary')
        h=header(1,self.plan,before['sha256'],plan['source'],digest,plan['seed_sha256'],
                 pilot_held=True,recovered=True)
        journal=JournalWriter(root/'journal.jsonl',h)
        try:
            journal.append(dict(kind='recover_begin',rollout=0,before=h['initial'],original_plan=self.plan))
            candidate,result=_candidate_rollout(jax,self.jp,np,api['optax'],api['stats'],api['losses'],
                network,state,audited,root=root,rollout_path=source,manifest_receipt=receipt,
                model=self.inputs['model'],limits=self.limits,journal=journal,local_rollout=0,wp5=self)
        finally:journal.close()
        self.check_resources()
        records=read_journal(journal.path)
        need(records==journal.records and result['collected']==plan['restored']['indexed'],
             'WP5 continuation persisted recovery edge')
        chain={'boundary_00.leaf':before,'collected_00.leaf':result['collected'],
               'boundary_01.leaf':result['candidate']}
        review=read_transaction(jax,np,root,0,h,records,result['transaction'],chain,
                                self.inputs['model'],self.limits,wp5=self)
        self.check_resources()
        return h,candidate,dict(result,independent_review=review,committed=False)

    def verify_tick(self,tick,packet,behavior,gae):
        """Reopen physical evidence and compare every loss input by lane."""
        from .lf1_r4_solver_exit_witness import read_wp5_physical_edge,wp4_dictionary
        from .lf1_p1_chain import read_wp5_packet
        from .lf1_p1 import tick_packet
        from types import SimpleNamespace
        np=self.np
        need(self.phase=='collected' and 0<=tick<UNROLL,'WP5 complete physical collection required')
        self.check_deadline()
        root=None
        restored=getattr(self,'restored_hashes',())
        for i,(sink,_,_) in enumerate(self.parts):
            self.check_deadline()
            sl=slice(i*self.size,(i+1)*self.size)
            need(not sink.failed and sink.pending is None,'WP5 failed physical capture')
            receipts=sink.receipts
            def read(name):return flat(np,read_wp5_packet(sink.out/name,receipts[name],sink.cap))
            if i>=len(restored):
                seed=read('initial_reset_pre_-1.leaf')
                need(int(seed["['offset']"])==sl.start and int(seed["['width']"])==self.lanes,'WP5 shard order')
                if root is None:root=seed["['input_key']"]
                exact({'key':root},{'key':seed["['input_key']"]},'WP5 shard reset key')
            c2=dict(c2_held=True) if self.c2_held else {}
            if self.pilot_native or getattr(self,'continuation_native',False):
                c2.update(geometry_reference=self.geometry_reference,coupled_projection=True,scan_held=True,
                          pilot_held=self.pilot_native)
            consumed=getattr(self,'consumed_pilot',None)
            if consumed is not None:
                c2.update(coupled_projection=True,scan_held=True,pilot_held=True,consumed_pilot=consumed)
            if getattr(self,'lane_local',False):
                c2.update(lane_local=True,geometry_reference=self.geometry_reference)
            if getattr(self,'continuation_held',False):
                c2.update(continuation_held=True,restored_sha256=restored[i] if i<len(restored) else None)
            operands={}
            edge=read_wp5_physical_edge(self.jax,sink.out,tick,receipts,None,self.inputs,self.limits,
                self.metadata,journal_plan_sha256=self.plan,completed_rollout=True,
                search_rule=self.search_rule,learner_operands=operands,**c2)
            need(edge['physical_review']['accepted_control'] is True and edge['journal_origin_verified']
                 and edge['full_Data_transport_verified'] and edge['learning_transport_verified'],
                 'WP5 pre-SGD physical replay')
            if tick==UNROLL-1:
                need(edge['reset_lineage']['reset_key_Data_lineage_verified'] is True,
                     'WP5 final reset lineage')
            need(set(operands)=={'transition','pre'},'WP5 authenticated learner operands')
            row=operands['transition'];pre=operands['pre']
            data=SimpleNamespace(**{k:wp4_dictionary(row,'.'+k) for k in
                ('observation','next_observation','extras')},reward=row['.reward'],discount=row['.discount'])
            for k,v in vars(data).items():
                setattr(data,k,self.jax.tree_util.tree_map(lambda x:x[:,None],v))
            actual=tick_packet(np,data,0,research_projection=True,c2_held=getattr(self,'c2_held',False),
                               lane_local=getattr(self,'lane_local',False))
            exact({k:v[sl] for k,v in packet.items()},actual,'WP5 tick physical identity')
            expected={'.action':behavior['action'][sl,tick],
                ".extras['policy_extras']['raw_action']":behavior['raw'][sl,tick],
                ".extras['policy_extras']['log_prob']":behavior['delivered'][sl,tick],
                ".observation['state']":behavior['obs'][sl,tick],
                ".observation['privileged_state']":gae['obs'][sl,tick]}
            for k in ('state','privileged_state'):
                name=".obs["+repr(k)+"]"
                exact({k:pre["['state']"+name]},{k:expected[".observation["+repr(k)+"]"]},'WP5 pre obs')
            if tick==UNROLL-1:expected[".next_observation['privileged_state']"]=gae['last_obs'][sl]
            exact(expected,{k:row[k] for k in expected},'WP5 physical learner binding')
        self.check_deadline()


def production_evidence_floor(free_bytes):
    """Lower bound for the existing uncompressed full-block packet writer.

    Not a resource authorization or proposed smaller block. Count only
    known dense payloads written by PreSGDCapture and _candidate_rollout.
    Excludes physical ticks, resets, state snapshots, packet headers, logs,
    filesystem overhead and reserve. Passing the floor cannot grant admission.
    """
    from .lf1_p0 import budget
    from .lf1_p1_ppo_witness import MINIBATCHES
    need(type(free_bytes) is int and free_bytes>=0,'production free bytes')
    # Shapes are the existing pinned actor/critic architecture, not a new NN.
    layers=((103,512,256,64,58),(216,256,256,256,256,1))
    parameters=sum((a+1)*b for sizes in layers for a,b in zip(sizes,sizes[1:]))
    need(parameters==457979 and LANES==MINIBATCHES*BATCH,'production storage schema')
    behavior=ROWS*((103+2*29+3)*4+2)
    logits=ROWS*3*58*(4+1)
    gae=ROWS*(216+6)*4+LANES*(216+1)*4
    # weights, gradient, updates, after(params+Adam mu+nu) = six FP32
    # parameter inventories; witness logits + ten time-first scalar arrays,
    # plus bootstrap. Omit the normalizer, count and all other metadata.
    per_update=parameters*6*4+BATCH*UNROLL*(58+10)*4+BATCH*4
    per_rollout=behavior+logits+gae+UPDATES*per_update
    block=ROLLOUTS*per_rollout
    resources=budget(1)['resources']
    # Existing LF0 summary payload only (six 29D maxima/count vectors,
    # count, finite, two legacy contact counts). Preserve source precision;
    # optional split contact attribution adds two more int32 counters.
    from .native_binding import SUBSTEP_EXCESS_FIELDS
    axes=len(SUBSTEP_EXCESS_FIELDS)*29
    need(axes==174,'WP5 physical summary inventory')
    summary_f32=axes*(4+4)+4+1+2*4
    summary_f64=axes*(8+4)+4+1+2*4
    return dict(parameters=parameters,behavior_bytes=behavior,logits_bytes=logits,
                gae_bytes=gae,update_bytes=per_update,rollout_bytes=per_rollout,
                block_bytes=block,free_bytes=free_bytes,
                free_bytes_meet_payload_floor=free_bytes>=block,
                proposed_one_rollout=dict(controls=ROWS,optimizer_updates=UPDATES,
                    initial_reset_lanes=LANES,possible_fresh_reset_lanes=ROWS,
                    control_forwards=11*ROWS,control_integrations=10*ROWS,
                    control_solver_attempts=11*12*ROWS,control_positive_trials=11*12*6*ROWS,
                    reset_solver_budget=None,
                    prospective_single_forward_reset_bound=dict(
                        initial_lanes=LANES,fresh_lanes=ROWS,total_lanes=LANES+ROWS,
                        forwards=LANES+ROWS,integrations=0,
                        solver_attempts=12*(LANES+ROWS),positive_trials=72*(LANES+ROWS),
                        total_forwards=11*ROWS+LANES+ROWS,
                        total_solver_attempts=12*(11*ROWS+LANES+ROWS),
                        total_positive_trials=72*(11*ROWS+LANES+ROWS),
                        excludes_geometry_kinematics_and_evidence_bytes=True,
                        numerical_approved=False,runtime_authorized=False),
                    minimum_dense_evidence_bytes=per_rollout,
                    physical_summary_payload=dict(per_control_f32=summary_f32,per_control_f64=summary_f64,
                        optional_split_contact_bytes_per_control=8,
                        all_rows_f32=ROWS*summary_f32,all_rows_f64=ROWS*summary_f64,
                        all_rows_f64_with_split=ROWS*(summary_f64+8),
                        excludes_raw_trace_and_solver_witness=True,
                        independent_physical_proof=False,retention_approved=False),
                    free_bytes_meet_dense_floor=free_bytes>=per_rollout,
                    scalar_r3_packet_bytes=1725510,
                    naive_scalar_packet_projection_bytes=1725510*ROWS,
                    held_chunk_scaling_warning=dict(chunk_lanes=16,
                        chunks_per_tick=LANES//16,control_batch_calls=ROWS//16,
                        control_journal_events=42*(ROWS//16),
                        reset_journal_events=2*(LANES+ROWS),
                        journal_serialized_allowance_bytes=4096*(42*(ROWS//16)+2*(LANES+ROWS)),
                        control_packet_cap_projection_bytes=268435456*(ROWS//16),
                        packet_cap_projection_fits_free_bytes=free_bytes>=268435456*(ROWS//16),
                        excludes_data_reset_packets_filesystem_and_gpu=True,
                        production_chunking_approved=False),
                    numerical_approved=False,runtime_authorized=False),
                packet_payloads_fit_individual_cap=max(behavior,logits,gae,per_update)<=PACKET_CAP,
                explicit_attempt_cap_present=resources['attempt_bytes'] is not None,
                explicit_free_reserve_present=resources['free_reserve_bytes'] is not None,
                resource_qualified=False,runtime_authorized=False)


def supervisor_preflight(root,plan,*,log,receipt,manifest_raw,expected_count):
    """Read-only preflight, independently binds evidence before reservation.

    The external plan is not an Owner signature. Never reserves or dispatches;
    a missing authenticated authorization remains a hard hold.
    """
    need(type(manifest_raw) is bytes and manifest_raw==
         (sha(log)+'  static.log\n'+sha(receipt)+'  static.receipt\n').encode(),
         'static manifest exact identity')
    static=verify_static_identity(log,receipt,plan,expected_count)
    parent=canonical_evidence_parent(root,plan)
    stage=parent/('lf1_stage_'+plan['lineage'])
    # lstat detects broken symlinks too: any existing namespace consumes it.
    try:
        stage.lstat()
    except FileNotFoundError:
        pass
    else:
        raise ValueError('fresh lineage already reserved')
    from .lf1_p0 import budget
    from shutil import disk_usage
    storage=production_evidence_floor(disk_usage(parent).free)
    return dict(schema='LF1_P1_SUPERVISOR_PREFLIGHT_1',static=static,storage_floor=storage,
                plan_sha256=sha(canonical(plan)),manifest_sha256=sha(manifest_raw),
                evidence_parent=str(parent),reserved=_stage_caps(1),
                resources=budget(1)['resources'],owner_authority_verified=False,
                dispatched=False,runtime_authorized=False,committed=False)


def supervise_production(root):
    """Distinct future entrypoint; hard stop before any I/O or worker launch."""
    require_production_authority()
    raise AssertionError('unreachable: Owner authority and live supervisor not installed')


def _fresh_worker_candidate(root,plan,plan_receipt,claim_receipt):
    """Held integration body: fresh claim -> same network -> candidate block.

    The separate future supervisor must authenticate the Owner seal, bind
    a live dispatch claim and provide a verified static evidence preflight.
    No authorization is granted here; no continuation or commit.
    """
    require_production_authority()
    from . import native_qualification as nq
    from .lf1_p1_learner import make_production_audit
    parent=canonical_evidence_parent(root,plan)
    candidate=parent/('lf1_stage_'+plan['lineage'])/'block_01'/'candidate'
    read_fresh_claim(candidate,plan,plan_receipt,claim_receipt)
    need(not any(candidate.iterdir()),'fresh worker candidate must be empty')
    root=Path(root)
    raw=(root/nq.CONTRACT).read_bytes()
    need(sha(raw)==plan['contract'],'fresh worker contract identity')
    c=nq.validate_contract(nq.exact_json(raw))
    from .lf1_seed_scope import verify_lf1_seeds
    verify_lf1_seeds(root,c)
    # Initial model failure evidence stays outside strict block inventory.
    api=load_production_native(root,c,candidate.parent)
    jax,jp,np=(api[k] for k in ('jax','jp','np'))
    env=api['env'];model=env.lf0_model_witness;limits=c['limits']
    ledger=OperationJournal(candidate/'operations.jsonl',1)
    try:
        init,collect=make_bound_collector(jax,jp,api['types'],env,ledger)
        initialize,audit,network=make_production_audit(
            jax,jp,api['optax'],api['networks'],api['losses'],api['stats'],
            api['specs'],return_network=True)
        state=initialize(plan['train_root'],init)
        jax.block_until_ready(state)
        h,ir=bind_fresh_initial(np,candidate,plan,plan_receipt,claim_receipt,
                               ledger,pack(jax,np,state,CAP))
        state,receipt,report=_candidate_block(jax,jp,np,api['optax'],api['stats'],
            api['losses'],network,state,root=candidate,header=h,audit_rollout=audit,
            collect=collect,model=model,limits=limits,operation_events=ledger)
        need(report['committed'] is False and report['runtime_authorized'] is False,
             'candidate is not commit')
        return dict(header=h,initial=ir,candidate=receipt,committed=False,
                    runtime_authorized=False)
    finally:
        ledger.close()



def _restore_training_candidate(root,c,out,*,block,snapshot_path,snapshot_receipt):
    """Held continuation preparation, not a dispatch or committed-parent proof.

    Future authenticated supervisor must bind parent receipt and stage claim
    before calling. Never call collector init or reset on continuation.
    """
    require_production_authority()
    from .lf1_p0 import MAX_BLOCKS
    from .lf1_p1_learner import make_production_audit,training_fullstate_template
    from .lf1_p1_state import restore_training_fullstate
    need(type(block) is int and 2<=block<=MAX_BLOCKS,'LF1 continuation block')
    raw=read_packet(snapshot_path,snapshot_receipt,CAP)
    api=load_production_native(root,c,out)
    jax,jp,np=(api[k] for k in ('jax','jp','np'))
    rollout=(block-1)*ROLLOUTS
    expected=snapshot_receipt['sha256']
    _,_,groups=read_state(np,raw,expected,rollout)
    need(norm_leaves(np,groups['normalizer'])==rollout*ROWS,
         'LF1 continuation normalizer count')
    del groups
    _,audit,network=make_production_audit(jax,jp,api['optax'],api['networks'],
               api['losses'],api['stats'],api['specs'],return_network=True)
    template=training_fullstate_template(jax,jp,api['optax'],network,api['losses'],
               api['stats'],api['specs'],api['env'])
    state=restore_training_fullstate(jax,np,raw,expected,rollout,template,jax.local_devices()[0])
    return api,state,audit,network


def prepare_scientific_loader():
    """Distinct raw evaluation loader, exact held R15 projection."""
    from . import native_qualification as nq
    source=project_production_loader(Path(nq.__file__).read_bytes())
    old="qualification_only=False,raw_trace=False,reset_limits=c['limits']"
    new="qualification_only=True,raw_trace=True,reset_limits=c['limits']"
    need(source.count(old)==1 and source.count('def load_production_native(')==1,
         'LF1 scientific loader projection anchors')
    source=source.replace(old,new).replace('def load_production_native(','def load_scientific_native(',1)
    scope=dict(vars(nq),require_production_authority=require_production_authority)
    exec(compile(source,'<LF1-held-scientific-loader>','exec',dont_inherit=True),scope)
    return scope['load_scientific_native']


def load_scientific_native(root,c,out):
    require_production_authority()
    return prepare_scientific_loader()(root,c,out)


class ScientificOperationJournal:
    """Exclusive fsynced evaluation edges, not hardware operation proof."""
    def __init__(self,path,*,block,snapshot,seed_plan):
        from .lf1_p1 import scientific_round_inventory
        self.names=list(scientific_round_inventory(block,snapshot,seed_plan))
        self.path=Path(path)
        directory(self.path.parent)
        self.index=self.tick=self.size=0
        self.phase='reset_begin'
        self.failed=False
        self.digest=hashlib.sha256()
        self.out=self.path.open('xb')
        try:
            _sync_directory(self.path.parent)
            self._write(dict(schema='LF1_SCIENTIFIC_OPERATIONS_1',block=block,
                             snapshot=snapshot,seed_sha=sha(canonical(seed_plan))))
        except BaseException:
            self.close()
            raise

    def close(self):self.out.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def _write(self,event):
        raw=canonical(event)+b'\n'
        need(self.size+len(raw)<=MANIFEST_CAP,'scientific operations cap')
        need(self.out.write(raw)==len(raw),'scientific operation write')
        self.out.flush()
        os.fsync(self.out.fileno())
        self.digest.update(raw)
        self.size+=len(raw)

    def __call__(self,name,tick,kind,edge):
        try:
            need(not self.failed and not self.out.closed and self.index<len(self.names)
                 and name==self.names[self.index] and type(tick) is int
                 and tick==self.tick and tick<500,'scientific operation identity')
            need((kind,edge) in (('reset','begin'),('reset','end'),
                                 ('control','begin'),('control','end'))
                 and self.phase==kind+'_'+edge,'scientific operation order')
            self._write([name,tick,kind,edge])
            if edge=='begin':self.phase=kind+'_end'
            else:
                if kind=='control':self.tick+=1
                self.phase='control_begin'
        except BaseException:
            self.failed=True
            self.close()
            raise

    def finish(self,name,terminal):
        try:
            need(not self.failed and not self.out.closed and self.index<len(self.names)
                 and name==self.names[self.index] and self.phase=='control_begin'
                 and 1<=self.tick<=500 and type(terminal) is bool
                 and (self.tick==500 or terminal),'scientific trial closure')
            self._write([name,self.tick,'finish',terminal])
            self.index+=1
            self.tick=0
            self.phase='reset_begin'
        except BaseException:
            self.failed=True
            self.close()
            raise

    def seal(self):
        need(not self.failed and not self.out.closed and self.index==len(self.names)
             and self.phase=='reset_begin','scientific operations incomplete')
        self.close()
        receipt=dict(bytes=self.size,sha256=self.digest.hexdigest())
        read_packet(self.path,receipt,MANIFEST_CAP)
        return receipt


def read_scientific_operations(out,operation_receipt,round_receipt,*,block,snapshot,seed_plan):
    """Bind complete journal to persisted rows. Missing/torn logs are STOP;
    supervisor must retain the reserved evaluation envelope on failure."""
    from .lf1_p1 import scientific_round_inventory,scientific_trial_rows
    from .lf1_p0 import budget
    import io
    out=directory(out)
    raw=read_packet(out/'evaluation_operations.jsonl',operation_receipt,MANIFEST_CAP)
    trials=directory(out/'trials')
    identities=scientific_round_inventory(block,snapshot,seed_plan)
    m=manifest(trials/'manifest.json',round_receipt,MANIFEST_CAP)
    need(set(m)=={'schema','block','snapshot','seed_sha','artifacts'}
         and m['schema']=='LF1_P1_SCIENTIFIC_ROUND_1' and type(m['block']) is int
         and m['block']==block and m['snapshot']==snapshot
         and m['seed_sha']==sha(canonical(seed_plan))
         and type(m['artifacts']) is dict and set(m['artifacts'])==set(identities),
         'scientific operations round identity')
    need({p.name for p in trials.iterdir()}==set(identities)|{'manifest.json'},
         'scientific operations trial inventory')
    stream=io.BytesIO(raw)
    def edge(event):
        need(stream.readline()==canonical(event)+b'\n','scientific operation/row mismatch')
    edge(dict(schema='LF1_SCIENTIFIC_OPERATIONS_1',block=block,
              snapshot=snapshot,seed_sha=sha(canonical(seed_plan))))
    controls=0
    for name,identity in identities.items():
        packet_raw=read_packet(trials/name,m['artifacts'][name],MANIFEST_CAP)
        packet=json.loads(packet_raw)
        need(canonical(packet)==packet_raw,'scientific operations canonical trial')
        _,rows,_,_,_=scientific_trial_rows(packet,identity)
        n=len(rows)
        terminal=rows[-1][5]
        need(type(terminal) is bool and (n==500 or terminal),'scientific operations closure')
        edge([name,0,'reset','begin']);edge([name,0,'reset','end'])
        for tick in range(n):
            edge([name,tick,'control','begin']);edge([name,tick,'control','end'])
        edge([name,n,'finish',terminal])
        controls+=n
    need(stream.read(1)==b'','scientific operations trailing data')
    caps=budget(block)['evaluation']
    resets=len(identities)
    need(resets==caps['reset_cap'] and controls<=caps['control_cap']
         and 10*controls<=caps['integration_cap']
         and 11*controls+resets<=caps['forward_cap'],'scientific operations envelope')
    return dict(block=block,snapshot=snapshot,round_receipt=round_receipt,
                operations=operation_receipt,reset_calls=resets,control_calls=controls,
                logical_integration_envelope=10*controls,
                logical_forward_envelope=11*controls+resets,
                native_measurement_origin_verified=False,committed=False,
                runtime_authorized=False)


def _scientific_round_candidate(root,c,out,*,api,block,snapshot,seed_plan,state,network,operation):
    """Held round: separate raw env, deterministic Actor, no AutoReset.

    Evaluation edges are durably bound to trial packets. Raw replay remains
    in-process; compact persisted evidence is not independent native proof.
    """
    require_production_authority()
    from .lf1_p1 import (scientific_round_inventory,scientific_fixed_hooks,
                          scientific_native_row,write_scientific_round,read_scientific_round)
    from .foundation_contract import transition_numerator
    from .lf1_p0 import LF0_CONTRACT
    from . import native_qualification as nq
    identities=scientific_round_inventory(block,snapshot,seed_plan)
    root=Path(root);out=directory(out)
    contract=(root/nq.CONTRACT).read_bytes()
    need(sha(contract)==LF0_CONTRACT and c==nq.validate_contract(nq.exact_json(contract)),
         'LF1 scientific exact frozen contract')
    need(operation is None,'LF1 external evaluation callback forbidden')
    # Distinct worker loader must precede JAX imports. The snapshot bytes
    # are externally bound; this body builds its own pinned network.
    need(network is None,'LF1 external scientific network forbidden')
    need(type(api) is dict and api['config_sha256']==c['config_sha256']
         and api['projection_sha256']==c['projection_sha256'],'LF1 evaluation API identity')
    jax,jp,np=(api[k] for k in ('jax','jp','np'))
    env=api['env'];model=env.lf0_model_witness;limits=c['limits']
    need(env.lf0_qualification_only is True and env.lf0_raw_trace is True and
         env.lf0_stage=='LF1' and env.lf0_tier==0,'LF1 raw evaluation environment')
    from .lf1_p1_state import restore_policy_projection
    from .lf1_p1_learner import make_production_network,scientific_parameter_template
    raw=state
    _,_,groups=read_state(np,raw,snapshot,block*ROLLOUTS)
    need(norm_leaves(np,groups['normalizer'])==block*ROLLOUTS*ROWS,
         'LF1 scientific frozen normalizer count')
    del groups
    network=make_production_network(jax,jp,api['networks'],api['stats'])
    template=scientific_parameter_template(jax,jp,network,api['losses'],api['stats'],api['specs'])
    state=restore_policy_projection(jax,np,raw,snapshot,block*ROLLOUTS,template,jax.devices()[0])
    projected=sha(pack(jax,np,state))
    original_assign=env.lf0_assign
    resets=controls=0
    def finite(tree):
        return all(bool(jp.all(jp.isfinite(x))) for x in jax.tree_util.tree_leaves(tree)
                   if hasattr(x,'dtype') and jp.issubdtype(x.dtype,jp.inexact))
    def measure_command(s,u):
        expected=np.asarray(u,np.float32)/np.float32(25000)
        actual=np.asarray(s.info['command'])
        need(actual.shape==(3,) and actual.dtype==np.float32 and np.all(np.abs(actual-expected)<=1e-7)
             and np.array_equal(np.asarray(s.obs['state'])[9:12],actual)
             and np.array_equal(np.asarray(s.obs['privileged_state'])[9:12],actual),
             'LF1 evaluation command/observation identity')
        return actual
    def policy(obs):
        logits=network.policy_network.apply(state['normalizer'],state['params'].policy,obs)
        need(logits.shape==(58,) and logits.dtype==jp.float32,'LF1 deterministic Actor logits')
        return network.parametric_action_distribution.mode(logits)
    infer=jax.jit(policy)
    def packets():
        nonlocal resets,controls
        previous=None
        for name,identity in identities.items():
            kind,case=identity['kind'],identity['case']
            key=(kind,case)
            if key!=previous:
                env.lf0_assign,env.lf0_advance=scientific_fixed_hooks(jax,jp,original_assign,identity)
                def reset_case(k):return env.reset(k)
                def step_case(s,a):return env.step(s,a)
                reset=jax.jit(reset_case);step=jax.jit(step_case)
                previous=key
            def numerator(t):
                return tuple(25*x for x in case) if kind=='steady' else transition_numerator(case,t)
            operation(name,0,'reset','begin')
            s=reset(jax.random.PRNGKey(identity['seed']))
            jax.block_until_ready(s)
            operation(name,0,'reset','end');resets+=1
            need(finite(s) and bool(s.info['lf0_reset_geometry']['valid'])
                 and bool(s.info['lf0_contact_valid']) and bool(jp.all(s.data.qvel==0))
                 and bool(jp.all(s.data.ctrl==s.data.qpos[7:]))
                 and bool(jp.all(s.info['last_act']==0))
                 and int(s.info['step'])==int(s.info['lf0_assignment']['tick'])==0
                 and int(s.info['lf0_substeps']['count'])==0 and float(s.done)==0.,
                 'LF1 scientific reset validity')
            rows=[]
            for tick in range(500):
                u=numerator(tick);actual=measure_command(s,u)
                need(int(s.info['lf0_assignment']['tick'])==tick and finite(s)
                     and float(s.done)==0. and not bool(s.info['lf0_fixture_terminal']),
                     'LF1 scientific pre-step boundary')
                action=infer(s.obs)
                target,valid=env.lf0_target(action)
                need(action.shape==(29,) and bool(valid) and finite(action),'LF1 evaluation action')
                operation(name,tick,'control','begin')
                terminal=step(s,action)
                jax.block_until_ready(terminal)
                operation(name,tick,'control','end');controls+=1
                need(finite(terminal) and bool(terminal.info['lf0_contact_valid'])
                     and np.array_equal(np.asarray(terminal.info['lf0_used_command']),actual)
                     and bool(jp.all(terminal.data.ctrl==target))
                     and bool(jp.all(terminal.info['motor_targets']==target))
                     and bool(jp.all(terminal.info['push']==0))
                     and float(terminal.done) in (0.,1.),'LF1 scientific native endpoint')
                done=bool(terminal.done)
                need(done==bool(terminal.info['lf0_native_done']),'LF1 natural terminal identity')
                measure_command(terminal,numerator(tick if done else min(tick+1,499)))
                ex={k:terminal.info[k] for k in ('lf0_contact_detail','lf0_physical','lf0_substeps',
                        'lf0_slip_by_foot','lf0_load_bw','lf0_reward_raw')}
                ex['lf0_target']=target
                ex=jax.tree_util.tree_map(lambda x:np.asarray(x).tolist(),ex)
                w=ex['lf0_contact_detail']
                for k in ('qpos','qvel','time','ctrl'):
                    need(np.array_equal(np.asarray(w[k]),np.asarray(getattr(terminal.data,k))),
                         'LF1 raw endpoint continuity '+k)
                rows.append(scientific_native_row(np,ex,model,limits,tick=tick,
                        command=case if kind=='steady' else u,terminal=done))
                if done:break
                s=terminal
            operation.finish(name,done)
            yield name,dict(identity=identity,rows=rows)
    with ScientificOperationJournal(out/'evaluation_operations.jsonl',block=block,
                                    snapshot=snapshot,seed_plan=seed_plan) as operation:
        receipt=write_scientific_round(out/'trials',block=block,snapshot=snapshot,seed_plan=seed_plan,trials=packets())
        report=read_scientific_round(out/'trials',receipt,block=block,snapshot=snapshot,seed_plan=seed_plan)
        op_receipt=operation.seal()
    op_report=read_scientific_operations(out,op_receipt,receipt,block=block,
                                         snapshot=snapshot,seed_plan=seed_plan)
    need(op_report['reset_calls']==resets and op_report['control_calls']==controls,
         'LF1 scientific persisted operation conservation')
    need(resets==160 and controls==report['recorded_control_rows'] and controls<=80000,
         'LF1 evaluation operation conservation')
    need(sha(raw)==snapshot and sha(pack(jax,np,state))==projected,
         'LF1 frozen scientific snapshot/projection changed')
    return dict(receipt=receipt,report=report,operation_report=op_report,
                snapshot=snapshot,policy_projection_sha256=projected,
                training_environment_restored=False,committed_parent_verified=False,
                reset_calls=resets,control_calls=controls,
                native_measurement_origin_verified=False,committed=False,runtime_authorized=False)

def _scientific_worker_candidate(root,c,out,*,block,snapshot,seed_plan,snapshot_path,snapshot_receipt):
    """Held separate worker body: immutable source packet, loader, projection.

    External supervisor must authenticate committed candidate provenance and
    dispatch. No caller-provided network, device state, or operation callback.
    """
    require_production_authority()
    need(type(snapshot_receipt) is dict and snapshot_receipt.get('sha256')==snapshot,
         'LF1 scientific worker external snapshot identity')
    raw=read_packet(snapshot_path,snapshot_receipt,CAP)
    api=load_scientific_native(root,c,out)
    return _scientific_round_candidate(root,c,out,api=api,block=block,snapshot=snapshot,
                   seed_plan=seed_plan,state=raw,network=None,operation=None)


def _run_monitored_child(out,argv,*,cwd,environ,sample,deadline_seconds,
                         interval_seconds,log_cap,deadline_at=None,exit_grace_seconds=0.,resource_cap=MANIFEST_CAP,continuation_progress=False):
    """Host process primitive for future supervisor, no native authorization.

    All resource inputs must be bound to the frozen production contract by
    the future authorized caller. Tests use only synthetic CPU subprocesses.
    Sample is a blocking bounded callback (GPU query must have its own
    timeout). Only this child's process group may be terminated.
    An explicitly scoped CPU caller may allow bounded natural teardown after
    zero leader exit. No signal-assisted success; final quiescence is required.
    """
    import selectors
    import signal
    import subprocess
    import time
    import math
    need(type(argv) is list and argv and all(type(x) is str for x in argv),
         'child argv')
    need(all(type(x) in (int,float) and math.isfinite(x) and x>0
             for x in (deadline_seconds,interval_seconds)) and
         type(log_cap) is int and 0<log_cap<=MANIFEST_CAP and
         type(resource_cap) is int and MANIFEST_CAP<=resource_cap<=128<<20 and
         type(continuation_progress) is bool and
         type(exit_grace_seconds) in (int,float) and math.isfinite(exit_grace_seconds)
         and 0<=exit_grace_seconds<=2.,'child resource bounds')
    out=directory(out)
    need(not any(out.iterdir()),'child namespace must be empty')
    # Create the claim first, never retry this namespace after any failure.
    write_packet(out/'dispatch.json',canonical(dict(schema='LF1_HELD_CHILD_1',
        argv_sha256=sha(canonical(argv)),supervisor_pid=os.getpid(),
        runtime_authorized=False)),MANIFEST_CAP)
    p=None;rc=None;error=None;logs=None;samples=0;group_quiescent=None
    cleanup_error=None
    progress_tail=b''
    start=time.monotonic();deadline=start+deadline_seconds
    if deadline_at is not None:
        need(type(deadline_at) in (float,int) and math.isfinite(deadline_at) and start<deadline_at,
             'absolute child deadline')
        deadline=min(deadline,deadline_at)
    def group_alive():
        try:os.killpg(p.pid,0)
        except ProcessLookupError:return False
        return True
    try:
        with (out/'worker.log').open('xb') as log,(out/'resource.jsonl').open('xb') as resource:
            def observe():
                nonlocal samples
                need(time.monotonic()<deadline,'child watchdog')
                row=sample()
                need(type(row) is dict,'resource sample schema')
                raw=canonical(dict(elapsed=time.monotonic()-start,sample=row))+b'\n'
                need(len(raw)<=65536 and resource.tell()+len(raw)<=resource_cap,
                     'resource evidence cap')
                need(resource.write(raw)==len(raw),'resource evidence write')
                resource.flush();os.fsync(resource.fileno());samples+=1
                need(time.monotonic()<deadline,'child watchdog')
            observe()
            p=subprocess.Popen(argv,cwd=cwd,env=environ,stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,start_new_session=True)
            with selectors.DefaultSelector() as sel:
                sel.register(p.stdout,selectors.EVENT_READ)
                next_sample=time.monotonic()+interval_seconds
                eof=False;exit_deadline=None
                while True:
                    now=time.monotonic()
                    need(now<deadline,'child watchdog')
                    rc=p.poll();group_pending=False
                    if rc is not None:
                        group_pending=group_alive()
                        if group_pending:
                            need(rc==0 and exit_grace_seconds>0,
                                 'child process group survives leader exit')
                            if exit_deadline is None:
                                exit_deadline=min(deadline,now+exit_grace_seconds)
                            need(now<exit_deadline,'child process group survives leader exit grace')
                        elif eof:break
                    if now>=next_sample:
                        observe();next_sample=time.monotonic()+interval_seconds
                    wait=max(0.,min(.1,deadline-time.monotonic(),
                                    next_sample-time.monotonic(),
                                    exit_deadline-time.monotonic() if group_pending else .1))
                    if eof:
                        # EOF is not process exit. Keep watchdog and sampling active.
                        time.sleep(wait)
                        continue
                    if not sel.select(timeout=wait):continue
                    raw=os.read(p.stdout.fileno(),65536)
                    if not raw:
                        sel.unregister(p.stdout)
                        eof=True
                        continue
                    remaining=log_cap-log.tell()
                    if remaining>0:
                        part=raw[:remaining]
                        need(log.write(part)==len(part),'child log write')
                        log.flush();os.fsync(log.fileno())
                    need(len(raw)<=remaining,'child log cap')
                    if continuation_progress:
                        # Preserve the complete worker log for independent
                        # review; forward only compact actual progress.
                        lines=(progress_tail+raw).split(b'\n')
                        progress_tail=lines.pop()
                        if len(progress_tail)>MANIFEST_CAP:progress_tail=b''
                        for line in lines:
                            marker=b'LF1_CONTINUATION_REVIEWED_BOUNDARY '
                            if line.startswith(marker):
                                try:
                                    row=json.loads(line[len(marker):])
                                    p=row['progress'];elapsed=time.monotonic()-start
                                    steps=p['fresh_training_steps'];sps=steps/elapsed
                                    print('LF1_TRAINING_PROGRESS '+canonical(dict(
                                        progress=p,monitor_elapsed_seconds=elapsed,
                                        measured_session_sps_to_boundary=sps,
                                        estimated_remaining_seconds=(ROLLOUTS-p['completed_rollouts'])*ROWS/sps,
                                        storage=row['storage'],training_metrics=row['training_metrics'])).decode(),flush=True)
                                except (KeyError,ValueError,TypeError,ZeroDivisionError):
                                    # Malformed evidence is still rejected
                                    # by the independent exit reader.
                                    pass
                            elif line.startswith(b'WP5_CONTINUATION_INITIAL_GATE_PASS '):
                                print(line.decode('ascii',errors='replace'),flush=True)
                need(rc==0,'child nonzero exit')
                observe()
                need(not group_alive(),'child process group survives final sample')
            log.flush();os.fsync(log.fileno())
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc)[:1024]
    finally:
        if p is not None:
            # Reap the leader and independently check its own process group.
            # A lingering group (even a zombie-only group) fails closed.
            # This is not a proof about descendants that escaped the session.
            group_quiescent=False
            try:
                if group_alive():
                    if error is None:error='child process group survives leader exit'
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                rc=p.wait(timeout=5.)
                cleanup_deadline=time.monotonic()+2.
                while group_alive() and time.monotonic()<cleanup_deadline:
                    time.sleep(.02)
                group_quiescent=not group_alive()
                if not group_quiescent:cleanup_error='child process group quiescence unproven'
            except BaseException as exc:
                cleanup_error=type(exc).__name__+': '+str(exc)[:1024]
                rc=p.poll()
            finally:
                if p.stdout is not None:p.stdout.close()
            if cleanup_error and error is None:error=cleanup_error
        logs={}
        for name in ('worker.log','resource.jsonl'):
            path=out/name
            if path.exists():
                raw=_stop_log_bytes(path,cap=resource_cap if name=='resource.jsonl' else MANIFEST_CAP)
                logs[name]=dict(bytes=len(raw),sha256=sha(raw))
        # Zero exit is insufficient if final log/reap/hash exceeded deadline.
        if error is None and time.monotonic()>=deadline:
            error='child watchdog: final evidence exceeded deadline'
        report=dict(schema='LF1_HELD_CHILD_RESULT_2',status='STOP' if error else 'CHILD_EXIT_ZERO',
                    worker_rc=rc,error=error,samples=samples,artifacts=logs,
                    group_quiescent=group_quiescent,cleanup_error=cleanup_error,
                    committed=False,runtime_authorized=False)
        write_packet(out/'child_result.json',canonical(report),MANIFEST_CAP)
    return report


def gradient_fixture(jax,jp,types,network,params,normalizer):
    """Deterministic synthetic resource workload, not a rollout or seed sample.

    Nonzero varying obs/actions/rewards and both types of episode boundaries.
    Exactly 1024 x 32; no environment, sampling, reset or optimizer calls.
    """
    def obs(d,offset):
        n=jp.arange(BATCH*UNROLL*d,dtype=jp.int32).reshape(BATCH,UNROLL,d)
        return ((n+offset)%97-48).astype(jp.float32)/jp.float32(97)
    observations={'state':obs(103,0),'privileged_state':obs(216,13)}
    successor={'state':obs(103,1),'privileged_state':obs(216,14)}
    raw=obs(29,7)
    dist=network.parametric_action_distribution
    logits=network.policy_network.apply(normalizer,params.policy,observations)
    old=dist.log_prob(logits,raw)
    i=jp.arange(BATCH*UNROLL,dtype=jp.int32).reshape(BATCH,UNROLL)
    truncated=(i%127==0)
    terminal=(i%113==0)&~truncated
    return types.Transition(observations,dist.postprocess(raw),
        ((i%31)-15).astype(jp.float32)/jp.float32(31),
        (~(terminal|truncated)).astype(jp.float32),successor,
        {'policy_extras':{'raw_action':raw,'log_prob':old},
         'state_extras':{'truncation':truncated.astype(jp.float32)}})


def gradient_gate_proposal():
    """Exact diagnostic scope. No production or numerical approval is implied."""
    return dict(schema='LF1_GRADIENT_REVIEW_GATES_1',shape=[BATCH,UNROLL],
                fixture='SYNTHETIC_RESOURCE_ONLY',backward_cap=1,optimizer_updates=0,
                native_resets=0,integrations=0,committed_training_transitions=0,
                r15_limits=['action_abs','logprob_abs','critic_abs','gae_abs'],
                frozen_weights=True,finite_float32_gradient=True,
                ratio_and_norm='DIAGNOSTIC_ONLY',resource='SAMPLED_ONLY',
                warnings='RETAIN_FOR_REVIEW',retry_allowed=False,production_admission=False)


def gradient_test_inventory(root,log):
    """Match identities, including docstring-bearing tests, to tracked source."""
    import ast,re
    from .native_qualification import git
    expected=[]
    paths=git(root,'ls-tree','-r','--name-only','HEAD','research/locomotion_foundation').decode().splitlines()
    for path in paths:
        p=Path(path)
        if p.parent!=Path('research/locomotion_foundation') or not p.match('test_*.py'):continue
        raw=(Path(root)/p).read_bytes()
        for cls in ast.parse(raw).body:
            if isinstance(cls,ast.ClassDef):
                for f in cls.body:
                    if isinstance(f,ast.FunctionDef) and f.name.startswith('test_'):
                        expected.append((f.name,'research.locomotion_foundation.'+p.stem+'.'+cls.name))
    from .lf1_static_log_parser import passed_tests
    actual=passed_tests(log.decode())
    need(expected and len(set(expected))==len(expected) and sorted(expected)==sorted(actual),
         'gradient exact test identities')
    return len(expected)


def _gradient_remote_head(head,*,continuation=False):
    """Require publication on the fixed project branch, not a local lookalike.

    Repository authorization is scoped to the published marker. This cannot
    independently establish the identity of the human who approved it.
    """
    import subprocess
    from .lf1_p0 import digest
    need(digest(head,40),'gradient published commit')
    need(type(continuation) is bool,'gradient publication scope')
    ref='refs/heads/research/lf1-throughput-storage' if continuation else 'refs/heads/research/iarl-foundation-first'
    url='https://github.com/nguyenbui5701/G1_PAPER_REPRO.git'
    transport={k:os.environ[k] for k in ('HTTPS_PROXY','https_proxy','NO_PROXY','no_proxy') if k in os.environ}
    raw=subprocess.check_output(['/usr/bin/git','-c','http.followRedirects=false',
        'ls-remote','--exit-code','--refs',url,ref],cwd='/',timeout=30,
        env=dict(PATH='/usr/bin:/bin',GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL='/dev/null',
                 GIT_TERMINAL_PROMPT='0',GIT_ALLOW_PROTOCOL='https',**transport))
    need(raw==(head+'\t'+ref+'\n').encode(),'gradient published branch mismatch')


def _gradient_grant_head(root,grant):
    """Classify inactive grants before publication or reservation."""
    from .native_qualification import git
    from .lf1_p0 import digest
    marker=json.loads(grant)
    need(type(marker) is dict and canonical(marker)==grant
         and marker.get('schema')=='LF1_GRADIENT_OWNER_ONCE_1'
         and digest(marker.get('seal_commit'),40),'gradient grant identity')
    parents=git(root,'rev-list','--parents','-n','1','HEAD').decode().split()
    if len(parents)!=2 or parents[1]!=marker['seal_commit']:
        raise RuntimeError('LF1 gradient HELD: historical or inactive Owner grant')
    need(digest(parents[0],40),'gradient HEAD identity')
    return parents[0]


def _gradient_local_grant():
    """Rebuild the exact marker chain locally. Publication is a supervisor gate."""
    from .native_qualification import git,ROOT_BLOB
    root=Path.cwd()
    docs=root/'docs/research_rules'
    try:
        grant=_stop_log_bytes(docs/'LF1_GRADIENT_OWNER_ONCE.json')
        seal=_stop_log_bytes(docs/'LF1_GRADIENT_STATIC_SEAL.json')
    except FileNotFoundError as exc:
        raise RuntimeError('LF1 gradient HELD: no separate seal/Owner grant') from exc
    need(root==Path(__file__).resolve().parents[2] and grant and seal,'gradient source location')
    candidate_head=_gradient_grant_head(root,grant)
    body=json.loads(seal)
    static=body['static']
    plan=gradient_qualification_plan(static['source'],static['tree'],static['static_receipt'])
    parent,head=gradient_git_edges(root,plan,static,body['manifest_sha256'])
    need(head==candidate_head,'gradient HEAD drift')
    need(git(root,'rev-parse',head+':G1_RESEARCH_RULES.md').decode().strip()==ROOT_BLOB,
         'gradient root ABI')
    pin=dict(version=OPTAX_VERSION,python_inventory_sha256=OPTAX_PYTHON_INVENTORY_SHA,
             candidate_sha256=OPTAX_CANDIDATE_SHA,source_identity_matched=True,
             optimizer_updates=0,numerical_approved=False,runtime_authorized=False)
    return plan,dict(static=static,optimizer=pin,edge_head=head,plan_sha256=sha(canonical(plan)),
                     evidence_parent=str(parent),manifest_sha256=body['manifest_sha256'],
                     owner_authority_verified=True,dispatched=False,runtime_authorized=False)


def require_gradient_authority():
    """Verify publication before reserving. Never query the network in CUDA."""
    plan,verified=_gradient_local_grant()
    _gradient_remote_head(verified['edge_head'])
    return plan,verified


def _gradient_live_worker():
    """Only the child which consumed the exclusive worker claim can enter CUDA."""
    root=Path.cwd()
    plan,verified=_gradient_local_grant()
    slot=review_reserved_gradient(root,plan,verified)
    _gradient_process_binding(slot,plan)
    return slot


def _gradient_supervisor_argv():
    import sys
    return [sys.executable,'-B','-c',
            'from research.locomotion_foundation.lf1_p1_transaction import _gradient_supervisor_entry; _gradient_supervisor_entry()']


def _gradient_cmdline(pid,expected):
    """Linux process identity check, independent of stored worker receipts."""
    import sys
    proc=Path('/proc',str(pid))
    need((proc/'exe').samefile(sys.executable) and (proc/'cwd').resolve()==Path.cwd(),
         'gradient executable or working directory')
    command=b''.join(os.fsencode(x)+b'\0' for x in expected)
    with (proc/'cmdline').open('rb') as f:
        need(f.read(len(command)+1)==command,'gradient process command')


def _gradient_static_inputs(parent,plan,count):
    """Find only the exact sealed static capture under its canonical parent."""
    pattern='lf1_p1_gradient_admission_static_'+plan['source'][:12]+'_????????'
    matches=[]
    for path in directory(parent).glob(pattern):
        receipt=directory(path)/'static.receipt'
        if not receipt.exists():continue
        raw=_stop_log_bytes(receipt)
        if sha(raw)==plan['static_receipt']:matches.append((path,raw))
    need(len(matches)==1,'gradient sealed static capture')
    path,receipt=matches[0]
    return dict(log=_stop_log_bytes(path/'static.log'),receipt=receipt,
                manifest_raw=_stop_log_bytes(path/'SHA256SUMS'),expected_count=count)


def _gradient_supervisor_entry():
    plan,local=_gradient_local_grant()
    evidence=_gradient_static_inputs(Path(local['evidence_parent']),plan,local['static']['tests'])
    receipt=supervise_gradient_only(Path.cwd(),plan,**evidence)
    print('LF1_GRADIENT_EXIT_RECEIPT '+canonical(receipt).decode(),flush=True)


def _gradient_process_binding(slot,plan):
    parent=os.getppid()
    need(parent>1 and os.getsid(0)==os.getpid(),'gradient worker session')
    _gradient_cmdline(parent,_gradient_supervisor_argv())
    _gradient_cmdline(os.getpid(),_gradient_argv())
    dispatch=_stop_log_bytes(directory(slot/'monitor')/'dispatch.json')
    need(dispatch==canonical(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=parent,
         argv_sha256=sha(canonical(_gradient_argv())),runtime_authorized=False))
         and _stop_log_bytes(slot/'worker_once.json')==canonical(dict(pid=os.getpid(),
             dispatch=sha(dispatch),plan_sha256=sha(canonical(plan)))),'gradient active worker')
    need({p.name for p in slot.iterdir()}=={'plan.json','claim.json','preflight.json',
         'static','monitor','candidate','worker_once.json'}
         and {p.name for p in (slot/'monitor').iterdir()}=={'worker.log','resource.jsonl','dispatch.json'}
         and not any(directory(slot/'candidate').iterdir()),'gradient worker already started')


def _gradient_feasibility_candidate(api,out):
    """Held synthetic CUDA backward probe; no Adam, no training credit.

    Requires dedicated loader, one-use qualification authority and
    external resource monitor. Python warnings are captured; process/XLA
    stderr remains the supervisor's responsibility. Not a numerical GO.
    """
    slot=_gradient_live_worker()
    need(out==slot/'candidate','gradient bound output')
    import warnings,time
    from .lf1_p1_learner import make_production_network
    jax,jp,np=(api[k] for k in ('jax','jp','np'))
    need(jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1
         and not jax.config.jax_enable_x64,'gradient probe CUDA identity')
    out=directory(out)
    need(not any(out.iterdir()),'gradient probe namespace')
    network=make_production_network(jax,jp,api['networks'],api['stats'])
    # Keys are deterministic synthetic fixture identities, not training seeds.
    params=api['losses'].PPONetworkParams(policy=network.policy_network.init(jax.random.PRNGKey(0)),
                                        value=network.value_network.init(jax.random.PRNGKey(1)))
    normalizer=api['stats'].init_state({k:api['specs'].Array((d,),jp.float32) for k,d in OBS.items()})
    key=jax.random.PRNGKey(2)
    before=pack(jax,np,dict(params=params,normalizer=normalizer))
    weights=write_packet(out/'weights.leaf',before,PACKET_CAP)
    data=gradient_fixture(jax,jp,api['types'],network,params,normalizer)
    jax.block_until_ready(data)
    inputs=write_packet(out/'inputs.leaf',pack(jax,np,dict(data=data,key=key)),PACKET_CAP)
    begin=write_packet(out/'backward_begin.json',canonical(dict(weights=weights,inputs=inputs,
                  shape=[BATCH,UNROLL],fixture='SYNTHETIC_RESOURCE_ONLY')),MANIFEST_CAP)
    start=time.monotonic()
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter('always')
        value,metrics,witness,grad,report=gradient_witness(jax,jp,np,api['losses'],
                                                network,params,normalizer,data,key)
    elapsed=time.monotonic()-start
    need(pack(jax,np,dict(params=params,normalizer=normalizer))==before,
         'gradient probe frozen parameters changed')
    frozen_after=write_packet(out/'weights_after.leaf',pack(jax,np,dict(params=params,normalizer=normalizer)),PACKET_CAP)
    artifacts=dict(weights=weights,inputs=inputs,begin=begin,weights_after=frozen_after)
    for name,packet in [('metrics',dict(loss=value,metrics=metrics)),('witness',witness),
                        ('gradient',dict(params=grad))]:
        artifacts[name]=write_packet(out/(name+'.leaf'),pack(jax,np,packet),PACKET_CAP)
    # Python warning observation is not proof that CUDA/XLA stderr is clean.
    records=[dict(category=x.category.__name__,message=str(x.message)[:2048],
                  filename=str(x.filename)[-512:],line=x.lineno) for x in observed]
    result=dict(schema='LF1_P1_GRADIENT_PROBE_1',fixture='SYNTHETIC_RESOURCE_ONLY',
                shape=[BATCH,UNROLL],artifacts=artifacts,elapsed_seconds=elapsed,
                python_warnings=records,witness_report=report,
                backward_attempts=1,backward_completed=1,optimizer_updates=0,
                native_resets=0,integrations=0,committed_training_transitions=0,
                resource_qualified=False,independent_gradient_origin_verified=False,
                numerical_approved=False,runtime_authorized=False)
    return write_packet(out/'gradient_result.json',canonical(result),MANIFEST_CAP)



def gradient_dependency_inventory(root):
    """Read-only pre-import identity; no GPU, model, optimizer or permission."""
    import sys
    from .source_inventory import native_bootstrap_identity,inventory
    boot=native_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    need(not boot['reasons'],'gradient CUDA bootstrap identity')
    sources=inventory()
    need(not sources['reasons'],'gradient installed source identity')
    return dict(bootstrap=boot,sources=sources,runtime_authorized=False)


def apply_lf1_nvcc_compat(root):
    """Apply the existing LF0-pinned, process-local shim before JAX imports.

    No package files are patched and no GPU, optimizer, or runtime authority
    is acquired by this compatibility preparation.
    """
    import sys
    from types import ModuleType
    from .native_qualification import NVCC_REL,NVCC_SHA
    need(os.environ.get('JAX_PLATFORMS') in ('cpu','cuda') and
         not any(k in sys.modules for k in ('jax','jaxlib','optax')),
         'LF1 NVCC requires fresh explicit backend before JAX/Optax import')
    shim=(Path(root).resolve().parent/NVCC_REL).resolve()
    raw=shim.read_bytes()
    need(sha(raw)==NVCC_SHA,'LF1 NVCC source identity')
    module=ModuleType('lf1_pinned_nvcc_compat')
    module.__file__=str(shim)
    exec(compile(raw,str(shim),'exec'),module.__dict__)
    receipt=module.apply()
    need(type(receipt) is dict and receipt.get('process_memory_only') is True,
         'LF1 NVCC process-only compatibility')
    need(not any(k in sys.modules for k in ('jax','jaxlib','optax')),
         'LF1 NVCC unexpected early import')
    return dict(shim_sha256=NVCC_SHA,receipt=receipt,runtime_authorized=False)


def load_gradient_only(root):
    """Separate held loader; never constructs a native environment or Adam.

    Future qualification authority must be separate from production authority.
    """
    _gradient_live_worker()
    need(root==Path.cwd(),'gradient loader checkout')
    gradient_dependency_inventory(root)
    nvcc=apply_lf1_nvcc_compat(root)
    import jax
    import jax.numpy as jp
    import numpy as np
    from brax.training import types
    from brax.training.acme import running_statistics as stats,specs
    from brax.training.agents.ppo import networks,losses
    need(jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1
         and not jax.config.jax_enable_x64,'gradient loader CUDA identity')
    return dict(jax=jax,jp=jp,np=np,types=types,stats=stats,specs=specs,
                networks=networks,losses=losses,nvcc=nvcc)


def gradient_input_template(jax,types):
    """Independent abstract Transition schema, no policy call or RNG draw."""
    def a(*shape):return jax.ShapeDtypeStruct(shape,'float32')
    def obs():return {k:a(BATCH,UNROLL,d) for k,d in OBS.items()}
    return dict(data=types.Transition(obs(),a(BATCH,UNROLL,29),a(BATCH,UNROLL),
                a(BATCH,UNROLL),obs(),{'policy_extras':{'raw_action':a(BATCH,UNROLL,29),
                'log_prob':a(BATCH,UNROLL)},'state_extras':{'truncation':a(BATCH,UNROLL)}}),
                key=jax.ShapeDtypeStruct((2,),'uint32'))


def _gradient_typed_packet(jax,np,raw,template):
    """Decode using independent template; no device transfer or inference."""
    h,leaves=decode_leaf_packet(np,raw)
    pairs,structure=jax.tree_util.tree_flatten_with_path(template)
    need(h['structure_sha256']==hashlib.sha256(str(structure).encode()).hexdigest(),
         'gradient packet static identity')
    names=[jax.tree_util.keystr(p) for p,_ in pairs]
    need(names==list(leaves),'gradient packet leaf inventory')
    values=[]
    for name,(_,v) in zip(names,pairs):
        x=leaves[name]
        if type(v) is int:
            # Host counters are serialized by leaf_packet using np.asarray.
            expected=np.asarray(v)
            need(expected.dtype.kind in 'iu' and x.shape==expected.shape==()
                 and x.dtype==expected.dtype and x.tobytes()==expected.tobytes(),
                 'gradient packet host counter '+name)
            values.append(v)
        else:
            need(hasattr(v,'shape') and hasattr(v,'dtype') and
                 x.shape==tuple(v.shape) and x.dtype==np.dtype(v.dtype),
                 'gradient packet schema '+name)
            values.append(x)
    return jax.tree_util.tree_unflatten(structure,values)


def gradient_fixture_identity(np,data,key,limits):
    """Independent host reconstruction in lane order. No policy inference."""
    from .lf1_p1 import exact_limits
    exact_limits(limits)
    need(np.array_equal(key,np.array([0,2],np.uint32)) and key.dtype==np.uint32,
         'gradient synthetic loss key')
    rows=BATCH*UNROLL
    def check(x,width,offset,modulus):
        # Require one exact arithmetic representation for the entire tensor.
        # The consumed CUDA archive independently reconstructs all /97 values
        # with reciprocal bits 0x3c28e840; compiler lowering origin is unproven.
        # This is a fixed /97-only representation, not a tolerance or fitted scale.
        need(x.shape==((BATCH,UNROLL,width) if width else (BATCH,UNROLL))
             and x.dtype==np.float32,'gradient synthetic tensor schema')
        period=np.arange(modulus,dtype=np.float32)-np.float32(modulus//2)
        tables={'division':period/np.float32(modulus),
                'reciprocal':period*(np.float32(1)/np.float32(modulus))}
        if modulus==97:
            tables['cuda_observed_reciprocal_97']=period*np.array(
                0x3c28e840,dtype=np.uint32).view(np.float32)
        alive=list(tables)
        values=x.reshape(-1)
        for start in range(0,values.size,65536):
            a=values[start:start+65536]
            ids=(np.arange(a.size,dtype=np.int32)+start+offset)%modulus
            alive=[k for k in alive if np.array_equal(a,tables[k][ids])]
            need(bool(alive),'gradient synthetic sequence')
        return alive[0]
    modes={}
    for k,d,offset in [('state',103,0),('privileged_state',216,13)]:
        modes[k]=check(data.observation[k],d,offset,97)
        modes['next_'+k]=check(data.next_observation[k],d,offset+1,97)
    raw=data.extras['policy_extras']['raw_action']
    modes['raw']=check(raw,29,7,97)
    modes['reward']=check(data.reward,0,0,31)
    delta=float(np.max(np.abs(np.tanh(raw.astype(np.float64))-data.action)))
    need(delta<=limits['action_abs'],'gradient NormalTanh action')
    return dict(rows=rows,arithmetic=modes,action_max_error=delta)


def gradient_forward_review(np,inp,w,weights,limits):
    """Reuse the frozen all-row Actor, Critic and GAE checks for this fixture."""
    data=inp['data']
    identity=gradient_fixture_identity(np,data,inp['key'],limits)
    policy=data.extras['policy_extras']
    behavior=dict(obs=data.observation['state'],raw=policy['raw_action'],delivered=policy['log_prob'])
    gae=dict(obs=data.observation['privileged_state'],last_obs=data.next_observation['privileged_state'][:,-1],
             reward=data.reward,discount=data.discount,truncation=data.extras['state_extras']['truncation'])
    replay=replay_minibatch(np,w,weights,behavior,gae,np.arange(BATCH,dtype=np.int32),limits)
    need(replay['existing_numerical_limits_pass'],'gradient independent forward replay')
    # Identical frozen policy on this synthetic batch, never an updated policy.
    delta=float(np.max(np.abs(w['behavior_logp'].astype(np.float64)-w['target_logp'])))
    need(delta<=limits['logprob_abs'],'gradient same-policy density')
    return dict(fixture=identity,replay=replay,same_policy_max_error=delta,
                backward_arithmetic_verified=False,numerical_approved=False)


def gradient_norm_evidence(np,leaves):
    """Host float64 diagnostics only. No clipping, update or new tolerance."""
    import math
    need(len(leaves)>0,'gradient empty')
    squares=[];nonzero=0;size=0;peak=0.
    for a in leaves:
        need(a.dtype==np.float32 and a.size and np.isfinite(a).all(),'gradient leaf')
        x=a.astype(np.float64)
        squares.append(float(np.sum(x*x,dtype=np.float64)))
        peak=max(peak,float(np.max(np.abs(x))))
        nonzero+=int(np.count_nonzero(a));size+=a.size
    norm=math.sqrt(math.fsum(squares))
    return dict(elements=size,nonzero=nonzero,max_abs=peak,l2_float64=norm,
                exceeds_clip_norm=norm>1.,diagnostic_only=True)


def read_gradient_probe(jax,np,types,out,receipt,weight_template,*,limits=None):
    """Independent CPU packet/schema and input-to-witness checks, not gradient origin.

    weight_template must originate from the pinned network's abstract factory.
    Resource sampling, process exit and Owner authentication are external.
    Never runs a backward, reset or optimizer.
    """
    import math
    out=directory(out)
    m=manifest(out/'gradient_result.json',receipt,MANIFEST_CAP)
    fields={'schema','fixture','shape','artifacts','elapsed_seconds','python_warnings',
            'witness_report','backward_attempts','backward_completed','optimizer_updates',
            'native_resets','integrations','committed_training_transitions','resource_qualified',
            'independent_gradient_origin_verified','numerical_approved','runtime_authorized'}
    need(set(m)==fields and m['schema']=='LF1_P1_GRADIENT_PROBE_1'
         and m['fixture']=='SYNTHETIC_RESOURCE_ONLY' and m['shape']==[BATCH,UNROLL],
         'gradient result schema')
    for k,n in dict(backward_attempts=1,backward_completed=1,optimizer_updates=0,
                    native_resets=0,integrations=0,committed_training_transitions=0).items():
        need(type(m[k]) is int and m[k]==n,'gradient operation count '+k)
    for k in ('resource_qualified','independent_gradient_origin_verified','numerical_approved','runtime_authorized'):
        need(m[k] is False,'gradient claim '+k)
    need(type(m['elapsed_seconds']) in (int,float) and math.isfinite(m['elapsed_seconds'])
         and m['elapsed_seconds']>=0,'gradient elapsed')
    need(type(m['python_warnings']) is list,'gradient warnings')
    for row in m['python_warnings']:
        need(type(row) is dict and set(row)=={'category','message','filename','line'}
             and all(type(row[k]) is str for k in ('category','message','filename'))
             and len(row['message'])<=2048 and len(row['filename'])<=512
             and type(row['line']) is int and row['line']>0,'gradient warning schema')
    a=m['artifacts']
    names=dict(weights='weights.leaf',weights_after='weights_after.leaf',inputs='inputs.leaf',
               begin='backward_begin.json',metrics='metrics.leaf',witness='witness.leaf',gradient='gradient.leaf')
    need(type(a) is dict and set(a)==set(names) and
         {p.name for p in out.iterdir()}==set(names.values())|{'gradient_result.json'},
         'gradient artifact inventory')
    def get(k):return read_packet(out/names[k],a[k],PACKET_CAP)
    begin=manifest(out/names['begin'],a['begin'],MANIFEST_CAP)
    need(begin==dict(weights=a['weights'],inputs=a['inputs'],shape=[BATCH,UNROLL],
                     fixture='SYNTHETIC_RESOURCE_ONLY'),'gradient begin identity')
    need(type(weight_template) is dict and set(weight_template)=={'params','normalizer'},
         'gradient weights template')
    weights=get('weights')
    need(get('weights_after')==weights,'gradient frozen weights byte identity')
    _gradient_typed_packet(jax,np,weights,weight_template)
    gradient=_gradient_typed_packet(jax,np,get('gradient'),dict(params=weight_template['params']))
    norm=gradient_norm_evidence(np,jax.tree_util.tree_leaves(gradient))
    inp=_gradient_typed_packet(jax,np,get('inputs'),gradient_input_template(jax,types))
    data=inp['data']
    i=np.arange(BATCH*UNROLL,dtype=np.int32).reshape(BATCH,UNROLL)
    tr=i%127==0;term=(i%113==0)&~tr
    need(np.array_equal(data.extras['state_extras']['truncation'],tr.astype(np.float32))
         and np.array_equal(data.discount,(~(term|tr)).astype(np.float32)),
         'gradient fixture boundary identity')
    need(np.all(np.abs(data.action)<=1) and np.any(data.reward!=0),'gradient fixture action/reward')
    witness_paths=flat(np,get('witness'))
    w={k[2:-2]:v for k,v in witness_paths.items()}
    need(set(witness_paths)=={"['"+k+"']" for k in w},'gradient witness path identity')
    report=check_witness(np,w,lanes=BATCH,unroll=UNROLL)
    for k,v in dict(rewards=(data.reward*np.float32(PPO['reward_scaling'])).T,truncation=tr.T.astype(np.float32),
                    termination=term.T.astype(np.float32),
                    behavior_logp=data.extras['policy_extras']['log_prob'].T).items():
        need(np.array_equal(w[k],v),'gradient input witness '+k)
    need(canonical(report)==canonical(m['witness_report']),'gradient witness report')
    metrics=flat(np,get('metrics'))
    expected={"['loss']"}|{"['metrics']['"+k+"']" for k in
                            ('total_loss','policy_loss','v_loss','entropy_loss')}
    need(set(metrics)==expected and all(v.shape==() and v.dtype==np.float32 for v in metrics.values())
         and np.array_equal(metrics["['loss']"],metrics["['metrics']['total_loss']"]),
         'gradient metrics schema')
    forward=None if limits is None else gradient_forward_review(np,inp,w,flat(np,weights),limits)
    return dict(artifact_integrity=True,template_schema_verified=True,input_witness_bound=True,
                forward_review=forward,gradient_norm=norm,
                frozen_weights_verified=True,backward_attempts_recorded=1,backward_completed_recorded=1,
                python_warning_count=len(m['python_warnings']),witness_report=report,
                optimizer_updates=0,committed_training_transitions=0,
                resource_qualified=False,independent_gradient_origin_verified=False,
                numerical_approved=False,runtime_authorized=False)



def optimizer_dependency_witness(optax):
    """Inventory actual installed Optax on the pinned CPU host; no optimizer call.

    This is a prospective source/default receipt, not an approved pin. Bind its
    exact version and digest externally before any future production update.
    """
    from importlib import metadata
    version=metadata.version('optax')
    need(type(version) is str and version==optax.__version__,'Optax version identity')
    root=Path(optax.__file__).resolve().parent
    functions={}
    for name in ('adam','scale_by_adam','clip_by_global_norm','chain','scale','apply_updates'):
        fn=getattr(optax,name)
        path=Path(inspect.getfile(inspect.unwrap(fn))).resolve()
        need(path.is_relative_to(root) and path.is_file(),'Optax callable origin '+name)
        raw=path.read_bytes()
        need(0<len(raw)<=PACKET_CAP,'Optax source bound')
        functions[name]=dict(module=fn.__module__,path=path.relative_to(root).as_posix(),
                             sha256=sha(raw),signature=str(inspect.signature(fn)))
    def defaults(name,expected):
        params=inspect.signature(getattr(optax,name)).parameters
        for k,v in expected.items():
            need(k in params and type(params[k].default) is type(v) and
                 params[k].default==v,'Optax default '+name+'.'+k)
        if 'nesterov' in params:
            need(params['nesterov'].default is False,'Optax nesterov default')
    for name in ('adam','scale_by_adam'):
        defaults(name,dict(b1=.9,b2=.999,eps=1e-8,eps_root=0.,mu_dtype=None))
    # A package-wide Python source inventory includes private helpers called
    # indirectly by the public functions. This is not a binary/dependency pin.
    files={}
    for p in sorted(root.rglob('*.py')):
        need(not p.is_symlink() and p.resolve().is_relative_to(root) and p.is_file(),
             'Optax source path')
        need(len(files)<4096 and p.stat().st_size<=PACKET_CAP,'Optax source inventory bound')
        files[p.relative_to(root).as_posix()]=sha(p.read_bytes())
    need(files and all(files[v['path']]==v['sha256'] for v in functions.values()),
         'Optax callable/source inventory identity')
    return dict(schema='LF1_P1_OPTAX_CANDIDATE_1',version=version,functions=functions,
                python_files=files,python_inventory_sha256=sha(canonical(files)),
                defaults=dict(b1=.9,b2=.999,eps=1e-8,eps_root=0.,mu_dtype=None),
                clip_norm=1.,learning_rate=1e-4,optimizer_updates=0,
                source_approved=False,numerical_approved=False,runtime_authorized=False)



# Reviewed actual CPU receipt at 68ed7c59; source pin only, not arithmetic GO.
OPTAX_VERSION='0.2.4'
OPTAX_PYTHON_INVENTORY_SHA='63c1bda9d47614ef8be86d9eee04d0acbe9078a1c88def89053ce36acdd45673'
OPTAX_CANDIDATE_SHA='5bf60e9e835c7f0076e382bee91c383a3d400d8bb333b23dcbad6b087143a09a'


def verify_optimizer_candidate(candidate):
    """Exact source/default receipt pin, independent of candidate PASS claims."""
    need(type(candidate) is dict and candidate.get('version')==OPTAX_VERSION
         and candidate.get('python_inventory_sha256')==OPTAX_PYTHON_INVENTORY_SHA,
         'Optax pinned version/inventory')
    files=candidate.get('python_files')
    need(type(files) is dict and len(files)==116 and
         sha(canonical(files))==OPTAX_PYTHON_INVENTORY_SHA,'Optax pinned source map')
    need(sha(canonical(candidate))==OPTAX_CANDIDATE_SHA,'Optax exact receipt identity')
    return dict(version=OPTAX_VERSION,python_inventory_sha256=OPTAX_PYTHON_INVENTORY_SHA,
                candidate_sha256=OPTAX_CANDIDATE_SHA,source_identity_matched=True,
                optimizer_updates=0,numerical_approved=False,runtime_authorized=False)


def verify_optimizer_static_log(log):
    """Independent binding of actual Optax inventory in complete static log."""
    need(type(log) is bytes and 0<len(log)<=MANIFEST_CAP,'Optax log bounds')
    tag=b'LF1_OPTAX_CANDIDATE '
    rows=[row[len(tag):] for row in log.splitlines() if row.startswith(tag)]
    need(len(rows)==1,'Optax candidate marker')
    candidate=json.loads(rows[0])
    need(canonical(candidate)==rows[0],'Optax canonical receipt')
    return verify_optimizer_candidate(candidate)


def bind_installed_optimizer(optax):
    """Repeat actual source/default inventory on installed package before use."""
    return verify_optimizer_candidate(optimizer_dependency_witness(optax))


def gradient_resource_reader(raw,contract,*,wp5=False,pilot_plan=None):
    """Independent sampled-memory evidence; never an instantaneous peak proof.

    The child monitor includes pre-launch and final samples. Only the sampled
    values and ordering are checked here, not interval completeness or origin.
    """
    import math
    from .native_qualification import validate_contract
    from .lf1_p0 import budget
    c=validate_contract(contract)
    res=budget(1)['resources']
    need(type(wp5) is bool,'resource reader scope')
    deadline=res['rollout_deadline_seconds']
    if wp5:
        from .lf1_r4_candidate import wp5_contract
        deadline=wp5_contract()['deadline_seconds']
    cap=res['log_bytes']
    if pilot_plan is not None and pilot_plan.get('scope')=='LF1_WP5_TRAINED_PARENT_CONTINUATION_1':
        from .lf1_r4_candidate import wp5_contract
        need(pilot_plan==wp5_contract(continuation=True),'WP5 continuation resource reader contract')
        deadline=pilot_plan['deadline_seconds'];cap=pilot_plan['monitor_resource_bytes']
    need(type(raw) is bytes and 0<len(raw)<=cap and raw.endswith(b'\n'),
         'gradient resource evidence bound')
    elapsed=[];used=[];host=[]
    for line in raw.splitlines():
        need(0<len(line)<=65536,'gradient sample bound')
        row=json.loads(line)
        need(type(row) is dict and set(row)=={'elapsed','sample'} and
             canonical(row)==line,'gradient sample schema')
        t=row['elapsed'];s=row['sample']
        need(type(t) in (int,float) and math.isfinite(t) and 0<=t<deadline
             and (not elapsed or t>elapsed[-1]),'gradient sample clock')
        if pilot_plan is not None:
            need(set(s)=={'gpu','available_ram_bytes','free_bytes','allocated_bytes','serialized_bytes'}
                 and all(type(s[k]) is int for k in ('available_ram_bytes','free_bytes','allocated_bytes','serialized_bytes'))
                 and s['available_ram_bytes']>=pilot_plan['minimum_available_ram_bytes']
                 and s['free_bytes']>=pilot_plan['reserve_bytes']
                 and 0<=min(s['allocated_bytes'],s['serialized_bytes'])
                 <=max(s['allocated_bytes'],s['serialized_bytes'])<pilot_plan['attempt_bytes'],
                 'WP5 pilot sampled host resources')
            host.append(s)
            s=s['gpu']
        need(type(s) is dict and set(s)=={'uuid','total_mib','used_mib'}
             and s['uuid']==c['resources']['gpu_uuid']
             and type(s['total_mib']) is int and s['total_mib']==res['gpu_total_mib']
             and type(s['used_mib']) is int and 0<=s['used_mib']<res['gpu_used_mib_exclusive'],
             'gradient GPU sample identity/limit')
        elapsed.append(t);used.append(s['used_mib'])
    need(len(elapsed)>=2,'gradient resource endpoint samples')
    pilot={}
    if host:
        pilot=dict(min_available_ram_bytes=min(s['available_ram_bytes'] for s in host),
            min_free_bytes=min(s['free_bytes'] for s in host),
            peak_allocated_bytes=max(s['allocated_bytes'] for s in host),
            peak_serialized_bytes=max(s['serialized_bytes'] for s in host))
    return dict(samples=len(used),sampled_peak_mib=max(used),first_elapsed=elapsed[0],
                last_elapsed=elapsed[-1],max_sample_gap_seconds=max(b-a for a,b in zip(elapsed,elapsed[1:])),
                log_sha256=sha(raw),sample_limits_verified=True,instantaneous_peak_verified=False,
                interval_completeness_verified=False,resource_qualified=False,runtime_authorized=False,**pilot)


def gradient_stop_accounting(parent,plan):
    """Conservative read-only STOP reconciliation, even before BEGIN.

    Existing stable namespace consumes one reservation. Missing result is
    unknown actual completion, not zero. Call only after worker quiescence.
    """
    claim=_gradient_claim(plan)
    root=directory(directory(parent)/('lf1_gradient_'+plan['lineage']))
    evidence={};errors={}
    def read(path,name):
        try:
            raw=_stop_log_bytes(path)
            evidence[name]=dict(bytes=len(raw),sha256=sha(raw))
            return raw
        except (OSError,ValueError) as exc:
            evidence[name]=None;errors[name]=type(exc).__name__;return None
    if read(root/'plan.json','plan')!=canonical(plan):errors['plan']='identity'
    if read(root/'claim.json','claim')!=canonical(claim):errors['claim']='identity'
    begin=None;result=None
    try:
        candidate=directory(root/'candidate')
        begin=read(candidate/'backward_begin.json','begin')
        result=read(candidate/'gradient_result.json','result')
    except (OSError,ValueError) as exc:
        errors['candidate']=type(exc).__name__
    return dict(schema='LF1_P1_GRADIENT_STOP_1',plan_sha256=sha(canonical(plan)),
                reserved_backward=1,begin_bytes_present=begin is not None,
                result_bytes_present=result is not None,actual_backward_completed=None,
                artifacts=evidence,errors=errors,retry_allowed=False,
                committed_training_transitions=0,resource_qualified=False,
                numerical_approved=False,runtime_authorized=False)


def gradient_qualification_plan(source,tree,static_receipt):
    """Separate one-backward namespace, independent of training lineage.

    Scope is a held proposal; fixed identity across source revisions prevents
    retry under the same canonical root. No new runtime permission.
    """
    from .lf1_p0 import digest,LF0_CONTRACT,budget
    need(digest(source,40) and digest(tree,40) and digest(static_receipt),
         'gradient qualification identity')
    lineage=sha(canonical(dict(domain='LF1/gradient-only/1',contract=LF0_CONTRACT,
                               shape=[BATCH,UNROLL])))
    return dict(schema='LF1_P1_GRADIENT_QUALIFICATION_HELD_1',lineage=lineage,
                source=source,tree=tree,static_receipt=static_receipt,contract=LF0_CONTRACT,
                shape=[BATCH,UNROLL],backward_cap=1,optimizer_updates=0,
                native_resets=0,integrations=0,resources=budget(1)['resources'],
                numerical_approved=False,runtime_authorized=False)


def _gradient_claim(plan):
    need(type(plan) is dict and canonical(plan)==canonical(gradient_qualification_plan(
        plan['source'],plan['tree'],plan['static_receipt'])),'gradient plan identity')
    return dict(schema='LF1_P1_GRADIENT_CLAIM_HELD_1',plan_sha256=sha(canonical(plan)),
                reserved_backward=1,optimizer_updates=0,native_resets=0,integrations=0,
                runtime_authorized=False)


def verify_gradient_static(log):
    pin=verify_optimizer_static_log(log)
    for tag,value in [(b'LF1_OPTAX_PIN_MATCH ',pin),
                      (b'LF1_OPTAX_CPU_PIN_PASS ',dict(backend='cpu',jax='0.4.35',jaxlib='0.4.35'))]:
        need([x for x in log.splitlines() if x.startswith(tag)]==[tag+canonical(value)],
             'gradient static pin marker')
    return pin


def gradient_git_edges(root,plan,static,manifest_sha256):
    """Check content and ancestry only. Local Git cannot prove Owner consent."""
    from .native_qualification import git
    _gradient_claim(plan)
    def rev(ref):return git(root,'rev-parse','--verify',ref).decode().strip()
    head=rev('HEAD')
    seal=rev(head+'^')
    source=plan['source']
    need(rev(source+'^{tree}')==plan['tree'],'gradient source tree')
    body=dict(schema='LF1_GRADIENT_SEAL_1',plan_sha256=sha(canonical(plan)),
              static=static,manifest_sha256=manifest_sha256,optax_sha256=OPTAX_CANDIDATE_SHA)
    grant=dict(schema='LF1_GRADIENT_OWNER_ONCE_1',seal_commit=seal,
               gates_sha256=sha(canonical(gradient_gate_proposal())),
               seal_sha256=sha(canonical(body)),plan_sha256=sha(canonical(plan)),
               scope='SYNTHETIC_RESOURCE_ONLY',backward_cap=1,optimizer_updates=0,
               integrations=0,native_resets=0,production_admission=False)
    for parent,child,name,value in [(source,seal,'STATIC_SEAL',body),(seal,head,'OWNER_ONCE',grant)]:
        path='docs/research_rules/LF1_GRADIENT_'+name+'.json'
        need(git(root,'rev-list','--parents','-n','1',child).decode().split()==[child,parent]
             and git(root,'diff','--no-renames','--name-status',parent,child,'--')==
             ('A\t'+path+'\n').encode(),'gradient exclusive Git edge')
        need(git(root,'ls-tree',child,'--',path).startswith(b'100644 blob ')
             and git(root,'show',child+':'+path)==canonical(value)
             and _stop_log_bytes(Path(root)/path)==canonical(value),'gradient Git evidence')
    checkout=fresh_stage_plan(head,rev(head+'^{tree}'),plan['static_receipt'])
    return canonical_evidence_parent(root,checkout),head


def _gradient_static_review(root,plan,*,log,receipt,manifest_raw,expected_count,
                                  inspect_edges=False):
    """Read-only qualification preflight, never consumes production lineage."""
    _gradient_claim(plan)
    need(type(manifest_raw) is bytes and manifest_raw==
         (sha(log)+'  static.log\n'+sha(receipt)+'  static.receipt\n').encode(),
         'gradient static manifest')
    fresh=fresh_stage_plan(plan['source'],plan['tree'],plan['static_receipt'])
    static=verify_static_identity(log,receipt,fresh,expected_count)
    pin=verify_gradient_static(log)
    if inspect_edges:
        need(gradient_test_inventory(root,log)==expected_count,'gradient source test count')
        parent,head=gradient_git_edges(root,plan,static,sha(manifest_raw))
    else:
        parent,head=canonical_evidence_parent(root,fresh),None
    return dict(static=static,optimizer=pin,edge_head=head,plan_sha256=sha(canonical(plan)),evidence_parent=str(parent),
                manifest_sha256=sha(manifest_raw),owner_authority_verified=False,
                dispatched=False,runtime_authorized=False)


def gradient_supervisor_preflight(root,plan,**evidence):
    """Before reservation the stable lineage must be completely absent."""
    report=_gradient_static_review(root,plan,**evidence)
    parent=Path(report['evidence_parent'])
    slot=parent/('lf1_gradient_'+plan['lineage'])
    try:slot.lstat()
    except FileNotFoundError:pass
    else:raise ValueError('gradient lineage already reserved')
    return report


def review_reserved_gradient(root,plan,verified):
    """After reservation re-read the sealed static bytes and recorded claim.

    The caller must independently authenticate verified. Disk flags never
    grant authority. This path cannot reserve, dispatch or retry a worker.
    """
    claim=_gradient_claim(plan)
    slot=directory(directory(Path(root)/'m463_runs')/('lf1_gradient_'+plan['lineage']))
    need(_stop_log_bytes(slot/'plan.json')==canonical(plan)
         and _stop_log_bytes(slot/'claim.json')==canonical(claim)
         and _stop_log_bytes(slot/'preflight.json')==canonical(verified),'gradient reserved identity')
    static=directory(slot/'static')
    need({p.name for p in static.iterdir()}=={'static.log','static.receipt','SHA256SUMS'},
         'gradient reserved static inventory')
    report=_gradient_static_review(root,plan,log=_stop_log_bytes(static/'static.log'),
            receipt=_stop_log_bytes(static/'static.receipt'),manifest_raw=_stop_log_bytes(static/'SHA256SUMS'),
            expected_count=verified['static']['tests'],inspect_edges=True)
    need(report['evidence_parent']==str(slot.parent) and
         canonical(verified)==canonical(dict(report,owner_authority_verified=True)),
         'gradient reserved preflight drift')
    return slot


def _persist_gradient_static(slot,evidence):
    static=_exclusive_directory(directory(slot)/'static')
    for name,key in [('static.log','log'),('static.receipt','receipt'),('SHA256SUMS','manifest_raw')]:
        write_packet(static/name,evidence[key],MANIFEST_CAP)


def reserve_gradient_qualification(parent,plan):
    """Exclusive reservation primitive. Supervisor checks the published grant first.

    Existence consumes the whole backward cap even on interrupted writes.
    Never creates or modifies the production-stage directory.
    """
    claim=_gradient_claim(plan)
    root=_exclusive_directory(directory(parent)/('lf1_gradient_'+plan['lineage']))
    pr=write_packet(root/'plan.json',canonical(plan),MANIFEST_CAP)
    cr=write_packet(root/'claim.json',canonical(claim),MANIFEST_CAP)
    candidate=_exclusive_directory(root/'candidate')
    need(manifest(root/'plan.json',pr,MANIFEST_CAP)==plan and
         manifest(root/'claim.json',cr,MANIFEST_CAP)==claim,'gradient claim readback')
    return candidate,pr,cr


def gradient_warning_attribution(raw):
    """Bounded merged process-log diagnostics; never claims warning-free GPU.

    Preserve exact log hash; classify lines, not inferred causes. The existing
    child monitor merges stderr/stdout so stream origin is not proven.
    """
    import re
    need(type(raw) is bytes and len(raw)<=MANIFEST_CAP,'gradient log bound')
    matches=[]
    categories={'overflow':0,'nonfinite':0,'resource':0,'warning':0}
    for i,line in enumerate(raw.decode('utf-8',errors='replace').splitlines(),1):
        tags=[]
        for name,pattern in (
            ('overflow',r'overflow|underflow'),
            ('nonfinite',r'non.?finite|\bnan\b|\binfinity\b'),
            ('resource',r'out of memory|resource_exhausted|cuda_error_out_of_memory'),
            ('warning',r'warning|\bW\d{4}\b')):
            if re.search(pattern,line,re.I):
                categories[name]+=1;tags.append(name)
        if tags and len(matches)<64:
            matches.append(dict(line=i,tags=tags,text=line[:2048]))
    return dict(log_sha256=sha(raw),log_bytes=len(raw),categories=categories,
                first_matches=matches,stream='MERGED_STDOUT_STDERR',
                warning_origin_verified=False,resource_qualified=False,
                runtime_authorized=False)


def read_gradient_monitor(out,argv,contract,dispatch_sha,child_sha,*,wp5=False,pilot_plan=None):
    """Rebuild a zero-exit report from independently bound process files."""
    out=directory(out)
    need({p.name for p in out.iterdir()}=={'dispatch.json','worker.log','resource.jsonl',
         'child_result.json'},'gradient process inventory')
    dispatch=_stop_log_bytes(out/'dispatch.json')
    d=json.loads(dispatch)
    need(sha(dispatch)==dispatch_sha and type(d['supervisor_pid']) is int and d['supervisor_pid']>0
         and dispatch==canonical(dict(schema='LF1_HELD_CHILD_1',argv_sha256=sha(canonical(argv)),
         supervisor_pid=d['supervisor_pid'],runtime_authorized=False)),'gradient dispatch identity')
    artifacts={}
    for name in ('resource.jsonl','worker.log'):
        cap=(pilot_plan.get('monitor_resource_bytes',MANIFEST_CAP) if pilot_plan is not None and name=='resource.jsonl' else MANIFEST_CAP)
        raw=_stop_log_bytes(out/name,cap=cap)
        artifacts[name]=dict(bytes=len(raw),sha256=sha(raw))
        if name=='resource.jsonl':resources=gradient_resource_reader(raw,contract,wp5=wp5,pilot_plan=pilot_plan)
        else:warnings=gradient_warning_attribution(raw)
    child=_stop_log_bytes(out/'child_result.json')
    need(sha(child)==child_sha and child==canonical(dict(schema='LF1_HELD_CHILD_RESULT_2',
         status='CHILD_EXIT_ZERO',worker_rc=0,error=None,samples=resources['samples'],
         artifacts=artifacts,group_quiescent=True,cleanup_error=None,committed=False,
         runtime_authorized=False)),'gradient child exit/evidence')
    return dict(dispatch_sha256=dispatch_sha,child_sha256=child_sha,resources=resources,
                warnings=warnings,runtime_authorized=False)


def gradient_terminal_candidate(parent,plan,argv,contract,api,exit_receipt):
    """Post-exit CPU review only. Never import CUDA or run another backward."""
    from .lf1_p1_learner import make_production_network,scientific_parameter_template
    claim=_gradient_claim(plan)
    slot=directory(directory(parent)/('lf1_gradient_'+plan['lineage']))
    need(_stop_log_bytes(slot/'claim.json')==canonical(claim)
         and _stop_log_bytes(slot/'plan.json')==canonical(plan),'gradient terminal plan')
    worker=_stop_log_bytes(slot/'worker_once.json')
    pid=json.loads(worker)['pid']
    need(type(pid) is int and pid>0 and worker==canonical(dict(pid=pid,
         dispatch=sha(_stop_log_bytes(directory(slot/'monitor')/'dispatch.json')),
         plan_sha256=claim['plan_sha256'])),'gradient worker identity')
    record=read_packet(slot/'exit.json',exit_receipt,MANIFEST_CAP)
    ex=json.loads(record)
    need(set(ex)=={'plan_sha256','dispatch','child','result','worker','preflight'}
         and ex['worker']==sha(worker) and ex['preflight']==sha(_stop_log_bytes(slot/'preflight.json'))
         and record==canonical(ex)
         and ex['plan_sha256']==claim['plan_sha256'],'gradient exit identity')
    monitor=read_gradient_monitor(slot/'monitor',argv,contract,ex['dispatch'],ex['child'])
    jax,jp=api['jax'],api['jp']
    need(jax.default_backend()=='cpu' and not jax.config.jax_enable_x64,'gradient reader CPU only')
    net=make_production_network(jax,jp,api['networks'],api['stats'])
    template=scientific_parameter_template(jax,jp,net,api['losses'],api['stats'],api['specs'])
    probe=read_gradient_probe(jax,api['np'],api['types'],slot/'candidate',ex['result'],template,limits=contract['limits'])
    need(probe.get('forward_review') is not None,'gradient forward review missing')
    return dict(schema='LF1_GRADIENT_REVIEW_1',exit_sha256=sha(record),monitor=monitor,
                probe=probe,review_required=True,retry_allowed=False,resource_qualified=False,
                numerical_approved=False,runtime_authorized=False,committed_training_transitions=0)


def review_gradient_exit(root,exit_receipt):
    """Fresh pinned CPU process only. No reservation, worker or gradient call."""
    import sys
    from .source_inventory import host_bootstrap_identity,inventory
    from .native_qualification import CONTRACT,validate_contract
    plan,verified=require_gradient_authority()
    slot=review_reserved_gradient(root,plan,verified)
    need({p.name for p in slot.iterdir()}=={'plan.json','claim.json','preflight.json',
         'static','monitor','candidate','worker_once.json','exit.json'},'gradient exit inventory')
    need(read_packet(slot/'exit.json',exit_receipt,MANIFEST_CAP),'gradient external exit receipt')
    boot=host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    need(not boot['reasons'] and not inventory()['reasons'],'gradient CPU reader dependencies')
    contract=validate_contract(json.loads((Path(root)/CONTRACT).read_bytes()))
    nvcc=apply_lf1_nvcc_compat(root)
    import jax,jaxlib,optax
    need(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu'
         and not jax.config.jax_enable_x64,'gradient pinned CPU review')
    need(canonical(bind_installed_optimizer(optax))==canonical(verified['optimizer']),
         'gradient CPU optimizer drift')
    import numpy as np
    import jax.numpy as jp
    from brax.training import types
    from brax.training.acme import running_statistics as stats,specs
    from brax.training.agents.ppo import networks,losses
    api=dict(jax=jax,jp=jp,np=np,types=types,stats=stats,specs=specs,networks=networks,losses=losses)
    review=gradient_terminal_candidate(slot.parent,plan,_gradient_argv(),contract,api,exit_receipt)
    need(review_reserved_gradient(root,plan,verified)==slot,'gradient source drift after review')
    return dict(review,plan_sha256=verified['plan_sha256'],edge_head=verified['edge_head'],
                static_receipt=plan['static_receipt'],nvcc_sha256=nvcc['shim_sha256'])


def _gradient_worker():
    """Reserved worker route. No path or Python payload supplied by the caller."""
    import ctypes,signal
    root=Path.cwd()
    plan,evidence=_gradient_local_grant()
    parent=os.getppid()
    _gradient_cmdline(parent,_gradient_supervisor_argv())
    _gradient_cmdline(os.getpid(),_gradient_argv())
    need(parent>1 and ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0
         and os.getppid()==parent,'gradient parent death guard')
    claim=_gradient_claim(plan)
    slot=review_reserved_gradient(root,plan,evidence)
    need({p.name for p in slot.iterdir()}=={'plan.json','claim.json','preflight.json',
         'static','monitor','candidate'} and not any(directory(slot/'candidate').iterdir()),
         'gradient worker already consumed or incomplete')
    dispatch=_stop_log_bytes(directory(slot/'monitor')/'dispatch.json')
    need(dispatch==canonical(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=os.getppid(),
         argv_sha256=sha(canonical(_gradient_argv())),runtime_authorized=False)),
         'gradient worker parent')
    write_packet(slot/'worker_once.json',canonical(dict(pid=os.getpid(),dispatch=sha(dispatch),
                 plan_sha256=claim['plan_sha256'])),MANIFEST_CAP)
    return _gradient_feasibility_candidate(load_gradient_only(root),directory(slot/'candidate'))


def _gradient_argv():
    import sys
    return [sys.executable,'-B','-c',
            'from research.locomotion_foundation.lf1_p1_transaction import _gradient_worker; _gradient_worker()']


def supervise_gradient_only(root,plan=None,**evidence):
    """Held orchestration. Never accept an external command, sampler or grant flag."""
    from .native_qualification import CONTRACT,validate_contract
    approved,verified=require_gradient_authority()
    _gradient_cmdline(os.getpid(),_gradient_supervisor_argv())
    need(Path(root)==Path.cwd(),'gradient supervisor checkout')
    pre=gradient_supervisor_preflight(root,plan,inspect_edges=True,**evidence)
    need(canonical(plan)==canonical(approved) and verified.get('owner_authority_verified') is True
         and canonical(verified)==canonical(dict(pre,owner_authority_verified=True)),
         'gradient Owner authentication absent')
    gradient_dependency_inventory(root)
    contract=validate_contract(json.loads((Path(root)/CONTRACT).read_bytes()))
    parent=Path(pre['evidence_parent'])
    candidate,_,_=reserve_gradient_qualification(parent,plan)
    slot=candidate.parent
    monitor=_exclusive_directory(slot/'monitor')
    write_packet(slot/'preflight.json',canonical(verified),MANIFEST_CAP)
    _persist_gradient_static(slot,evidence)
    review_reserved_gradient(root,plan,verified)
    argv=_gradient_argv()
    res=plan['resources']
    child=_run_monitored_child(monitor,argv,cwd=root,environ=dict(os.environ),
          sample=lambda:production_gpu_sample(contract),deadline_seconds=res['rollout_deadline_seconds'],
          interval_seconds=res['sample_interval_seconds'],log_cap=res['log_bytes'])
    need(child['group_quiescent'] is True or (child['group_quiescent'] is None and
         child['worker_rc'] is None and child['status']=='STOP'),'gradient quiescence unproven')
    if child['status']!='CHILD_EXIT_ZERO':
        write_packet(slot/'stop.json',canonical(gradient_stop_accounting(parent,plan)),MANIFEST_CAP)
        raise ValueError('gradient worker STOP')
    review_reserved_gradient(root,plan,verified)
    raw=_stop_log_bytes(candidate/'gradient_result.json')
    exit_record=dict(plan_sha256=pre['plan_sha256'],child=sha(canonical(child)),
                     worker=sha(_stop_log_bytes(slot/'worker_once.json')),preflight=sha(canonical(verified)),
                     dispatch=sha(_stop_log_bytes(monitor/'dispatch.json')),
                     result=dict(bytes=len(raw),sha256=sha(raw)))
    read_gradient_monitor(monitor,argv,contract,exit_record['dispatch'],exit_record['child'])
    return write_packet(slot/'exit.json',canonical(exit_record),MANIFEST_CAP)


def production_gpu_sample(contract):
    """Exact inherited UUID, LF1 frozen memory cap, no occupancy check."""
    from .native_qualification import validate_contract,gpu_sample
    from .lf1_p0 import budget
    c=validate_contract(contract)
    res=budget(1)['resources']
    return gpu_sample(dict(gpu_uuid=c['resources']['gpu_uuid'],
        gpu_total_mib=res['gpu_total_mib'],gpu_used_mib_exclusive=res['gpu_used_mib_exclusive']))


# Separate production-shape native diagnostic. No production authority or SGD.
def wp5_learner_probe(np,limits):
    """Full-shape distinct synthetic rows, independent closed-form gradient.

    Zero hidden weights intentionally isolate the final bias derivative.
    Not native FP32 gradient/Adam parity and not fresh on-policy experience.
    Time both fused reference passes required by the bounded transaction.
    """
    import time
    n,u=BATCH,UNROLL
    shape=(n,u)
    ids=np.arange(n*u,dtype=np.float64).reshape(shape)
    obs=np.broadcast_to((ids/(n*u)).astype(np.float32)[...,None],shape+(103,)).copy()
    privileged=np.broadcast_to(((ids+1)/(n*u)).astype(np.float32)[...,None],shape+(216,)).copy()
    raw=(.2*np.sin(ids[...,None]*.017+np.arange(29)*.13)).astype(np.float32)
    weights={};gradient={}
    for branch,q,sizes in (('policy','state',(103,512,256,64,58)),
                           ('value','privileged_state',(216,256,256,256,256,1))):
        weights["['normalizer'].mean['"+q+"']"]=np.zeros(sizes[0],np.float32)
        weights["['normalizer'].std['"+q+"']"]=np.ones(sizes[0],np.float32)
        for i,(a,b) in enumerate(zip(sizes,sizes[1:])):
            k="['params']."+branch+"['params']['hidden_"+str(i)+"']"
            for suffix,size in (("['kernel']",(a,b)),("['bias']",(b,))):
                weights[k+suffix]=np.zeros(size,np.float32)
                gradient[k+suffix]=np.zeros(size,np.float32)
    sigma=np.log(2.)+.001
    z=raw.astype(np.float64)
    logp=np.sum(-.5*(z/sigma)**2-.5*np.log(2*np.pi)-np.log(sigma)
                -2*(np.log(2.)-z-np.logaddexp(0.,-2*z)),axis=-1)
    old=logp.astype(np.float32)
    reward=(.2*np.sin(ids*.031)).astype(np.float32)
    discount=np.ones(shape,np.float32);tr=np.zeros(shape,np.float32)
    discount[::3,-1]=0;discount[1::3,-1]=0;tr[1::3,-1]=1
    term=(1-discount)*(1-tr)
    # Zero critic, independently evaluate GAE as finite sums of future deltas.
    delta=reward.astype(np.float64)*.1*(1-tr)
    vs=np.zeros(shape,np.float64)
    for i in range(u):
        carry=np.ones(n,np.float64)
        for j in range(i,u):
            vs[:,i]+=carry*delta[:,j]
            carry*=.98*.95*(1-term[:,j])*(1-tr[:,j])
    adv=(reward.astype(np.float64)*.1+.98*(1-term)*np.concatenate(
          (vs[:,1:],np.zeros((n,1))),axis=1))*(1-tr)
    vs=vs.astype(np.float32);adv=adv.astype(np.float32)
    a=adv.astype(np.float64);a=(a-a.mean())/(a.std()+1e-8)
    ratio=np.exp(logp-old.astype(np.float64))
    jac=np.concatenate((z/sigma**2,.5*(z*z/sigma**3-1/sigma)),axis=-1)
    gradient["['params'].policy['params']['hidden_3']['bias']"]=(
        np.sum((-a*ratio/(n*u))[...,None]*jac,axis=(0,1))).astype(np.float32)
    gradient["['params'].value['params']['hidden_4']['bias']"]=np.array(
        [-.5*vs.astype(np.float64).mean()],np.float32)
    behavior=dict(obs=obs,raw=raw,delivered=old)
    gae=dict(obs=privileged,last_obs=privileged[:,-1].copy(),reward=reward,
             discount=discount,truncation=tr)
    witness=dict(logits=np.zeros((u,n,58),np.float32),baseline=np.zeros((u,n),np.float32),
        bootstrap=np.zeros(n,np.float32),target_logp=old.T.copy(),behavior_logp=old.T.copy(),
        vs=vs.T.copy(),raw_advantages=adv.T.copy(),advantages=a.astype(np.float32).T.copy(),
        ratio=np.ones((u,n),np.float32),rewards=(reward*np.float32(.1)).T.copy(),
        truncation=tr.T.copy(),termination=term.T.copy())
    # Construct an independent first-step, zero-moment Adam fixture on the
    # same parameter inventory; no call to Optax or the runtime optimizer.
    prefix="['optimizer'][1][0]";counter=prefix+'.count'
    before={k:v for k,v in weights.items() if k.startswith("['params']")}
    after={};updates={}
    before[counter]=np.array(0,np.int32);after[counter]=np.array(1,np.int32)
    norm=np.sqrt(sum(float(np.sum(g.astype(np.float64)**2)) for g in gradient.values()))
    scale=min(1.,1./norm) if norm else 1.
    for k,g in gradient.items():
        suffix=k[len("['params']"):]
        mk,vk=prefix+'.mu'+suffix,prefix+'.nu'+suffix
        before[mk]=np.zeros_like(g);before[vk]=np.zeros_like(g)
        v=g.astype(np.float64)*scale
        after[mk]=(.1*v).astype(np.float32);after[vk]=(.001*v*v).astype(np.float32)
        updates[k]=(-1e-4*v/(np.abs(v)+1e-8)).astype(np.float32)
        after[k]=(before[k]+updates[k]).astype(np.float32)
    policy=-float(a.mean());value=.25*float(np.mean(vs.astype(np.float64)**2))
    metrics={"['metrics']['"+k+"']":np.array(v,np.float32) for k,v in
             dict(policy_loss=policy,v_loss=value,entropy_loss=0.,total_loss=policy+value).items()}
    indices=np.arange(n,dtype=np.int32)
    start=time.perf_counter_ns()
    legacy=replay_minibatch(np,witness,weights,behavior,gae,indices,limits)
    legacy_ns=time.perf_counter_ns()-start
    need(legacy['existing_numerical_limits_pass'],'WP5 synthetic forward reference')
    elapsed=[];reports=[]
    for _ in range(2):
        start=time.perf_counter_ns()
        fused=replay_minibatch(np,witness,weights,behavior,gae,indices,limits,gradient=gradient)
        ref=fused['gradient_reference']
        adam=adam_reference(np,before,after,gradient,updates,wp5=True)
        loss=loss_reference(np,witness,metrics)
        gate=wp5_learning_gate(np,ref,adam=adam,loss=loss)
        elapsed.append(time.perf_counter_ns()-start)
        need(all(gate[k] is True for k in ('gradient_proposal_pass','adam_proposal_pass','loss_proposal_pass'))
             and fused['existing_numerical_limits_pass']
             and fused['gae']==legacy['gae']
             and abs(fused['actor_max_error']-legacy['actor_max_error'])<1e-10,
             'WP5 synthetic full-shape fused parity')
        reports.append(ref['comparison']['max_abs_error'])
    return dict(rule='WP5_DISTINCT_SYNTHETIC_FINAL_BIAS_V1',rows=n*u,
        distinct_observation_rows=n*u,gradient_elements=457979,gradient_leaves=18,
        legacy_ns=legacy_ns,fused_ns=elapsed,max_gradient_abs_error=max(reports),
        forward_parity=True,gradient_proposal_pass=True,adam_proposal_pass=True,loss_proposal_pass=True,
        native_backward_calls=0,native_optimizer_updates=0,resource_qualified=False,runtime_authorized=False)


def wp5_learner_abstract(jax,jp,optax,stats,losses,network,types,specs,*,pilot_held=False):
    """Production shape learner ABI only: trace existing normalizer/GAE/loss/Adam.

    Uses the actual pinned network/optimizer factories; no numerical rollout,
    backward execution, parameter update, training transition or authority.
    Caller must supply admitted installed dependencies; this is not a worker.
    """
    need(type(pilot_held) is bool,'WP5 held learner shape scope')
    lanes,batch=LANES,BATCH
    if pilot_held:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract(pilot_held=True)
        lanes,batch=proposal['lanes'],proposal['minibatch_lanes']
        need(proposal['unroll']==UNROLL and lanes==8*batch and proposal['updates']==UPDATES,
             'WP5 held pilot learner contract')
    from .lf1_p1_learner import scientific_parameter_template,make_production_optimizer
    from .lf1_p1 import native_gae
    need(git_blob(Path(inspect.getfile(stats)).read_bytes())==STATS_BLOB,
         'WP5 abstract pinned statistics')
    bind_installed_optimizer(optax)
    # Brax init_state selects the statistics dtype from the global x64 flag.
    # Initialize the same FP32 learner as LF0 before tracing wide M1/actor.
    with jax.experimental.disable_x64():
        learner=scientific_parameter_template(jax,jp,network,losses,stats,specs)
    p,n=learner['params'],learner['normalizer']
    optimizer=make_production_optimizer(optax)
    oschema=jax.eval_shape(optimizer.init,p)
    def shape(lanes):
        def a(*tail):return jax.ShapeDtypeStruct((lanes,UNROLL)+tail,jp.float32)
        obs={k:a(d) for k,d in OBS.items()}
        return types.Transition(observation=obs,action=a(29),reward=a(),discount=a(),
            next_observation=dict(obs),extras={'policy_extras':{'raw_action':a(29),'log_prob':a()},
                                               'state_extras':{'truncation':a()}})
    data=shape(lanes);mb=shape(batch)
    key=jax.ShapeDtypeStruct((2,),jp.uint32)
    from brax.training.agents.ppo import networks
    infer=networks.make_inference_fn(network)
    obs={k:jax.ShapeDtypeStruct((lanes,d),jp.float32) for k,d in OBS.items()}
    action,extra=jax.eval_shape(lambda n,p,o,k:infer((n,p.policy,p.value))(o,k),n,p,obs,key)
    need(action.shape==extra['raw_action'].shape==(lanes,29) and extra['log_prob'].shape==(lanes,)
         and action.dtype==extra['raw_action'].dtype==extra['log_prob'].dtype==jp.float32,
         'WP5 production inference schema')
    norm=jax.eval_shape(stats.update,n,data.observation)
    gae=jax.eval_shape(lambda p,n,d:native_gae(jax,jp,network,losses,dict(params=p,normalizer=n),d),
                       p,n,data)
    (loss,(metrics,witness)),grad=jax.eval_shape(compiled_gradient(jax,losses,network),p,norm,mb,key)
    def apply(p,o,g):
        updates,new=optimizer.update(g,o,p)
        return optax.apply_updates(p,updates),new,updates
    after,adam,updates=jax.eval_shape(apply,p,oschema,grad)
    def same_schema(a,b,label):
        x,tx=jax.tree_util.tree_flatten(a);y,ty=jax.tree_util.tree_flatten(b)
        need(tx==ty and len(x)==len(y) and all(i.shape==j.shape and i.dtype==j.dtype for i,j in zip(x,y)),
             'WP5 abstract '+label)
    same_schema(n,norm,'normalizer ABI')
    for obj,label in ((grad,'gradient'),(updates,'updates'),(after,'params')):
        same_schema(p,obj,label)
    same_schema(oschema,adam,'Adam ABI')
    need(all(x.dtype==jp.float32 for x in jax.tree_util.tree_leaves((p,norm,gae,loss,metrics,witness,grad,updates,after))),
         'WP5 abstract FP32 learner ABI')
    need(gae['vs'].shape==gae['advantages'].shape==(lanes,UNROLL)
         and gae['bootstrap'].shape==(lanes,) and loss.shape==(),
         'WP5 abstract GAE/loss shape')
    return dict(policy_shape=[lanes,29],rollout_shape=[lanes,UNROLL],minibatch_shape=[batch,UNROLL],optimizer_updates=UPDATES,
                normalizer_schema=True,gae_schema=True,gradient_schema=True,adam_schema=True,
                numerical_backward_calls=0,numerical_optimizer_updates=0,
                actual_rollout_bound=False,resource_qualified=False,production_admission=False,
                runtime_authorized=False,scientific_acceptance=False)


def rollout_admission_contract():
    """Prospective one-use diagnostic using the existing N5 research seed."""
    from .lf1_p0 import LF0_CONTRACT,budget
    return dict(schema='LF1_P1_ROLLOUT_ADMISSION_PROPOSED_1',contract=LF0_CONTRACT,
                scope='COMPACT_NATIVE_PRE_SGD_ONLY',diagnostic_seed=1534070408,
                shape=[LANES,UNROLL],rollouts=1,control_cap=ROWS,
                initial_resets=LANES,reset_cap=LANES+ROWS,integration_cap=10*ROWS,
                forward_cap=12*ROWS+LANES,backward_cap=0,optimizer_updates=0,
                committed_training_transitions=0,resources=budget(1)['resources'],
                retry_allowed=False,numerical_approved=False,runtime_authorized=False)


def require_rollout_admission_authority():
    from .lf1_rollout_supervisor import live_worker
    return live_worker()


def prepare_rollout_admission_loader():
    """Reuse exact compact native projection, but never the production gate."""
    from . import native_qualification as nq
    raw=Path(nq.__file__).read_bytes()
    source=project_production_loader(raw)
    need(source.count('require_production_authority()')==1,'rollout loader authority anchor')
    source=source.replace('require_production_authority()','require_rollout_admission_authority()')
    scope=dict(vars(nq),require_rollout_admission_authority=require_rollout_admission_authority)
    exec(compile(source,'<LF1-held-rollout-admission-loader>','exec',dont_inherit=True),scope)
    return scope['load_production_native']


def read_rollout_admission(np,out,receipt,model,limits):
    """Independent compact pre-SGD evidence, no live authority or optimizer.
    
    The model argument must come from a separately authenticated model witness.
    The future supervisor must also bind process exit and resource sampling.
    """
    from .lf1_p1 import operation_report
    out=directory(out)
    need({p.name for p in out.iterdir()}=={'before.leaf','collected.leaf','operations.jsonl',
         'rollout','admission.json'},'rollout admission inventory')
    m=manifest(out/'admission.json',receipt,MANIFEST_CAP)
    need(set(m)=={'schema','contract_sha256','before','collected','operations','pre_sgd'}
         and m['schema']=='LF1_P1_ROLLOUT_ADMISSION_EVIDENCE_1'
         and m['contract_sha256']==sha(canonical(rollout_admission_contract())),
         'rollout admission contract')
    path=directory(out/'rollout')
    need(not (path/'failure.json').exists() and (path/'report.json').is_file(),'rollout success inventory')
    report=read_pre_sgd(np,path,m['pre_sgd'],model,limits)
    need(report['pre_sgd_measurements_pass'] is True and report['rows']==ROWS,
         'rollout admission pre-SGD gate')
    artifacts=manifest(path/'manifest.json',m['pre_sgd'],PACKET_CAP)['artifacts']
    def get(name):return read_packet(path/name,artifacts[name],PACKET_CAP)
    before=read_packet(out/'before.leaf',m['before'],CAP)
    collected=read_packet(out/'collected.leaf',m['collected'],CAP)
    edge=bind_pre_sgd_fullstate(np,before,collected,get('weights.leaf'),get('start.leaf'),
                               get('end.leaf'),rollout=0)
    raw=read_packet(out/'operations.jsonl',m['operations'],MANIFEST_CAP)
    counts=[x['reset_count'] for x in report['physical']]
    need(len(counts)==UNROLL,'rollout admission tick inventory')
    operations=operation_report(1,decode_operations(raw),counts,complete=False)
    need(operations['pending'] is None and operations['ticks']==UNROLL
         and operations['charged']==operations['completed']==dict(control=ROWS,reset=LANES+sum(counts))
         and operations['next_stage']=='control','rollout admission operation conservation')
    return dict(schema='LF1_P1_ROLLOUT_ADMISSION_REVIEW_1',edge=edge,pre_sgd=report,
                operations=operations,backward_attempts_recorded=0,optimizer_updates=0,
                committed_training_transitions=0,resource_qualified=False,
                independent_substep_reconstruction=False,production_admission=False,
                numerical_approved=False,runtime_authorized=False)


def _rollout_admission_candidate(root,c,out):
    """Held compact rollout route; exactly one collection, no backward/update.
    
    Future supervisor must reserve the distinct namespace and bind authority,
    source, model and resource evidence. Never invoke the production worker.
    """
    require_rollout_admission_authority()
    from . import native_qualification as nq
    from .native_binding import collector_factory
    from .lf1_p1 import PreSGDCapture
    from .lf1_p1_learner import make_production_audit
    root=Path(root);out=directory(out)
    need(not any(out.iterdir()),'rollout admission candidate not empty')
    raw=(root/nq.CONTRACT).read_bytes()
    proposal=rollout_admission_contract()
    need(sha(raw)==proposal['contract'] and canonical(c)==raw
         and c['seeds']['N5']==[proposal['diagnostic_seed']],'rollout admission seed/contract')
    nq.validate_contract(c)
    from .lf1_rollout_supervisor import verify_worker_seeds,adapters
    verify_worker_seeds(root,c,out)
    # Reserve the journal before model initialization, so a pre-reset STOP
    # preserves an independently readable empty operation prefix.
    ledger=OperationJournal(out/'operations.jsonl',1,max_rollouts=1)
    try:
        api=prepare_rollout_admission_loader()(root,c,out.parent)
        bind_installed_optimizer(api['optax'])
        jax,jp,np=(api[k] for k in ('jax','jp','np'))
        env=api['env'];model=env.lf0_model_witness;limits=c['limits']
        # Exact R15 adapters and model binding before any reset.
        with adapters(root,c,api):
            from .reset_geometry import batch_reset_failure
            def reset_failure(kind,tick,state,eligible,valid):
                nq.save_json(out.parent,'reset_failure.json',dict(phase='LF1_ROLLOUT',kind=kind,tick=tick,
                    **batch_reset_failure(jax,np,state,eligible,valid,include_solver=True)),PACKET_CAP)
            def contact_failure(tick,state,valid,before,action,requested,predicates):
                nq.save_json(out.parent,'contact_failure.json',dict(phase='LF1_ROLLOUT',tick=tick,
                    **nq.batch_contact_failure(jax,np,state,valid,before,action,requested,predicates)),PACKET_CAP)
            init,collect=collector_factory(jax,jp,api['types'],env,LANES,UNROLL,
                                          qualification_only=False,operation=ledger,
                                          reset_failure=reset_failure,contact_failure=contact_failure)
            initialize,audit,network=make_production_audit(jax,jp,api['optax'],api['networks'],
                api['losses'],api['stats'],api['specs'],return_network=True)
            state=initialize(proposal['diagnostic_seed'],init)
            jax.block_until_ready(state)
            ledger.verify_initial()
            before=write_state(out/'before.leaf',jax,np,state,0)
            capture=PreSGDCapture(out/'rollout',jax,np,model,limits)
            audited=audit(state,collect,capture=capture)
            need(audited['pre_sgd_measurements_pass'] is True,'rollout admission producer gate')
            raw=(out/'rollout'/'manifest.json').read_bytes()
            pre=dict(bytes=len(raw),sha256=sha(raw))
            report=read_pre_sgd(np,out/'rollout',pre,model,limits)
            need(report['pre_sgd_measurements_pass'] is True,'rollout admission persisted gate')
            ledger.verify_rollout(0,[x['reset_count'] for x in report['physical']])
            artifacts=manifest(out/'rollout'/'manifest.json',pre,PACKET_CAP)['artifacts']
            def fields(name):
                return {k[2:-2]:v for k,v in flat(np,read_packet(out/'rollout'/name,artifacts[name],PACKET_CAP)).items()}
            bind_loss_inputs(np,audited['data'],fields('behavior.leaf'),fields('gae.leaf'))
            collected=dict(state,environment=audited['environment'],collector_key=audited['collector_key'])
            after=write_state(out/'collected.leaf',jax,np,collected,0)
    finally:
        ledger.close()
    receipt=write_packet(out/'admission.json',canonical(dict(schema='LF1_P1_ROLLOUT_ADMISSION_EVIDENCE_1',
        contract_sha256=sha(canonical(proposal)),before=before,collected=after,
        operations=ledger.receipt(),pre_sgd=pre)),MANIFEST_CAP)
    review=read_rollout_admission(np,out,receipt,model,limits)
    return receipt,review
