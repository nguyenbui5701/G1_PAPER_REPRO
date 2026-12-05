"""Held compact native fullstate binding for R6B13.

No constructor/reset/fit/SGD on import. The historical wrapper, model and row
producer remain pinned. A separate exact one-use admission is mandatory.
"""
from copy import copy
from hashlib import sha256
import inspect
from pathlib import Path
import numpy as np
from . import r6b13_binding as b, r6b13_qualification as q
from . import r6b12_binding as chain
from .r6b9_qualification import tree_digest

ID='H4IARL_CAP1_R6B13_NATIVE_GO'
N=128
H=250
PINS={'r6b4_diagnostic.py':'2bc94ed575a6e3f9af1e42d19386aa9c573bbe63',
      'r6b9_qualification.py':'86692e01059eaa1988a62f836fc1e148522e6403',
      'r6b12_binding.py':'50c8020c7644b7f33cd068fc290721bba347b833'}
require=q.require


def exact(a,c):
    a,c=np.asarray(a),np.asarray(c)
    return a.shape==c.shape and a.dtype==c.dtype and a.tobytes()==c.tobytes()


def gather_state(jax, state, indices, size):
    """Full wrapper State, not obs reconstruction; every leaf must be lane-major."""
    ix=np.asarray(indices,np.int32)
    require(ix.ndim==1 and len(ix)>0 and np.all((ix>=0)&(ix<size)),'STATE_INDEX')
    def take(x):
        require(hasattr(x,'shape') and x.ndim>=1 and x.shape[0]==size,'STATE_LANE_AXIS')
        return x[ix]
    return jax.tree_util.tree_map(take,state)


def gather_model(jax, model, axes, indices, size):
    """Use actual installed DR in_axes, not a shape heuristic."""
    ix=np.asarray(indices,np.int32)
    require(ix.ndim==1 and len(ix)>0 and np.all((ix>=0)&(ix<size)),'DR_INDEX')
    def take(axis,leaf):
        if axis is None:return leaf
        require(type(axis) is int and axis==0 and hasattr(leaf,'shape')
                and leaf.ndim>=1 and leaf.shape[0]==size,'DR_AXIS')
        return leaf[ix]
    return jax.tree_util.tree_map(take,axes,model,is_leaf=lambda x:x is None)


def select_cells(events,groups,tiers):
    """Prospective first actual event per motion/group; unsafe stays selected.

    Events contain only event-row facts; future labels never enter selection.
    Deterministic tie is fixed original lane index. No replacement or fill.
    """
    require(groups.shape==tiers.shape==(N,) and np.isin(groups,(0,1)).all()
            and np.isin(tiers,(-1,0,1)).all(),'COHORTS')
    cells={(g,m):None for g in (0,1) for m in range(6)}
    for lane,e in sorted(events.items(),key=lambda kv:(kv[1]['tick'],kv[0])):
        key=(int(groups[lane]),int(e['motion']))
        require(key in cells,'CELL')
        # Proposed balanced tier plan, not an approved numerical floor.
        if int(tiers[lane])!=(key[0]+key[1])%3-1:continue
        if cells[key] is None:cells[key]=lane
    return cells


def compact_projector(d, ids, roles):
    """Exact frozen row projection with lane cardinality/identity scoped only.

    Add the already qualified chain witness; primary scalar-vmap replay stays
    unchanged. Repeated IDs are intentional sibling candidate clones.
    """
    require(len(ids)==len(roles)>0,'ROW_IDS')
    source=chain.project_tick_source(inspect.getsource(d.project_tick))
    scope=dict(vars(d),N=len(ids),online_identity=lambda:(tuple(ids),np.asarray(roles,bool)))
    exec(compile(source,'<R6B13 compact primary row>','exec'),scope)
    return scope['project_tick'],sha256(source.encode()).hexdigest()


def off_environment(env,on_source):
    """Copy actual configured environment; only its coverage step is projected.

    No reset, constructor or global monkeypatch. LC class remains first in MRO.
    """
    lc,hook=type(env).__bases__
    require(type(env).__name__=='CAP1R6B11HeldEnvironment'
            and len(hook.__bases__)==1 and 'step' in hook.__dict__,'OFF_MRO')
    scope=dict(hook.__dict__['step'].__globals__)
    off=q.project_off_step(on_source)
    exec(compile(off,'<R6B13 OFF coverage step>','exec'),scope)
    off_hook=type('R6B13OffHook',hook.__bases__,{'step':scope['step']})
    cls=type('R6B13OffEnvironment',(lc,off_hook),{})
    other=copy(env);other.__class__=cls
    require(other is not env and other._mjx_model is env._mjx_model
            and cls.__mro__.index(lc)<cls.__mro__.index(off_hook),'OFF_COPY')
    return other,sha256(off.encode()).hexdigest()


def compact_wrapper(wrapped,env,model):
    """Preserve actual Brax AutoReset/Episode/DR wrapper classes and settings."""
    auto=copy(wrapped);ep=copy(wrapped.env);dr=copy(wrapped.env.env)
    auto.env=ep;ep.env=dr;dr.env=env;dr._mjx_model_v=model
    require(auto is not wrapped and auto.env.env.env is env
            and dr._in_axes is wrapped.env.env._in_axes
            and ep.episode_length==wrapped.env.episode_length
            and ep.action_repeat==wrapped.env.action_repeat
            and auto.unwrapped is env,'COMPACT_WRAPPER')
    return auto,dr


class Native:
    """Private future callback implementation; no existing marker can enter."""
    def __init__(self,root,ctx,network,payload,wrapped,initial,source,cap):
        from . import production as p,r6b4_diagnostic as d,actor
        from .qualification import blob
        require(p.r5f_require_context(root) is ctx and ctx.get('r6b13_admitted') is True
                and ctx['authorization'].get('id')==ID
                and ctx.get('r6b13_payload') is payload and ctx.get('r6b13_network') is network
                and ctx.get('r5f_wrapper') is wrapped and ctx.get('r5f_reset_state') is initial
                and ctx.get('r5f_typed_parent_verified') is True and ctx.get('r5f_attempted') is False
                and ctx.get('training_authorized') is False
                and ctx['authorization'].get('parent_sha256')==d.PARENT_SHA
                and ctx['authorization'].get('numeric')==dict(band=.02,sha256=d.numeric_digest(.02))
                and ctx['authorization'].get('scope',{}).get('native_steps_max')==cap
                and all(ctx['authorization'].get(k) is False for k in q.DENIALS),'PRIVATE_CONTEXT')
        ctx['r5f_attempted']=True
        for mod,pin in ((d,PINS['r6b4_diagnostic.py']),(chain,PINS['r6b12_binding.py'])):
            require(blob(Path(inspect.getfile(mod)).read_bytes())==pin,'MODULE_PIN')
        import jax
        import jax.numpy as jp
        from flax import serialization,linen
        from brax.training import distribution,networks
        from brax.training.acme import running_statistics as statistics
        from brax.training.agents.ppo import networks as ppo_networks
        from brax.envs.wrappers import training
        from mujoco_playground._src import wrapper
        from ..lc.integration import transition
        from m462_ppo_warmstart_run import sample_gpu
        require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu'
                and jax.local_device_count()==jax.process_count()==1,'DEVICE')
        require(blob(Path(inspect.getfile(wrapper)).read_bytes())=='62e2823b80b692befe29e4640d0b7a816e52271c'
                and blob(Path(inspect.getfile(training)).read_bytes())=='2c09c8268a29d14c832dd07050575e4541ee98af','WRAPPER_PIN')
        env=ctx['environment'];dr=wrapped.env.env
        require(type(wrapped) is wrapper.BraxAutoResetWrapper
                and type(wrapped.env) is training.EpisodeWrapper
                and type(dr) is wrapper.BraxDomainRandomizationVmapWrapper
                and dr.env is env and wrapped.unwrapped is env
                and ctx['r5f_dr_model'] is dr._mjx_model_v and ctx['r5f_dr_axes'] is dr._in_axes
                and tuple(ctx['r5f_ids'])==d.online_identity()[0]
                and initial.obs['state'].shape==(N,103),'NATIVE_WRAPPER')
        p.r5f_require_concrete(jax,initial,'R6B13 reset')
        layout,_=d.native_layout(env,dr)
        ts=payload['training_state'];params=(ts.normalizer_params,ts.params.policy)
        old,new,op,fp,_,_,cal=d.bind_pair(jax,network,params,distribution,ppo_networks,layout,band=.02)
        require(d.transport_target_bound(layout,cal)<=d.numeric_contract(.02)['target_delta_rad'],'LAYOUT')
        latent=actor.bind_latent(networks,ppo_networks,statistics,linen,normalize_observations=True)
        def infer(net,policy):
            dist=net.parametric_action_distribution
            def one(state,key,offset):
                obs=actor.native_policy_observation(params[0],state)
                a,x=policy(obs,key)
                z=x['raw_action'];lp=x['log_prob']
                logits,projected=actor.logits_witness(ts.params,params[0],obs,net.policy_network.apply,latent,linen)
                def same(u,v):return jp.all(jp.isfinite(u)&jp.isfinite(v)&(u==v)&(jp.signbit(u)==jp.signbit(v)))
                executed,shift=b.guided_action(jp,dist,z,offset)
                ok=same(a,dist.postprocess(z))&same(lp,dist.log_prob(logits,z))&same(logits,projected)
                return executed,z,shift,lp,ok
            return jax.jit(jax.vmap(one))
        self.infer={'O':infer(old,op),'F':infer(new,fp)}
        self.root,self.ctx,self.p,self.d=root,ctx,p,d
        self.jax,self.jp,self.env,self.dr,self.wrapped=jax,jp,env,dr,wrapped
        self.layout,self.lc,self.gpu=layout,d.make_lc_row_replay(jax,jp,transition()),sample_gpu
        self.ids,self.roles=d.online_identity()
        self.modelstamp=tree_digest(jax,dr._mjx_model_v)
        self.payload,self.serialization=payload,serialization
        self.parentstamp=sha256(serialization.to_bytes(payload)).hexdigest()
        self.initial=d.attach_online(jp,initial,self.ids)
        self.key=payload['local_key']
        require(self.key.shape==(2,) and self.key.dtype==jp.uint32,'PARENT_KEY')
        from . import r6b11_curriculum as curriculum
        expected_source=curriculum.project_scheduler((Path(root)/'m463_coverage_env.py').read_bytes())
        require(source==expected_source and sha256(source.encode()).hexdigest()==ctx['authorization'].get('on_projection_sha256'),'ON_PROJECTION_PIN')
        self.off,self.off_sha=off_environment(env,source)
        require(self.off_sha==ctx['authorization'].get('off_projection_sha256'),'OFF_PROJECTION_PIN')
        self.charge=b.Charge(cap);self.counter=0;self.graphs={}
        self.projectors={};self.duplicates=[]

    def keys(self,tick,indices,stream):
        j=self.jax
        base=j.random.fold_in(j.random.fold_in(self.key,stream),tick)
        return j.vmap(lambda i:j.random.fold_in(base,i))(self.jp.asarray(indices,self.jp.uint32))

    def graph(self,indices,off):
        ids=tuple(int(i) for i in indices);key=(ids,bool(off))
        if key in self.graphs:return self.graphs[key]
        j=self.jax;env=self.off if off else self.env
        if ids==tuple(range(N)) and not off:
            wrapped,dr=self.wrapped,self.dr
        else:
            model=gather_model(j,self.dr._mjx_model_v,self.dr._in_axes,ids,N)
            wrapped,dr=compact_wrapper(self.wrapped,env,model)
        step=j.jit(lambda s,a:wrapped.step(j.tree_util.tree_map(lambda x:x,s),a))
        projector,pin=compact_projector(self.d,[self.ids[i] for i in ids],[self.roles[i] for i in ids])
        require(len(self.graphs)<6,'GRAPH_CACHE_CAP')
        self.graphs[key]=(step,env,dr,projector,pin)
        return self.graphs[key]

    def dispatch(self,policy,state,indices,keys,offset,*,off=False,tick=-1):
        require(self.p.r5f_require_context(self.root) is self.ctx and policy in self.infer
                and (policy=='F' or not np.any(offset)),'DISPATCH_CONTEXT')
        n=len(indices)
        require(state.obs['state'].shape==(n,103) and keys.shape==(n,2)
                and offset.shape==(n,29) and offset.dtype==np.float32,'DISPATCH_SHAPE')
        step,env,dr,projector,pin=self.graph(indices,off)
        action,z,shift,lp,ok=self.infer[policy](state.obs['state'],keys,self.jp.asarray(offset))
        require(bool(self.jp.all(ok)) and bool(self.jp.all(self.jp.isfinite(action))),'INFERENCE')
        self.p.r5f_check_gpu(self.gpu())
        self.charge.reserve(str(self.counter),n,1);self.counter+=1
        self.ctx['charged_steps']=self.charge.used
        self.ctx['r6b13_journal'].reserve(policy,tuple(indices),tick,off,self.charge.used)
        after=self.p.r5f_model_call(self.jax,env,dr,
            lambda:self.jax.block_until_ready(step(state,action)),'R6B13 compact step')
        self.p.r5f_check_gpu(self.gpu())
        row,w,side=b.capture_physical(self.jax,env,state,after,action,self.layout,env.mjx_model,
            lc_replay=self.lc,off=off,tick=tick,project_tick=projector,
            failure_path=self.ctx['out']/'r6b13_lc_failure.npz')
        require(not (policy=='F' and np.any(row['ctrl'])),'FEASIBLE_CTRL')
        capture=dict(pre=np.asarray(state.obs['state']),action=np.asarray(action),raw=np.asarray(z),
                     shifted=np.asarray(shift),logprob=np.asarray(lp),keys=np.asarray(keys))
        self.ctx['r6b13_journal'].complete()
        return after,row,side,capture

    def frozen(self):
        require(tree_digest(self.jax,self.dr._mjx_model_v)==self.modelstamp
                and sha256(self.serialization.to_bytes(self.payload)).hexdigest()==self.parentstamp,'FROZEN')

    def prefix(self,policy,ticks,stream):
        """Capture the first actual event in the first assigned episode, even unsafe."""
        j=self.jax;ids=tuple(range(N));state=j.tree_util.tree_map(lambda x:x,self.initial)
        assigned={};events={};rows=[];chain_rows=[];delta_rows=[]
        initial_stamp=tree_digest(j,state)
        for tick in range(ticks):
            # Snapshot before step: wrapper may update Python info dictionaries.
            before=j.tree_util.tree_map(lambda x:x,state)
            keys=self.keys(tick,ids,stream)
            state,row,side,cap=self.dispatch(policy,state,ids,keys,np.zeros((N,29),np.float32),tick=tick)
            rows.append(row);chain_rows.append({k:side[k].copy() for k in chain.FIELDS})
            delta_rows.append(side['delta'].copy())
            for i in np.flatnonzero(row['assigned']):
                assigned.setdefault(int(i),int(row['episode'][i]))
            for i in np.flatnonzero(np.any(side['delta']!=0,axis=1)):
                i=int(i)
                if i in events or assigned.get(i)!=int(row['episode'][i]):continue
                events[i]=dict(tick=tick,motion=int(row['motion'][i]),episode=int(row['episode'][i]),
                    direction=int(row['direction'][i]),phase=int(row['phase'][i]),dose=float(row['dose'][i]),
                    pre=j.device_get(gather_state(j,before,[i],N)),post=j.device_get(gather_state(j,state,[i],N)),
                    row={k:v[i:i+1].copy() for k,v in row.items()},
                    side={k:v[i:i+1].copy() if isinstance(v,np.ndarray) else v for k,v in side.items()},
                    action=cap['action'][i:i+1].copy(),key=np.asarray(keys[i:i+1]))
        self.frozen()
        trace={k:np.stack([r[k] for r in rows]) for k in rows[0]}
        carry={k:np.stack([r[k] for r in chain_rows]) for k in chain.FIELDS}
        chain.identities(trace,carry)
        return dict(events=events,assigned=assigned,trace=trace,chain=carry,delta=np.stack(delta_rows),initial_sha=initial_stamp)

    def duplicate_event(self,policy,lane,event,count):
        """Actual full-to-compact and sibling duplicate proof before search.

        Different compiled shapes may legitimately differ; this contract stops
        instead of declaring an approximate duplicate equivalent.
        """
        j=self.jax;ids=(lane,)*count
        pre=gather_state(j,event['pre'],[0]*count,1)
        key=self.jp.asarray(np.repeat(event['key'],count,axis=0))
        after,row,side,cap=self.dispatch(policy,pre,ids,key,np.zeros((count,29),np.float32),tick=event['tick'])
        stamp=tree_digest(j,event['post'])
        for i in range(count):
            require(tree_digest(j,gather_state(j,after,[i],count))==stamp
                    and all(exact(v[i:i+1],event['row'][k]) for k,v in row.items())
                    and exact(cap['action'][i:i+1],event['action'])
                    and exact(side['frames'][i:i+1],event['side']['frames'])
                    and exact(side['delta'][i:i+1],event['side']['delta'])
                    and all(exact(side[k][i:i+1],event['side'][k]) for k in chain.FIELDS),'FULLSTATE_DUPLICATE')
        self.frozen()
        self.duplicates.append(dict(policy=policy,lane=lane,count=count,tick=event['tick'],
            pre_sha=tree_digest(j,event['pre']),post_sha=stamp,duplicate_sha=stamp))
        return stamp

    def release_compact(self):
        # Bound cached compact JITs to the current cell, retain the prefix graph.
        for key in list(self.graphs):
            if key[0]!=tuple(range(N)):
                step,*_=self.graphs.pop(key)
                step.clear_cache()

    def rollout(self,policy,lane,event,offsets,stream,*,off=False):
        """Batched candidates share exact fullstate and per-lane noise keys.

        Event row is included in the 250-row endpoint. OFF executes its own
        sham event from the pre-push snapshot; ON starts at actual post-push.
        """
        j=self.jax;count=len(offsets);ids=(lane,)*count
        require(offsets.ndim==3 and offsets.shape[-1]==29 and 0<offsets.shape[1]<H
                and offsets.dtype==np.float32 and np.isfinite(offsets).all(),'ROLLOUT_OFFSETS')
        if off:
            require(not np.any(offsets),'OFF_OFFSET')
            state=gather_state(j,event['pre'],[0]*count,1)
            state,row,side,event_cap=self.dispatch(policy,state,ids,self.jp.asarray(np.repeat(event['key'],count,0)),
                np.zeros((count,29),np.float32),off=True,tick=event['tick'])
            require(not np.any(side['delta']) and exact(event_cap['action'],np.repeat(event['action'],count,0)),'OFF_ACTUAL_ACTION')
        else:
            state=gather_state(j,event['post'],[0]*count,1)
            row={k:np.repeat(v,count,axis=0) for k,v in event['row'].items()}
            side={k:np.repeat(v,count,axis=0) if isinstance(v,np.ndarray) else v for k,v in event['side'].items()}
        rows=[row];sides=[side];captures=[event_cap] if off else []
        for u in range(1,H):
            offset=offsets[:,u-1] if u<=offsets.shape[1] else np.zeros((count,29),np.float32)
            # Same key for all siblings; independent stream for confirmation.
            keys=self.keys(event['tick']+u,ids,stream)
            state,row,side,cap=self.dispatch(policy,state,ids,keys,offset,off=off,tick=event['tick']+u)
            rows.append(row);sides.append(side);captures.append(cap)
        self.frozen()
        return rows,sides,captures


def window(rows,sides,index,tick,label):
    """Construct physical window from actual row/sidecar only."""
    r={k:np.asarray([x[k][index] for x in rows]) for k in rows[0]}
    result={k:r[k] for k in set(q.BAD+q.BREAK+('episode','scheduled')) if k in r}
    result.update(frames=np.stack([s['frames'][index] for s in sides]),
                  command=np.stack([s['command'][index] for s in sides]),
                  delta=np.stack([s['delta'][index] for s in sides]),
                  scheduled=r['event'],tick=np.arange(tick,tick+len(rows),dtype=np.int32),
                  lc_label=label)
    return result


def strict_label(d,prefix,rows,sides,lane,index,event):
    """Original strict reader on first-episode prefix + actual branch rows.

    Only cardinality and original lane identity are projected, not the
    strict reader's success/unsafe/censor conditions.
    """
    from . import r6b11_curriculum as curriculum
    tick=event['tick']
    trace={k:np.concatenate((v[:tick,lane:lane+1],
          np.stack([r[k][index:index+1] for r in rows]))) for k,v in prefix['trace'].items()}
    carry={k:np.concatenate((v[:tick,lane:lane+1],
          np.stack([r[k][index:index+1] for r in sides]))) for k,v in prefix['chain'].items()}
    chain.identities(trace,carry)
    ids,roles=d.online_identity()
    scope=dict(vars(d),N=1,TICKS=len(trace['episode']),online_identity=lambda:((ids[lane],),roles[lane:lane+1]))
    for fn in (d._validate_trace,d.read_trace):
        exec(compile(inspect.getsource(fn),'<R6B13 strict lane reader>','exec'),scope)
    require(not roles[lane] or not trace['repeat'].any(),'LEARNING_REPEAT')
    report=scope['read_trace'](trace)['lanes'][0]
    status=report['first_status']
    w=curriculum.window_status(trace,0,tick,curriculum.unsafe(trace))
    return ('UNSAFE' if status=='UNSAFE' or w=='UNSAFE' else
            'UNKNOWN' if status=='CENSORED' or w=='CENSORED' else
            'SAFE_SUCCESS' if status=='SUCCESS' and w=='SAFE_WINDOW' else 'INCOMPLETE')


def runtime(*args,**kwargs):
    raise RuntimeError('R6B13_EXACT_NUMERIC_RUNTIME_ADMISSION_HOLD')
