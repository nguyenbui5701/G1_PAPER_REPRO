"""Held CAP1 predictor diagnostic, separate from PPO and actor inference."""
import numpy as np

SHAPES = ((93,64),(64,),(64,67),(67,))
MODELS = ('persistence','state_only','action_conditioned','online')
FEATURES = {'velocity':(0,3),'gyro':(3,6),'gravity':(6,9),
            'joint_position':(9,38),'joint_velocity':(38,67)}


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_PROBE_'+key)


def load_anchors(root):
    """Only accept complete independently replayed experience; verify file pins again."""
    from . import experience_store as store
    from .core import lane_plan
    report=store.read_all(root)
    require(report['complete'] and report['D01'], 'SUPPORT_HOLD')
    raw=[];meta=[]
    for f in report['files']:
        path=store._path(root,f['index'])
        require(store._sha_file(path)==f['sha256'],'EXPERIENCE_PIN')
        a=store._read_file(path,f['receipt_sha256'])
        require(store._sha_file(path)==f['sha256'],'EXPERIENCE_CHANGED')
        raw.append(a['sparse_raw']);meta.append(a['sparse_meta'])
    raw=np.concatenate(raw);meta=np.concatenate(meta)
    require(len(raw)==report['sparse_rows'],'COUNT')
    plan=lane_plan()
    split=np.asarray([plan['split'][int(l)] for l in meta[:,0]])
    learning=set(plan['learning'])
    role=np.asarray([int(l) in learning for l in meta[:,0]],bool)
    return raw,meta,split,role,report


def target(raw,scale):
    require(raw.ndim==2 and raw.shape[1]==235 and raw.dtype==np.float32 and np.isfinite(raw).all(),'RAW')
    require(scale.shape==(67,) and scale.dtype==np.float32 and np.isfinite(scale).all() and np.all(scale>=1e-6),'SCALE')
    require(np.all(np.abs(raw[:,103:132])<=1) and np.array_equal(raw[:,9:12],raw[:,141:144]),'ACTION_COMMAND')
    d=raw[:,132:]-raw[:,:103]
    t=np.concatenate((d[:,:9],d[:,12:70]),axis=-1)/scale
    require(np.isfinite(t).all(),'TARGET')
    return t


def check_head(params):
    require(type(params) is tuple and len(params)==4,'HEAD_TREE')
    for p,s in zip(params,SHAPES):
        require(p.shape==s and p.dtype==np.float32 and np.isfinite(p).all(),'HEAD_LEAF')


def predict_host(z,a,params):
    """Independent host arithmetic, not training loss or claimed score."""
    check_head(params)
    w,b,v,c=(p.astype(np.float64) for p in params)
    return np.tanh(np.concatenate((z,a),axis=-1).astype(np.float64)@w+b)@v+c


def huber_rows(pred,t):
    require(pred.shape==t.shape and np.isfinite(pred).all() and np.isfinite(t).all(),'PREDICTION')
    e=np.abs(pred.astype(np.float64)-t.astype(np.float64));q=np.minimum(e,1.)
    return .5*q*q+(e-q)


def support(meta,split,role):
    n=len(meta)
    require(meta.shape==(n,12) and meta.dtype==np.int32 and split.shape==role.shape==(n,) and role.dtype==np.bool_,'META')
    require(np.all(np.isin(split,('train','validation','test'))) and np.all((meta[:,0]>=0)&(meta[:,0]<8192)) and np.all((meta[:,1]>=1)&(meta[:,1]<=2)) and np.all(meta[:,2]>=0) and np.all((meta[:,5]>=0)&(meta[:,5]<6)),'META_RANGE')
    kind,age,bits=meta[:,7],meta[:,8],meta[:,9]
    ordinary=(kind==0)&(age==0)&((bits&(1<<12))==0)
    recovery=((kind==1)|(kind==2))&(age>=1)&(age<=100)
    require(np.all((bits&1)!=0) and np.all(ordinary^recovery),'STRATUM')
    require(len({(int(l),bool(r)) for l,r in zip(meta[:,0],recovery)})==n,'DUPLICATE')
    require(len({int(l) for l in meta[:,0]})==len({(int(l),s,bool(r)) for l,s,r in zip(meta[:,0],split,role)}),'SPLIT_LEAK')
    groups={}
    for s in ('train','validation','test'):
        groups[s]={}
        for name,m in (('ordinary',ordinary),('recovery',recovery)):
            q=meta[(split==s)&m]
            groups[s][name]=len({tuple(map(int,r)) for r in q[:,:3]})
    ok=all(g['ordinary']>=256 and g['recovery']>=32 for g in groups.values())
    return ordinary,recovery,groups,ok


def compare(losses):
    """Both positive baselines required; no epsilon substitution or rounding."""
    require(set(losses)==set(MODELS) and all(np.isfinite(v) and v>=0 for v in losses.values()),'LOSS')
    p,s=losses['persistence'],losses['state_only']
    return {k:bool(p>0 and s>0 and losses[k]<=.90*p and losses[k]<=.90*s)
            for k in ('action_conditioned','online')}


def score(raw,meta,split,role,z,scale,state_head,action_head,online_head):
    """Numerical reader only; caller must independently pin model provenance."""
    t=target(raw,scale)
    require(z.shape==(len(raw),64) and z.dtype==np.float32 and np.isfinite(z).all(),'LATENT')
    ordinary,recovery,counts,d01=support(meta,split,role)
    a=raw[:,103:132]
    errors=dict(persistence=huber_rows(np.zeros_like(t),t),
                state_only=huber_rows(predict_host(z,np.zeros_like(a),state_head),t),
                action_conditioned=huber_rows(predict_host(z,a,action_head),t),
                online=huber_rows(predict_host(z,a,online_head),t))
    def metrics(mask):
        if not np.any(mask):return None
        return {k:dict(loss=float(v[mask].mean()), per_feature=v[mask].mean(axis=0).tolist(),
                       feature_groups={f:float(v[mask,i:j].mean()) for f,(i,j) in FEATURES.items()}) for k,v in errors.items()}
    reports={};decisions={}
    for s in ('train','validation','test'):
        reports[s]={}
        for name,m in (('ordinary',ordinary),('recovery',recovery)):
            mask=(split==s)&m; all_rows=metrics(mask)
            reports[s][name]=dict(count=int(mask.sum()),overall=all_rows,
                motion=[metrics(mask&(meta[:,5]==j)) for j in range(6)],
                epoch=[metrics(mask&(meta[:,1]==j)) for j in (1,2)],
                role=[metrics(mask&(role==j)) for j in (False,True)])
            if s=='test':
                decisions[name]=compare({k:v['loss'] for k,v in all_rows.items()}) if all_rows else dict(action_conditioned=False,online=False)
    gates=dict(D01=d01,D02=d01 and decisions['ordinary']['action_conditioned'],
               D03=d01 and decisions['recovery']['action_conditioned'],
               D04=d01 and all(d['online'] for d in decisions.values()))
    return dict(gates=gates,support=counts,reports=reports,provenance_verified=False)


def _fit_train_pair(z,a,t):
    """Held numerical fit kernel. Caller must supply train-only frozen arrays.

    No call from PPO, no model selection, no early stop/retry. Separate Owner
    authorization and provenance reservation required before any real fit.
    """
    import jax
    import jax.numpy as jnp
    import optax
    from .core import residual
    require(z.shape==(len(a),64) and a.shape==(len(z),29) and t.shape==(len(z),67) and 288<=len(z)<=2048,'FIT_SHAPE')
    require(all(v.dtype==np.float32 and np.isfinite(v).all() for v in (z,a,t)) and np.all(np.abs(a)<=1),'FIT_INPUT')
    k1,k2=jax.random.split(jax.random.PRNGKey(4202))
    def weight(k,i,o):
        lim=(6./(i+o))**.5
        return jax.random.uniform(k,(i,o),jnp.float32,-lim,lim)
    initial=(weight(k1,93,64),jnp.zeros(64,jnp.float32),weight(k2,64,67),jnp.zeros(67,jnp.float32))
    opt=optax.adam(1e-3,b1=.9,b2=.999,eps=1e-8)
    z,a,t=map(jnp.asarray,(z,a,t))
    def fit(actions):
        def loss(p):
            e=jnp.abs(residual(jnp,z,actions,p,jax.lax.stop_gradient)-t);q=jnp.minimum(e,1.)
            return jnp.mean(.5*q*q+(e-q))
        def step(c,_):
            p,s,ok=c;l,g=jax.value_and_grad(loss)(p);u,s=opt.update(g,s,p);p=optax.apply_updates(p,u)
            good=jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in jax.tree_util.tree_leaves((p,s,g,l))]))
            return (p,s,ok&good),l
        (p,s,ok),trace=jax.lax.scan(step,(initial,opt.init(initial),jnp.asarray(True)),None,length=200)
        require(bool(ok),'FIT_NONFINITE')
        return tuple(np.asarray(v) for v in p),np.asarray(trace)
    return fit(jnp.zeros_like(a)),fit(a)


def _diagnostic(root,params,norm,online_head,scale,*,networks,ppo_networks,statistics,linen):
    """Held orchestration: final frozen actor, train-only pair, then score once.

    Typed checkpoint identity, actor logits witness, exact source admission,
    exclusive fit authorization and durable result provenance are still required.
    No actor or online head update; this is not a runtime entry point.
    """
    import jax
    import jax.numpy as jnp
    from . import actor
    raw,meta,split,role,report=load_anchors(root)
    t=target(raw,scale)
    check_head(online_head)
    latent=actor.bind_latent(networks,ppo_networks,statistics,linen,normalize_observations=True)
    shared=actor.shared_get(params)
    z=np.asarray(jax.device_get(latent(shared,norm,jnp.asarray(raw[:,:103]))))
    require(z.shape==(len(raw),64) and z.dtype==np.float32 and np.isfinite(z).all(),'LATENT')
    train=split=='train'
    (state,trace_state),(action,trace_action)=_fit_train_pair(z[train],raw[train,103:132],t[train])
    result=score(raw,meta,split,role,z,scale,state,action,online_head)
    require(result['gates']['D01']==report['D01'],'SUPPORT_RECONCILE')
    return dict(result=result,experience=report,probe_heads=(state,action),
                fit_traces=(trace_state,trace_action),fit_steps_per_probe=200)


def runtime(*args,**kwargs):
    raise RuntimeError('CAP1_PREDICTOR_DIAGNOSTIC_HOLD')
