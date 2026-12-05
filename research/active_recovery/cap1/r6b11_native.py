"""R6B11 isolated exact source projections; runtime requires private admission."""
from hashlib import sha256
from pathlib import Path
import inspect
import numpy as np
from . import r6b11_curriculum as q

ID='H4IARL_CAP1_R6B11_NATIVE_GO'
PINS={'production.py':'97014e14acf0569ea80a7c5b6cb7f68cb30e35ea',
      'qualification.py':'10e3c4905912b6d6d427b50d05039742e832f22a',
      'adapters.py':'616184bc93f09943e48518491157a1778bc1b681',
      'r6b4_diagnostic.py':'2bc94ed575a6e3f9af1e42d19386aa9c573bbe63',
      'r6b10_native.py':'3a1648e7380d069fb8e2ee004292af9f028475ac'}

def replace(source,old,new):
    q.require(source.count(old)==1 and new not in source,'PROJECTION_ANCHOR')
    return source.replace(old,new,1)

def pin(mod):
    from .qualification import blob
    path=Path(inspect.getfile(mod))
    q.require(path.name in PINS and blob(path.read_bytes())==PINS[path.name],'PIN_'+path.name)

def compose(raw,legacy,lc_class):
    from .adapters import FIELDS,protected_reference,same_values
    ns=dict(vars(legacy),_cap1_protected_reference=protected_reference,
            _cap1_same=same_values,_cap1_fields=FIELDS,_r6b11_easier=q.easier)
    exec(compile(q.project_scheduler(raw),'<R6B11 scheduler>','exec'),ns)
    base=legacy.CoverageJoystick
    hook=type('CAP1R6B11CoverageHook',(base,),{'step':ns['step']})
    cls=type('CAP1R6B11HeldEnvironment',(lc_class,hook),{})
    mro=cls.__mro__
    q.require(mro.index(lc_class)<mro.index(hook) and mro[mro.index(hook)+1] is base,'MRO')
    return cls

def project_environment(source):
    return replace(source,"    compose=r5f_r1_environment if scheduler_revision=='R1' else projected_environment\n",
        "    require(scheduler_revision=='R1','R6B11_SCHEDULER_REVISION')\n    compose=_r6b11_compose\n")

def project_make_environment(source):
    return replace(source,
        "    ctx['env_type']=environment_class(root,legacy,xp,scheduler_revision=scheduler_revision)\n",
        "    require(ctx.get('r6b11_admitted') is True and ctx['authorization']['id']==_r6b11_id\n"
        "            and ctx['authorization'].get('curriculum')==_r6b11_contract,'R6B11_CONTEXT')\n"
        "    ctx['env_type']=_r6b11_environment_class(root,legacy,xp,scheduler_revision=scheduler_revision)\n")

def project_env_bootstrap(source):
    return replace(source,"    environment=production.make_environment(root,train_cfg)\n",
                   "    environment=_r6b11_make_environment(root,train_cfg)\n")

def project_bootstrap(source):
    from . import r6b10_native as n
    code=n.project_bootstrap(source)
    code=replace(code,'H4IARL_CAP1_R6B10_NATIVE_GO',ID)
    code=replace(code,"api,cfg,env=qualification.native_environment_bootstrap(root,args,ctx)",
                 "api,cfg,env=_r6b11_env_bootstrap(root,args,ctx)")
    code=replace(code,"ctx.update(r6b10_payload=payload,r6b10_network=net,r6b10_callback=r6b10_callback)",
                 "ctx.update(r6b11_payload=payload,r6b11_network=net,r6b11_callback=r6b11_callback)")
    return replace(code,"result=r6b10_callback(root,ctx,net,payload,wrapped,initial,ctx['r6b10_scale'])",
                   "result=r6b11_callback(root,ctx,net,payload,wrapped,initial,ctx['r6b11_scale'])")

def replay_capture(arrays):
    from . import r6b4_diagnostic as d,r6b10_native as n
    pin(d);pin(n)
    q.require(set(arrays)==set(d.TRACE_FIELDS)|{'pre','post','action','raw_action','logprob','key','roles'},'INVENTORY')
    q.require(n.exact(arrays['roles'],d.online_identity()[1]),'ROLE')
    for key,shape,dtype in (
        ('pre',(q.TICKS,q.LANES,103),np.float32),('post',(q.TICKS,q.LANES,103),np.float32),
        ('action',(q.TICKS,q.LANES,29),np.float32),('raw_action',(q.TICKS,q.LANES,29),np.float32),
        ('logprob',(q.TICKS,q.LANES),np.float32),('key',(q.TICKS,2),np.uint32)):
        a=arrays[key]
        q.require(a.shape==shape and a.dtype==dtype and np.isfinite(a).all(),'CAPTURE_'+key)
    q.require(np.all(np.abs(arrays['action'])<=1) and
              n.exact(arrays['pre'][1:],arrays['post'][:-1]) and
              len({k.tobytes() for k in arrays['key']})==q.TICKS,'CHRONOLOGY')
    trace={k:arrays[k] for k in d.TRACE_FIELDS}
    validate,reader=n.readers(q.TICKS);validate(trace)
    q.require(not trace['ctrl'].any(),'CTRL')
    result=q.summarize(trace,reader)
    # Independently check actual observation commands; invalid rows never
    # become learning successors. Keep all attempts and strict outcomes.
    invalid=np.logical_or.reduce([trace[k] for k in
        ('boundary','event','terminal','timeout','changed','truncation')])
    same_command=np.all(arrays['pre'][...,9:12]==arrays['post'][...,9:12],axis=-1)
    valid=~invalid & same_command & (trace['motion']==trace['actor_motion'])
    tier,group=q.cohorts()
    result['valid_transition_rows']={f'{t}:{g}':int(valid[:,(tier==t)&(group==g)].sum())
        for t in (-1,0,1) for g in (0,1)}
    for row in result['rows']:
        tick,lane=row['anchor'],row['lane']
        row['anchor_transition_valid']=bool(tick>=0 and valid[tick,lane])
        if row['label']=='SAFE_SUCCESS' and tick>=0:
            q.require(row['anchor_transition_valid'],'SAFE_ANCHOR_ENDPOINT')
    result['diagnostic_rows_not_ppo']=True
    return result

def read_capture(path,pin_sha):
    import zipfile
    from io import BytesIO
    from .r6b9_admission import read_pin
    raw=read_pin(path,pin_sha,q.CAP)
    with zipfile.ZipFile(BytesIO(raw)) as z:
        names=z.infolist()
        q.require(len(names)==len({v.filename for v in names}) and
                  all(v.filename.endswith('.npy') and '/' not in v.filename for v in names)
                  and sum(v.file_size for v in names)<=q.CAP and z.testzip() is None,'ZIP')
    with np.load(BytesIO(raw),allow_pickle=False) as f:
        return replay_capture({k:f[k] for k in f.files})

def project_callback(source):
    """Reuse prior actor/math/typed parent/native row guards; replace fork loop only."""
    cut="    prefix=[]; used=np.zeros(LANES,bool); arrays=dict(scale=scale,roles=roles)\n"
    q.require(source.count(cut)==1,'CALLBACK_CUT')
    code=source.split(cut,1)[0]
    for token in ('r6b10_admitted','r6b10_callback','r6b10_payload','r6b10_network',
                  'r6b10_lc_failure.npz'):
        code=replace(code,token,token.replace('r6b10','r6b11'))
    code=replace(code,'R6B10 reset','R6B11 reset')
    code=replace(code,"and ctx['authorization'].get('heads_sha256')==HEAD_PIN",
                 "and ctx['authorization'].get('curriculum')==CURRICULUM"
                 "\n            and ctx.get('r6b11_scale') is scale"
                 "\n            and type(ctx['environment']).__name__=='CAP1R6B11HeldEnvironment'")
    code=replace(code,"    heads=fit.read_artifact(Path(root)/fit.OUT/'heads.npz',HEAD_PIN)\n    (_, _),(head,_)=fit.unpack_arrays(heads)\n",
                 "    # No fit or predictor evaluation in this experience qualification.\n")
    code+= '''    rows=[]; samples={k:[] for k in ('pre','post','action','raw_action','logprob','key')}
    modelstamp=tree_digest(jax,dr._mjx_model_v)
    key=jax.random.fold_in(key,11)
    for t in range(TICKS):
        pre=np.asarray(state.obs['state'])
        a,capture=sample(state,jax.random.fold_in(key,t))
        state,row=dispatch(state,a,t,0)
        rows.append(row)
        samples['pre'].append(pre)
        samples['post'].append(np.asarray(state.obs['state']))
        for k in ('action','raw_action','logprob','key'):
            samples[k].append(capture[k])
    arrays=dict(stack(rows),roles=roles,**{k:np.stack(v) for k,v in samples.items()})
    require(charge==LANES*TICKS==SCOPE['native_steps_max'] and
            tree_digest(jax,dr._mjx_model_v)==modelstamp and
            sha256(serialization.to_bytes(payload)).hexdigest()==frozen,'FROZEN')
    require(sum(v.nbytes+1024 for v in arrays.values())<=CAP,'CAPTURE_BUDGET')
    result=replay_capture(arrays)
    path=ctx['out']/'r6b11_experience.npz'; pin=prev.write_capture(path,arrays,CAP)
    require(read_capture(path,pin)==result,'REPORT_REPLAY')
    return dict(result,artifact_sha256=pin,dr_sha256=modelstamp,typed_parent_unchanged=True,
                scope=SCOPE.copy(),actual_resets=1,probe_optimizer_updates=0,
                ppo_optimizer_updates=0,normalizer_updates=0,production_committed_rollouts=0)
'''
    compile(code,'<R6B11 callback>','exec')
    return code

def held_bindings():
    """Compile isolated functions only. No constructor, dispatch or monkeypatch."""
    from . import production as p,qualification as qa,adapters,r6b4_diagnostic as d,r6b10_native as n
    for mod in (p,qa,adapters,d,n):pin(mod)
    def build(fn,project,scope):
        source=project(inspect.getsource(fn))
        exec(compile(source,'<R6B11 held binding>','exec'),scope)
        return scope[fn.__name__],sha256(source.encode()).hexdigest()
    env,env_sha=build(p.environment_class,project_environment,dict(vars(p),_r6b11_compose=compose))
    make,make_sha=build(p.make_environment,project_make_environment,
        dict(vars(p),_r6b11_id=ID,_r6b11_contract=q.CONTRACT,_r6b11_environment_class=env))
    boot_env,boot_env_sha=build(qa.native_environment_bootstrap,project_env_bootstrap,
        dict(vars(qa),_r6b11_make_environment=make))
    callback_scope=dict(vars(n),ID=ID,SCOPE=q.SCOPE,DENIALS=q.DENIALS,require=q.require,
        CURRICULUM=q.CONTRACT,CAP=q.CAP,TICKS=q.TICKS,replay_capture=replay_capture,read_capture=read_capture)
    callback,callback_sha=build(n.native_callback,project_callback,callback_scope)
    source=project_bootstrap(inspect.getsource(p.r5f_run))
    scope=dict(vars(p),r6b4_online_identity=d.online_identity,r6b4_scope=q.SCOPE,
               _r6b11_env_bootstrap=boot_env,r6b11_callback=callback)
    exec(compile(source,'<R6B11 bootstrap>','exec'),scope)
    return scope['r6b4_bootstrap'],callback,dict(environment=env_sha,make=make_sha,
        env_bootstrap=boot_env_sha,callback=callback_sha,bootstrap=sha256(source.encode()).hexdigest())

def runtime(*args,**kwargs):
    q.runtime(*args,**kwargs)
