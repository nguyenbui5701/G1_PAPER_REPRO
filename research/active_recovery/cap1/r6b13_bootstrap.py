"""Exact isolated bootstrap projection from qualified R6B11 source.
No native construction at import or held_bindings; actual admission separate.
"""
from hashlib import sha256
import inspect
from pathlib import Path
from . import r6b13_native as n,r6b13_integrated as i,r6b13_artifacts as a,r6b13_replay as replay
from . import r6b13_qualification as q,r6b11_native as old,r6b11_curriculum as curriculum

def callback(root,ctx,network,payload,wrapped,initial):
    from . import production as p
    q.require(p.r5f_require_context(root) is ctx and ctx['r6b13_callback'] is callback,'CALLBACK')
    auth=ctx['authorization'];cfg=auth['search']
    journal=a.Journal(ctx['out'],auth['scope']['native_steps_max']);ctx['r6b13_journal']=journal
    sink=a.Sink(ctx['out'])
    try:
        source=curriculum.project_scheduler((Path(root)/'m463_coverage_env.py').read_bytes())
        metric=q.bind_recovery((Path(root)/'m463_gate3_cp_eval.py').read_bytes())
        native=n.Native(root,ctx,network,payload,wrapped,initial,source,auth['scope']['native_steps_max'])
        result=i.run_held(native,metric,**cfg,sink=sink)
        native.frozen()
    finally:journal.close()
    jp=a.digest(journal.path,a.JOURNAL_CAP)
    independent=replay.replay(sink,jp,cfg,auth['decision'],metric)
    summarized=[{k:x[k] for k in ('group','motion','lane','status')} for x in independent['rows']]
    q.require(result['rows']==summarized and all(result[k]==independent[k] for k in result.keys()&independent.keys() if k!='rows')
              and result['actual_transitions']==ctx['charged_steps'],'REPLAY_RESULT')
    result.update(independent)
    return dict(result,status='PHYSICAL_UTILITY_DIAGNOSTIC_HOLD',artifact_pins=sink.pins,
        journal_sha256=jp,artifact_raw_bytes=sink.raw,artifact_stored_bytes=sink.size,
        typed_parent_unchanged=True,actual_resets=1,probe_optimizer_updates=0,ppo_optimizer_updates=0,
        normalizer_updates=0,production_committed_rollouts=0)

def project_bootstrap(source):
    code=old.project_bootstrap(source)
    for x,y in ((old.ID,n.ID),
        ("ctx.update(r6b11_payload=payload,r6b11_network=net,r6b11_callback=r6b11_callback)",
         "ctx.update(r6b13_payload=payload,r6b13_network=net,r6b13_callback=r6b13_callback)"),
        ("result=r6b11_callback(root,ctx,net,payload,wrapped,initial,ctx['r6b11_scale'])",
         "result=r6b13_callback(root,ctx,net,payload,wrapped,initial)"),
        ("r6b4_scope.copy()","ctx['authorization']['scope'].copy()"),
        ("2*1024**3+(336+17)*1024**2","2*1024**3+(152+16+1)*1024**2")):
        code=old.replace(code,x,y)
    compile(code,'<R6B13 held bootstrap>','exec')
    return code

def held_bindings():
    from . import production as p,qualification as qa,r6b4_diagnostic as d
    for mod in (p,qa,d):old.pin(mod)
    def build(fn,project,scope):
        source=project(inspect.getsource(fn))
        exec(compile(source,'<R6B13 held projection>','exec'),scope)
        return scope[fn.__name__],sha256(source.encode()).hexdigest()
    env,env_sha=build(p.environment_class,old.project_environment,dict(vars(p),_r6b11_compose=old.compose))
    def make_project(source):
        return old.replace(old.project_make_environment(source),'r6b11_admitted','r6b13_admitted')
    make,make_sha=build(p.make_environment,make_project,
        dict(vars(p),_r6b11_id=n.ID,_r6b11_contract=curriculum.CONTRACT,_r6b11_environment_class=env))
    env_boot,env_boot_sha=build(qa.native_environment_bootstrap,old.project_env_bootstrap,
        dict(vars(qa),_r6b11_make_environment=make))
    code=project_bootstrap(inspect.getsource(p.r5f_run))
    scope=dict(vars(p),r6b4_online_identity=d.online_identity,_r6b11_env_bootstrap=env_boot,r6b13_callback=callback)
    exec(compile(code,'<R6B13 bootstrap>','exec'),scope)
    return scope['r6b4_bootstrap'],dict(environment=env_sha,make=make_sha,env_bootstrap=env_boot_sha,
        bootstrap=sha256(code.encode()).hexdigest())

def runtime(*args,**kwargs):
    raise RuntimeError('R6B13_OWNER_NUMERIC_AND_NATIVE_GO_HOLD')
