"""R6B13-R3 held targeted exact duplicate isolation; identity-only successor. No native authority."""
from hashlib import sha256
import inspect
from pathlib import Path
import numpy as np
from . import r6b13_native as n, r6b13_qualification as q
from . import r6b13_artifacts as a, r6b13r1_duplicate as diag
from . import r6b13_bootstrap as boot, r6b11_native as old

ID='H4IARL_CAP1_R6B13R3_NATIVE_GO'
OUT='m463_runs/m470_h4_m42_cap_r6b13r3_native'
CAP=12930
TICKS=100
LANE=5
STREAM=131
O_PIN='e534e4a17094ac80f52fcc1dce6a16f2ae35a6f654831a42836dd480b23cefc3'
INITIAL='318aea1edf23041d9ba7a2aed1cbabca04fb562f3d957895f2b7d9d552645b4f'
NATIVE_PIN='4d0b6f10fcbcd3b8326915330547fabf4a6b1e6d'
BOOT_PIN='e15ea5cb8d92c6bc15c322e8387228f24a8b4783'
# Deliberately no public runtime route, no owner release or constructor here.
require=q.require


def replace(code,before,after):
    require(code.count(before)==1,'R1_ANCHOR')
    return code.replace(before,after,1)


def pinned_source(module,pin):
    require(q.blob(Path(inspect.getfile(module)).read_bytes())==pin,'R1_SOURCE_PIN')


def project_native(source):
    # Isolated class, not a global mutation of the consumed implementation.
    source=replace(source,'from . import production as p,r6b4_diagnostic as d,actor',
                   'from . import production as p,r6b4_diagnostic as d')
    source=replace(source,"ctx['r5f_attempted']=True",
                   "ctx['r5f_attempted']=True\n        from . import actor")
    source=replace(source,"ctx.get('r6b13_admitted') is True",
                   "ctx.get('r6b13r1_admitted') is True")
    source=replace(source,"ctx['authorization'].get('scope',{}).get('native_steps_max')==cap",
                   "ctx['authorization'].get('scope',{}).get('native_steps_max')==cap==12930")
    source=replace(source,'*,off=False,tick=-1):','*,off=False,tick=-1,recorded_action=None):')
    source=replace(source,"        self.p.r5f_check_gpu(self.gpu())\n        self.charge.reserve",
        """        inferred=np.asarray(action).copy()
        if recorded_action is not None:
            require(policy=='O' and not off and tuple(indices)==(5,) and tick==99
                    and self.charge.used==12929 and not np.any(offset),'R1_FIXED_SCOPE')
            fixed=np.asarray(recorded_action)
            require(fixed.shape==(1,29) and fixed.dtype==np.float32
                    and np.isfinite(fixed).all() and np.all(np.abs(fixed)<=1),'R1_FIXED_ACTION')
            action=self.jp.asarray(fixed)
            require(exact(action,fixed),'R1_FIXED_TRANSPORT')
        self.p.r5f_check_gpu(self.gpu())
        self.charge.reserve""")
    source=replace(source,"capture=dict(pre=np.asarray(state.obs['state']),action=np.asarray(action),",
                   "capture=dict(pre=np.asarray(state.obs['state']),inferred=inferred,action=np.asarray(action),")
    compile(source,'<R6B13R1 Native>','exec')
    return source


def compare_fields(expected,actual):
    require(set(expected)==set(actual),'R1_FIELDS')
    return [k for k in sorted(expected) if not n.exact(expected[k],actual[k])]


def prior_prefix(path):
    retained=a.decode(Path(path),O_PIN)
    require(set(retained)=={'trace','chain','delta','census','initial_sha'}
            and retained['initial_sha']==INITIAL
            and len(retained['census'])==128
            and retained['census'][LANE]==dict(assigned_episode=0,event=dict(
                direction=0,dose=0.27611079812049866,episode=0,motion=0,phase=2,tick=99),
                group=0,lane=5,tier=-1),'R1_RETAINED_EVENT')
    require(all(v.shape[:2]==(608,128) for v in retained['trace'].values())
            and set(retained['chain'])==set(n.chain.FIELDS)
            and all(v.shape[:2]==(608,128) for v in retained['chain'].values())
            and retained['delta'].shape==(608,128,2),'R1_RETAINED_SHAPE')
    return retained


def classify(same,compact,fixed,inference_exact):
    if not same: return 'SAME_SHAPE_MISMATCH_HOLD'
    if compact and fixed: return 'DUPLICATE_REPRODUCED_EXACT_HOLD'
    if not compact and fixed and not inference_exact: return 'INFERENCE_PATH_ISOLATED_HOLD'
    return 'COMPACT_NATIVE_OR_CAPTURE_MISMATCH_HOLD'


def run_held(native,retained):
    """Call only from separately admitted typed native callback.
    Compare original prefix, then same graph replay and two compact controls.
    Failed comparisons are diagnostic outcomes, NEVER equivalence approval.
    """
    j=native.jax
    require(native.ctx.get('r6b13r1_admitted') is True and native.charge.cap==CAP
            and native.charge.used==0,'R1_DRIVER_CONTEXT')
    ids=tuple(range(128))
    clone=lambda s:j.tree_util.tree_map(lambda x:x,s)
    state=clone(native.initial)
    require(n.tree_digest(j,state)==retained['initial_sha']==INITIAL,'R1_INITIAL')
    zero=np.zeros((128,29),np.float32)
    for tick in range(TICKS):
        before=clone(state)
        keys=native.keys(tick,ids,STREAM)
        state,row,side,cap=native.dispatch('O',state,ids,keys,zero,tick=tick)
        bad=compare_fields({k:v[tick] for k,v in retained['trace'].items()},row)
        bad+=compare_fields({k:v[tick] for k,v in retained['chain'].items()},
                            {k:side[k] for k in n.chain.FIELDS})
        require(not bad and n.exact(side['delta'],retained['delta'][tick]),
                'R1_PREFIX_MISMATCH_TICK_%d_%s'%(tick,','.join(bad)[:256]))
    require(native.charge.used==12800 and bool(np.any(side['delta'][LANE]))
            and not np.any(retained['delta'][:99,LANE]),'R1_ANCHOR_EVENT')
    post=clone(state)
    expected_action=cap['action'].copy()
    event=dict(pre=j.device_get(n.gather_state(j,before,[LANE],128)),
               post=j.device_get(n.gather_state(j,post,[LANE],128)),
               row={k:v[LANE:LANE+1].copy() for k,v in row.items()},
               side={k:v[LANE:LANE+1].copy() if isinstance(v,np.ndarray) else v
                     for k,v in side.items()},
               action=expected_action[LANE:LANE+1].copy(),
               key=np.asarray(keys[LANE:LANE+1]).copy())
    def audit(after,r,s,c,index,size):
        # Diagnose selected lane, including exact digest/schema and all original predicates.
        return diag.audit_duplicate(j,n.gather_state,n.tree_digest,event,
            n.gather_state(j,after,[index],size),
            {k:v[index:index+1] for k,v in r.items()},
            {k:v[index:index+1] if isinstance(v,np.ndarray) else v for k,v in s.items()},
            {k:v[index:index+1] for k,v in c.items()},1,n.chain.FIELDS)
    after,r,s,c=native.dispatch('O',clone(before),ids,keys,zero,tick=99)
    full=dict(post_exact=n.tree_digest(j,post)==n.tree_digest(j,after),
              row_mismatch=compare_fields(row,r),
              action_exact=n.exact(expected_action,c['action']),
              side_mismatch=compare_fields({k:v for k,v in side.items() if isinstance(v,np.ndarray)},
                                           {k:v for k,v in s.items() if isinstance(v,np.ndarray)}))
    same=audit(after,r,s,c,LANE,128)
    full_ok=bool(full['post_exact'] and full['action_exact'] and not full['row_mismatch']
                 and not full['side_mismatch'] and same['exact'])
    result=dict(full=full,same_shape=same,compact=None,fixed=None,
                prefix_ticks=100,prefix_exact=True,anchor_lane=LANE,anchor_tick=99,
                pre_sha=n.tree_digest(j,event['pre']),post_sha=n.tree_digest(j,event['post']),
                action_sha=sha256(event['action'].tobytes()).hexdigest())
    if full_ok:
        k=native.jp.asarray(event['key']);z=np.zeros((1,29),np.float32)
        pre=lambda:n.gather_state(j,event['pre'],[0],1)
        after,r,s,c=native.dispatch('O',pre(),(LANE,),k,z,tick=99)
        result['compact']=audit(after,r,s,c,0,1)
        result['compact_inference']=diag.array_witness(event['action'],c['inferred'])
        after,r,s,c=native.dispatch('O',pre(),(LANE,),k,z,tick=99,recorded_action=event['action'])
        result['fixed']=audit(after,r,s,c,0,1)
        result['fixed_inference']=diag.array_witness(event['action'],c['inferred'])
        require(native.charge.used==CAP,'R1_FINAL_CHARGE')
    else:require(native.charge.used==12928,'R1_EARLY_CHARGE')
    native.frozen()
    result.update(status=classify(full_ok,
                    bool(result['compact'] and result['compact']['exact']),
                    bool(result['fixed'] and result['fixed']['exact']),
                    bool(result.get('compact_inference',{}).get('exact'))),
                  actual_transitions=native.charge.used,duplicate_gate_closed=False,
                  diagnostic_only=True,typed_parent_unchanged=True,actual_resets=1,
                  probe_optimizer_updates=0,ppo_optimizer_updates=0,normalizer_updates=0,
                  production_committed_rollouts=0,**q.DENIALS)
    return result


def callback(root,ctx,network,payload,wrapped,initial):
    from . import production as p,r6b11_curriculum as curriculum
    require(p.r5f_require_context(root) is ctx and ctx.get('r6b13r1_admitted') is True
            and ctx['authorization']['id']==ID and ctx['r6b13_callback'] is callback
            and ctx.get('r6b13r1_class') is not None,'R1_CALLBACK')
    retained=prior_prefix(ctx['r6b13r1_retained'])
    journal=a.Journal(ctx['out'],CAP);ctx['r6b13_journal']=journal
    try:
        src=curriculum.project_scheduler((Path(root)/'m463_coverage_env.py').read_bytes())
        native=ctx['r6b13r1_class'](root,ctx,network,payload,wrapped,initial,src,CAP)
        result=run_held(native,retained)
    finally:journal.close()
    jp=a.digest(journal.path,a.JOURNAL_CAP)
    calls,used=a.read_journal(journal.path,jp,CAP)
    require(used==result['actual_transitions'] and len(calls) in (101,103),'R1_JOURNAL')
    expected=[('O',list(range(128)),t,False) for t in range(100)]+[('O',list(range(128)),99,False)]
    if used==CAP:expected += [('O',[5],99,False)]*2
    require([(c['policy'],c['indices'],c['tick'],c['off']) for c in calls]==expected,'R1_JOURNAL_ORDER')
    return dict(result,journal_sha256=jp)


def held_bindings():
    """Generate exact successor callback/class/bootstrap without dispatch."""
    from . import production as p,qualification as qa,r6b4_diagnostic as d,r6b11_curriculum as curriculum
    pinned_source(n,NATIVE_PIN);pinned_source(boot,BOOT_PIN)
    for mod in (p,qa,d):old.pin(mod)
    code=project_native(inspect.getsource(n.Native))
    scope=dict(vars(n),ID=ID)
    exec(compile(code,'<R6B13R1 Native>','exec'),scope)
    cls=scope['Native']
    def build(fn,project,scope):
        source=project(inspect.getsource(fn))
        exec(compile(source,'<R6B13R1 held>','exec'),scope)
        return scope['r6b4_bootstrap' if fn.__name__=='r5f_run' else fn.__name__],sha256(source.encode()).hexdigest()
    env,env_sha=build(p.environment_class,old.project_environment,dict(vars(p),_r6b11_compose=old.compose))
    make,make_sha=build(p.make_environment,
        lambda s:old.replace(old.project_make_environment(s),'r6b11_admitted','r6b13r1_admitted'),
        dict(vars(p),_r6b11_id=ID,_r6b11_contract=curriculum.CONTRACT,_r6b11_environment_class=env))
    eb,eb_sha=build(qa.native_environment_bootstrap,old.project_env_bootstrap,
                    dict(vars(qa),_r6b11_make_environment=make))
    def projection(s):return replace(boot.project_bootstrap(s),n.ID,ID)
    runner,run_sha=build(p.r5f_run,projection,dict(vars(p),r6b4_online_identity=d.online_identity,
                                     _r6b11_env_bootstrap=eb,r6b13_callback=callback))
    # The generated function is named r6b4_bootstrap by historical projection.
    return runner,cls,dict(native=sha256(code.encode()).hexdigest(),environment=env_sha,
                            make=make_sha,env_bootstrap=eb_sha,bootstrap=run_sha)


def runtime(*args,**kwargs):
    raise RuntimeError('R6B13R1_OWNER_NATIVE_GO_HOLD')
