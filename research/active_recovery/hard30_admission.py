"""Candidate-only Hard30 integration, deliberately non-dispatchable.
The production supervisor, resource acceptance and marker are not provided here.
"""
import ast
import hashlib
import math
from pathlib import Path
from . import hard30 as h

LEGACY = {
    'm463_push_ppo_train.py': '1b9dbbeb5720ef74d48f2999c724d88f5dee767c',
    'm463_instrument_brax.py': '4ccd27e5c0c26708566a610d214c560b8f0febd3',
    'research/active_recovery/train.py': '05ab29b5b403cfecc0fe980ff8e423252d50d55d',
    'research/active_recovery/ledger.py': 'c7ac90d8256097a13ba23a8ed0f90a5363181a86',
    'research/active_recovery/instrumentation.py': 'c81127b6f2116f9089145ddeb4a2a7975d091eb7',
    'research/active_recovery/runtime.py': '1cbe7bf273988f94feff660d45c74ff91b7ca120',
}
CAP = dict(training=29884416, optimizer=4560, evaluation=12000,
           train_reset_lanes=65536, eval_reset_lanes=12)
SHAPE = (8192, 32)


def schedule():
    prefix = ('template_reset_before','template_reset_after','restore_payload',
              'restore_reset_before','restore_reset_after','initial')
    epoch = ('epoch',) + ('chunk_before','chunk_after','chunk_ledger')*4 + (
        'reset_before','reset_after','eval_before','eval_after','checkpoint')
    return prefix + epoch*6 + ('finish',)


class Budget:
    def __init__(self):
        self.attempted = dict.fromkeys(CAP, 0)
        self.recorded = dict.fromkeys(CAP, 0)
        self.events = []
        self.complete = False

    def advance(self, event):
        seq = schedule(); i = len(self.events)
        h.require(not self.complete and i < len(seq) and seq[i] == event, 'BUDGET_SEQUENCE')
        charge = {}; target = None
        if event in ('template_reset_before','restore_reset_before','reset_before',
                     'template_reset_after','restore_reset_after','reset_after'):
            target = 'attempted' if event.endswith('before') else 'recorded'
            charge = {'train_reset_lanes':8192}
        elif event in ('chunk_before','chunk_ledger'):
            n = h.ROLLOUTS[self.events.count('chunk_ledger')]
            target = 'attempted' if event == 'chunk_before' else 'recorded'
            charge = {'training':n*262144,'optimizer':n*40}
        elif event in ('eval_before','eval_after'):
            target = 'attempted' if event == 'eval_before' else 'recorded'
            charge = {'evaluation':2000,'eval_reset_lanes':2}
        if target:
            nxt = dict(getattr(self,target))
            for k,v in charge.items():
                nxt[k] += v
                h.require(nxt[k] <= CAP[k] and (target != 'recorded' or nxt[k] <= self.attempted[k]), 'BUDGET_'+k)
            setattr(self,target,nxt)
        if event == 'finish':
            h.require(self.attempted == self.recorded == CAP, 'BUDGET_FINAL')
            self.complete = True
        self.events.append(event)

    def snapshot(self):
        return dict(attempted=dict(self.attempted),recorded=dict(self.recorded),events=list(self.events),complete=self.complete)


def source(root, name, blob):
    p = Path(root)/name
    h.require(p.is_file() and not p.is_symlink(), 'PIN_PATH '+name)
    raw = p.read_bytes()
    actual = hashlib.sha1(('blob %d\0' % len(raw)).encode()+raw).hexdigest()
    h.require(actual == blob, 'PIN_BLOB '+name)
    return raw.decode('utf8')


def definition(src, name):
    nodes = [n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name == name]
    h.require(len(nodes)==1 and not nodes[0].decorator_list, 'DEF '+name)
    n = nodes[0]
    return '\n'.join(src.splitlines()[n.lineno-1:n.end_lineno])+'\n'


def patch(src, edits):
    out = src
    for a,b in edits:
        out = h.once(out,a,b)
    back = out
    for a,b in reversed(edits):
        back = h.once(back,b,a)
    h.require(back == src, 'PROJECTION_REVERSE')
    return out


def held_environment_type(root):
    """Bind projected step functions in isolated namespaces; constructor stays HOLD."""
    import inspect
    import jax.numpy as jp
    import m463_coverage_env as legacy
    from . import env
    steps = h.projected_sources(root)
    for mod,name in ((legacy,'m463_coverage_env.py'),(env,'research/active_recovery/env.py')):
        h.require(Path(inspect.getfile(mod)).resolve()==(Path(root)/name).resolve(), 'NATIVE_MODULE '+name)
    ns = dict(vars(legacy),hard30=h)
    for label in ('coverage','ptr','clear'):
        exec(compile(steps[label],'<hard30 '+label+'>','exec'),ns)
    vn = dict(vars(env),hard30_clear_step=ns['hard30_clear_step'])
    exec(compile(steps['v1'],'<hard30 v1>','exec'),vn)

    class Hard30HeldCoverageJoystick(env.IARLHeldCoverageJoystick):
        def __init__(self,*,config):
            raise RuntimeError('HARD30_NATIVE_CONSTRUCTOR_HELD')

        def reset(self,rng):
            state = super().reset(rng)
            return state.replace(info={**state.info,h.FIELD:jp.asarray(0,jp.int32)})

        def step(self,state,action):
            return vn['hard30_v1_step'](self,state,action)
    return Hard30HeldCoverageJoystick


def verify_typed_payload(jax,np,optax,serialization,template,payload,root):
    """Independent exact M37 restore; no fallback to M30 or policy-only weights."""
    from m463_push_ppo_train import ptr_typed_leaves,h4m12_tree_equal
    evidence = h.parent_evidence(root); p = Path(root)/h.PARENT
    raw = h.pin(p/h.FULL,h.PINS[h.FULL])
    h.require(set(payload)=={'training_state','local_key','key_envs','eval_key'},'PAYLOAD_KEYS')
    independent = serialization.from_bytes(template,raw)
    h4m12_tree_equal(jax,np,payload,independent,'HARD30_TYPED_PAYLOAD')
    h.require(jax.tree_util.tree_structure(payload)==jax.tree_util.tree_structure(template),'PAYLOAD_TREE')
    leaves = lambda v:jax.device_get(jax.tree_util.tree_leaves(v))
    ptr_typed_leaves(np,leaves(payload),leaves(template))
    ts = payload['training_state']
    adam = [v for v in jax.tree_util.tree_leaves(ts.optimizer_state,is_leaf=lambda v:isinstance(v,optax.ScaleByAdamState)) if isinstance(v,optax.ScaleByAdamState)]
    h.require(len(adam)==1,'ADAM_LAYOUT')
    vals = [np.asarray(jax.device_get(v)) for v in (ts.env_steps,adam[0].count,ts.normalizer_params.count)]
    h.require(all(v.shape==() for v in vals) and vals[0].dtype.kind in 'iu' and vals[1].dtype.kind in 'iu' and vals[2].dtype==np.float32 and [v.item() for v in vals]==list(h.INITIAL.values()),'TYPED_COUNTERS')
    local,keys,ev = (np.asarray(jax.device_get(payload[k])) for k in ('local_key','key_envs','eval_key'))
    rng = evidence['rng']
    h.require(local.dtype==keys.dtype==ev.dtype==np.uint32 and local.shape==ev.shape==(2,) and keys.shape==(1,8192,2) and local.tolist()==rng['local_key'] and ev.tolist()==rng['eval_key'] and hashlib.sha256(keys.tobytes()).hexdigest()==rng['reset_sha256'],'TYPED_RNG')
    policy = (ts.normalizer_params,ts.params)
    h4m12_tree_equal(jax,np,policy,serialization.from_bytes(policy,h.pin(p/h.POLICY,h.PINS[h.POLICY])),'HARD30_POLICY_EQUAL')
    return True


def project_state(state,jax,np,*,reset=False):
    from .train import project_state as v1_project
    info = dict(state.info); value = info.pop(h.FIELD)
    q = np.asarray(jax.device_get(value))
    h.require(q.shape==(1,8192) and q.dtype==np.int32 and np.all((q>=0)&(q<=2)), 'STATE_STRATUM')
    if reset:
        h.require(np.all(q==0),'STATE_RESET')
    return v1_project(state.replace(info=info),jax,np,reset=reset)


def stratum_bad(xp,x,before,after,shape=SHAPE):
    """Actual Transition checks; no reward/observation changes, JIT-safe."""
    g=x[h.FIELD]; b=before[h.FIELD]; a=after[h.FIELD]
    h.require(g.shape==shape and b.shape==a.shape==shape[:1] and g.dtype==b.dtype==a.dtype==xp.int32,'STRATUM_SCHEMA')
    old=xp.concatenate((b[:,None],g[:,:-1]),axis=1)
    boundary=x['h4_boundary']==1; nominal=x['m463_no_push']==1
    e=x['m463_event']==1; rep=x['m463_repeat']==1; first=e&~rep
    hard=g==2; age=x['h4_age']; due=x['h4_target']; mag=x['m463_magnitude']; direction=x['m463_direction']
    bad=(g<0)|(g>2)|((g==0)!=nominal)|(x['h4_class']!=xp.where(g==0,0,1))|((~boundary)&(g!=old))|(g[:,-1:]!=a[:,None])
    bad=bad|(nominal&e)|(rep&~e)|(hard&((direction!=2)&(direction!=3)))
    bad=bad|(hard&boundary&((due<240)|(due>300)))
    bad=bad|(hard&e&((age<due)|(age>due+8)|~xp.isfinite(mag)))
    bad=bad|(hard&((x['h4_repeat_assigned']==1)!=first))
    bad=bad|(hard&first&((due<240)|(due>300)|(age<240)|(age>308)|(mag<xp.asarray(.45,xp.float32))|(mag>=xp.asarray(.60,xp.float32))|((x['m463_phase_matched']!=1)&(age!=due+8))))
    gap=x['m463_repeat_gap']; target_gap=gap-(age-due)
    bad=bad|(hard&rep&((gap<15)|(gap>38)|(target_gap<15)|(target_gap>30)|(mag<xp.asarray(.35,xp.float32))|(mag>=xp.asarray(.60,xp.float32))|((x['m463_repeat_side_matched']!=1)&(age!=due+8))))
    return bad


def actual_batch(xp,data,before,after,before_done,after_done):
    from .instrumentation import actual_batch as v1_actual
    return v1_actual(xp,data,before,after,before_done,after_done)|stratum_bad(xp,data.extras['state_extras'],before,after)


def exposure_counts(xp,x,valid):
    g=x[h.FIELD]; e=x['m463_event']==1; rep=x['m463_repeat']==1
    count=lambda mask:xp.where(valid,xp.sum(mask.astype(xp.float32)),xp.asarray(0.,xp.float32))
    out={}
    for j in range(3):
        q=g==j; prefix='hard30_'+str(j)+'_'
        for name,mask in (('rows',q),('assign',q&(x['h4_boundary']==1)),('first',q&e&~rep),('repeat',q&rep),('repeat_assigned',q&(x['h4_repeat_assigned']==1)),('first_closed',q&(x['h4_first_closed']==1)),('repeat_closed',q&(x['h4_repeat_closed']==1))):
            out[prefix+name]=count(mask)
        for m in range(6):
            for d in range(6):
                for k,mask in ((1,e&~rep),(2,rep)):
                    out[f'{prefix}event_{m}_{d}_{k}']=count(q&mask&(x['h4_motion']==m)&(x['m463_direction']==d))
        for k in (1,2):
            for tick in (10,25,50,100,250):
                out[f'{prefix}tail_{k}_{tick}']=count(q&(x['h4_tick_kind']==k)&(x['h4_tick_age']==tick)&(x['h4_tick_survived']==1))
    return out


def reduce(xp,reward,x,bad,valid):
    from .ledger import reduce as v1_reduce
    out=v1_reduce(xp,reward,x,bad,valid)
    out.update(exposure_counts(xp,x,valid))
    return out


def generated_held_source(raw):
    """Exact V1 PPO projection. The execution HOLD remains unconditional."""
    from .instrumentation import make_held_source
    from .acceptance import HELD_SHA
    from . import config as c
    import m463_instrument_brax as b
    held,original=make_held_source(raw)
    h.require(hashlib.sha256(held.encode()).hexdigest()==HELD_SHA and original==b.PINNED_SHA,'V1_GENERATED_PIN')
    fields=b.EXT_FIELDS+b.H4_EXT_FIELDS+b.R12_FIELDS+b.PTR_FIELDS+b.PTR_CLEAR_FIELDS+c.FIELDS
    fmt=lambda fs:"extra_fields=('truncation', "+', '.join(repr(k) for k in fs)+'),'
    carry=tuple(c.PREFIX+k for k in c.CARRY)
    capture=lambda keys:"    iarl_before={k:state.info[k] for k in "+repr(keys)+"}\n"
    result=patch(held,(
        ("raise RuntimeError('IARL_V1_GENERATED_EXECUTION_HOLD')","raise RuntimeError('HARD30_GENERATED_EXECUTION_HOLD')"),
        (fmt(fields),fmt(fields+(h.FIELD,))),
        (capture(carry),capture(carry+(h.FIELD,))),
        ("k.startswith(('r12_','ptr_','iarl_'))","k.startswith(('r12_','ptr_','iarl_','hard30_'))"),
        ('from research.active_recovery.instrumentation import actual_batch,reduce','from research.active_recovery.hard30_admission import actual_batch,reduce'),
        ('num_timesteps != 9961472 or num_evals != 3','num_timesteps != 29884416 or num_evals != 7'),
        ('num_training_steps_per_epoch != 19 or num_evals != 3','num_training_steps_per_epoch != 19 or num_evals != 7'),
        ('or num_resets_per_eval != 1 or num_timesteps != 9961472','or num_resets_per_eval != 1 or num_timesteps != 29884416'),
        ('m470_resume_expected_steps != 25690112','m470_resume_expected_steps != 35651584'),
        ("_m470_sha(m470_raw).hexdigest() != '"+c.PARENT_SHA+"'","_m470_sha(m470_raw).hexdigest() != '"+h.PINS[h.FULL]+"'"),
        ('total_steps != 35651584','total_steps != 65536000'),
    ))
    h.require(result.count("raise RuntimeError('HARD30_GENERATED_EXECUTION_HOLD')")==1 and result.count('jax.lax.cond(r12_valid,r12_update,r12_reject,None)')==1,'GENERATED_GUARD')
    compile(result,'<Hard30 held PPO>','exec')
    return result,original


def ledger_projection(root):
    """Reuse exact legacy validators with only prospective 3x horizon/floors.
    No legacy global mutation and no artificial splitting/padding of real rows.
    """
    import inspect
    import m463_push_ppo_train as t
    from . import train,ledger
    modules=((t,'m463_push_ppo_train.py'),(train,'research/active_recovery/train.py'),(ledger,'research/active_recovery/ledger.py'))
    raw={}
    for mod,path in modules:
        h.require(Path(inspect.getfile(mod)).resolve()==(Path(root)/path).resolve(),'LEDGER_MODULE '+path)
        raw[path]=source(root,path,LEGACY[path])
    tn=dict(vars(t),PTR_CLEAR_ROLLOUTS=h.ROLLOUTS)
    for name,edits in (
        ('ptr_clear_chunk_size',(('1 <= index <= 8','1 <= index <= 24'),)),
        ('ptr_clear_check_rows',()),
        ('ptr_clear_read_ledgers',(('len(rows)!=8 or len(epochs)!=2','len(rows)!=24 or len(epochs)!=6'),
            ('halves[name][(j-1)//4]','halves[name][(j-1)//12]'),
            ("totals[name]['collected']!=38 or totals[name]['batch_committed']!=38","totals[name]['collected']!=114 or totals[name]['batch_committed']!=114"),
            ('nominal>=1741812','nominal>=5225436'),("d['nonzero_consumed']>=10000","d['nonzero_consumed']>=30000"),
            ("c['nonzero_consumed']>=10000","c['nonzero_consumed']>=30000"),('=v>=1000','=v>=3000'),('>=floor','>=3*floor'))),
    ):
        code=patch(definition(raw[modules[0][1]],name),edits)
        exec(compile(code,'<Hard30 '+name+'>','exec'),tn)
    vn=dict(vars(train),hard30_base_read=tn['ptr_clear_read_ledgers'])
    code=patch(definition(raw[modules[1][1]],'exposure'),(
        ('from m463_push_ppo_train import ptr_clear_read_ledgers','ptr_clear_read_ledgers=hard30_base_read'),
        ('ledgers[:4]','ledgers[:12]'),('ledgers[4:]','ledgers[12:]'),('>=1977625','>=5932875'),("total['iarl_eligible']>=10000","total['iarl_eligible']>=30000"),("h['iarl_eligible']>=1000","h['iarl_eligible']>=3000")))
    exec(compile(code,'<Hard30 V1 exposure>','exec'),vn)
    ln=dict(vars(ledger),hard30_chunk_size=tn['ptr_clear_chunk_size'],core_exposure=vn['exposure'])
    code=patch(definition(raw[modules[2][1]],'check_chunk'),(('    import m463_push_ppo_train as t\n','    # Hard30 isolated chunk contract.\n'),('t.ptr_clear_chunk_size(j)','hard30_chunk_size(j)')))
    exec(compile(code,'<Hard30 V1 check chunk>','exec'),ln)
    exec(compile(definition(raw[modules[2][1]],'exposure'),'<Hard30 V1 ledger>','exec'),ln)
    return ln['exposure']


def check_exposure(row):
    """Independent compact hard-vs-broad reconciliation of committed rows."""
    idx=row['index']; h.require(type(idx) is int and 1<=idx<=24,'EXPOSURE_INDEX')
    cap=h.ROLLOUTS[idx-1]*262144; z=row['hard30']; broad=row['broad']
    names=('rows','assign','first','repeat','repeat_assigned','first_closed','repeat_closed')
    expected={f'hard30_{g}_{n}' for g in range(3) for n in names}
    expected|={f'hard30_{g}_event_{m}_{d}_{k}' for g in range(3) for m in range(6) for d in range(6) for k in (1,2)}
    expected|={f'hard30_{g}_tail_{k}_{tick}' for g in range(3) for k in (1,2) for tick in (10,25,50,100,250)}
    h.require(set(z)==expected and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=cap and int(v)==v for v in z.values()),'EXPOSURE_SCHEMA')
    v=lambda g,n:z[f'hard30_{g}_{n}']
    h.require(sum(v(g,'rows') for g in range(3))==cap,'EXPOSURE_ROWS')
    for n,bn in (('rows','steps'),('assign','assign'),('first','first_events'),('repeat','repeat_events'),('repeat_assigned','repeat_assigned'),('first_closed','first_closed'),('repeat_closed','repeat_closed')):
        for j,groups in ((0,(0,)),(1,(1,2))):
            h.require(sum(v(g,n) for g in groups)==broad[f'm463_h4_class_{j}_{bn}_per_rollout'],'EXPOSURE_BROAD '+n)
    h.require(all(v(0,n)==0 for n in names if n not in ('rows','assign')),'NOMINAL_LEAK')
    h.require(v(2,'repeat_assigned')==v(2,'first'),'HARD_REPEAT_ASSIGN')
    for g in range(3):
        for k,n in ((1,'first'),(2,'repeat')):
            h.require(sum(v(g,f'event_{m}_{d}_{k}') for m in range(6) for d in range(6))==v(g,n),'EXPOSURE_CELL')
            if g==2:
                h.require(all(v(g,f'event_{m}_{d}_{k}')==0 for m in range(6) for d in (0,1,4,5)),'HARD_DIRECTION')
    return True


def exposure(root,rows,epochs):
    h.require(len(rows)==24 and len(epochs)==6,'EXPOSURE_LENGTH')
    for row in rows:check_exposure(row)
    report=ledger_projection(root)(rows,epochs)
    h.require(len(report['checks'])==64,'V1_64_INVENTORY')
    sums=lambda rr:{k:sum(row['hard30'][k] for row in rr) for k in sorted(rows[0]['hard30'])}
    report.update(hard30=sums(rows),hard30_halves=[sums(rows[:12]),sums(rows[12:])],
                  hard30_epochs=[sums(rows[i:i+4]) for i in range(0,24,4)],
                  hard30_exposure_status='DESCRIPTIVE_PENDING_ADMISSION',promotion_authorized=False)
    return report


def epoch_steps():
    return [h.counters(n)['steps'] for n in range(4,25,4)]


def held_worker_sources(root):
    """Exact host callback/worker/reader source integration, still fail-closed.
    Future admission must bind independent reservation, generated guard and launcher.
    No runtime entrypoint exists and worker starts with an unconditional HOLD.
    """
    name='m463_push_ppo_train.py'; raw=source(root,name,LEGACY[name])
    edits={
        'ptr_clear_lat_counters':(),
        'ptr_clear_lat_chunk_callback':(
            ('clear={};lat={}','clear={};iarl={};hard30={}'),
            ("elif k.startswith('ptr_lat_'):lat[k[8:]]=float(a)","elif k.startswith('iarl_'):iarl[k]=float(a)\n            elif k.startswith('hard30_'):hard30[k]=float(a)"),
            ('        row=dict(index=j,','        ia_raw=np.asarray(jax.device_get(env_state.info[\'iarl_active\']))\n        if ia_raw.shape!=(1,8192) or ia_raw.dtype!=np.int32 or not np.isin(ia_raw,(0,1)).all():raise RuntimeError(\'HARD30_IARL_PENDING\')\n        ia=int(np.count_nonzero(ia_raw));ib=rows[-1][\'iarl_after\'] if j%4!=1 else 0\n        row=dict(index=j,'),
            ('clear=clear,lat=lat,','clear=clear,iarl=iarl,hard30=hard30,iarl_before=ib,iarl_after=ia,'),
            ('ptr_clear_lat_check_rows(j,clear,lat)','iarl_check_chunk(row);check_exposure(row)'),
            ('dcr_closed=da,clear_closed=ca)','dcr_closed=da,clear_closed=ca,iarl_closed=ia)')),
        'ptr_clear_lat_worker':(
            ('    h4m12_require(__name__==\'m463_push_ppo_train\'',"    raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')\n    h4m12_require(__name__=='research.active_recovery.hard30_admission'"),
            ("sys.modules.get('m463_push_ppo_train') is sys.modules[__name__]","sys.modules.get('m463_push_ppo_train') is legacy_module"),
            ('scaled.num_timesteps=9961472','scaled.num_timesteps=29884416'),('scaled.num_evals=3','scaled.num_evals=7'),
            ('num_timesteps=9961472,num_evals=3','num_timesteps=29884416,num_evals=7'),
            ('m470_resume_expected_steps=25690112','m470_resume_expected_steps=35651584'),
            ("'m463_ptr_clear_lat_v1_generated'","'m463_iarl_v1_hard30m_generated'"),
            ("n in (4,8) and len(r['clear_chunks'])","n in range(4,25,4) and len(r['clear_chunks'])"),
            ("row['ptr_host_reset_closed']=r['clear_epochs'][-1]['clear_closed']","row['ptr_host_reset_closed']=r['clear_epochs'][-1]['clear_closed']\n                row['iarl_host_reset_closed']=r['clear_epochs'][-1]['iarl_closed']"),
            ('row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0)','row.update(r12_host_reset_closed=0,ptr_host_reset_closed=0,iarl_host_reset_closed=0)'),
            ("n in (0,4),'CLEAR_EPOCH_INDEX'","n in range(0,24,4),'CLEAR_EPOCH_INDEX'"),
            ("n in (4,8) and v['step']==ptr_clear_lat_expected_counters(n)['steps'],'EVAL_STEP'","n in range(4,25,4) and v['step']==ptr_clear_lat_expected_counters(n)['steps'],'EVAL_STEP'"),
            ("n in (4,8) and v['step']==ptr_clear_lat_expected_counters(n)['steps'] and all","n in range(4,25,4) and v['step']==ptr_clear_lat_expected_counters(n)['steps'] and all"),
            ("n==8,'FINISH'","n==24,'FINISH'"),("row=counters(v['training_state'],8)","row=counters(v['training_state'],24)"),
            ("len(r['report_history'])<2 and step==(30670848,35651584)[len(r['report_history'])]","len(r['report_history'])<6 and step==epoch_steps()[len(r['report_history'])]"),
            ('if step==35651584:','if step==epoch_steps()[-1]:'),
            ('step in (30670848,35651584) and pending_policy is None','step in epoch_steps() and pending_policy is None'),
            ('step in (30670848,35651584) and pending_policy is not None','step in epoch_steps() and pending_policy is not None'),
            ('counters(ts,4 if step==30670848 else 8,False)','counters(ts,4*(epoch_steps().index(step)+1),False)'),
            ('if step==30670848:','if step!=epoch_steps()[-1]:'),
            ("k.startswith(('r12_','ptr_')) or k=='h4x_finite'","k.startswith(('r12_','ptr_','iarl_','hard30_')) or k=='h4x_finite'")),
        'ptr_clear_lat_read_complete':(
            ("r['parent']['parent_pins'][PTR_CLEAR_FULL]","r['parent']['pins'][PTR_CLEAR_FULL]"),
            (' or n!=8:',' or n!=24:'),('len(pre)!=8 or len(post)!=8 or len(epochs)!=2','len(pre)!=24 or len(post)!=24 or len(epochs)!=6'),
            ('len(reset_before)!=4 or len(reset_after)!=4','len(reset_before)!=8 or len(reset_after)!=8'),
            ('    expected_steps=[30670848,35651584]',"    if [v['iarl_host_reset_closed'] for v in reset_after]!=[0,0]+[e['iarl_closed'] for e in r['clear_epochs']]:raise RuntimeError('HARD30_READER_RESET_CARRY')\n    expected_steps=epoch_steps()"),
            ("[v['saved'] for v in ck]!=[False,True]","[v['saved'] for v in ck]!=[False]*5+[True]"),
            ('ptr_clear_lat_expected_counters(8)','ptr_clear_lat_expected_counters(24)')),
        'ptr_clear_lat_checkpoint_meta':(('ptr_clear_lat_expected_counters(8)','ptr_clear_lat_expected_counters(24)'),),
        'ptr_clear_lat_read_final':(('num_timesteps=9961472,num_evals=3','num_timesteps=29884416,num_evals=7'),),
        'ptr_clear_lat_read_partial':(("    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False)","    for row in r.get('clear_chunks',[]):\n        if row.get('passed') is True:iarl_check_chunk(row);check_exposure(row)\n    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False)"),),
    }
    result={}
    for fn,pairs in edits.items():
        code=patch(definition(raw,fn),pairs)
        compile(code,'<Hard30 '+fn+'>','exec');result[fn]=code
    h.require(result['ptr_clear_lat_worker'].count("raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')")==1,'WORKER_HOLD')
    return result


def held_worker_namespace(root):
    """Bind exact source in a private namespace; all admission/dispatch calls HOLD."""
    from functools import partial
    import m463_push_ppo_train as t
    h.require(t.ssrpc_static_no_native(),'WORKER_STATIC_ONLY')
    ledger_fn=ledger_projection(root)
    ln=ledger_fn.__globals__; vn=ln['core_exposure'].__globals__
    tn=vn['hard30_base_read'].__globals__
    def held(*args,**kwargs):
        raise RuntimeError('HARD30_PRODUCTION_ADMISSION_HELD')
    def spec():
        return dict(id='H4-IARL-V1-HARD30M',arm='cand',output=h.OUT,rollouts=list(h.ROLLOUTS),
                    budget=dict(CAP),parent_sha256=h.PINS[h.FULL],promotion_authorized=False)
    ns=dict(vars(t),__name__=__name__,legacy_module=t,
        PTR_CLEAR_ROLLOUTS=h.ROLLOUTS,PTR_CLEAR_CAP=dict(CAP),PTR_CLEAR_LAT_START=tuple(h.INITIAL.values()),
        PTR_CLEAR_LAT_OUT=Path(h.OUT),PTR_CLEAR_LAT_PARENT=Path(h.PARENT),PTR_CLEAR_FULL=h.FULL,
        PTR_CLEAR_LAT_PARENT_SHA=h.PINS[h.FULL],PTR_CLEAR_LAT_POLICY='m463_easy_repeat_support_longtrain_step_065536000.msgpack',
        PTR_CLEAR_LAT_FULL='m470_fullstate_step_065536000.msgpack',PTR_CLEAR_LAT_MANIFEST='m470_fullstate_step_065536000.json',
        PTR_CLEAR_LAT_ROLE='IARL_V1_HARD30M_CHILD_ROLE',PTR_CLEAR_LAT_BOOT='IARL_V1_HARD30M_BOOTSTRAP_SHA256',
        PTRClearBudget=Budget,ptr_clear_schedule=schedule,ptr_clear_lat_expected_counters=h.counters,
        ptr_clear_chunk_size=tn['ptr_clear_chunk_size'],ptr_clear_check_rows=tn['ptr_clear_check_rows'],
        ptr_clear_lat_parent_evidence=h.parent_evidence,ptr_clear_lat_verify_typed_payload=verify_typed_payload,
        ptr_clear_lat_project_state=project_state,ptr_clear_lat_read_ledgers=partial(exposure,root),
        iarl_check_chunk=ln['check_chunk'],check_exposure=check_exposure,epoch_steps=epoch_steps,
        ptr_clear_lat_spec=spec,ptr_clear_lat_authorization=held,ptr_clear_lat_validate_inputs=held,
        ptr_clear_lat_reservation=held,ptr_clear_lat_prepare_environment=held,ptr_clear_lat_make_environment=held,
        ptr_clear_lat_bind_callbacks=held,ptr_clear_lat_guarded_generated_source=generated_held_source,
        ptr_clear_lat_runtime_main=held)
    sources=held_worker_sources(root)
    for name,code in sources.items():
        exec(compile(code,'<Hard30 held '+name+'>','exec'),ns)
    h.require(t.ssrpc_static_no_native() and all(ns[name].__globals__ is ns for name in sources),'WORKER_NAMESPACE')
    return ns
