"""CAP1 held production bindings. No legacy authorization is reused."""
import inspect
import textwrap
from pathlib import Path


def require(ok,key):
    if not bool(ok):
        raise RuntimeError('CAP1_PRODUCTION_'+key)


R4_EVIDENCE = 'docs/research_rules/evidence/M42_PRETRAIN_QUAL_R4'
R4_PINS = {
    'm470_h4_m42_cap1_pretrain_qual_r4_outer.receipt.json': '0cfb46af56dd9cc214872fb1f88948362dc14d85588f1d4c69f37a6959521c99',
    'm470_h4_m42_cap1_pretrain_qual_r4_outer.log': '54c521116441d864f4570b2876ee03ca0567d0d50c8563ca6593941c9ecb01fd',
    'report.json': '46b432648092a9719b1dea7be56737121a8539edea4cd37431d47d0cbec95683',
    'attempt.json': '56c01e40374878e4a8b20fa2abbe371f9c48a38e6dcd24e5f75b08ecdc04b33c',
}


def read_r4_evidence(root):
    """Admit exact historical R4 evidence, never runtime authority."""
    import hashlib
    import json
    base=Path(root)/R4_EVIDENCE
    require(base.is_dir() and not base.is_symlink(),'R4_EVIDENCE_DIR')
    raw={}
    for name,pin in R4_PINS.items():
        p=base/name
        require(p.is_file() and not p.is_symlink() and p.stat().st_size<=256*1024,'R4_FILE '+name)
        data=p.read_bytes()
        require(hashlib.sha256(data).hexdigest()==pin,'R4_SHA '+name)
        raw[name]=data
    receipt=json.loads(raw['m470_h4_m42_cap1_pretrain_qual_r4_outer.receipt.json'])
    report=json.loads(raw['report.json'])
    attempt=json.loads(raw['attempt.json'])
    require(receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0
            and receipt['stop_sha256'] is None and receipt['stored_log_bytes']==len(raw['m470_h4_m42_cap1_pretrain_qual_r4_outer.log'])
            and receipt['report_sha256']==R4_PINS['report.json']
            and receipt['attempt_sha256']==report['attempt_sha256']==R4_PINS['attempt.json']
            and receipt['outer_log_sha256']==R4_PINS['m470_h4_m42_cap1_pretrain_qual_r4_outer.log'],'R4_RECEIPT')
    require(receipt['release_head']==report['release_head']==attempt['release_head']=='fa7189040c81e2536ca0eeedd6991a32f9aedaeb'
            and report['authorization']==attempt['authorization']
            and report['status']=='FOCUSED_TEMPLATE_LEARNING_PASS'
            and report['learning']['status']=='DISPOSABLE_LEARNING_PASS'
            and report['native']['status']=='NATIVE_TEMPLATE_PASS','R4_SCOPE')
    require(all(x['training_authorized'] is False for x in (receipt,report,report['authorization'],report['native'],report['learning']))
            and receipt['promotion_authorized'] is report['promotion_authorized'] is False
            and report['native_scheduler_verified'] is report['production_peak_vram_verified'] is False
            and report['native']['typed_restore_verified'] is False
            and report['learning']['typed_parent_verified'] is True,'R4_HOLD')
    return dict(status='R4_EVIDENCE_ACCEPTED',release_head=report['release_head'],
                report_sha256=R4_PINS['report.json'],disposable_learning_verified=True,
                native_scheduler_verified=False,production_typed_restore_verified=False,
                production_peak_vram_verified=False,training_authorized=False,
                promotion_authorized=False)



EDGE_R1_EVIDENCE = 'docs/research_rules/evidence/M42_NATIVE_EDGE_R1'
EDGE_R1_PINS = {
    'm470_h4_m42_cap1_native_edge_r1_outer.receipt.json': '56020e7718a1318351e24d035118f884e5411bd02db12db9e9f5b8d51b28a22a',
    'm470_h4_m42_cap1_native_edge_r1_outer.log': 'b3b65c3501fe4cc1c9fbe72528bfa61af5d220f0663c9a888aea1d14a9d20b9c',
    'report.json': 'acf2797fdeb7535bd1de2e58c9e02737642dee547c64de0237d0a1e20a61612b',
    'attempt.json': 'f3996cce5832b0844b28381a786d93060503d332e42ed061c6ffebe99f07138d',
}


def read_edge_r1_evidence(root):
    """Held R5C prerequisite; never promotes direct-step evidence to production."""
    import hashlib
    import json
    base = Path(root)/EDGE_R1_EVIDENCE
    require(base.is_dir() and not base.is_symlink(), 'EDGE_R1_DIR')
    raw = {}
    for name, pin in EDGE_R1_PINS.items():
        p = base/name
        require(p.is_file() and not p.is_symlink(), 'EDGE_R1_FILE '+name)
        with p.open('rb') as f:
            data = f.read(256*1024+1)
        require(len(data)<=256*1024 and hashlib.sha256(data).hexdigest()==pin, 'EDGE_R1_SHA '+name)
        raw[name] = data
    receipt = json.loads(raw['m470_h4_m42_cap1_native_edge_r1_outer.receipt.json'])
    log = raw['m470_h4_m42_cap1_native_edge_r1_outer.log']
    report = json.loads(raw['report.json'])
    attempt = json.loads(raw['attempt.json'])
    require(receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0
            and receipt['stop_sha256'] is None and receipt['stored_log_bytes']==len(log)
            and receipt['outer_log_sha256']==EDGE_R1_PINS['m470_h4_m42_cap1_native_edge_r1_outer.log']
            and receipt['report_sha256']==EDGE_R1_PINS['report.json']
            and receipt['attempt_sha256']==report['attempt_sha256']==EDGE_R1_PINS['attempt.json'],
            'EDGE_R1_RECEIPT')
    require(receipt['release_head']==report['release_head']==attempt['release_head']=='fae27f92ad43f2ef14846ccac04f65cfa8337941'
            and report['authorization']==attempt['authorization']
            and report['authorization']['source_head']=='1949dd15c3fe4755d270a6779190f626f804e35f'
            and report['authorization']['id']=='H4-M42-CAP1-NATIVE-EDGE-R1'
            and report['authorization']['scope']==dict(constructor_calls=1,reset_lanes=1,native_steps=24,optimizer_updates=0),
            'EDGE_R1_AUTH')
    require(report['status']=='NATIVE_EDGE_FIXTURES_PASS'
            and report['source']['status']=='EDGE_SOURCE_PASS' and report['source']['compile_pass']==41
            and report['consumed_stop']['status']=='CONSUMED_STOP_VERIFIED'
            and (report['constructor_calls'],report['reset_lanes'],report['native_steps'],report['optimizer_updates'])==(1,1,24,0)
            and report['diagnostic_dr'] is False and report['wrapper_step_verified'] is False,
            'EDGE_R1_SCOPE')
    scheduler = report['scheduler']
    require(scheduler['status']=='NATIVE_SCHEDULER_FIXTURES_PASS'
            and (scheduler['reset_lanes'],scheduler['native_steps'],scheduler['optimizer_updates'])==(1,24,0)
            and scheduler['r4_report_sha256']==report['source']['r4_report_sha256']==R4_PINS['report.json'],
            'EDGE_R1_SCHEDULER')
    expected = [(c[0],c[-2],c[-1]) for c in scheduler_cases(scheduler['phase'],scheduler['support'])]
    protected = scheduler['protected_cases']
    require([(c['case'],c['event'],c['repeat']) for c in protected]==expected
            and all(type(c['compared_leaves']) is int and c['compared_leaves']==522 for c in protected),
            'EDGE_R1_PROTECTED')
    learning = scheduler['learning_cases']
    require(len(learning)==4,'EDGE_R1_LEARNING_COUNT')
    for c,(tier,boundary) in zip(learning,((1,True),(1,False),(2,True),(2,False))):
        lo,hi = (.20,.30) if tier==1 else (.30,.40)
        require(c['tier']==tier and c['boundary'] is boundary and c['event']==int(not boundary)
                and (12<=c['due']<=96 and c['magnitude']==0 if boundary else c['due']==2**30 and lo<=c['magnitude']<hi),
                'EDGE_R1_LEARNING')
    require(all(x['training_authorized'] is False for x in (receipt,report,report['authorization'],report['source'],scheduler))
            and all(x['promotion_authorized'] is False for x in (receipt,report,scheduler))
            and all(x['production_native_scheduler_verified'] is x['production_peak_vram_verified'] is False for x in (report,scheduler)),
            'EDGE_R1_HOLD')
    require(('CAP1_NATIVE_EDGE_PASS '+EDGE_R1_PINS['report.json']).encode() in log
            and log.rstrip().endswith(b'CAP1_NATIVE_EDGE_HOST_EXIT_OK'),'EDGE_R1_LOG')
    return dict(status='R5B_R1_EVIDENCE_ACCEPTED',release_head=report['release_head'],
                report_sha256=EDGE_R1_PINS['report.json'],protected_cases=10,learning_cases=4,
                compared_leaves=5220,native_steps=24,optimizer_updates=0,
                native_scheduler_fixtures_verified=True,wrapper_step_verified=False,
                production_native_scheduler_verified=False,production_typed_restore_verified=False,
                production_peak_vram_verified=False,training_authorized=False,promotion_authorized=False)



INTEGRATED_EVIDENCE = 'docs/research_rules/evidence/M42_INTEGRATED_SOURCE_QUAL'
INTEGRATED_HEAD = '262fb4c9d285ae60386e662caccaf00112086bfa'
INTEGRATED_PINS = {
    'm470_h4_m42_cap1_integrated_source_qual_outer.receipt.json': '6257d7d75f222076090c564682302cba893c6f9fa576897f0eacefe00d681271',
    'm470_h4_m42_cap1_integrated_source_qual_outer.log': 'bb56714b8ed71887414162bc9fa4e808d9fc0d6273fc13a23d642a70af94ac73',
    'm470_h4_m42_cap1_integrated_source_qual.json': '09343e086e77c0f899660453eb326315614d3a18245e61822fe2d3c5e4a898ca',
}


def read_integrated_evidence(root):
    """Admit the historical integrated source capture, never runtime authority."""
    import hashlib
    import json
    base = Path(root)/INTEGRATED_EVIDENCE
    require(base.is_dir() and not base.is_symlink(), 'INTEGRATED_EVIDENCE_DIR')
    raw = {}
    for name, pin in INTEGRATED_PINS.items():
        p = base/name
        require(p.is_file() and not p.is_symlink(), 'INTEGRATED_EVIDENCE_FILE '+name)
        with p.open('rb') as f:
            data = f.read(256*1024+1)
        require(len(data)<=256*1024 and hashlib.sha256(data).hexdigest()==pin,
                'INTEGRATED_EVIDENCE_SHA '+name)
        raw[name] = data
    stem = 'm470_h4_m42_cap1_integrated_source_qual'
    receipt = json.loads(raw[stem+'_outer.receipt.json'])
    log = raw[stem+'_outer.log']
    report = json.loads(raw[stem+'.json'])
    require(receipt['status']=='CAPTURE_COMPLETE'
            and type(receipt['outer_rc']) is type(receipt['tee_rc']) is int
            and receipt['outer_rc']==receipt['tee_rc']==0
            and receipt['stored_log_bytes']==len(log)==381
            and receipt['outer_log_sha256']==INTEGRATED_PINS[stem+'_outer.log']
            and receipt['host_report_sha256']==INTEGRATED_PINS[stem+'.json'],
            'INTEGRATED_EVIDENCE_RECEIPT')
    require(receipt['source_head']==report['source_head']==INTEGRATED_HEAD
            and report['status']=='CAP1_INTEGRATED_SOURCE_PASS'
            and log.splitlines().count(('EXPECTED_HEAD='+INTEGRATED_HEAD).encode())==1
            and log.splitlines().count(('CAP1_INTEGRATED_SOURCE_PASS '+INTEGRATED_PINS[stem+'.json']).encode())==1
            and log.rstrip().endswith(b'CAP1_INTEGRATED_SOURCE_QUAL_HOST_EXIT_OK'),
            'INTEGRATED_EVIDENCE_SCOPE')
    canonical = json.dumps(report['source'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    require(len(report['source'])==139 and report['compile_pass']==41
            and len(report['dependency_blobs'])==9 and report['adapters']==CAP_ADAPTER
            and hashlib.sha256(canonical).hexdigest()==report['source_sha256']
            and report['r4_report_sha256']==R4_PINS['report.json']
            and report['edge_report_sha256']==EDGE_R1_PINS['report.json'],
            'INTEGRATED_EVIDENCE_BINDING')
    require(all(x[k] is True for x in (receipt,report) for k in
                ('zero_native_execution','zero_training_optimizer_updates'))
            and report['zero_physical_transitions'] is True
            and all(x[k] is False for x in (receipt,report) for k in
                ('training_authorized','promotion_authorized'))
            and all(report[k] is False for k in ('production_native_scheduler_verified',
                'production_typed_restore_verified','production_peak_vram_verified')),
            'INTEGRATED_EVIDENCE_HOLD')
    return dict(status='INTEGRATED_SOURCE_EVIDENCE_ACCEPTED',source_head=INTEGRATED_HEAD,
                report_sha256=INTEGRATED_PINS[stem+'.json'],source_sha256=report['source_sha256'],
                generated_sha256=report['generated_sha256'],compile_pass=41,
                production_native_scheduler_verified=False,production_typed_restore_verified=False,
                production_peak_vram_verified=False,training_authorized=False,promotion_authorized=False)


def require_context(root):
    # Qualification and production contexts must never coexist.
    from . import qualification_admission, edge_admission
    active=(qualification_admission._CONTEXT,edge_admission._CONTEXT,_PRODUCTION_CONTEXT,_R5F_CONTEXT)
    require(sum(x is not None for x in active)<=1,'CONTEXT_COLLISION')
    if _R5F_CONTEXT is not None:
        return r5f_require_context(root)
    if _PRODUCTION_CONTEXT is not None:
        return production_require_context(root)
    if edge_admission._CONTEXT is not None:
        return edge_admission.require_context(root)
    return qualification_admission.require_context(root)


def scheduler_cases(phase, support):
    """Fixed diagnostic scheduler clocks on one native reset, not training rows."""
    if type(phase) is not int or phase not in (0, 1, 2) or type(support) is not int or support not in (0, 1, 2, 3):
        raise ValueError('CAP1_EDGE_CONTACT')
    if phase != (0 if support == 0 else 2 if support == 3 else 1):
        raise ValueError('CAP1_EDGE_CONTACT_IDENTITY')
    mismatch = 2 if phase == 1 else 1
    wrong_side = 3 if support == 1 else 2
    # name, boundary, age, count, due, direction, phase target, nominal, event, repeat
    return (
        ('boundary', True, 0, 0, 12, 0, 0, 0, 0, 0),
        ('nominal', False, 12, 0, 12, 0, 0, 1, 0, 0),
        ('not_due', False, 11, 0, 12, 0, 0, 0, 0, 0),
        ('first', False, 12, 0, 12, 0, 0, 0, 1, 0),
        ('phase_wait', False, 12, 0, 12, 0, mismatch, 0, 0, 0),
        ('phase_fallback', False, 20, 0, 12, 0, mismatch, 0, 1, 0),
        ('repeat', False, 50, 1, 50, 0, 0, 0, 1, 1),
        ('side_wait', False, 50, 1, 50, wrong_side, 0, 0, 0, 0),
        ('side_fallback', False, 58, 1, 50, wrong_side, 0, 0, 1, 1),
        ('exhausted', False, 58, 2, 50, 0, 0, 0, 0, 0),
    )


def strip_scheduler_fields(state, fields):
    """Strip exactly the admitted scalar CAP1 metadata, never native leaves."""
    if {k for k in state.info if k.startswith('cap1_')} != set(fields):
        raise ValueError('CAP1_EDGE_FIELDS')
    return state.replace(info={k:v for k,v in state.info.items() if k not in fields})


def qualify_native_scheduler(root, state):
    """Held native differential; a future one-use edge admission supplies state.

    One actual wrapped reset lane, ten protected pairs and four learning
    fixtures, 24 direct native environment steps, zero SGD. Scheduler clocks
    are deliberately constructed on the reset state; no exposure/skill claim.
    This does not certify the outer wrapper step or full rollout.
    """
    ctx=require_context(root)
    require(ctx.get('qualification_role')=='CAP1_NATIVE_EDGE' and
            ctx.get('training_authorized') is False and
            ctx.get('scheduler_attempted') is False and
            ctx.get('scheduler_reset_state') is state and
            ctx.get('scheduler_scope')==dict(reset_lanes=1,native_steps=24,optimizer_updates=0),
            'SCHEDULER_CONTEXT')
    ctx['scheduler_attempted']=True
    r4=read_r4_evidence(root)
    import jax
    import jax.numpy as jp
    import numpy as np
    import m463_coverage_env as legacy
    from .adapters import FIELDS,COVERAGE_BLOB
    from .core import lane_plan
    from .qualification import blob,compare_with_diagnostic
    from ..lc.qualify import compare_tree
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and
            jax.process_count()==jax.local_device_count()==1,'SCHEDULER_CUDA')
    require(blob(Path(legacy.__file__).read_bytes())==COVERAGE_BLOB,'SCHEDULER_SOURCE')
    env=ctx['environment']
    require(type(env) is ctx['env_type'] and ctx['constructor_attempted'] is True and
            env.action_size==29 and float(env.dt)==.02,'SCHEDULER_ENV')
    require(state.done.shape==() and int(state.done)==int(state.info['steps'])==0 and
            state.obs['state'].shape==(103,) and state.obs['privileged_state'].shape==(216,) and
            not any(k.startswith('cap1_') for k in state.info),'SCHEDULER_RESET')
    contacts=[bool(legacy.geoms_colliding(state.data,g,env._floor_geom_id)) for g in env._feet_geom_id]
    require(len(contacts)==2,'SCHEDULER_CONTACT')
    phase=sum(contacts);support=int(contacts[0])+2*int(contacts[1])
    cases=scheduler_cases(phase,support)
    plan=lane_plan()
    protected=next(i for i in range(8192) if i not in plan['learning'])
    learner=plan['learning'][0]
    action=jp.zeros(29,jp.float32)
    def fixture(case):
        name,boundary,age,count,due,direction,target,nominal,_,_=case
        # Only scheduler history is constructed, never robot pose, command,
        # action or RNG. Each fixture is forked independently from one reset.
        updates=dict(steps=0 if boundary else age,m463_age=age,m463_push_count=count,
            m463_next=due,m463_direction=direction,m463_phase_target=target,
            m463_no_push=nominal,m463_recent=80 if count else 0,
            m463_last_event_age=age-20 if count else -1,h4_class=0 if nominal else 1)
        info=dict(state.info)
        for k,v in updates.items():
            require(k in info and info[k].shape==(),'SCHEDULER_FIELD '+k)
            info[k]=jp.asarray(v,dtype=info[k].dtype)
        return state.replace(info=info)
    def attach(s,lane,learning,tier,boundary):
        fields=dict(cap1_lane=jp.int32(lane),cap1_learning=jp.asarray(learning),
            cap1_epoch=jp.int32(tier if learning else 1),
            cap1_tiers=jp.full((6,),tier,jp.int32),
            cap1_tier=jp.int32(0 if boundary else tier),
            cap1_episode=jp.int32(-1 if boundary else 0),
            cap1_bad=jp.asarray(False),cap1_checked=jp.int32(0))
        require(set(fields)==set(FIELDS),'SCHEDULER_METADATA')
        return s.replace(info={**s.info,**fields})
    def pair(a,b):
        return env.step(a,action),env.step(b,action)
    run_pair=jax.jit(pair)
    run_one=jax.jit(lambda s:env.step(s,action))
    report=[]
    for case in cases:
        name,boundary,_,_,_,_,_,_,event,repeat=case
        plain=fixture(case)
        ref,got=run_pair(plain,attach(plain,protected,False,1,boundary))
        leaves=compare_with_diagnostic(jax,np,ref,strip_scheduler_fields(got,FIELDS),
            'CAP1_SCHEDULER_'+name,compare_tree)
        require(int(ref.info['m463_event'])==event and int(ref.info['m463_repeat'])==repeat and
                bool(ref.info['h4_boundary'])==boundary and
                (name!='phase_fallback' or bool(ref.info['m463_fallback'])) and
                (name!='side_fallback' or bool(ref.info['m463_repeat_side_fallback'])) and
                not any(k.startswith('cap1_') for k in ref.info) and
                int(got.info['cap1_checked'])==1 and not bool(got.info['cap1_bad']) and
                int(got.info['cap1_episode'])==0 and int(got.info['cap1_lane'])==protected,
                'SCHEDULER_EXPECTED '+name)
        report.append(dict(case=name,compared_leaves=leaves,event=event,repeat=repeat))
    learning_report=[]
    for tier in (1,2):
        for case in (cases[0],cases[3]):
            boundary=case[1]
            got=run_one(attach(fixture(case),learner,True,tier,boundary))
            x=got.info
            require(not bool(x['cap1_bad']) and int(x['cap1_checked'])==0 and
                    int(x['cap1_tier'])==tier and int(x['cap1_episode'])==0 and
                    int(x['cap1_lane'])==learner and bool(x['cap1_learning']) and
                    int(x['m463_repeat'])==0,'SCHEDULER_LEARNING')
            if boundary:
                require(12<=int(x['m463_next'])<=96 and int(x['m463_event'])==0,'SCHEDULER_EARLY')
            else:
                lo,hi=((.20,.30) if tier==1 else (.30,.40))
                require(int(x['m463_event'])==1 and int(x['m463_push_count'])==2 and
                        int(x['m463_next'])==2**30 and np.float32(lo)<=np.float32(x['m463_magnitude'])<np.float32(hi),
                        'SCHEDULER_LEARNING_PUSH')
            learning_report.append(dict(tier=tier,boundary=boundary,event=int(x['m463_event']),
                due=int(x['m463_next']),magnitude=float(x['m463_magnitude'])))
    require(len(report)==10 and len(learning_report)==4,'SCHEDULER_COUNTS')
    return dict(status='NATIVE_SCHEDULER_FIXTURES_PASS',r4_report_sha256=r4['report_sha256'],
        protected_cases=report,learning_cases=learning_report,phase=phase,support=support,
        reset_lanes=1,native_steps=24,optimizer_updates=0,training_authorized=False,
        promotion_authorized=False,production_native_scheduler_verified=False,
        production_peak_vram_verified=False)


R5F_LANES = 8
R5F_TICKS = 608
R5F_R4_TICKS = 1536


def r5f_scope():
    return dict(reset_lanes=R5F_LANES, ticks=R5F_TICKS,
                paired_native_steps=2*R5F_LANES*R5F_TICKS,
                optimizer_updates=0)


def r5f_protected_ids(plan, *, offset=0):
    """Fixed diagnostic subset, never choose lanes based on outcomes."""
    learning=set(plan['learning'])
    require(len(learning)==512 and all(type(i) is int and 0<=i<8192 for i in learning),
            'R5F_ROLE_PLAN')
    require(type(offset) is int and offset in (0,R5F_LANES),'R5F_LANE_OFFSET')
    return tuple(i for i in range(8192) if i not in learning)[offset:offset+R5F_LANES]


def r5f_pair_metadata(xp,state,ids):
    """Diagnostic-only subset; do not change the 8192-lane training ABI."""
    require(state.done.shape==(R5F_LANES,) and len(ids)==len(set(ids))==R5F_LANES
            and not any(k.startswith('cap1_') for k in state.info),'R5F_RESET')
    n=R5F_LANES
    info=dict(state.info,cap1_lane=xp.asarray(ids,dtype=xp.int32),
        cap1_learning=xp.zeros(n,dtype=xp.bool_),cap1_epoch=xp.ones(n,dtype=xp.int32),
        cap1_tiers=xp.ones((n,6),dtype=xp.int32),cap1_tier=xp.zeros(n,dtype=xp.int32),
        cap1_episode=xp.full(n,-1,dtype=xp.int32),cap1_bad=xp.zeros(n,dtype=xp.bool_),
        cap1_checked=xp.zeros(n,dtype=xp.int32))
    return state.replace(info=info)


def r5f_step_counts(np, ref, got, ids, tick, previous_episode, previous_done, *, ticks=R5F_TICKS):
    """Check actual protected metadata and boundary/event evidence, not assumed coverage."""
    n=R5F_LANES; x=got.info; y=ref.info
    require(ticks in (R5F_TICKS,R5F_R4_TICKS) and type(tick) is int and 1<=tick<=ticks and
            not any(k.startswith('cap1_') for k in y),'R5F_TICK')
    for k in ('cap1_lane','cap1_epoch','cap1_tier','cap1_episode','cap1_checked'):
        require(x[k].shape==(n,) and x[k].dtype==np.int32,'R5F_META '+k)
    for k in ('cap1_learning','cap1_bad'):
        require(x[k].shape==(n,) and x[k].dtype==np.bool_,'R5F_META '+k)
    require(x['cap1_tiers'].shape==(n,6) and x['cap1_tiers'].dtype==np.int32 and
            np.array_equal(x['cap1_lane'],np.asarray(ids,dtype=np.int32)) and
            np.all(x['cap1_epoch']==1) and np.all(x['cap1_tiers']==1) and
            np.all(x['cap1_tier']==1) and not np.any(x['cap1_learning']) and
            not np.any(x['cap1_bad']) and np.all(x['cap1_checked']==tick),'R5F_PROTECTED')
    require(previous_episode.shape==previous_done.shape==(n,) and
            previous_episode.dtype==np.int32 and previous_done.dtype==np.bool_,'R5F_PREVIOUS')
    vals=[np.asarray(y[k]) for k in ('h4_boundary','m463_event','m463_repeat','truncation')]
    vals.append(np.asarray(ref.done))
    require(all(v.shape==(n,) and np.all((v==0)|(v==1)) for v in vals),'R5F_FLAGS')
    boundary,event,repeat,truncation,done=(v.astype(np.bool_) for v in vals)
    require(np.all(~repeat|event) and np.all(~truncation|done) and
            np.all(~previous_done|boundary) and
            np.array_equal(x['cap1_episode'],previous_episode+boundary.astype(np.int32)),
            'R5F_CHRONOLOGY')
    if tick==1:require(np.all(boundary),'R5F_FIRST_BOUNDARY')
    return dict(ordinary=int((~event&~done&~boundary).sum()),first_push=int((event&~repeat).sum()),
                repeat_push=int(repeat.sum()),done=int(done.sum()),truncation=int(truncation.sum()),
                after_done=int((previous_done&boundary).sum()),boundary=int(boundary.sum()))


def r5f_raw_budget(plan):
    """Worst-case raw payload only; no compression ratio or resource waiver assumed."""
    online=tuple(plan['online']);dense=tuple(plan['dense'])
    require(len(online)==len(set(online))==len(dense)==len(set(dense))==128 and
            all(type(i) is int and 0<=i<8192 for i in online+dense),'R5F_CAPTURE_PLAN')
    overlap=len(set(online)&set(dense));missing=128-overlap
    rows=missing*32*38
    current=(128*32*38+4096)*988
    added=rows*988
    return dict(overlap=overlap,missing=missing,additional_rows=rows,
        existing_max_payload=current,additional_raw_bytes=added,
        union_max_payload=current+added,payload_cap=151*1024**2,
        disk_cap=160*1024**2,raw_union_fits=current+added<=151*1024**2)



def r5f_stop_witness(jax,np,ref,got,fields,action,tick):
    """Bounded host-only failure forensics; never a replacement equality gate."""
    import hashlib
    left,lt=jax.tree_util.tree_flatten_with_path(ref)
    right,rt=jax.tree_util.tree_flatten_with_path(strip_scheduler_fields(got,fields))
    result=dict(tick=tick,tree_equal=lt==rt,reference_leaves=len(left),
                protected_leaves=len(right),groups={},scheduler={},
                action_sha256=hashlib.sha256(np.asarray(action).tobytes()).hexdigest())
    def compare(a,b):
        x=np.asarray(a);y=np.asarray(b)
        if x.shape!=y.shape or x.dtype!=y.dtype:
            return dict(equal=False,schema_equal=False)
        a_bytes=x.tobytes();b_bytes=y.tobytes()
        z=np.frombuffer(a_bytes,np.uint8)!=np.frombuffer(b_bytes,np.uint8)
        detail=dict(equal=not bool(z.any()),schema_equal=True,
                    finite=bool(np.isfinite(x).all() and np.isfinite(y).all()),
                    different_bytes=int(z.sum()))
        if x.ndim and x.shape[0]==R5F_LANES:
            detail['different_lanes']=np.flatnonzero(z.reshape(R5F_LANES,-1).any(axis=1)).tolist()
        return detail
    if lt==rt and len(left)==len(right):
        for (path,x),(_,y) in zip(left,right):
            name=jax.tree_util.keystr(path)
            group=name.split('.')[1].split('[')[0] if name.startswith('.') else 'other'
            d=compare(x,y)
            g=result['groups'].setdefault(group,dict(leaves=0,mismatched=0,nonfinite=0,first_mismatch=None))
            g['leaves']+=1
            if not d['equal']:
                g['mismatched']+=1
                if g['first_mismatch'] is None:g['first_mismatch']=dict(path=name,**d)
            if d.get('finite') is False:g['nonfinite']+=1
    for name in ('rng','steps','h4_boundary','m463_event','m463_repeat','m463_next',
                 'm463_direction','m463_phase_target','m463_no_push','m463_push_count',
                 'm463_magnitude','truncation'):
        if name in ref.info and name in got.info:
            result['scheduler'][name]=compare(ref.info[name],got.info[name])
        else:result['scheduler'][name]=dict(missing=True)
    for name in ('cap1_bad','cap1_checked','cap1_learning','cap1_episode','cap1_lane'):
        x=np.asarray(got.info[name]) if name in got.info else None
        result['scheduler'][name]=(x.tolist() if x is not None and x.shape==(R5F_LANES,)
                                    and x.dtype.kind in 'biu' else None)
    return result


def r5f_repeat_snapshot(jax,np,tree):
    """Held host witness: copy no device buffers, retain only immutable hashes.

    device_get synchronizes each captured leaf. Capture the first output before
    submitting the second native call; capture input state/action/DR model on
    both sides of each invocation. No step, compilation, or admission here.
    """
    import hashlib
    leaves,treedef=jax.tree_util.tree_flatten_with_path(tree)
    rows=[]
    for path,value in leaves:
        a=np.asarray(jax.device_get(value))
        require(not a.dtype.hasobject,'R5F_REPEAT_OBJECT')
        finite=int(np.count_nonzero(~np.isfinite(a)))
        rows.append((jax.tree_util.keystr(path),tuple(a.shape),str(a.dtype),
                     a.dtype.str,hashlib.sha256(a.tobytes(order='C')).hexdigest(),
                     finite))
    require(len({row[0] for row in rows})==len(rows),'R5F_REPEAT_PATHS')
    return treedef,tuple(rows)


def r5f_repeat_witness(before,between,after,first,second):
    """Compare immutable snapshots; diagnostic only, never a runtime gate.

    Input model may contain nonfinite sentinels: require exact input bytes,
    while every output must remain finite as in the frozen LC comparator.
    Count every mismatch but bound emitted path metadata to 16 entries.
    """
    def delta(a,b):
        ta,ra=a;tb,rb=b
        schema_equal=ta==tb and len(ra)==len(rb)
        schema_mismatch=byte_mismatch=0
        details=[]
        if schema_equal:
            for x,y in zip(ra,rb):
                schema=x[:4]==y[:4]
                same=x[4]==y[4]
                schema_mismatch+=int(not schema)
                byte_mismatch+=int(schema and not same)
                if (not schema or not same or x[5] or y[5]) and len(details)<16:
                    details.append(dict(path=x[0],reference_path=y[0],
                        schema_equal=schema,bytes_equal=schema and same,
                        first_nonfinite=x[5],second_nonfinite=y[5]))
        return dict(tree_equal=schema_equal,first_leaves=len(ra),second_leaves=len(rb),
            schema_mismatches=schema_mismatch,byte_mismatches=byte_mismatch,
            first_nonfinite=sum(x[5] for x in ra),second_nonfinite=sum(y[5] for y in rb),
            exact=schema_equal and schema_mismatch==byte_mismatch==0,details=details)
    left=delta(before,between);right=delta(between,after);out=delta(first,second)
    if not left['exact'] or not right['exact']:
        status='INPUT_CHANGED'
    elif not out['tree_equal'] or out['schema_mismatches']:
        status='OUTPUT_SCHEMA_MISMATCH'
    elif out['first_nonfinite'] or out['second_nonfinite']:
        status='OUTPUT_NONFINITE'
    elif not out['exact']:
        status='OUTPUT_BYTES_DIFFER'
    else:
        status='OUTPUT_EXACT_FINITE'
    return dict(status=status,input_first=left,input_second=right,output=out,
                diagnostic_only=True,training_authorized=False)



# R1 is separate from the immutable historical projection/authorization.
R5F_R1_BASE='fa5e053bc0554f7706de0ed3c10ca95d59c21613'
R5F_R1_ROOT_BLOB='c36936d7955442962217bc13baf3994ef774633c'
R5F_R1_OUT=Path('m463_runs/m470_h4_m42_cap1_r5f_r1')
R5F_R1_LAUNCHER='m463_iarl_cap1_r5f_r1_launcher.sh'
R5F_R1_MARKER=b'H4IARL_CAP1_R5F_R1_GO: '
R5F_R1_CLOSED=b'H4IARL_CAP1_R5F_CONSUMED: '


def r5f_r1_scope():
    return dict(r5f_scope(),repeatability_native_steps=R5F_LANES,
                prephysics_prefix_pairs=1)


def r5f_r1_projection(raw):
    """Restore native info schema at the precise physical step boundary."""
    from .adapters import project_step
    old=project_step(raw)
    anchor='    after = super(CoverageJoystick,self).step(state, action)\n'
    line='    state = state.replace(info={k:v for k,v in state.info.items() if k not in _cap1_fields})\n'
    require(old.count(anchor)==1 and '_cap1_fields' not in old,'R5F_R1_BOUNDARY_ANCHOR')
    new=old.replace(anchor,line+anchor,1)
    require(new.count(line+anchor)==1 and new.replace(line+anchor,anchor,1)==old,
            'R5F_R1_BOUNDARY_REVERSE')
    compile(new,'<CAP1 R5F R1 scheduler>','exec')
    return new


def r5f_r1_environment(raw,legacy,lc_class):
    from .adapters import FIELDS,protected_reference,same_values
    ns=dict(vars(legacy),_cap1_protected_reference=protected_reference,
            _cap1_same=same_values,_cap1_fields=FIELDS)
    exec(compile(r5f_r1_projection(raw),'<CAP1 R5F R1 scheduler>','exec'),ns)
    base=legacy.CoverageJoystick
    hook=type('CAP1R5FR1CoverageHook',(base,),{'step':ns['step']})
    cls=type('CAP1R5FR1HeldEnvironment',(lc_class,hook),{})
    mro=cls.__mro__
    require(mro.index(lc_class)<mro.index(hook) and mro[mro.index(hook)+1] is base,'R5F_R1_MRO')
    return cls


def r5f_r1_prefix(source,anchor,protected):
    """Isolated scheduler prefix, never dispatch native step."""
    require(source.count(anchor)==1,'R5F_R1_PREFIX_ANCHOR')
    prefix=source.split(anchor,1)[0]
    fallback=("    if 'cap1_lane' not in info:\n"
              "        return CoverageJoystick.step(self,state,action)\n")
    if protected:
        require(prefix.count(fallback)==1,'R5F_R1_PREFIX_FALLBACK')
        prefix=prefix.replace(fallback,"    if 'cap1_lane' not in info:\n        raise RuntimeError('R5F_R1_PREFIX_METADATA')\n",1)
    result=prefix+("    return dict(state=state,action=action,event=event,rng=rng,"
        "next_step=next_step,direction=direction,phase_target=phase_target,"
        "disabled=disabled,magnitude=magnitude,world_delta=world_delta)\n")
    compile(result,'<CAP1 R5F R1 prephysics>','exec')
    return result


def r5f_r1_prephysics(root,jax,env,dr,ref,got,action,compare):
    """Separate prefix probe, not proof of the fused wrapper's inputs."""
    import m463_coverage_env as legacy
    from .adapters import FIELDS,protected_reference,same_values
    raw=(Path(root)/'m463_coverage_env.py').read_bytes()
    projected=r5f_r1_projection(raw)
    original=textwrap.dedent(inspect.getsource(legacy.CoverageJoystick.step).expandtabs(8))
    ns=dict(vars(legacy),_cap1_protected_reference=protected_reference,
            _cap1_same=same_values,_cap1_fields=FIELDS)
    def build(source,anchor,protected):
        local=dict(ns)
        exec(compile(r5f_r1_prefix(source,anchor,protected),'<CAP1 R5F R1 prephysics>','exec'),local)
        fn=local['step']
        def one(model,state,act):
            prior=env._mjx_model
            try:
                env._mjx_model=model
                return fn(env,state,act)
            finally:
                env._mjx_model=prior
        return jax.jit(jax.vmap(one,in_axes=(dr._in_axes,0,0)))
    a=build(original,'    after = super().step(state, action)\n',False)(dr._mjx_model_v,ref,action)
    b=build(projected,'    after = super(CoverageJoystick,self).step(state, action)\n',True)(dr._mjx_model_v,got,action)
    n=compare(a,b,'R5F_R1_ISOLATED_PREPHYSICS')
    require(n>0,'R5F_R1_PREFIX_LEAVES')
    print('CAP1_R5F_R1_ISOLATED_PREPHYSICS_PASS',n,flush=True)
    return n


def r5f_r1_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .checkpoint import PARENT_SHA
    from .qualification import blob
    require(blob(old)==R5F_R1_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source)
            and re.fullmatch('[0-9a-f]{64}',launcher),'R5F_R1_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_MARKER) and R5F_R1_CLOSED not in old
            and R5F_R1_MARKER not in old and old.endswith(b'\n'),'R5F_R1_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F-R1',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_R1_OUT),scope=r5f_r1_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5F_R1_CLOSED+prior[0][len(R5F_MARKER):],1)+R5F_R1_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_R1_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_R1_ROOT_DELTA')
    return auth


def r5f_r1_release_admission(root,head):
    """Separate root-only release based on exactly one reviewed source commit."""
    from .qualification_admission import git,sha
    import re
    root=Path(root).resolve()
    g=lambda *a:git(root,*a)
    v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head
            and v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
            and not g('status','--porcelain','--untracked-files=no')
            and not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5F_R1_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5F_R1_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,R5F_R1_BASE]
            and v('rev-parse',source+':'+PRODUCTION_ROOT)==R5F_R1_ROOT_BLOB
            and v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5F_R1_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5F_R1_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5F_R1_LAUNCHER}
    require(expected<=changed and changed<=expected|PRODUCTION_DOCS
            and not v('diff','--name-only','--no-renames','--diff-filter=D',R5F_R1_BASE,source),'R5F_R1_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve()==p
                and p.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5F_R1_SOURCE '+name)
    auth=r5f_r1_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                      sha((root/R5F_R1_LAUNCHER).read_bytes()))
    r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5F_R1_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],static_sha256=integrated['report_sha256'],
        training_authorized=False,promotion_authorized=False)


# Distinct R2 diagnostic. Historical R1 namespace and launcher stay frozen.
R5F_R2_BASE='9f0596cc0c9aba23967c5a54cb4d9c7e8921b755'
R5F_R2_ROOT_BLOB='efdc02455114b13df7373a10ab8750ce42b4bd94'
R5F_R2_OUT=Path('m463_runs/m470_h4_m42_cap1_r5f_r2')
R5F_R2_LAUNCHER='m463_iarl_cap1_r5f_r2_launcher.sh'
R5F_R2_MARKER=b'H4IARL_CAP1_R5F_R2_GO: '
R5F_R2_CLOSED=b'H4IARL_CAP1_R5F_R1_CONSUMED: '
R5F_R1_RELEASE='4d3fa749a8bb394c746136e03ddbf45719f73a97'
R5F_R1_STOP_SHA={
    '_outer.log':'b8a52473163225df086e4c926573e1cae4d80dafee95e82723e38b2f7f0e3f2b',
    '_outer.receipt.json':'1ee0b109344ac8554883a501dddead4877e2b3fbb8fceaad83a111aa5b04f6f2',
    '/attempt.json':'567d6c60411dd0013261d049c851621fb4d06672b94d1b5080aa2bd344d5f150',
    '/stop.json':'4104fef7a96a981a8722ec6a1b646777cfc38da6272fe32b762de5e5e2448f1c',
}


def r5f_r2_scope():
    return dict(reset_lanes=8,reference_native_steps=16,paired_native_steps=0,
                prephysics_prefix_pairs=0,optimizer_updates=0,ticks=1)


def r5f_revision_scope(revision):
    require(revision in (None,'R1','R2','R2C','R2D','R2E','R3','R4','G1'),'R5F_REVISION_SCOPE')
    if revision=='G1':return r5g1_scope()
    return r5f_r4_scope() if revision=='R4' else r5f_r3_scope() if revision=='R3' else r5f_r2e_scope() if revision=='R2E' else r5f_r2d_scope() if revision=='R2D' else r5f_r2c_scope() if revision=='R2C' else r5f_r2_scope() if revision=='R2' else r5f_r1_scope() if revision=='R1' else r5f_scope()


def r5f_r2_old_evidence(root):
    """Rehash original Owner STOP files locally before any new native call."""
    import json
    from .qualification_admission import sha
    raws={}
    for suffix,pin in R5F_R1_STOP_SHA.items():
        path=Path(str(root/R5F_R1_OUT)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=256*1024,'R5F_R2_OLD_FILE '+suffix)
        raws[suffix]=path.read_bytes()
        require(sha(raws[suffix])==pin,'R5F_R2_OLD_SHA '+suffix)
    receipt=json.loads(raws['_outer.receipt.json']);attempt=json.loads(raws['/attempt.json'])
    stop=json.loads(raws['/stop.json']);log=raws['_outer.log']
    require(receipt['status']=='STOP' and receipt['outer_rc']==1 and receipt['tee_rc']==0 and
            receipt['stored_log_bytes']==len(log)==3135 and receipt['report_sha256'] is None and
            receipt['outer_log_sha256']==R5F_R1_STOP_SHA['_outer.log'] and
            receipt['attempt_sha256']==stop['attempt_sha256']==R5F_R1_STOP_SHA['/attempt.json'] and
            receipt['stop_sha256']==R5F_R1_STOP_SHA['/stop.json'] and
            receipt['release_head']==attempt['release_head']==stop['release_head']==R5F_R1_RELEASE and
            receipt['training_authorized'] is receipt['promotion_authorized'] is stop['training_authorized'] is False and
            stop['status']=='STOP' and stop['error']=="RuntimeError('LC_QUAL_BITWISE_R5F_R1_SAME_PATH_REPEAT_2')" and
            attempt['authorization']['id']=='H4-M42-CAP1-R5F-R1' and
            attempt['authorization']['scope']==r5f_r1_scope() and
            attempt['authorization']['training_authorized'] is False,'R5F_R2_OLD_RECEIPT')
    key=b'CAP1_BITWISE_DIAGNOSTIC '
    rows=[json.loads(line[len(key):]) for line in log.splitlines() if line.startswith(key)]
    require(log.splitlines().count(b'CAP1_R5F_R1_ISOLATED_PREPHYSICS_PASS 531')==1 and len(rows)==1,'R5F_R2_OLD_DIAGNOSTIC')
    q=rows[0]
    require(q['label']=='R5F_R1_SAME_PATH_REPEAT' and q['path']=='.data.qpos' and
            q['actual_shape']==q['reference_shape']==[8,36] and
            q['actual_dtype']==q['reference_dtype']=='float32' and
            q['actual_finite'] is q['reference_finite'] is q['tree_equal'] is True and
            q['actual_leaves']==q['reference_leaves']==522 and q['index']==2 and
            q['different_bytes']==376 and q['max_abs_difference']==6.145983934402466e-05,'R5F_R2_OLD_QPOS')
    report=root/R5F_R1_OUT/'report.json'
    require(not report.exists() and not report.is_symlink(),'R5F_R2_OLD_REPORT')
    return dict(pins=R5F_R1_STOP_SHA,diagnostic=q,prephysics_leaves=531)


def r5f_r2_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .qualification import blob
    from .checkpoint import PARENT_SHA
    require(blob(old)==R5F_R2_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source) and
            re.fullmatch('[0-9a-f]{64}',launcher),'R5F_R2_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_R1_MARKER) and
            R5F_R2_CLOSED not in old and R5F_R2_MARKER not in old and old.endswith(b'\n'),'R5F_R2_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F-R2',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_R2_OUT),scope=r5f_r2_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5F_R2_CLOSED+prior[0][len(R5F_R1_MARKER):],1)+R5F_R2_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_R2_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_R2_ROOT_DELTA')
    return auth


def r5f_r2_release_admission(root,head):
    import re
    from .qualification_admission import git,sha
    root=Path(root).resolve();g=lambda *a:git(root,*a);v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head and
            v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no') and
            not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5F_R2_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5F_R2_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,R5F_R2_BASE] and
            v('rev-parse',source+':'+PRODUCTION_ROOT)==R5F_R2_ROOT_BLOB and
            v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5F_R2_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5F_R2_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5F_R2_LAUNCHER}|PRODUCTION_DOCS
    require(changed==expected and not v('diff','--name-only','--no-renames','--diff-filter=D',R5F_R2_BASE,source),'R5F_R2_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5F_R2_SOURCE '+name)
    auth=r5f_r2_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                       sha((root/R5F_R2_LAUNCHER).read_bytes()))
    old=r5f_r2_old_evidence(root);r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5F_R2_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        old_stop=old,r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],static_sha256=integrated['report_sha256'],
        training_authorized=False,promotion_authorized=False)


R5F_R2C_BASE='3afaaa30aaabfa22d67c0c18402e8507de08b9e3'
R5F_R2C_ROOT_BLOB='23871f28e032ef8f50b61944864675cd7dca4e96'
R5F_R2C_OUT=Path('m463_runs/m470_h4_m42_cap1_r5f_r2c')
R5F_R2C_LAUNCHER='m463_iarl_cap1_r5f_r2c_launcher.sh'
R5F_R2C_MARKER=b'H4IARL_CAP1_R5F_R2C_GO: '
R5F_R2C_CLOSED=b'H4IARL_CAP1_R5F_R2_CONSUMED: '
R5F_R2_STOP_SHA={
    '_outer.log':'49e24cff7d29a2725b0b26f7ab6dd8beca68470a4e9ed35830663f847879f83f',
    '_outer.receipt.json':'85ed36f53f282d91fb3086bf2fe3f44d50444a84ac1db6f0ea000491f101a49a',
    '/attempt.json':'f4e198d8e93361af446bbcdb76271503f4012b2dbc8df629475183554e87abd7',
    '/stop.json':'2b0c62cfd932cc7c0636d3c90b01fce04021630858681fc77439e0d062c5a45e',
}


def r5f_r2c_scope():
    return r5f_r2_scope()


def r5f_r2c_old_evidence(root):
    import json
    from .qualification_admission import sha
    raws={}
    for suffix,pin in R5F_R2_STOP_SHA.items():
        path=Path(str(root/R5F_R2_OUT)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=256*1024,'R5F_R2C_OLD_FILE '+suffix)
        raws[suffix]=path.read_bytes()
        require(sha(raws[suffix])==pin,'R5F_R2C_OLD_SHA '+suffix)
    receipt=json.loads(raws['_outer.receipt.json']);attempt=json.loads(raws['/attempt.json'])
    stop=json.loads(raws['/stop.json']);log=raws['_outer.log']
    require(receipt['status']==stop['status']=='STOP' and receipt['outer_rc']==1 and receipt['tee_rc']==0 and
            receipt['stored_log_bytes']==len(log)==2853 and receipt['report_sha256'] is None and
            receipt['witness_sha256'] is None and receipt['outer_log_sha256']==R5F_R2_STOP_SHA['_outer.log'] and
            receipt['attempt_sha256']==stop['attempt_sha256']==R5F_R2_STOP_SHA['/attempt.json'] and
            receipt['stop_sha256']==R5F_R2_STOP_SHA['/stop.json'] and
            receipt['release_head']==attempt['release_head']==stop['release_head']==R5F_R2C_BASE and
            receipt['training_authorized'] is receipt['promotion_authorized'] is stop['training_authorized'] is False and
            attempt['authorization']['id']=='H4-M42-CAP1-R5F-R2' and
            attempt['authorization']['scope']==r5f_r2_scope() and attempt['authorization']['training_authorized'] is False and
            "TracerArrayConversionError" in stop['error'] and b'before_compile=inputs()' in log and
            b'wrapper.py:158 (reset)' in log,'R5F_R2C_OLD_RECEIPT')
    for name in ('report.json','witness.json'):
        path=root/R5F_R2_OUT/name
        require(not path.exists() and not path.is_symlink(),'R5F_R2C_OLD_OUTPUT '+name)
    return dict(pins=R5F_R2_STOP_SHA,stage='before_compile',reference_native_steps=0,
                prior_r1=r5f_r2_old_evidence(root))


def r5f_r2c_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .qualification import blob
    from .checkpoint import PARENT_SHA
    require(blob(old)==R5F_R2C_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source) and
            re.fullmatch('[0-9a-f]{64}',launcher),'R5F_R2C_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_R2_MARKER) and
            R5F_R2C_CLOSED not in old and R5F_R2C_MARKER not in old and old.endswith(b'\n'),'R5F_R2C_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F-R2C',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_R2C_OUT),scope=r5f_r2c_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5F_R2C_CLOSED+prior[0][len(R5F_R2_MARKER):],1)+R5F_R2C_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_R2C_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_R2C_ROOT_DELTA')
    return auth


def r5f_r2c_release_admission(root,head):
    import re
    from .qualification_admission import git,sha
    root=Path(root).resolve();g=lambda *a:git(root,*a);v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head and
            v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no') and
            not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5F_R2C_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5F_R2C_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,'6b186a6082dab3d5a82025913db804991375fc6c'] and
            v('rev-list','--parents','-n','1','6b186a6082dab3d5a82025913db804991375fc6c').split()==['6b186a6082dab3d5a82025913db804991375fc6c',R5F_R2C_BASE] and
            v('rev-parse',source+':'+PRODUCTION_ROOT)==R5F_R2C_ROOT_BLOB and
            v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5F_R2C_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5F_R2C_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5F_R2C_LAUNCHER}|PRODUCTION_DOCS
    require(changed==expected and not v('diff','--name-only','--no-renames','--diff-filter=D',R5F_R2C_BASE,source),'R5F_R2C_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5F_R2C_SOURCE '+name)
    auth=r5f_r2c_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                       sha((root/R5F_R2C_LAUNCHER).read_bytes()))
    old=r5f_r2c_old_evidence(root);r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5F_R2C_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        old_stop=old,r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],static_sha256=integrated['report_sha256'],
        training_authorized=False,promotion_authorized=False)


R5F_R2D_BASE='dfa37c808b9831ca645080c2952834a31cecc9e1'
R5F_R2D_ROOT_BLOB='16c3a1e78cf3e0d990b94c1a840808971946b011'
R5F_R2D_OUT=Path('m463_runs/m470_h4_m42_cap1_r5f_r2d')
R5F_R2D_LAUNCHER='m463_iarl_cap1_r5f_r2d_launcher.sh'
R5F_R2D_MARKER=b'H4IARL_CAP1_R5F_R2D_GO: '
R5F_R2D_CLOSED=b'H4IARL_CAP1_R5F_R2C_CONSUMED: '
R5F_R2D_FLAG='--xla_gpu_deterministic_ops=true'
R5F_R2C_STOP_SHA={
    '_outer.log':'639ee3da46775fa7bd455aaac08b66883bbb7b388c406a15c05368a160fda675',
    '_outer.receipt.json':'62fb48ca3b6d1453e3efabd367b504da6037c917c0e39b0cd8494eec687e79fd',
    '/attempt.json':'78bfc5f797816c0c9f3a44e6c520c39b2486660f28cfb8bc8a007482ee6dc0d5',
    '/stop.json':'06db37d510318adba7ca370dd09ba2ab75b3f53161ef17f389d2879abf68817a',
    '/witness.json':'74b12f983d09cccd40ac6d24cbaa9114b3ed7e7b94a85280bbdfa1ae650a5e30',
}


def r5f_r2d_scope():
    return r5f_r2c_scope()


def r5f_r2d_flag(environ):
    require(environ.get('XLA_FLAGS')==R5F_R2D_FLAG,'R5F_R2D_EXECUTION_FLAG')
    return R5F_R2D_FLAG


def r5f_r2d_witness_gate(witness):
    require(witness['status']=='OUTPUT_EXACT_FINITE' and
            all(witness[k]['exact'] is True and witness[k]['tree_equal'] is True and
                witness[k]['first_leaves']==witness[k]['second_leaves']==729 and
                witness[k]['byte_mismatches']==witness[k]['schema_mismatches']==0
                for k in ('input_first','input_second')) and
            witness['output']['exact'] is witness['output']['tree_equal'] is True and
            witness['output']['first_leaves']==witness['output']['second_leaves']==522 and
            witness['output']['byte_mismatches']==witness['output']['schema_mismatches']==0 and
            witness['output']['first_nonfinite']==witness['output']['second_nonfinite']==0,
            'R5F_R2D_STRICT_WITNESS')
    return True


def r5f_r2d_old_evidence(root):
    import json
    from .qualification_admission import sha
    raw={}
    for suffix,pin in R5F_R2C_STOP_SHA.items():
        path=Path(str(root/R5F_R2C_OUT)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=256*1024,'R5F_R2D_OLD_FILE '+suffix)
        raw[suffix]=path.read_bytes()
        require(sha(raw[suffix])==pin,'R5F_R2D_OLD_SHA '+suffix)
    receipt=json.loads(raw['_outer.receipt.json']);attempt=json.loads(raw['/attempt.json'])
    stop=json.loads(raw['/stop.json']);w=json.loads(raw['/witness.json']);log=raw['_outer.log']
    require(receipt['status']==stop['status']=='STOP' and receipt['outer_rc']==1 and receipt['tee_rc']==0 and
            receipt['stored_log_bytes']==len(log)==4111 and receipt['report_sha256'] is None and
            receipt['outer_log_sha256']==R5F_R2C_STOP_SHA['_outer.log'] and
            receipt['attempt_sha256']==stop['attempt_sha256']==w['attempt_sha256']==R5F_R2C_STOP_SHA['/attempt.json'] and
            receipt['stop_sha256']==R5F_R2C_STOP_SHA['/stop.json'] and
            receipt['witness_sha256']==R5F_R2C_STOP_SHA['/witness.json'] and
            receipt['release_head']==attempt['release_head']==stop['release_head']==w['release_head']==R5F_R2D_BASE and
            receipt['training_authorized'] is receipt['promotion_authorized'] is stop['training_authorized'] is
            w['training_authorized'] is w['promotion_authorized'] is False and
            attempt['authorization']['id']=='H4-M42-CAP1-R5F-R2C' and
            attempt['authorization']['scope']==r5f_r2c_scope() and attempt['authorization']['training_authorized'] is False and
            stop['error']=="RuntimeError('LC_QUAL_BITWISE_R5F_R2_SYNCHRONIZED_REFERENCE_2')",'R5F_R2D_OLD_RECEIPT')
    v=w['witness'];q=w['qpos']
    require(w['stage']=='second' and w['lane_ids']==list(range(8)) and w['reference_native_steps']==16 and
            w['protected_native_steps']==w['optimizer_updates']==0 and v['diagnostic_only'] is True and
            v['status']=='OUTPUT_BYTES_DIFFER' and v['training_authorized'] is False and
            all(v[k]['exact'] is True and v[k]['byte_mismatches']==v[k]['schema_mismatches']==0 and
                v[k]['first_nonfinite']==v[k]['second_nonfinite']==0 and
                v[k]['first_leaves']==v[k]['second_leaves']==729 for k in ('input_first','input_second')) and
            v['output']['byte_mismatches']==85 and v['output']['first_leaves']==v['output']['second_leaves']==522 and
            v['output']['schema_mismatches']==v['output']['first_nonfinite']==v['output']['second_nonfinite']==0 and
            q['finite'] is True and q['shape']==q['reference_shape']==[8,36] and
            q['dtype']==q['reference_dtype']=='float32' and q['different_bytes']==382 and
            q['max_abs']==6.093829870223999e-05 and
            w['hlo']['xla_flags_sha256']=='e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
            'R5F_R2D_OLD_WITNESS')
    require(log.splitlines().count(('CAP1_R5F_R2C_WITNESS '+R5F_R2C_STOP_SHA['/witness.json']).encode())==1,
            'R5F_R2D_OLD_LOG')
    report=root/R5F_R2C_OUT/'report.json'
    require(not report.exists() and not report.is_symlink(),'R5F_R2D_OLD_REPORT')
    return dict(pins=R5F_R2C_STOP_SHA,stage='second',reference_native_steps=16,
                mismatch_leaves=85,qpos=q,prior_r2=r5f_r2c_old_evidence(root))


def r5f_r2d_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .qualification import blob
    from .checkpoint import PARENT_SHA
    require(blob(old)==R5F_R2D_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source) and
            re.fullmatch('[0-9a-f]{64}',launcher),'R5F_R2D_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_R2C_MARKER) and
            R5F_R2D_CLOSED not in old and R5F_R2D_MARKER not in old and old.endswith(b'\n'),'R5F_R2D_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F-R2D',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_R2D_OUT),scope=r5f_r2d_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5F_R2D_CLOSED+prior[0][len(R5F_R2C_MARKER):],1)+R5F_R2D_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_R2D_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_R2D_ROOT_DELTA')
    return auth


def r5f_r2d_release_admission(root,head):
    import re
    import os
    from .qualification_admission import git,sha
    r5f_r2d_flag(os.environ)
    root=Path(root).resolve();g=lambda *a:git(root,*a);v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head and
            v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no') and
            not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5F_R2D_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5F_R2D_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,R5F_R2D_BASE] and
            v('rev-parse',source+':'+PRODUCTION_ROOT)==R5F_R2D_ROOT_BLOB and
            v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5F_R2D_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5F_R2D_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5F_R2D_LAUNCHER}|PRODUCTION_DOCS
    require(changed==expected and not v('diff','--name-only','--no-renames','--diff-filter=D',R5F_R2D_BASE,source),'R5F_R2D_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5F_R2D_SOURCE '+name)
    auth=r5f_r2d_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                       sha((root/R5F_R2D_LAUNCHER).read_bytes()))
    old=r5f_r2d_old_evidence(root);r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5F_R2D_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        old_stop=old,r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],static_sha256=integrated['report_sha256'],
        xla_flags=R5F_R2D_FLAG,training_authorized=False,promotion_authorized=False)



R5F_R2E_BASE='1553c477f7bf54391b30a90cfd8328fe8af7487d'
R5F_R2E_ROOT_BLOB='f0317af0f1a70bb87c31204b011f62c3c0d3622d'
R5F_R2E_OUT=Path('m463_runs/m470_h4_m42_cap1_r5f_r2e')
R5F_R2E_LAUNCHER='m463_iarl_cap1_r5f_r2e_launcher.sh'
R5F_R2E_MARKER=b'H4IARL_CAP1_R5F_R2E_GO: '
R5F_R2E_CLOSED=b'H4IARL_CAP1_R5F_R2D_CONSUMED: '
R5F_R2E_FLAG='--xla_gpu_deterministic_ops=true --xla_disable_hlo_passes=scatter_determinism_expander'
R5F_R2D_STOP_SHA={
    '_outer.log':'995f81a0858a00073953e678622609ff3c2ab25ce505d3c4e8502e478e04ce8e',
    '_outer.receipt.json':'e57351c00d5340392c2bf2615ec457ff421d3da82e2f0d8d6abdac8b74a45770',
    '/attempt.json':'978ceffdea3b944fcff21e938518fc50c16611a6e92a6412869da9e43baab200',
}
R5F_R2E_PHASES=('BOOTSTRAP_BEGIN','TEMPLATE_BEGIN','RESET_BEGIN','RESET_SYNC_DONE',
                 'ACTION_BEGIN','ACTION_SYNC_DONE','LOWER_BEGIN','COMPILE_BEGIN',
                 'COMPILE_DONE','FIRST_BEGIN','FIRST_SYNC_DONE','SECOND_BEGIN','SECOND_SYNC_DONE')


def r5f_r2e_scope():
    return r5f_r2d_scope()


def r5f_r2e_flag(environ):
    require(environ.get('XLA_FLAGS')==R5F_R2E_FLAG,'R5F_R2E_EXECUTION_FLAG')
    return R5F_R2E_FLAG


def r5f_r2e_phase(ctx,phase):
    if ctx.get('r5f_revision')=='R2E':
        stages=ctx.setdefault('r5f_r2e_phases',[])
        require(len(stages)<len(R5F_R2E_PHASES) and
                R5F_R2E_PHASES[len(stages)]==phase,'R5F_R2E_PHASE_ORDER')
        stages.append(phase)
        print('CAP1_R5F_R2E_PHASE '+phase,flush=True)


def r5f_r2e_log_phases(log):
    prefix=b'CAP1_R5F_R2E_PHASE '
    rows=tuple(line[len(prefix):].decode('ascii') for line in log.splitlines() if line.startswith(prefix))
    require(rows==R5F_R2E_PHASES[:len(rows)],'R5F_R2E_LOG_PHASE_ORDER')
    return rows


def r5f_r2e_old_evidence(root):
    import json
    from .checkpoint import PARENT_SHA
    from .qualification_admission import sha
    raw={}
    for suffix,pin in R5F_R2D_STOP_SHA.items():
        path=Path(str(root/R5F_R2D_OUT)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=256*1024,'R5F_R2E_OLD_FILE '+suffix)
        raw[suffix]=path.read_bytes()
        require(sha(raw[suffix])==pin,'R5F_R2E_OLD_SHA '+suffix)
    receipt=json.loads(raw['_outer.receipt.json']);attempt=json.loads(raw['/attempt.json']);log=raw['_outer.log']
    require(receipt['status']=='STOP' and receipt['outer_rc']==134 and receipt['tee_rc']==0 and
            receipt['stored_log_bytes']==len(log)==1754 and
            receipt['outer_log_sha256']==R5F_R2D_STOP_SHA['_outer.log'] and
            receipt['attempt_sha256']==R5F_R2D_STOP_SHA['/attempt.json'] and
            all(receipt[k] is None for k in ('report_sha256','stop_sha256','witness_sha256')) and
            receipt['release_head']==attempt['release_head']==R5F_R2E_BASE and
            receipt['training_authorized'] is receipt['promotion_authorized'] is False,
            'R5F_R2E_OLD_RECEIPT')
    require(attempt['authorization']==dict(id='H4-M42-CAP1-R5F-R2D',
            source_head='4ad91da718ae7ba0ce5162327374ca925cba94c2',
            launcher_sha256='1087e9f9de1d88a5b641567e741807cd93605fd88f38f8d9d869252fa99e50c5',
            parent_sha256=PARENT_SHA,output=str(R5F_R2D_OUT),scope=r5f_r2d_scope(),
            training_authorized=False),'R5F_R2E_OLD_AUTH')
    require(b'scatter_determinism_expander.cc:70' in log and
            b'Check failed: scatter_shape.dimensions_size() == 1 (2 vs. 1)' in log and
            b'PAPER_CONFIG_VERIFIED=YES' in log and
            b'CAP1_R5F_HOST_EXIT_OK' not in log and b'CAP1_R5F_RESULT ' not in log and
            b'CAP1_R5F_R2D_WITNESS ' not in log,'R5F_R2E_OLD_LOG')
    for name in ('report.json','stop.json','witness.json'):
        path=root/R5F_R2D_OUT/name
        require(not path.exists() and not path.is_symlink(),'R5F_R2E_OLD_OUTPUT '+name)
    return dict(pins=R5F_R2D_STOP_SHA,classification='XLA_FATAL_SCATTER_ASSERTION',
                exact_compile_stage='UNKNOWN',reference_repeatability_verified=False,
                prior_r2c=r5f_r2d_old_evidence(root))


def r5f_r2e_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .qualification import blob
    from .checkpoint import PARENT_SHA
    require(blob(old)==R5F_R2E_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source) and
            re.fullmatch('[0-9a-f]{64}',launcher),'R5F_R2E_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_R2D_MARKER) and
            R5F_R2E_CLOSED not in old and R5F_R2E_MARKER not in old and old.endswith(b'\n'),'R5F_R2E_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F-R2E',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_R2E_OUT),scope=r5f_r2e_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5F_R2E_CLOSED+prior[0][len(R5F_R2D_MARKER):],1)+R5F_R2E_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_R2E_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_R2E_ROOT_DELTA')
    return auth


def r5f_r2e_release_admission(root,head):
    import re
    import os
    from .qualification_admission import git,sha
    r5f_r2e_flag(os.environ)
    root=Path(root).resolve();g=lambda *a:git(root,*a);v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head and
            v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no') and
            not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5F_R2E_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5F_R2E_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,R5F_R2E_BASE] and
            v('rev-parse',source+':'+PRODUCTION_ROOT)==R5F_R2E_ROOT_BLOB and
            v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5F_R2E_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5F_R2E_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5F_R2E_LAUNCHER}|PRODUCTION_DOCS
    require(changed==expected and not v('diff','--name-only','--no-renames','--diff-filter=D',R5F_R2E_BASE,source),'R5F_R2E_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5F_R2E_SOURCE '+name)
    auth=r5f_r2e_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                       sha((root/R5F_R2E_LAUNCHER).read_bytes()))
    old=r5f_r2e_old_evidence(root);r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5F_R2E_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        old_stop=old,r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],static_sha256=integrated['report_sha256'],
        xla_flags=R5F_R2E_FLAG,training_authorized=False,promotion_authorized=False)


R5F_R3_BASE='80bf370cb9f85c1c3d2e8c52fade6f838823e083'
R5F_R3_ROOT_BLOB='17307d32ac7ae991e734d52996d81b9887616c1d'
R5F_R3_OUT=Path('m463_runs/m470_h4_m42_cap1_r5f_r3')
R5F_R3_LAUNCHER='m463_iarl_cap1_r5f_r3_launcher.sh'
R5F_R3_MARKER=b'H4IARL_CAP1_R5F_R3_GO: '
R5F_R3_CLOSED=b'H4IARL_CAP1_R5F_R2E_CONSUMED: '
R5F_R2E_PASS_SHA={
    '_outer.receipt.json':'2a9f3dab90253497401a291b620c9230988dcaa083e223630c347f868e693996',
    '_outer.log':'7738e4bfac64318b03fd583d71c3ac3eca36336c3f7cb2b923734779aa039199',
    '/report.json':'89eb6a48608f48c664617522312cd0c2109d7e3c8308832963bdb907ea47e725',
    '/witness.json':'5fdfdf38f81015e62c6024caa9cc60a130ebaeb56430deccf3987e3bb83558e5',
    '/attempt.json':'d18a42b906480084fef6a1aae5fa21e5b08e1599cca17160d0f8752c0d847103',
}


def r5f_r3_scope():
    return dict(r5f_scope(),prephysics_prefix_pairs=1)


def r5f_r3_old_evidence(root):
    import json
    from .qualification_admission import sha
    from .checkpoint import PARENT_SHA
    raw={}
    for suffix,pin in R5F_R2E_PASS_SHA.items():
        path=Path(str(root/R5F_R2E_OUT)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=256*1024,'R5F_R3_PRIOR_FILE '+suffix)
        raw[suffix]=path.read_bytes()
        require(sha(raw[suffix])==pin,'R5F_R3_PRIOR_SHA '+suffix)
    receipt=json.loads(raw['_outer.receipt.json']);report=json.loads(raw['/report.json'])
    attempt=json.loads(raw['/attempt.json']);w=json.loads(raw['/witness.json']);log=raw['_outer.log']
    require(receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0 and
            receipt['stored_log_bytes']==len(log)==2656 and receipt['stop_sha256'] is None and
            receipt['phase_count']==13 and r5f_r2e_log_phases(log)==R5F_R2E_PHASES and
            all(receipt[k]==R5F_R2E_PASS_SHA[s] for k,s in (
                ('outer_log_sha256','_outer.log'),('report_sha256','/report.json'),
                ('witness_sha256','/witness.json'),('attempt_sha256','/attempt.json'))),
            'R5F_R3_PRIOR_RECEIPT')
    require(report['authorization']==attempt['authorization'] and
            report['authorization']['id']=='H4-M42-CAP1-R5F-R2E' and
            report['scope']==r5f_r2e_scope() and report['status']=='REFERENCE_REPEAT_EXACT' and
            report['compared_leaves']==522 and report['typed_parent_verified'] is True and
            report['typed_parent_sha256']==PARENT_SHA and report['constructor_calls']==1 and
            report['production_native_scheduler_verified'] is report['production_peak_vram_verified'] is False and
            report['witness_sha256']==R5F_R2E_PASS_SHA['/witness.json'] and
            report['attempt_sha256']==w['attempt_sha256']==R5F_R2E_PASS_SHA['/attempt.json'] and
            all(x['release_head']==R5F_R3_BASE for x in (receipt,report,attempt,w)) and
            all(x['training_authorized'] is x['promotion_authorized'] is False for x in (receipt,report,w)),
            'R5F_R3_PRIOR_REPORT')
    require(r5f_r2d_witness_gate(w['witness']) and w['witness']['diagnostic_only'] is True and
            all(w['witness'][k][n]==0 for k in ('input_first','input_second') for n in ('first_nonfinite','second_nonfinite')) and
            w['reference_native_steps']==16 and w['protected_native_steps']==w['optimizer_updates']==0 and
            w['lane_ids']==list(range(8)) and w['qpos']['finite'] is True and
            w['qpos']['different_bytes']==w['qpos']['max_abs']==0 and
            w['hlo']['xla_flags']==report['source']['xla_flags']==R5F_R2E_FLAG and
            w['hlo']['xla_flags_sha256']==sha(R5F_R2E_FLAG.encode()) and
            log.splitlines().count(b'CAP1_R5F_HOST_EXIT_OK')==1,
            'R5F_R3_PRIOR_WITNESS')
    stop=root/R5F_R2E_OUT/'stop.json'
    require(not stop.exists() and not stop.is_symlink(),'R5F_R3_PRIOR_STOP')
    return dict(status='REFERENCE_REPEAT_EXACT',pins=R5F_R2E_PASS_SHA,
                reference_native_steps=16,compared_leaves=522,xla_flags=R5F_R2E_FLAG,
                prior_r2d=r5f_r2e_old_evidence(root))


def r5f_r3_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .qualification import blob
    from .checkpoint import PARENT_SHA
    require(blob(old)==R5F_R3_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source) and
            re.fullmatch('[0-9a-f]{64}',launcher),'R5F_R3_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_R2E_MARKER) and
            R5F_R3_CLOSED not in old and R5F_R3_MARKER not in old and old.endswith(b'\n'),'R5F_R3_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F-R3',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_R3_OUT),scope=r5f_r3_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5F_R3_CLOSED+prior[0][len(R5F_R2E_MARKER):],1)+R5F_R3_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_R3_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_R3_ROOT_DELTA')
    return auth


def r5f_r3_release_admission(root,head):
    import re
    import os
    from .qualification_admission import git,sha
    r5f_r2e_flag(os.environ)
    root=Path(root).resolve();g=lambda *a:git(root,*a);v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head and
            v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no') and
            not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5F_R3_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5F_R3_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,R5F_R3_BASE] and
            v('rev-parse',source+':'+PRODUCTION_ROOT)==R5F_R3_ROOT_BLOB and
            v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5F_R3_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5F_R3_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5F_R3_LAUNCHER}|PRODUCTION_DOCS
    require(changed==expected and not v('diff','--name-only','--no-renames','--diff-filter=D',R5F_R3_BASE,source),'R5F_R3_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5F_R3_SOURCE '+name)
    auth=r5f_r3_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                       sha((root/R5F_R3_LAUNCHER).read_bytes()))
    old=r5f_r3_old_evidence(root);r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5F_R3_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        reference_acceptance=old,r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],static_sha256=integrated['report_sha256'],
        xla_flags=R5F_R2E_FLAG,training_authorized=False,promotion_authorized=False)



R5F_R4_BASE='49f3d3ca2e45dea32509352a625360d3e404db59'
R5F_R4_ROOT_BLOB='d64aa1a025077dd4b10205eba3c416a70e25e153'
R5F_R4_OUT=Path('m463_runs/m470_h4_m42_cap1_r5f_r4')
R5F_R4_LAUNCHER='m463_iarl_cap1_r5f_r4_launcher.sh'
R5F_R4_MARKER=b'H4IARL_CAP1_R5F_R4_GO: '
R5F_R4_CLOSED=b'H4IARL_CAP1_R5F_R3_CONSUMED: '
R5F_R3_HOLD_SHA={
    '_outer.receipt.json':'f87d60ac7f05ce16de94609576e1429b48759e843cbec0513a86ed2c3b27e3a3',
    '_outer.log':'73d9b20b08f8469a97df9f6dbc9384745d305dad9eaf2c8cf7dbc545490f8e38',
    '/report.json':'f3bc353ec3ba1e7a6f3d466fd4486197924e42c5f27fe933712b263abd0aec26',
    '/attempt.json':'6ecfb2d63098b1caa0c79058e199a4b861a80e9df04b388b1f85e09ba383e81b',
}


def r5f_r4_scope():
    return dict(reset_lanes=8,ticks=R5F_R4_TICKS,paired_native_steps=2*8*R5F_R4_TICKS,
                prephysics_prefix_pairs=1,optimizer_updates=0,protected_offset=8)


def r5f_r4_old_evidence(root):
    """R3 exact finite differential with missing repeat coverage; not a PASS override."""
    import json
    from .qualification_admission import sha
    from .checkpoint import PARENT_SHA
    from .core import lane_plan
    raw={}
    for suffix,pin in R5F_R3_HOLD_SHA.items():
        path=Path(str(root/R5F_R3_OUT)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                0<path.stat().st_size<=256*1024,'R5F_R4_PRIOR_FILE '+suffix)
        raw[suffix]=path.read_bytes()
        require(sha(raw[suffix])==pin,'R5F_R4_PRIOR_SHA '+suffix)
    receipt=json.loads(raw['_outer.receipt.json']);report=json.loads(raw['/report.json'])
    attempt=json.loads(raw['/attempt.json']);log=raw['_outer.log']
    counts,status=r5f_replay_trace(report['trace'])
    require(receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0 and
            receipt['stored_log_bytes']==len(log)==2661 and receipt['stop_sha256'] is None and
            all(receipt[k]==R5F_R3_HOLD_SHA[s] for k,s in (
                ('outer_log_sha256','_outer.log'),('report_sha256','/report.json'),('attempt_sha256','/attempt.json'))),
            'R5F_R4_PRIOR_RECEIPT')
    require(all(x['release_head']==R5F_R4_BASE for x in (receipt,report,attempt)) and
            report['authorization']==attempt['authorization'] and
            report['authorization']['id']=='H4-M42-CAP1-R5F-R3' and
            report['authorization']['scope']==report['scope']==r5f_r3_scope() and
            report['attempt_sha256']==R5F_R3_HOLD_SHA['/attempt.json'] and
            report['status']==status=='WRAPPED_COVERAGE_HOLD' and report['counts']==counts==
            dict(ordinary=4844,first_push=6,repeat_push=0,done=3,truncation=0,after_done=3,boundary=11) and
            report['lane_ids']==list(r5f_protected_ids(lane_plan()))==list(range(8)) and
            report['scheduler_revision']=='R3' and report['compared_leaves']==522 and
            report['isolated_prephysics_leaves']==531 and report['paired_native_steps']==9728 and
            report['typed_parent_verified'] is True and report['typed_parent_sha256']==PARENT_SHA and
            report['constructor_calls']==report['abstract_reset_traces']==1 and
            report['production_native_scheduler_verified'] is report['production_peak_vram_verified'] is False and
            report['xla_flags']==report['source']['xla_flags']==R5F_R2E_FLAG and
            report['prior_reference_repeatability_sha256']==R5F_R2E_PASS_SHA['/report.json'] and
            all(x['training_authorized'] is x['promotion_authorized'] is False for x in (receipt,report)) and
            log.splitlines().count(b'CAP1_R5F_R3_TICK_EXACT 608')==1 and
            log.splitlines().count(b'CAP1_R5F_HOST_EXIT_OK')==1 and
            log.splitlines().count(('CAP1_R5F_RESULT '+R5F_R3_HOLD_SHA['/report.json']).encode())==1,
            'R5F_R4_PRIOR_REPORT')
    stop=root/R5F_R3_OUT/'stop.json'
    require(not stop.exists() and not stop.is_symlink(),'R5F_R4_PRIOR_STOP')
    return dict(status=status,pins=R5F_R3_HOLD_SHA,counts=counts,compared_leaves=522,
                paired_native_steps=9728,prior_reference=r5f_r3_old_evidence(root))


def r5f_r4_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .qualification import blob
    from .checkpoint import PARENT_SHA
    require(blob(old)==R5F_R4_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source) and
            re.fullmatch('[0-9a-f]{64}',launcher),'R5F_R4_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_R3_MARKER) and
            R5F_R4_CLOSED not in old and R5F_R4_MARKER not in old and old.endswith(b'\n'),'R5F_R4_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F-R4',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_R4_OUT),scope=r5f_r4_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5F_R4_CLOSED+prior[0][len(R5F_R3_MARKER):],1)+R5F_R4_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_R4_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_R4_ROOT_DELTA')
    return auth


def r5f_r4_release_admission(root,head):
    import re
    import os
    from .qualification_admission import git,sha
    r5f_r2e_flag(os.environ)
    root=Path(root).resolve();g=lambda *a:git(root,*a);v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head and
            v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no') and
            not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5F_R4_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5F_R4_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,R5F_R4_BASE] and
            v('rev-parse',source+':'+PRODUCTION_ROOT)==R5F_R4_ROOT_BLOB and
            v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5F_R4_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5F_R4_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5F_R4_LAUNCHER}|PRODUCTION_DOCS
    require(changed==expected and not v('diff','--name-only','--no-renames','--diff-filter=D',R5F_R4_BASE,source),'R5F_R4_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5F_R4_SOURCE '+name)
    auth=r5f_r4_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                       sha((root/R5F_R4_LAUNCHER).read_bytes()))
    old=r5f_r4_old_evidence(root);r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5F_R4_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        prior_r3_acceptance=old,r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],static_sha256=integrated['report_sha256'],
        xla_flags=R5F_R2E_FLAG,training_authorized=False,promotion_authorized=False)


def r5f_require_concrete(jax,tree,label):
    for path,value in jax.tree_util.tree_flatten_with_path(tree)[0]:
        require(not isinstance(value,jax.core.Tracer),
                'R5F_R2C_TRACER '+label+' '+jax.tree_util.keystr(path))


def r5f_model_call(jax,env,dr,fn,label):
    """Bound a Python-side model assignment to one wrapper tracing call."""
    model=env._mjx_model;batched=dr._mjx_model_v
    r5f_require_concrete(jax,(model,batched),label+' before')
    try:
        return fn()
    finally:
        env._mjx_model=model
        require(dr._mjx_model_v is batched,'R5F_R2C_DR_IDENTITY '+label)
        r5f_require_concrete(jax,(env._mjx_model,dr._mjx_model_v),label+' after')


def r5f_r2_reference(root,ctx,jax,jp,np,wrapped,initial,policy,dr,env,compare):
    """Two synchronized calls of one compiled reference; zero protected steps."""
    import hashlib
    import json
    import os
    import re
    from .adapters import FIELDS
    from .qualification_admission import write_once
    require(r5f_require_context(root) is ctx and ctx['r5f_revision'] in ('R2','R2C','R2D','R2E') and
            ctx['r5f_scope']==r5f_revision_scope(ctx['r5f_revision']) and ctx['r5f_attempted'] is True and
            ctx.get('r5f_r2_dispatched') is None and not any(k in initial.info for k in FIELDS),'R5F_R2_CONTEXT')
    ctx['r5f_r2_dispatched']=0
    clone=lambda state:jax.tree_util.tree_map(lambda x:x,state)
    ref=clone(initial);key=jax.random.PRNGKey(4204)
    r5f_r2e_phase(ctx,'ACTION_BEGIN')
    action=jax.jit(lambda obs,t:policy(obs,jax.random.fold_in(key,t))[0])(ref.obs,jp.int32(0))
    a=np.asarray(jax.device_get(action))
    require(a.shape==(8,29) and a.dtype==np.float32 and np.isfinite(a).all() and np.all(np.abs(a)<=1),'R5F_R2_ACTION')
    r5f_r2e_phase(ctx,'ACTION_SYNC_DONE')
    corrected=ctx['r5f_revision'] in ('R2C','R2D','R2E')
    r2e=ctx['r5f_revision']=='R2E'
    deterministic=ctx['r5f_revision'] in ('R2D','R2E')
    flag=r5f_r2e_flag if r2e else r5f_r2d_flag
    if deterministic:flag(os.environ)
    label='R5F_R2E' if r2e else 'R5F_R2D' if deterministic else 'R5F_R2C' if corrected else 'R5F_R2'
    def snapshot(tree):
        if corrected:r5f_require_concrete(jax,tree,label+' snapshot')
        return r5f_repeat_snapshot(jax,np,tree)
    if corrected:
        require(env._mjx_model is ctx['r5f_concrete_model'],'R5F_R2C_RESET_MODEL')
    inputs=lambda:snapshot((ref,action,dr._mjx_model_v,env._mjx_model))
    def persist(witness,**extra):
        result=dict(witness=witness,lane_ids=list(ctx['r5f_ids']),reference_native_steps=ctx['r5f_r2_dispatched'],
            protected_native_steps=0,optimizer_updates=0,release_head=ctx['release_head'],
            attempt_sha256=ctx['attempt_sha256'],training_authorized=False,promotion_authorized=False,**extra)
        pin=write_once(ctx['out']/'witness.json',result)
        print('CAP1_'+label+'_WITNESS '+pin,flush=True)
        print('CAP1_'+label+'_CLASSIFICATION '+json.dumps(dict(status=witness['status'],**extra),sort_keys=True,allow_nan=False),flush=True)
        return pin
    before_compile=inputs()
    def compile_reference():
        r5f_r2e_phase(ctx,'LOWER_BEGIN')
        lowered=jax.jit(lambda state,act:wrapped.step(clone(state),act)).lower(ref,action)
        if r2e:
            pre_hlo=lowered.compiler_ir(dialect='hlo').as_hlo_text()
            require(isinstance(pre_hlo,str) and bool(pre_hlo),'R5F_R2E_PRE_HLO')
            print('CAP1_R5F_R2E_PRE_HLO '+json.dumps(dict(
                sha256=hashlib.sha256(pre_hlo.encode()).hexdigest(),chars=len(pre_hlo),
                scatter=len(re.findall(r'\bscatter\(',pre_hlo))),sort_keys=True),flush=True)
            del pre_hlo
        r5f_r2e_phase(ctx,'COMPILE_BEGIN')
        result=lowered.compile()
        r5f_r2e_phase(ctx,'COMPILE_DONE')
        return result
    executable=r5f_model_call(jax,env,dr,compile_reference,'compile') if corrected else compile_reference()
    before=inputs()
    if before_compile!=before:
        persist(r5f_repeat_witness(before_compile,before,before,before,before),stage='compile')
        require(False,'R5F_R2_COMPILE_INPUT_MUTATION')
    hlo=executable.as_text()
    require(isinstance(hlo,str) and bool(hlo),'R5F_R2_HLO')
    hlo_info=dict(sha256=hashlib.sha256(hlo.encode()).hexdigest(),chars=len(hlo),
        scatter=len(re.findall(r'\bscatter\(',hlo)),reduce=len(re.findall(r'\breduce\(',hlo)),
        custom_call=len(re.findall(r'\bcustom-call\(',hlo)),
        xla_flags_sha256=hashlib.sha256(os.environ.get('XLA_FLAGS','').encode()).hexdigest())
    if deterministic:hlo_info['xla_flags']=flag(os.environ)
    del hlo
    ctx['r5f_r2_dispatched']+=8
    r5f_r2e_phase(ctx,'FIRST_BEGIN')
    first=executable(ref,action)
    first_snap=snapshot(first)
    first_q=np.array(jax.device_get(first.data.qpos),copy=True)
    between=inputs()
    r5f_r2e_phase(ctx,'FIRST_SYNC_DONE')
    if before!=between:
        persist(r5f_repeat_witness(before,between,between,first_snap,first_snap),stage='first',hlo=hlo_info)
        require(False,'R5F_R2_FIRST_INPUT_MUTATION')
    ctx['r5f_r2_dispatched']+=8
    r5f_r2e_phase(ctx,'SECOND_BEGIN')
    second=executable(ref,action)
    second_snap=snapshot(second)
    second_q=np.array(jax.device_get(second.data.qpos),copy=True)
    after=inputs()
    r5f_r2e_phase(ctx,'SECOND_SYNC_DONE')
    witness=r5f_repeat_witness(before,between,after,first_snap,second_snap)
    qpos=dict(shape=list(first_q.shape),reference_shape=list(second_q.shape),dtype=str(first_q.dtype),
              reference_dtype=str(second_q.dtype),finite=bool(np.isfinite(first_q).all() and np.isfinite(second_q).all()))
    if first_q.shape==second_q.shape==(8,36) and first_q.dtype==second_q.dtype==np.float32 and qpos['finite']:
        diff=np.abs(first_q.astype(np.float64)-second_q.astype(np.float64))
        qpos.update(per_lane_max_abs=diff.max(axis=1).tolist(),max_abs=float(diff.max()),
                    different_bytes=int(np.count_nonzero(np.frombuffer(first_q.tobytes(),np.uint8)!=np.frombuffer(second_q.tobytes(),np.uint8))))
    pin=persist(witness,stage='second',qpos=qpos,hlo=hlo_info)
    leaves=compare(first,second,'R5F_R2_SYNCHRONIZED_REFERENCE')
    require(witness['status']=='OUTPUT_EXACT_FINITE' and leaves==522 and ctx['r5f_r2_dispatched']==16,'R5F_R2_STRICT_WITNESS')
    if deterministic:r5f_r2d_witness_gate(witness)
    if r2e:require(tuple(ctx['r5f_r2e_phases'])==R5F_R2E_PHASES,'R5F_R2E_PHASE_COMPLETE')
    return dict(status='REFERENCE_REPEAT_EXACT',witness_sha256=pin,compared_leaves=leaves,scope=ctx['r5f_scope'],
        reduced_lane_diagnostic=True,production_native_scheduler_verified=False,production_peak_vram_verified=False,
        training_authorized=False,promotion_authorized=False)


def r5f_wrapped_differential(root,wrapped,initial,policy):
    """Held paired actual wrapper trajectory; admission/typed policy binding required.

    The metadata-free projected hook delegates to exact CoverageJoystick.step.
    Compare against the protected path under identical DR, state and action.
    A reduced-lane diagnostic is not full production-shape or learning evidence.
    """
    ctx=require_context(root)
    require(ctx.get('qualification_role')=='CAP1_WRAPPED_DIFFERENTIAL' and
            ctx.get('training_authorized') is False and ctx.get('r5f_scope')==r5f_revision_scope(ctx.get('r5f_revision')) and
            ctx.get('r5f_attempted') is False and ctx.get('r5f_wrapper') is wrapped and
            ctx.get('r5f_reset_state') is initial and ctx.get('r5f_policy') is policy and
            ctx.get('r5f_typed_parent_verified') is True,'R5F_CONTEXT')
    ctx['r5f_attempted']=True
    import jax
    import jax.numpy as jp
    import numpy as np
    from mujoco_playground._src import wrapper
    from brax.envs.wrappers import training
    from .qualification import blob,compare_with_diagnostic
    from ..lc.qualify import compare_tree
    from .adapters import FIELDS
    from .core import lane_plan
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and
            jax.process_count()==jax.local_device_count()==1,'R5F_CUDA')
    require(blob(Path(inspect.getfile(wrapper)).read_bytes())=='62e2823b80b692befe29e4640d0b7a816e52271c' and
            blob(Path(inspect.getfile(training)).read_bytes())=='2c09c8268a29d14c832dd07050575e4541ee98af',
            'R5F_WRAPPER_PIN')
    ep=wrapped.env; dr=ep.env; env=ctx['environment']
    require(type(wrapped) is wrapper.BraxAutoResetWrapper and type(ep) is training.EpisodeWrapper and
            type(dr) is wrapper.BraxDomainRandomizationVmapWrapper and dr.env is env and
            wrapped.unwrapped is env and ep.episode_length==1000 and ep.action_repeat==1 and
            env.action_size==29 and ctx['r5f_dr_model'] is dr._mjx_model_v and
            ctx['r5f_dr_axes'] is dr._in_axes,'R5F_WRAPPER_CHAIN')
    axes,ta=jax.tree_util.tree_flatten(dr._in_axes,is_leaf=lambda x:x is None)
    models,tb=jax.tree_util.tree_flatten(dr._mjx_model_v,is_leaf=lambda x:x is None)
    require(ta==tb and any(x is not None for x in axes) and all(
        a is None or (type(a) is int and a==0 and hasattr(v,'shape') and v.shape and v.shape[0]==R5F_LANES)
        for a,v in zip(axes,models)),'R5F_DR_AXES')
    ids=r5f_protected_ids(lane_plan(),offset=8 if ctx.get('r5f_revision')=='R4' else 0)
    require(ctx['r5f_ids']==ids and initial.obs['state'].shape==(R5F_LANES,103) and
            initial.obs['privileged_state'].shape==(R5F_LANES,216) and
            initial.done.shape==(R5F_LANES,) and np.all(np.asarray(initial.done)==0) and
            np.all(np.asarray(initial.info['steps'])==0),'R5F_INITIAL')
    if ctx.get('r5f_revision') in ('R2','R2C','R2D','R2E'):
        compare=lambda a,b,label:compare_with_diagnostic(jax,np,a,b,label,compare_tree)
        return r5f_r2_reference(root,ctx,jax,jp,np,wrapped,initial,policy,dr,env,compare)
    # Rebuild mutable pytree containers before either call: AutoReset mutates info.
    clone=lambda s:jax.tree_util.tree_map(lambda x:x,s)
    ref=clone(initial);got=r5f_pair_metadata(jp,clone(initial),ids)
    compare= lambda a,b,label:compare_with_diagnostic(jax,np,a,b,label,compare_tree)
    leaves=compare(ref,strip_scheduler_fields(got,FIELDS),'R5F_INITIAL')
    def pair(a,b,action):
        return wrapped.step(clone(a),action),wrapped.step(clone(b),action)
    run=jax.jit(pair)
    revision=ctx.get('r5f_revision')
    require(revision in (None,'R1','R3','R4'),'R5F_REVISION')
    ticks=R5F_R4_TICKS if revision=='R4' else R5F_TICKS
    standalone=jax.jit(lambda state,action:wrapped.step(clone(state),action)) if revision in ('R1','R3','R4') else None
    prefix_leaves=repeat_leaves=0
    if revision in ('R3','R4'):
        r5f_r2e_flag(__import__('os').environ)
        require(env._mjx_model is ctx['r5f_concrete_model'] and leaves==522,'R5F_R3_INITIAL')
    def guarded_step(state,action,tick,label):
        require(env._mjx_model is ctx['r5f_concrete_model'],'R5F_R3_MODEL_ID')
        if tick==1:print('CAP1_R5F_'+revision+'_PHASE '+label+'_BEGIN',flush=True)
        result=r5f_model_call(jax,env,dr,lambda:jax.block_until_ready(standalone(state,action)),label)
        r5f_require_concrete(jax,result,label+' output')
        if tick==1:print('CAP1_R5F_'+revision+'_PHASE '+label+'_SYNC_DONE',flush=True)
        return result
    key=jax.random.PRNGKey(4204)
    act=jax.jit(lambda obs,t:policy(obs,jax.random.fold_in(key,t))[0])
    counts=dict(ordinary=0,first_push=0,repeat_push=0,done=0,truncation=0,after_done=0,boundary=0)
    trace=[]
    previous_episode=np.full(R5F_LANES,-1,np.int32);previous_done=np.zeros(R5F_LANES,np.bool_)
    for tick in range(1,ticks+1):
        action=act(ref.obs,jp.int32(tick-1))
        a=np.asarray(action)
        require(a.shape==(R5F_LANES,29) and a.dtype==np.float32 and
                np.all(np.isfinite(a)) and np.all(np.abs(a)<=1),'R5F_ACTION')
        if revision=='R1':
            if tick==1:
                prefix_leaves=r5f_r1_prephysics(root,jax,env,dr,ref,got,action,compare)
                first=standalone(ref,action)
                repeat=standalone(ref,action)
                repeat_leaves=compare(first,repeat,'R5F_R1_SAME_PATH_REPEAT')
                require(repeat_leaves==leaves,'R5F_R1_REPEAT_LEAVES')
                print('CAP1_R5F_R1_SAME_PATH_REPEAT_PASS',repeat_leaves,flush=True)
            else:first=standalone(ref,action)
            got=standalone(got,action);ref=first
        elif revision in ('R3','R4'):
            if tick==1:
                print('CAP1_R5F_'+revision+'_PHASE PREFIX_BEGIN',flush=True)
                prefix_leaves=r5f_r1_prephysics(root,jax,env,dr,ref,got,action,compare)
                require(prefix_leaves==531,'R5F_R3_PREFIX_LEAVES')
                print('CAP1_R5F_'+revision+'_PHASE PREFIX_DONE',flush=True)
            ref=guarded_step(ref,action,tick,'REFERENCE')
            got=guarded_step(got,action,tick,'PROTECTED')
        else:ref,got=run(ref,got,action)
        a,b=jax.device_get((ref,got))
        try:
            require(compare(a,strip_scheduler_fields(b,FIELDS),'R5F_STEP_'+str(tick))==leaves,'R5F_LEAVES')
        except RuntimeError:
            # Capture existing outputs only; no extra step, tolerance, or retry.
            try:
                import json
                print('CAP1_R5F_STOP_WITNESS '+json.dumps(
                    r5f_stop_witness(jax,np,a,b,FIELDS,action,tick),
                    sort_keys=True,allow_nan=False),flush=True)
            except Exception as exc:
                print('CAP1_R5F_STOP_WITNESS_ERROR '+repr(exc)[:512],flush=True)
            raise
        row=r5f_step_counts(np,a,b,ids,tick,previous_episode,previous_done,ticks=ticks)
        trace.append(r5f_tick_record(jax,np,a,b,FIELDS))
        for k,v in row.items():counts[k]+=v
        previous_episode=b.info['cap1_episode'].copy();previous_done=np.asarray(a.done,dtype=np.bool_)
        if revision in ('R3','R4') and (tick==1 or tick%64==0 or tick==ticks):
            print('CAP1_R5F_'+revision+'_TICK_EXACT '+str(tick),flush=True)
    replay,status=r5f_replay_trace(trace,ticks=ticks)
    require(replay==counts,'R5F_TRACE_RECONCILE')
    result=dict(status=status,trace=trace,
        scope=ctx['r5f_scope'],lane_ids=list(ids),compared_leaves=leaves,counts=counts,
        reduced_lane_diagnostic=True,production_native_scheduler_verified=False,
        production_peak_vram_verified=False,training_authorized=False,promotion_authorized=False)
    if revision=='R1':
        result.update(scheduler_revision='R1',isolated_prephysics_leaves=prefix_leaves,repeatability_compared_leaves=repeat_leaves)
    if revision in ('R3','R4'):
        result.update(scheduler_revision=revision,isolated_prephysics_leaves=prefix_leaves,
                      xla_flags=R5F_R2E_FLAG,paired_native_steps=2*R5F_LANES*len(trace),
                      prior_reference_repeatability_sha256=R5F_R2E_PASS_SHA['/report.json'])
    if revision=='R4':
        result['prior_r3_report_sha256']=R5F_R3_HOLD_SHA['/report.json']
    return result


R5F_OUT = Path('m463_runs/m470_h4_m42_cap1_r5f')
R5F_LAUNCHER = 'm463_iarl_cap1_r5f_launcher.sh'
R5F_MARKER = b'H4IARL_CAP1_R5F_GO: '
_R5F_CONTEXT = None


def r5f_marker(old,new,source,launcher):
    import re
    from .qualification_admission import canonical
    from .checkpoint import PARENT_SHA
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(type(source) is str and re.fullmatch('[0-9a-f]{40}',source) and
            type(launcher) is str and re.fullmatch('[0-9a-f]{64}',launcher),'R5F_PINS')
    require(len(prior)==1 and prior[0].startswith(PRODUCTION_OLD) and
            PRODUCTION_CLOSED not in old and R5F_MARKER not in old and old.endswith(b'\n'),'R5F_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5F',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5F_OUT),scope=r5f_scope(),
              training_authorized=False)
    expected=old.replace(prior[0],PRODUCTION_CLOSED+prior[0][len(PRODUCTION_OLD):],1)+R5F_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5F_MARKER+canonical(auth)).rstrip(b'\n')],'R5F_ROOT_DELTA')
    return auth


def r5f_release_admission(root,head):
    from .qualification_admission import git,sha
    root=Path(root).resolve()
    parents=git(root,'rev-list','--parents','-n','1',head).decode().split()
    require(len(parents)==2 and parents[0]==head,'R5F_RELEASE_PARENT')
    source=parents[1]
    evidence=production_source_admission(root,source,head)
    lp=root/R5F_LAUNCHER
    require(lp.is_file() and not lp.is_symlink() and lp.resolve()==lp and
            lp.read_bytes()==git(root,'show',source+':'+R5F_LAUNCHER),'R5F_LAUNCHER')
    auth=r5f_marker(git(root,'show',source+':'+PRODUCTION_ROOT),
                    (root/PRODUCTION_ROOT).read_bytes(),source,sha(lp.read_bytes()))
    return auth,evidence


def r5f_require_context(root):
    import os
    from .qualification_admission import git,sha
    ctx=_R5F_CONTEXT
    require(ctx is not None and ctx['root']==Path(root).resolve() and ctx['pid']==os.getpid() and
            ctx['qualification_role']=='CAP1_WRAPPED_DIFFERENTIAL' and ctx['training_authorized'] is False,
            'R5F_CONTEXT')
    out=ctx['out'];p=out/'attempt.json'
    require(out.is_dir() and not out.is_symlink() and p.is_file() and not p.is_symlink() and
            p.stat().st_size<=65536 and sha(p.read_bytes())==ctx['attempt_sha256'] and
            git(root,'rev-parse','HEAD').decode().strip()==ctx['release_head'] and
            (Path(root)/PRODUCTION_ROOT).read_bytes()==git(root,'show',ctx['release_head']+':'+PRODUCTION_ROOT),
            'R5F_ATTEMPT')
    return ctx


def r5f_evidence_budget(plan):
    """Full raw union budget; Owner-approved disk-only extension, not runtime GO."""
    base=r5f_raw_budget(plan)
    extra_raw_action=128*32*38*29*4
    total=base['union_max_payload']+extra_raw_action
    # Ten separately stored int32 source fields, including source terminal.
    flags_bytes=128*32*38*10*4
    required=total+flags_bytes
    # V4 predicate/membership evidence and sidecars still require separate overhead.
    return dict(base,raw_action_bytes=extra_raw_action,minimum_payload=total,
        source_flags_bytes=flags_bytes,proposed_required_payload=required,
        current_payload_fits=required<=base['payload_cap'],proposed_payload_cap=320*1024**2,
        proposed_disk_cap=336*1024**2,proposed_chunk_cap=48*1024**2,
        proposed_total_output_cap=848*1024**2,storage_change_authorized=True)


def r5f_check_gpu(v):
    require(v['total_mib']==12288 and 0<=v['used_mib']<.95*12288,'R5F_GPU')
    return v


def r5f_run(root,args,ctx,evidence):
    import functools
    import inspect
    from . import qualification,checkpoint
    from .core import lane_plan
    from .qualification_admission import sha
    import m463_push_ppo_train as t
    require(r5f_require_context(root) is ctx and ctx['run_attempted'] is False and
            t.ssrpc_static_no_native(),'R5F_RUN')
    ctx['run_attempted']=True
    if ctx.get('r5f_revision')=='R2D':r5f_r2d_flag(__import__('os').environ)
    if ctx.get('r5f_revision') in ('R2E','R3','R4','G1'):r5f_r2e_flag(__import__('os').environ)
    if ctx.get('r5f_revision')=='G1':
        from .storage import check as storage_check
        storage_check(root/OUT,t.H4X_SPEC,initial=True,extended=True)
        import shutil
        require(shutil.disk_usage(root/OUT.parent).free>=2*1024**3+(848+17)*1024**2,'R5G1_DISK_RESERVE')
    raw=production_dependency_source(root)
    source,_=production_generated_source(raw)
    require(sha(source.encode())=='2fc9b2f33a80e9f30f15ded388f443d1a43129cd26a6963bcae9ea43257aadcb',
            'R5F_GENERATED_PIN')
    from m462_ppo_warmstart_run import GPUMonitor,sample_gpu
    before=r5f_check_gpu(sample_gpu())
    with GPUMonitor() as monitor:
        r5f_r2e_phase(ctx,'BOOTSTRAP_BEGIN')
        api,cfg,env=qualification.native_environment_bootstrap(root,args,ctx)
        import jax
        import jax.numpy as jp
        import numpy as np
        import optax
        from flax import serialization
        from brax.training.acme import running_statistics as rs
        from mujoco_playground import registry
        from paper_config import ENV
        require(api['randomizer'] is registry.get_domain_randomizer(ENV),'R5F_RANDOMIZER')
        ppo=api['ppo'];original_model=env._mjx_model
        r5f_r2e_phase(ctx,'TEMPLATE_BEGIN')
        projected=qualification.template_source(Path(inspect.getfile(ppo.train)).read_bytes())
        scope=dict(vars(ppo));exec(compile(projected,'<CAP1 R5F typed template>','exec'),scope)
        try:
            template,abstract=scope['native_template'](env,functools.partial(api['networks'].make_ppo_networks,**cfg['network_factory']),
                api['randomizer'],api['wrapper'].wrap_for_brax_training,cfg['learning_rate'],cfg.get('max_grad_norm'),
                cfg['normalize_observations'],cfg['episode_length'],cfg['action_repeat'])
        finally:
            env._mjx_model=original_model
        sizes=qualification.validate_reset_schema(abstract)
        require(sizes=={'state':103,'privileged_state':216},'R5F_TYPED_SHAPE')
        raw_parent=(Path(root)/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL).read_bytes()
        require(sha(raw_parent)==checkpoint.PARENT_SHA,'R5F_PARENT_BYTES')
        payload=serialization.from_bytes(template,raw_parent)
        checkpoint.verify_m30(root,jax,np,optax,serialization,template,payload)
        ts=payload['training_state'];keys=payload['key_envs']
        require(keys.shape==(1,8192,2) and str(keys.dtype)=='uint32','R5F_PARENT_KEYS')
        net=api['networks'].make_ppo_networks({k:v.shape for k,v in ts.normalizer_params.mean.items()},29,
            preprocess_observations_fn=rs.normalize,**cfg['network_factory'])
        policy=api['networks'].make_inference_fn(net)((ts.normalizer_params,ts.params.policy),deterministic=True)
        full=ctx.get('r5f_revision')=='G1'
        ids=tuple(range(8192)) if full else r5f_protected_ids(lane_plan(),offset=8 if ctx.get('r5f_revision')=='R4' else 0)
        ix=jp.asarray(ids,jp.int32)
        # Original seed-1 Brax DR key derivation; select fixed lane IDs, no new draw stream.
        _,local=jax.random.split(jax.random.PRNGKey(1));local=jax.random.fold_in(local,0)
        _,key_env,_=jax.random.split(local,3)
        all_drkeys=jax.random.split(key_env,8192)
        drkeys=all_drkeys if full else all_drkeys[ix]
        randomizer=functools.partial(api['randomizer'],rng=drkeys)
        wrapped=api['wrapper'].wrap_for_brax_training(env,episode_length=cfg['episode_length'],
                    action_repeat=cfg['action_repeat'],randomization_fn=randomizer)
        require(ctx['reset_attempted'] is False,'R5F_RESET_ONCE');ctx['reset_attempted']=True
        dr=wrapped.env.env
        r5f_r2e_phase(ctx,'RESET_BEGIN')
        if ctx.get('r5f_revision') in ('R2C','R2D','R2E','R3','R4','G1'):
            require(env._mjx_model is original_model,'R5F_R2C_PRE_RESET_MODEL')
            ctx['r5f_concrete_model']=original_model
            initial=r5f_model_call(jax,env,dr,lambda:jax.jit(wrapped.reset)(keys[0] if full else keys[0,ix]),'reset')
            r5f_require_concrete(jax,initial,'reset state')
        else:
            initial=jax.jit(wrapped.reset)(keys[0,ix])
        if ctx.get('r5f_revision') in ('R2E','R3','R4','G1'):
            jax.block_until_ready(initial)
            r5f_r2e_phase(ctx,'RESET_SYNC_DONE')
        ctx.update(r5f_wrapper=wrapped,r5f_reset_state=initial,r5f_policy=policy,r5f_ids=ids,
                   r5f_dr_model=dr._mjx_model_v,r5f_dr_axes=dr._in_axes,r5f_typed_parent_verified=True)
        if ctx.get('r5g2_scan') is not None:
            from . import r5g2_scan
            require(full and ctx['r5g2_scan'] is r5g2_scan.run and ctx['authorization']['id']==r5g2_scan.ID and ctx['r5f_scope']==r5g2_scan.SCOPE,'R5G2_ROUTE')
            result=r5g2_scan.run(root,ctx,source,ppo,net,payload,wrapped,initial,cfg)
        else:
            result=r5g1_full_shape(root,wrapped,initial,policy) if full else r5f_wrapped_differential(root,wrapped,initial,policy)
        after=r5f_check_gpu(sample_gpu())
    gpu=monitor.snapshot()
    require(gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors'] and
            gpu['peak_used_mib'] is not None and 0<=gpu['peak_used_mib']<.95*12288,'R5F_GPU_MONITOR')
    require(ctx['constructor_attempted'] and ctx['reset_attempted'] and ctx['r5f_attempted'],'R5F_SCOPE')
    return dict(result,source=evidence,typed_parent_sha256=checkpoint.PARENT_SHA,
                typed_parent_verified=True,abstract_reset_traces=1,constructor_calls=1,
                gpu=dict(before=before,after=after,sampled=gpu),raw_budget=r5f_evidence_budget(lane_plan()))


def r5f_main(argv=None,*,revision=None):
    import argparse
    import os
    import shutil
    from .qualification_admission import write_once
    from . import edge_admission,qualification_admission
    global _R5F_CONTEXT
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    for flag in ('checkpoint','restore-report','reward-report'):parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in
        (_R5F_CONTEXT,_PRODUCTION_CONTEXT,edge_admission._CONTEXT,qualification_admission._CONTEXT)), 'R5F_ENTRY')
    require(revision in (None,'R1','R2','R2C','R2D','R2E','R3','R4','G1'),'R5F_ENTRY_REVISION')
    admission=r5g1_release_admission if revision=='G1' else r5f_r4_release_admission if revision=='R4' else r5f_r3_release_admission if revision=='R3' else r5f_r2e_release_admission if revision=='R2E' else r5f_r2d_release_admission if revision=='R2D' else r5f_r2c_release_admission if revision=='R2C' else r5f_r2_release_admission if revision=='R2' else r5f_r1_release_admission if revision=='R1' else r5f_release_admission
    auth,evidence=admission(root,args.expected_head)
    production_static_compile(root)
    out=root/(R5G1_OUT if revision=='G1' else R5F_R4_OUT if revision=='R4' else R5F_R3_OUT if revision=='R3' else R5F_R2E_OUT if revision=='R2E' else R5F_R2D_OUT if revision=='R2D' else R5F_R2C_OUT if revision=='R2C' else R5F_R2_OUT if revision=='R2' else R5F_R1_OUT if revision=='R1' else R5F_OUT)
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink() and
            not (root/OUT).exists() and not (root/OUT).is_symlink(),'R5F_OUTPUT')
    require(shutil.disk_usage(out.parent).free>=2*1024**3+17*1024**2,'R5F_DISK')
    out.mkdir(exist_ok=False)
    pin=write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid()))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=pin,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',training_authorized=False,
        run_attempted=False,constructor_attempted=False,reset_attempted=False,r5f_attempted=False,
        r5f_scope=auth['scope'],r5f_revision=revision,r5f_typed_parent_verified=False,environment=None,env_type=None,config=None)
    _R5F_CONTEXT=ctx
    try:
        result=r5f_run(root,args,ctx,evidence)
        require(r5f_require_context(root) is ctx and result['status'] in (('REFERENCE_REPEAT_EXACT',) if revision in ('R2','R2C','R2D','R2E') else ('FULL_SHAPE_SCHEDULER_PASS','FULL_SHAPE_COVERAGE_HOLD') if revision=='G1' else ('WRAPPED_DIFFERENTIAL_PASS','WRAPPED_COVERAGE_HOLD')) and
                result['scope']==auth['scope'] and result['training_authorized'] is result['promotion_authorized'] is False,'R5F_RESULT')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin)
        digest=write_once(out/'report.json',result)
        print('CAP1_R5F_RESULT '+digest,flush=True)
    except BaseException as exc:
        write_once(out/'stop.json',dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,
            error=repr(exc)[:2048],training_authorized=False))
        raise
    finally:_R5F_CONTEXT=None


def r5f_tick_record(jax,np,ref,got,fields):
    """Bounded trace of actual compared native state bytes and per-lane flags."""
    import hashlib
    def digest(state):
        leaves,tree=jax.tree_util.tree_flatten(state)
        h=hashlib.sha256(str(tree).encode())
        for leaf in leaves:
            v=np.asarray(leaf)
            h.update(str((v.shape,v.dtype.str)).encode()+b'\0'+v.tobytes())
        return h.hexdigest()
    bits=lambda v:sum(int(bool(x))<<i for i,x in enumerate(v))
    f=[bits(ref.info[k]) for k in ('h4_boundary','m463_event','m463_repeat','truncation')]
    return [digest(ref),digest(strip_scheduler_fields(got,fields)),*f,bits(ref.done)]


def r5f_replay_trace(trace, *, ticks=R5F_TICKS):
    """Independent host replay of persisted event masks and equality digests."""
    import re
    require(ticks in (R5F_TICKS,R5F_R4_TICKS) and type(trace) is list and len(trace)==ticks,'R5F_TRACE_LENGTH')
    mask=(1<<R5F_LANES)-1;previous=0
    counts=dict(ordinary=0,first_push=0,repeat_push=0,done=0,truncation=0,after_done=0,boundary=0)
    for i,row in enumerate(trace):
        require(type(row) is list and len(row)==7 and all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) for x in row[:2])
                and row[0]==row[1] and all(type(x) is int and 0<=x<=mask for x in row[2:]),'R5F_TRACE_ROW')
        b,e,r,t,d=row[2:]
        require(not (r&~e) and not (t&~d) and not (previous&~b) and (i!=0 or b==mask),'R5F_TRACE_FLAGS')
        for k,v in zip(counts,(mask&~(e|d|b),e&~r,r,d,t,previous&b,b)):
            counts[k]+=v.bit_count()
        previous=d
    status='WRAPPED_DIFFERENTIAL_PASS' if all(counts[k]>0 for k in ('ordinary','first_push','repeat_push','done','after_done')) else 'WRAPPED_COVERAGE_HOLD'
    return counts,status


class _Constructor:
    """One-use exact class/config claim; no native calls in the claim itself."""
    def __init__(self):
        self.env_type=None
        self.context=None

    def claim(self,environment,config):
        ctx=self.context
        require(ctx is not None and ctx['constructor_attempted'] is True and
                ctx['environment'] is None and ctx['config'] is config and
                type(environment) is self.env_type and
                getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl','CONSTRUCTOR_CLAIM')
        ctx['environment']=environment

    def initialize(self,ctx,environment,config,red_init,bind_layout):
        require(self.context is None and ctx['constructor_attempted'] is False and
                ctx['environment'] is None and ctx['config'] is config and
                ctx['env_type'] is self.env_type and type(environment) is self.env_type,'CONSTRUCTOR_CONTEXT')
        ctx['constructor_attempted']=True
        self.context=ctx
        try:
            red_init(environment,arm='ctrl',config=config)
            require(ctx['environment'] is environment and
                    getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl' and
                    environment._r12_red_timing is True and environment._r12 is True and
                    environment._h4_arm=='control' and environment._m463_stage=='easy_repeat_support' and
                    not environment._ffe,'CONSTRUCTOR_FLAGS')
            bind_layout(environment,environment._mj_model)
        finally:
            self.context=None


def environment_class(root,legacy,xp,*,scheduler_revision=None):
    """Build an unconstructed class from exact frozen constructor/reward sources.

    The projected LC constructor calls CAP1's own hard-held context boundary.
    No import of legacy native modules here: caller provides the admitted module.
    Creating this class does not call any environment constructor or step.
    """
    from ..runtime import constructor_source,constructor_definitions,project_constructors
    from ..lc import held as h,integration as lc
    from ..v3 import env
    from .adapters import projected_environment
    root=Path(root).resolve();source=constructor_source(root);raw=source.encode('utf8')
    defs=constructor_definitions(source)
    for name,definition in defs.items():
        require(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),'CONSTRUCTOR_SOURCE '+name)
    binder=_Constructor()
    red_init=project_constructors(defs,vars(legacy),legacy.CoverageJoystick,binder.claim)
    def initialize(environment,config):
        ctx=require_context(root)  # hard HOLD before actual native constructor
        binder.initialize(ctx,environment,config,red_init,env.bind_native_layout)
    factory=h._build(env,'make_environment',lc.ENV_BLOB,(
        ("            raise RuntimeError('IARL_V3_CONSTRUCTOR_HOLD')\n",'            initialize_cap1(self,config)\n'),
    ),{'initialize_cap1':initialize,'transition':lc.transition()})
    require(scheduler_revision in (None,'R1'),'ENV_SCHEDULER_REVISION')
    compose=r5f_r1_environment if scheduler_revision=='R1' else projected_environment
    cls=compose(raw,legacy,factory(legacy.PTRClearHeldCoverageJoystick,xp,legacy.r11_sample))
    binder.env_type=cls
    require(cls.__init__ is not legacy.PTRClearHeldCoverageJoystick.__init__ and cls.__mro__.count(legacy.CoverageJoystick)==1,'CONSTRUCTOR_MRO')
    return cls



# R5G: exact R5F-R4 evidence admission, separate from production runtime GO.
R5G_R4_RELEASE = '8a1e9f39871332fc2a4fbe094ca6d6b684d03580'
R5G_R4_SOURCE = 'c43f037df706208b1e5b301aa78250332d997e35'
R5G_R4_PASS_SHA = {
    '_outer.receipt.json': '0e62b5803f460f1583442226777134dbf8ea3d0fc9db9623bd7f135ad821de90',
    '_outer.log': '6e7291a7f1600b74dad926b11718acc0ec2929ec7dfadceb323b1b31462a13ab',
    '/report.json': '4d1d344e222736c9d6349662cb24d4dde18756b73ae7c44590b3694be428e246',
    '/attempt.json': 'a5f69c3b7be32d818ad4ffb0c87f6b19b2cc4e7c7d47a8f9c1583a8d55655b0e',
}


def r5g_r4_bytes_gate(raw):
    """Rehash and replay the immutable accepted reduced-lane result, no native calls."""
    import json
    from .qualification_admission import sha
    from .checkpoint import PARENT_SHA
    from .core import lane_plan
    require(set(raw)==set(R5G_R4_PASS_SHA) and all(
        type(raw[k]) is bytes and 0<len(raw[k])<=256*1024 and
        sha(raw[k])==v for k,v in R5G_R4_PASS_SHA.items()),'R5G_R4_SHA')
    receipt=json.loads(raw['_outer.receipt.json'])
    report=json.loads(raw['/report.json'])
    attempt=json.loads(raw['/attempt.json'])
    log=raw['_outer.log']
    require(receipt['status']=='CAPTURE_COMPLETE' and
        type(receipt['outer_rc']) is type(receipt['tee_rc']) is int and
        receipt['outer_rc']==receipt['tee_rc']==0 and
        receipt['stored_log_bytes']==len(log)==3049 and receipt['stop_sha256'] is None and
        all(receipt[k]==R5G_R4_PASS_SHA[s] for k,s in (
            ('outer_log_sha256','_outer.log'),('report_sha256','/report.json'),
            ('attempt_sha256','/attempt.json'))),'R5G_R4_RECEIPT')
    auth=dict(id='H4-M42-CAP1-R5F-R4',source_head=R5G_R4_SOURCE,
        launcher_sha256='01cd8d84d609fbf00730153a262360bea0cf01f83aa16685bf060360499c1e8b',
        parent_sha256=PARENT_SHA,output=str(R5F_R4_OUT),scope=r5f_r4_scope(),
        training_authorized=False)
    counts,status=r5f_replay_trace(report['trace'],ticks=R5F_R4_TICKS)
    require(all(x['release_head']==R5G_R4_RELEASE for x in (receipt,report,attempt)) and
        report['authorization']==attempt['authorization']==auth and
        report['scope']==auth['scope'] and report['attempt_sha256']==R5G_R4_PASS_SHA['/attempt.json'] and
        report['status']==status=='WRAPPED_DIFFERENTIAL_PASS' and
        report['counts']==counts==dict(ordinary=12241,first_push=15,repeat_push=6,
            done=9,truncation=8,after_done=9,boundary=17) and
        report['lane_ids']==list(r5f_protected_ids(lane_plan(),offset=8)) and
        report['scheduler_revision']=='R4' and report['compared_leaves']==522 and
        report['isolated_prephysics_leaves']==531 and report['paired_native_steps']==24576 and
        report['typed_parent_verified'] is True and report['typed_parent_sha256']==PARENT_SHA and
        report['constructor_calls']==report['abstract_reset_traces']==1 and
        report['reduced_lane_diagnostic'] is True and
        report['production_native_scheduler_verified'] is report['production_peak_vram_verified'] is False and
        report['xla_flags']==report['source']['xla_flags']==R5F_R2E_FLAG and
        report['prior_r3_report_sha256']==R5F_R3_HOLD_SHA['/report.json'] and
        report['prior_reference_repeatability_sha256']==R5F_R2E_PASS_SHA['/report.json'] and
        report['raw_budget']==r5f_evidence_budget(lane_plan()) and
        all(x['training_authorized'] is x['promotion_authorized'] is False for x in (receipt,report)),
        'R5G_R4_REPORT')
    lines=log.splitlines()
    require(lines.count(b'CAP1_R5F_R4_TICK_EXACT 1536')==1 and
        lines.count(b'CAP1_R5F_HOST_EXIT_OK')==1 and
        lines.count(('CAP1_R5F_RESULT '+R5G_R4_PASS_SHA['/report.json']).encode())==1,
        'R5G_R4_LOG')
    gpu=report['gpu']['sampled']
    require(gpu['total_mib']==12288 and gpu['peak_used_mib']==700 and
        gpu['samples']==298 and gpu['sampler_errors']==[],'R5G_R4_GPU')
    return dict(status='REDUCED_PROTECTED_DIFFERENTIAL_ACCEPTED',pins=dict(R5G_R4_PASS_SHA),
        counts=counts,paired_native_steps=24576,compared_leaves=522,
        production_native_scheduler_verified=False,production_peak_vram_verified=False,
        training_authorized=False,promotion_authorized=False)


def r5g_r4_evidence(root):
    """Read the Owner's original local artifacts; never repeat a consumed run."""
    root=Path(root).resolve()
    raw={}
    for suffix in R5G_R4_PASS_SHA:
        path=Path(str(root/R5F_R4_OUT)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
            0<path.stat().st_size<=256*1024,'R5G_R4_FILE '+suffix)
        raw[suffix]=path.read_bytes()
    result=r5g_r4_bytes_gate(raw)
    stop=root/R5F_R4_OUT/'stop.json'
    require(not stop.exists() and not stop.is_symlink(),'R5G_R4_STOP')
    result['prior_r3_acceptance']=r5f_r4_old_evidence(root)
    return result



# R5G.1: held full-shape qualification. No production training authority.
R5G1_BASE='8a5c772d636816a03918edff8dbb1310524b5ebc'
R5G1_ROOT_BLOB='dd6072212fc5d5928d9d5f53345f35c0dcb8bff6'
R5G1_OUT=Path('m463_runs/m470_h4_m42_cap1_r5g1')
R5G1_LAUNCHER='m463_iarl_cap1_r5g1_launcher.sh'
R5G1_MARKER=b'H4IARL_CAP1_R5G1_GO: '
R5G1_CLOSED=b'H4IARL_CAP1_R5F_R4_CONSUMED: '


def r5g1_scope():
    return dict(reset_lanes=8192,ticks=32,protected_lanes=7680,learning_lanes=512,
                paired_native_steps=524288,optimizer_updates=0)


def r5g1_marker(old,new,source,launcher):
    import re
    from .qualification import blob
    from .qualification_admission import canonical
    from .checkpoint import PARENT_SHA
    require(blob(old)==R5G1_ROOT_BLOB and re.fullmatch('[0-9a-f]{40}',source) and
            re.fullmatch('[0-9a-f]{64}',launcher),'R5G1_MARKER_PINS')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(R5F_R4_MARKER) and
            R5G1_MARKER not in old and R5G1_CLOSED not in old and old.endswith(b'\n'),'R5G1_OLD_MARKER')
    auth=dict(id='H4-M42-CAP1-R5G1',source_head=source,launcher_sha256=launcher,
              parent_sha256=PARENT_SHA,output=str(R5G1_OUT),scope=r5g1_scope(),training_authorized=False)
    expected=old.replace(prior[0],R5G1_CLOSED+prior[0][len(R5F_R4_MARKER):],1)+R5G1_MARKER+canonical(auth)
    require(new==expected and active(new)==[(R5G1_MARKER+canonical(auth)).rstrip(b'\n')],'R5G1_ROOT_DELTA')
    return auth


def r5g1_release_admission(root,head):
    import os
    import re
    from .qualification_admission import git,sha
    r5f_r2e_flag(os.environ)
    root=Path(root).resolve();g=lambda *a:git(root,*a);v=lambda *a:g(*a).decode().strip()
    require(type(head) is str and re.fullmatch('[0-9a-f]{40}',head) and v('rev-parse','HEAD')==head and
            v('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no') and
            not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),'R5G1_HEAD')
    parents=v('rev-list','--parents','-n','1',head).split()
    require(len(parents)==2 and parents[0]==head,'R5G1_PARENT')
    source=parents[1]
    require(v('rev-list','--parents','-n','1',source).split()==[source,R5G1_BASE] and
            v('rev-parse',source+':'+PRODUCTION_ROOT)==R5G1_ROOT_BLOB and
            v('diff','--name-only','--no-renames',source,head)==PRODUCTION_ROOT,'R5G1_LINEAGE')
    changed=set(v('diff','--name-only','--no-renames',R5G1_BASE,source).splitlines())
    expected={'research/active_recovery/cap1/production.py','research/active_recovery/cap1/test_production.py',R5G1_LAUNCHER}|PRODUCTION_DOCS
    require(changed==expected and not v('diff','--name-only','--no-renames','--diff-filter=D',R5G1_BASE,source),'R5G1_DELTA')
    for name in changed|{PRODUCTION_ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path and
                path.read_bytes()==g('show',(head if name==PRODUCTION_ROOT else source)+':'+name),'R5G1_SOURCE '+name)
    auth=r5g1_marker(g('show',source+':'+PRODUCTION_ROOT),(root/PRODUCTION_ROOT).read_bytes(),source,
                     sha((root/R5G1_LAUNCHER).read_bytes()))
    old=r5g_r4_evidence(root);r4=read_r4_evidence(root);edge=read_edge_r1_evidence(root);integrated=read_integrated_evidence(root)
    return auth,dict(status='CAP1_R5G1_SOURCE_ADMITTED',source_head=source,source_sha256=sha(g('ls-tree','-r','-z',source)),
        prior_r4_acceptance=old,r4_sha256=r4['report_sha256'],edge_sha256=edge['report_sha256'],
        static_sha256=integrated['report_sha256'],xla_flags=R5F_R2E_FLAG,training_authorized=False,promotion_authorized=False)


def r5g1_leaf_ok(xp,a,b,protected):
    require(a.shape==b.shape and a.dtype==b.dtype and a.ndim>=1 and
            a.shape[0]==protected.shape[0] and protected.ndim==1 and protected.dtype==xp.bool_,'R5G1_LEAF_SCHEMA')
    mask=protected.reshape((protected.shape[0],)+(1,)*(a.ndim-1))
    equal=a==b
    if a.dtype.kind=='f':
        unsigned={2:xp.uint16,4:xp.uint32,8:xp.uint64}.get(a.dtype.itemsize)
        require(unsigned is not None,'R5G1_FLOAT_WIDTH')
        equal=a.view(unsigned)==b.view(unsigned)
        return xp.all(xp.isfinite(a))&xp.all(xp.isfinite(b))&xp.all(~mask|equal)
    require(a.dtype.kind in 'biu','R5G1_LEAF_DTYPE')
    return xp.all(~mask|equal)


def r5g1_row(np,x,y,learning,tick):
    require(type(tick) is int and 1<=tick<=32 and learning.shape==(8192,) and
            learning.dtype==np.bool_ and int(learning.sum())==512,'R5G1_ROLE')
    for k in ('cap1_lane','cap1_epoch','cap1_episode','cap1_tier','cap1_checked'):
        require(x[k].shape==y[k].shape==(8192,) and x[k].dtype==y[k].dtype==np.int32,'R5G1_META '+k)
    for k in ('cap1_learning','cap1_bad'):
        require(x[k].shape==y[k].shape==(8192,) and x[k].dtype==y[k].dtype==np.bool_,'R5G1_META '+k)
    require(np.array_equal(x['cap1_lane'],np.arange(8192)) and np.array_equal(y['cap1_lane'],x['cap1_lane']) and
            np.array_equal(x['cap1_learning'],learning) and np.array_equal(y['cap1_learning'],learning) and
            np.all(x['cap1_epoch']==1) and np.all(y['cap1_epoch']==1) and
            x['cap1_tiers'].shape==y['cap1_tiers'].shape==(8192,6) and
            x['cap1_tiers'].dtype==y['cap1_tiers'].dtype==np.int32 and
            np.all(x['cap1_tiers']==1) and np.all(y['cap1_tiers']==1) and
            np.all(y['cap1_tier']==1) and not np.any(x['cap1_bad']|y['cap1_bad']) and
            np.array_equal(x['cap1_checked'],np.where(learning,0,tick-1)) and
            np.array_equal(y['cap1_checked'],np.where(learning,0,tick)),'R5G1_META_VALUE')
    import base64
    require(x['done'].shape==(8192,) and np.all((x['done']==0)|(x['done']==1)),'R5G1_PRIOR_DONE')
    for k in ('h4_target','m463_next','m463_push_count'):
        require(y[k].shape==(8192,) and y[k].dtype==np.int32,'R5G1_FLAG_SCHEMA '+k)
    require(y['m463_magnitude'].shape==(8192,) and y['m463_magnitude'].dtype==np.float32,'R5G1_MAG_SCHEMA')
    for k in ('h4_boundary','m463_event','m463_repeat','truncation','done'):
        require(y[k].shape==(8192,) and np.all((y[k]==0)|(y[k]==1)),'R5G1_FLAG '+k)
    b,e,r,tr,d=(y[k].astype(np.bool_) for k in ('h4_boundary','m463_event','m463_repeat','truncation','done'))
    require(np.array_equal(b,np.ones(8192,np.bool_) if tick==1 else x['done'].astype(np.bool_)) and
            np.array_equal(y['cap1_episode'],x['cap1_episode']+b.astype(np.int32)) and
            not np.any(r&~e) and not np.any(tr&~d) and not np.any(r&learning),'R5G1_CHRONOLOGY')
    require(np.all((y['h4_target'][b&learning]>=12)&(y['h4_target'][b&learning]<=96)) and
            not np.any(e&b&learning),'R5G1_EARLY')
    m=y['m463_magnitude'][e&learning]
    require(np.all(np.isfinite(m)) and np.all((m>=np.float32(.20))&(m<np.float32(.30))) and
            np.all(y['m463_next'][e&learning]==2**30) and np.all(y['m463_push_count'][e&learning]==2),'R5G1_LEARNING_EVENT')
    masks=[base64.b64encode(np.packbits(v,bitorder='little').tobytes()).decode('ascii') for v in (b,e,r,tr,d)]
    return dict(tick=tick,masks=masks,protected_rows=int((~learning).sum()),learning_rows=int(learning.sum()),
        protected_events=int((e&~learning).sum()),learning_events=int((e&learning).sum()),
        protected_repeat=int((r&~learning).sum()),learning_repeat=int((r&learning).sum()),
        boundary=int(b.sum()),done=int(d.sum()),truncation=int(tr.sum()),
        learning_boundary=int((b&learning).sum()),compared_leaves=522)


def r5g1_replay(rows):
    """Pure host replay of actual per-lane masks; no NumPy/JAX dependency."""
    import base64
    from .core import lane_plan
    require(type(rows) is list and len(rows)==32,'R5G1_TRACE_LENGTH')
    keys={'tick','protected_rows','learning_rows','protected_events','learning_events','protected_repeat',
          'learning_repeat','boundary','done','truncation','learning_boundary','compared_leaves','masks'}
    full=(1<<8192)-1;learning=sum(1<<i for i in lane_plan()['learning']);protected=full^learning
    require(learning.bit_count()==512 and protected.bit_count()==7680,'R5G1_TRACE_ROLES')
    prev=full
    for i,row in enumerate(rows,1):
        require(type(row) is dict and set(row)==keys and all(type(row[k]) is int and row[k]>=0 for k in keys-{'masks'}) and
                row['tick']==i and row['protected_rows']==7680 and row['learning_rows']==512 and
                row['compared_leaves']==522 and type(row['masks']) is list and len(row['masks'])==5,'R5G1_TRACE_ROW')
        flags=[]
        for enc in row['masks']:
            require(type(enc) is str and len(enc)==1368,'R5G1_TRACE_MASK')
            raw=base64.b64decode(enc,validate=True)
            require(len(raw)==1024 and base64.b64encode(raw).decode('ascii')==enc,'R5G1_TRACE_MASK')
            flags.append(int.from_bytes(raw,'little'))
        b,e,r,tr,d=flags
        require(b==prev and not (r&~e) and not (tr&~d) and not (r&learning),'R5G1_TRACE_FLAGS')
        actual=dict(protected_events=(e&protected).bit_count(),learning_events=(e&learning).bit_count(),
            protected_repeat=(r&protected).bit_count(),learning_repeat=(r&learning).bit_count(),boundary=b.bit_count(),
            done=d.bit_count(),truncation=tr.bit_count(),learning_boundary=(b&learning).bit_count())
        require(all(row[k]==v for k,v in actual.items()),'R5G1_TRACE_RECONCILE')
        prev=d
    totals={k:sum(row[k] for row in rows) for k in keys-{'tick','compared_leaves','masks'}}
    require(totals['protected_rows']==245760 and totals['learning_rows']==16384,'R5G1_TRACE_TOTAL')
    return totals,('FULL_SHAPE_SCHEDULER_PASS' if totals['learning_events']>0 and totals['protected_events']>0
                   else 'FULL_SHAPE_COVERAGE_HOLD')



def r5g1_full_shape(root,wrapped,initial,policy):
    """Matched one-step reference from each actual mixed prestate, no training scan."""
    ctx=r5f_require_context(root)
    require(ctx['r5f_revision']=='G1' and ctx['r5f_scope']==r5g1_scope() and
            ctx['r5f_attempted'] is False and ctx['r5f_typed_parent_verified'] is True and
            ctx['r5f_wrapper'] is wrapped and ctx['r5f_reset_state'] is initial and ctx['r5f_policy'] is policy,'R5G1_CONTEXT')
    ctx['r5f_attempted']=True
    import jax
    import jax.numpy as jp
    import numpy as np
    from .adapters import FIELDS,attach_training_lanes,lane_integrity
    from .core import lane_plan
    from .rollout_binding import validate_training_wrapper
    from mujoco_playground._src import wrapper
    from mujoco_playground import registry
    from paper_config import ENV
    from m462_ppo_warmstart_run import sample_gpu
    env=ctx['environment'];dr=wrapped.env.env
    validate_training_wrapper(wrapped,env,wrapper.wrap_for_brax_training,registry.get_domain_randomizer(ENV),1000,1,8192)
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and
            jax.process_count()==jax.local_device_count()==1 and initial.done.shape==(8192,) and
            initial.obs['state'].shape==(8192,103) and initial.obs['privileged_state'].shape==(8192,216) and
            np.all(np.asarray(initial.done)==0) and np.all(np.asarray(initial.info['steps'])==0),'R5G1_INITIAL')
    learning=np.isin(np.arange(8192),lane_plan()['learning']);protected=jp.asarray(~learning)
    got=attach_training_lanes(jp,initial,1,(1,)*6)
    require(bool(lane_integrity(jp,got,1,(1,)*6)),'R5G1_LANES')
    clone=lambda s:jax.tree_util.tree_map(lambda x:x,s)
    step=jax.jit(lambda s,a:wrapped.step(clone(s),a))
    key=jax.random.PRNGKey(4204)
    action_fn=jax.jit(lambda obs,t:policy(obs,jax.random.fold_in(key,t))[0])
    def compare(ref,mixed):
        a,ta=jax.tree_util.tree_flatten(ref)
        b,tb=jax.tree_util.tree_flatten(strip_scheduler_fields(mixed,FIELDS))
        require(ta==tb and len(a)==len(b)==522,'R5G1_TREE')
        return jp.stack([r5g1_leaf_ok(jp,x,y,protected) for x,y in zip(a,b)])
    compare_fn=jax.jit(compare)
    names=FIELDS+('h4_boundary','m463_event','m463_repeat','truncation','h4_target','m463_magnitude','m463_next','m463_push_count')
    def metadata(state):
        return jax.device_get(dict({k:state.info[k] for k in names},done=state.done))
    trace=[]
    for tick in range(1,33):
        before=metadata(got)
        action=action_fn(got.obs,jp.int32(tick-1))
        require(action.shape==(8192,29) and action.dtype==jp.float32 and
                bool(jp.all(jp.isfinite(action)&(jp.abs(action)<=1))),'R5G1_ACTION')
        ref_input=strip_scheduler_fields(got,FIELDS)
        if tick==1:print('CAP1_R5G1_REFERENCE_BEGIN',flush=True)
        ref=r5f_model_call(jax,env,dr,lambda:jax.block_until_ready(step(ref_input,action)),'G1 reference')
        if tick==1:print('CAP1_R5G1_MIXED_BEGIN',flush=True)
        nxt=r5f_model_call(jax,env,dr,lambda:jax.block_until_ready(step(got,action)),'G1 mixed')
        if tick==1:print('CAP1_R5G1_COMPARE_BEGIN',flush=True)
        ok=np.asarray(jax.device_get(compare_fn(ref,nxt)))
        require(ok.shape==(522,) and ok.dtype==np.bool_ and np.all(ok),'R5G1_PROTECTED_EXACT tick='+str(tick)+' bad='+str(np.flatnonzero(~ok)[:16]))
        trace.append(r5g1_row(np,before,metadata(nxt),learning,tick))
        got=nxt
        del ref,ref_input,nxt,action
        r5f_check_gpu(sample_gpu())
        print('CAP1_R5G1_TICK_EXACT '+str(tick),flush=True)
    counts,status=r5g1_replay(trace)
    return dict(status=status,trace=trace,counts=counts,scope=r5g1_scope(),compared_leaves=522,
                paired_native_steps=524288,full_shape_scheduler_verified=status=='FULL_SHAPE_SCHEDULER_PASS',
                reduced_lane_diagnostic=False,production_native_scheduler_verified=False,
                production_peak_vram_verified=False,training_authorized=False,promotion_authorized=False,
                xla_flags=R5F_R2E_FLAG,prior_r4_report_sha256=R5G_R4_PASS_SHA['/report.json'],
                diagnostic_policy='M30 deterministic',production_scan_executed=False)


def scheduler_revision_for_context(ctx):
    """Route future production to the exact projection tested in R3/R4.
    
    The production context itself remains hard-held; this does not qualify
    mixed-role execution or allow training.
    """
    revision=ctx.get('r5f_revision')
    role=ctx.get('qualification_role')
    if role=='CAP1_PRODUCTION':
        require(revision is None and ctx.get('training_authorized') is True,'PRODUCTION_SCHEDULER_CONTEXT')
        return 'R1'
    require(revision is None or (revision in ('R1','R2','R2C','R2D','R2E','R3','R4','G1')
        and role=='CAP1_WRAPPED_DIFFERENTIAL' and ctx.get('training_authorized') is False),
        'ENV_R5F_REVISION')
    return 'R1' if revision else None


def make_environment(root,config):
    ctx=require_context(root)  # distinct future CAP1 admission only
    require(ctx['config'] is config and ctx['env_type'] is None and ctx['environment'] is None and ctx['constructor_attempted'] is False,'ENV_CONTEXT')
    import m463_coverage_env as legacy
    import jax.numpy as xp
    scheduler_revision=scheduler_revision_for_context(ctx)
    ctx['env_type']=environment_class(root,legacy,xp,scheduler_revision=scheduler_revision)
    result=ctx['env_type'](config=config)
    require(ctx['environment'] is result and type(result) is ctx['env_type'],'ENV_ID')
    return result


def _host_callbacks(out,read_report):
    """Bind existing CAP1 receipts and real first-half ledger bridge.

    The outer production caller must have reserved the output and authenticated
    the legacy report. This helper is not a runtime entry point. Until native
    equivalence is qualified the half guard returns False, never advances L2.
    """
    from .receipt import make_callback
    from .gates import first_half
    chunk=make_callback(out,include_experience=True,include_checkpoint=True,include_online_witness=True,include_raw_online=True)
    def guard(first_epoch_census):
        # The existing epoch_binding.epoch2_tiers independently consumes the
        # census after this guard; no labels from held predictor test are used.
        ok,_=first_half(out,read_report(),first_epoch_census)
        require(type(ok) is bool,'EPOCH_GUARD')
        return ok
    return chunk,guard


def _parent_audit(root,audit,ctx):
    """Bind the exact M30 restore verifier before the original audit event."""
    verified=False
    def wrapped(event,**v):
        nonlocal verified
        if event=='restore_payload':
            production_restore_dispatch(ctx)
            require(not verified and ctx['typed_restore_attempted'] is False and
                    ctx['typed_restore_verified'] is False,'PARENT_ONCE')
            production_wrapper_audit(ctx,event,v)
            ctx['typed_restore_attempted']=True
            import jax
            import numpy as np
            import optax
            from flax import serialization
            from .checkpoint import verify_m30
            verify_m30(root,jax,np,optax,serialization,v['template'],v['payload'])
            result=audit(event,**v)
            verified=True
            ctx['typed_restore_verified']=True
            return result
        if event in ('restore_reset_before','restore_reset_after','initial','epoch','chunk_before',
                     'chunk_after','chunk_ledger','eval_before','eval_after','finish'):
            require(verified and ctx['typed_restore_verified'] is True,'PARENT_REQUIRED')
        production_wrapper_audit(ctx,event,v)
        return audit(event,**v)
    wrapped.ptr_auth=getattr(audit,'ptr_auth',None)
    return wrapped


def bind_callbacks(root,environment,audit,abort,legacy_chunk):
    ctx=require_context(root)
    require(ctx.get('training_authorized') is True,'TRAINING_CALLBACKS_HELD')
    require(ctx['environment'] is environment and ctx['callbacks'] is None and all(callable(x) for x in (audit,abort,legacy_chunk)),'CALLBACK_BIND')
    import m463_push_ppo_train as t
    out=Path(ctx['out'])
    chunk,guard=_host_callbacks(out,lambda:t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap']))
    parent_audit=_parent_audit(root,audit,ctx)
    ctx['callbacks']=(parent_audit,abort,legacy_chunk,chunk,guard)
    return dict(h4x_audit_fn=parent_audit,cap1_chunk_fn=chunk,cap1_epoch_guard_fn=guard)


def runtime_main(argv=None):
    return production_entry(Path(__file__).resolve().parents[3],argv)


# Exact historical LC production projection, not the consumed LC authorization.
LC_PRODUCTION_BLOB = 'a72cf60275110a5553e912b6640d6cad7b2e77d0'
LC_ADAPTER = {
    'ptr_clear_lat_chunk_callback':'3618754a2455a1066cc7e1735a306b20d505428438e653310488a1ea20134e24',
    'ptr_clear_lat_read_complete':'ece2995545e9c4a0fb6cb6ec026e1e2899f2deb879f53f5ddf6f6ec37b2e316c',
    'ptr_clear_lat_read_final':'1e07904161fdb63c473af3f182c525422a9c92899fb672e9167204f7af814b93',
    'ptr_clear_lat_read_partial':'f36d70e19ad785eda146007ac0d9e6869f373d6a004601f3beda9d5f5194d3ca',
    'ptr_clear_lat_runtime_main':'7029bff205b4682ddef96faf76ae3b5cbc622f8f1a8866845ab76f89a3ca4465',
    'ptr_clear_lat_worker':'17586bba229f8d751056b2732749a6969c7e497cbe9c61c5364ce5fd9e74ceb7',
}
CAP_ADAPTER = {
    'ptr_clear_lat_chunk_callback':LC_ADAPTER['ptr_clear_lat_chunk_callback'],
    'ptr_clear_lat_worker':'008aa28533a9c0fa063a47e5c1dcd2cd1f1d606a5e3f6e77dbf9d79d5bf443ee',
    'ptr_clear_lat_read_complete':'0e8733072ba621d18a1007ae28e89f9d509f268c8209aa927ba2534bbe1844ca',
    'ptr_clear_lat_read_final':'32830253ec87eeb272fd4b2a1df3b04171fce436020d94f53da8a13452825cd3',
    'ptr_clear_lat_read_partial':'8ddba418342896cfe61d944ae351132ebf8be821ad64c6a7e2b46e18a8644d74',
    'ptr_clear_lat_runtime_main':'a9e8e65d985dfcb9f34be90755c3b926d6b1c80828c4c0398eadc3be7b1315f4',
}
OUT=Path('m463_runs/m470_h4_m42_iarl_cap1')
ROLE='IARL_CAP1_CHILD_ROLE'
BOOT='IARL_CAP1_BOOTSTRAP_SHA256'
MODULE='research.active_recovery.cap1.production'
ID='H4-M42-IARL-CAP1'


def held(*args,**kwargs):
    raise RuntimeError('CAP1_PRODUCTION_RUNTIME_HELD')


PRODUCTION_BASE = 'ed0f15aabe8772729b8630bba3e3438d52685f5e'
PRODUCTION_BASE_TREE = '96bc571a27f9390ef7be010125273aa4a991e2fa'
PRODUCTION_HISTORICAL_BASE = 'eca0d87c11f4eea4b5494704908f2674b59caaac'
PRODUCTION_ROOT = 'G1_RESEARCH_RULES.md'
PRODUCTION_ROOT_BLOB = 'c768c8e9d49c4457f6e23d21300bec3ada6e0206'
PRODUCTION_OLD = b'H4IARL_CAP1_R5G2_R3_GO: '
PRODUCTION_CLOSED = b'H4IARL_CAP1_R5G2_R3_CONSUMED: '
PRODUCTION_GO = b'H4IARL_CAP1_GO: '
PRODUCTION_LAUNCHER = 'm463_iarl_cap1_runtime_launcher.sh'
PRODUCTION_CODE = frozenset('research/active_recovery/cap1/'+n for n in (
    'production.py','projection.py','rollout_binding.py','receipt.py','gates.py','transaction.py',
    'test_production.py','test_binding.py','test_receipt.py','test_gates.py','test_transaction.py','qualification.py',
    'storage.py','test_storage.py','experience.py','experience_store.py','test_experience.py'))
PRODUCTION_DOCS = frozenset('docs/research_rules/'+n+'.md' for n in (
    'CURRENT_STATE','ACTIVE_EXPERIMENT','M41_IARL_RAC','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX'))


# Separate the historical integrated-source exceptions from new release edits.
R5G3_CODE = frozenset('research/active_recovery/cap1/'+n for n in (
    'production.py','test_production.py','r5g2_admission.py','test_binding.py'))
R5G3_DOCS = PRODUCTION_DOCS|{'docs/research_rules/M42_CAP1_R5G2.md'}
R5G3_ALLOWED = R5G3_CODE|R5G3_DOCS|{PRODUCTION_LAUNCHER}
R5G3_GENERATED_SHA = '2fc9b2f33a80e9f30f15ded388f443d1a43129cd26a6963bcae9ea43257aadcb'


def production_delta(changed, deleted):
    """Allow only reviewed release wiring relative to the accepted R5G3 tree."""
    paths=set(changed)
    require(not deleted and 'research/active_recovery/cap1/production.py' in paths
            and paths <= R5G3_ALLOWED,'RELEASE_SOURCE_DELTA')


def production_prior_marker():
    """Exact consumed R3 payload, not merely its marker name."""
    import json
    from . import r5g2_admission as a, r5g2_scan as scan
    from .checkpoint import PARENT_SHA
    auth=dict(id=scan.ID,source_head=a.R3_SOURCE,
        launcher_sha256='981120e75f3b1cfa4fff2a7fcb5203b796b9f7b669e3eb3937632b22cd28f2c7',
        parent_sha256=PARENT_SHA,output=str(a.R3_OUT),scope=scan.SCOPE,
        training_authorized=False)
    return PRODUCTION_OLD+json.dumps(auth,sort_keys=True,separators=(',',':'),
        allow_nan=False).encode()


def production_marker(old, new, auth):
    """Exact prospective consumed-R3 closure and new CAP1 root-only release."""
    import json
    import re
    from .checkpoint import PARENT_SHA
    keys={'id','arm','output','source_head','source_sha256','generated_sha256',
          'parent_sha256','launcher_sha256','static_sha256'}
    require(type(auth) is dict and set(auth)==keys and all(type(v) is str for v in auth.values())
            and auth['id']==ID and auth['arm']=='cand' and auth['output']==str(OUT)
            and re.fullmatch('[0-9a-f]{40}',auth['source_head']) is not None
            and all(re.fullmatch('[0-9a-f]{64}',auth[k]) is not None
                    for k in keys-{'id','arm','output','source_head'})
            and auth['parent_sha256']==PARENT_SHA
            and auth['generated_sha256']==R5G3_GENERATED_SHA
            and auth['static_sha256']==INTEGRATED_PINS['m470_h4_m42_cap1_integrated_source_qual.json'],
            'RELEASE_MARKER_SCHEMA')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(prior==[production_prior_marker()]
            and PRODUCTION_CLOSED not in old and PRODUCTION_GO not in old and old.endswith(b'\n'),
            'RELEASE_OLD_MARKER')
    raw=json.dumps(auth,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    expected=old.replace(prior[0],PRODUCTION_CLOSED+prior[0][len(PRODUCTION_OLD):],1)+PRODUCTION_GO+raw+b'\n'
    require(new==expected and active(new)==[PRODUCTION_GO+raw],'RELEASE_ROOT_DELTA')
    return auth


def production_source_admission(root, source_head, release_head=None):
    """Read-only source/receipt admission, distinct from native or training GO.

    The source fingerprint is the exact Git tree listing at the reviewed
    source HEAD, NOT the earlier host report's canonical source SHA256.
    """
    import hashlib
    import re
    import subprocess
    root=Path(root).resolve()
    g=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45)
    s=lambda *a:g(*a).decode().strip()
    head=source_head if release_head is None else release_head
    require(all(type(x) is str and re.fullmatch('[0-9a-f]{40}',x) is not None for x in (source_head,head))
            and s('rev-parse','HEAD')==head and s('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled'
            and not g('status','--porcelain','--untracked-files=no')
            and not g('ls-files','--others','--exclude-standard','--','research/active_recovery'),
            'RELEASE_HEAD')
    require(s('rev-parse',PRODUCTION_BASE+'^{tree}')==PRODUCTION_BASE_TREE
            and s('merge-base',PRODUCTION_HISTORICAL_BASE,PRODUCTION_BASE)==PRODUCTION_HISTORICAL_BASE
            and s('merge-base',PRODUCTION_BASE,source_head)==PRODUCTION_BASE
            and s('rev-parse',source_head+':'+PRODUCTION_ROOT)==PRODUCTION_ROOT_BLOB,'RELEASE_LINEAGE')
    root_before=g('show',source_head+':'+PRODUCTION_ROOT)
    require(re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',root_before)==[production_prior_marker()],
            'RELEASE_PRIOR_MARKER')
    if release_head is not None:
        require(s('rev-list','--parents','-n','1',head).split()==[head,source_head]
                and s('diff','--name-only','--no-renames',source_head,head)==PRODUCTION_ROOT,
                'RELEASE_ROOT_ONLY')
    changed=s('diff','--name-only','--no-renames',PRODUCTION_BASE,source_head).splitlines()
    deleted=s('diff','--name-only','--no-renames','--diff-filter=D',PRODUCTION_BASE,source_head).splitlines()
    production_delta(changed,deleted)
    r4=read_r4_evidence(root)
    edge=read_edge_r1_evidence(root)
    integrated=read_integrated_evidence(root)
    import json
    old=json.loads((root/INTEGRATED_EVIDENCE/'m470_h4_m42_cap1_integrated_source_qual.json').read_bytes())
    # Compare all accepted source paths to exact tracked bytes, including
    # reviewed edits. No compilation, native imports or historical replay.
    inventory=set(old['source'])|set(changed)|set(production_module_inventory(root))|{INTEGRATED_EVIDENCE+'/'+n for n in INTEGRATED_PINS}
    for name in sorted(inventory):
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve()==p,'RELEASE_SOURCE_FILE '+name)
        raw=p.read_bytes()
        require(raw==g('show',source_head+':'+name),'RELEASE_SOURCE_BYTES '+name)
        if name in old['source'] and name not in PRODUCTION_CODE|PRODUCTION_DOCS:
            require(hashlib.sha256(raw).hexdigest()==old['source'][name],'RELEASE_FROZEN_SOURCE '+name)
    rp=root/PRODUCTION_ROOT
    require(rp.is_file() and not rp.is_symlink() and rp.read_bytes()==g('show',head+':'+PRODUCTION_ROOT),
            'RELEASE_ROOT_BYTES')
    return dict(status='CAP1_PRODUCTION_SOURCE_ADMITTED',source_head=source_head,
                source_sha256=hashlib.sha256(g('ls-tree','-r','-z',source_head)).hexdigest(),
                static_sha256=integrated['report_sha256'],r4_sha256=r4['report_sha256'],
                edge_sha256=edge['report_sha256'],lineage_base=PRODUCTION_BASE,
                lineage_tree=PRODUCTION_BASE_TREE,source_delta=sorted(changed),
                training_authorized=False,promotion_authorized=False)


def production_release_admission(root, release_head):
    """Validate prospective root authorization without enabling execution."""
    import hashlib
    import json
    import re
    import subprocess
    root=Path(root).resolve()
    g=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45)
    require(type(release_head) is str and re.fullmatch('[0-9a-f]{40}',release_head) is not None,
            'RELEASE_HEAD_FORMAT')
    parents=g('rev-list','--parents','-n','1',release_head).decode().split()
    require(len(parents)==2 and parents[0]==release_head,'RELEASE_PARENT')
    source=parents[1]
    report=production_source_admission(root,source,release_head)
    old=g('show',source+':'+PRODUCTION_ROOT)
    new=(root/PRODUCTION_ROOT).read_bytes()
    lines=[line for line in new.splitlines() if line.startswith(PRODUCTION_GO)]
    require(len(lines)==1,'RELEASE_MARKER_COUNT')
    auth=production_marker(old,new,json.loads(lines[0][len(PRODUCTION_GO):]))
    lp=root/PRODUCTION_LAUNCHER
    require(lp.is_file() and not lp.is_symlink() and lp.resolve()==lp
            and lp.read_bytes()==g('show',source+':'+PRODUCTION_LAUNCHER)
            and hashlib.sha256(lp.read_bytes()).hexdigest()==auth['launcher_sha256']
            and auth['source_head']==source and auth['source_sha256']==report['source_sha256']
            and auth['static_sha256']==report['static_sha256'],'RELEASE_AUTH_BINDING')
    return auth


def production_worker_reservation(root,out,auth,*,require_worker):
    """Check existing supervisor/worker evidence; never reserve or dispatch.

    Call only after production_release_admission has authenticated auth.
    Kept disconnected from the held runtime until the release is complete.
    """
    import os
    import m463_push_ppo_train as t
    root=Path(root).resolve();out=Path(out)
    require(type(require_worker) is bool and out==root/OUT and out.is_dir()
            and not out.is_symlink() and out.resolve()==out and not out.parent.is_symlink(),
            'RELEASE_RESERVATION_PATH')
    boot=t.ssrpc_bootstrap_identity(root)
    require(boot==t.PTR_R8A_STATIC_BOOT and os.environ.get(ROLE)=='producer'
            and os.environ.get(BOOT)==boot and os.getpid()!=os.getppid()
            and os.getppid()>0,'RELEASE_RESERVATION_ROLE')
    a=t.ssrpc_read_json(out/'attempt.json',65536)
    require(type(a) is dict and type(a.get('parent_pid')) is int
            and a==dict(authorization=auth,authorization_head=t.ptr_head(root),parent_pid=os.getppid()),
            'RELEASE_ATTEMPT_PID')
    w=out/'worker.started.json';d=out/'dispatch.started.json'
    require(not d.exists() and not d.is_symlink(),'RELEASE_DISPATCH_USED')
    if require_worker:
        row=t.ssrpc_read_json(w,65536)
        require(type(row) is dict and type(row.get('pid')) is int
                and row==dict(authorization=auth,pid=os.getpid()),'RELEASE_WORKER_PID')
    else:
        require(not w.exists() and not w.is_symlink(),'RELEASE_WORKER_USED')


# Owner R6 conditional release: exact marker and all technical checks are still required.
# This is dispatch readiness, not actual-learning, exposure, L2 or promotion admission.
PRODUCTION_RELEASE_READY = True
_PRODUCTION_CONTEXT = None


def production_ready():
    if PRODUCTION_RELEASE_READY is not True:
        held()


def production_authorization(root):
    production_ready()
    import m463_push_ppo_train as t
    return production_release_admission(root,t.ptr_head(root))


def production_validate_inputs(root,auth):
    from ..v3.admission import parent_evidence
    from .checkpoint import PARENT_SHA
    require(production_authorization(root)==auth and
            parent_evidence(root)['parent_pins']['m470_fullstate_step_025690112.msgpack']==PARENT_SHA,
            'PRODUCTION_INPUTS')


def production_prepare_environment(root,out,auth,config):
    """One authenticated producer owns the constructor, never a reader."""
    global _PRODUCTION_CONTEXT
    import os
    import copy
    import m463_push_ppo_train as t
    from . import qualification_admission,edge_admission
    from .. import runtime as v1
    from ..v2 import runtime as v2
    from ..v3 import runtime as v3
    from ..lc import production as lc
    production_ready()
    root=Path(root).resolve();out=Path(out)
    require(_R5F_CONTEXT is None and _PRODUCTION_CONTEXT is None and all(m._CONTEXT is None for m in
            (qualification_admission,edge_admission,v1,v2,v3,lc)) and
            all(v is None for k,v in vars(t).items() if k.startswith('_PTR') and k.endswith('_CONTEXT')),
            'PRODUCTION_CONTEXT_COLLISION')
    production_validate_inputs(root,auth)
    production_worker_reservation(root,out,auth,require_worker=True)
    _PRODUCTION_CONTEXT=dict(root=root,out=out,authorization=copy.deepcopy(auth),
        release_head=t.ptr_head(root),pid=os.getpid(),training_authorized=True,
        qualification_role='CAP1_PRODUCTION',config=config,constructor_attempted=False,
        environment=None,env_type=None,callbacks=None,dispatch_receipt=None,
        typed_restore_attempted=False,typed_restore_verified=False,wrapper_binding=None)


def production_require_context(root):
    import os
    import m463_push_ppo_train as t
    production_ready()
    ctx=_PRODUCTION_CONTEXT
    require(ctx is not None and Path(root).resolve()==ctx['root'] and ctx['pid']==os.getpid()
            and ctx['qualification_role']=='CAP1_PRODUCTION' and ctx['training_authorized'] is True,
            'PRODUCTION_CONTEXT')
    require(t.ptr_head(ctx['root'])==ctx['release_head'] and
            production_authorization(ctx['root'])==ctx['authorization'],'PRODUCTION_CONTEXT_AUTH')
    production_worker_reservation(ctx['root'],ctx['out'],ctx['authorization'],require_worker=True)
    return ctx


PRODUCTION_HELD_GENERATED_SHA = '3fc00b53dc43a57d8a4bf59257102f75b469c1af79b51b8ddb30178547a014e3'
PRODUCTION_DEPENDENCIES = {
    'envs/wrappers/training.py':'2c09c8268a29d14c832dd07050575e4541ee98af',
    'training/acme/running_statistics.py':'4361e185b49917543dfa759feb521be14aeaa487',
    'training/acting.py':'ec6f81d3e3c48e96a22f7df292fb1a98b63f938d',
    'training/agents/ppo/losses.py':'93d0b1e39a610d55a5a8ed5d5027fc8684945417',
    'training/agents/ppo/networks.py':'1922bad3499988bc664c3024f9640332d66982d5',
    'training/agents/ppo/train.py':'66ee2308cc015f51d6f3fc3d98fc1830b89cfe53',
    'training/distribution.py':'971a4a9abd0a9145eecec387a203ab7be8261a98',
    'training/gradients.py':'185419fb4ea35d232be50ebf3561e850f74ea692',
    'training/networks.py':'ee63e0b5aa964ac9800b797d095a80a628eaf00e',
}
PRODUCTION_GUARD = (
    '  from research.active_recovery.cap1.production import production_generated_guard\n'
    '  production_generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, '
    'r12_abort_fn, h4_chunk_fn, cap1_chunk_fn, cap1_epoch_guard_fn)\n'
)


def production_guard_projection(source):
    """Replace only the exact generated HOLD, with a reversible runtime guard."""
    from .projection import HOLD, OLD_HOLD
    require(source.count(HOLD)==1 and OLD_HOLD not in source and
            PRODUCTION_GUARD not in source,'PRODUCTION_GENERATED_ANCHOR')
    result=source.replace(HOLD,PRODUCTION_GUARD,1)
    require(result.count(PRODUCTION_GUARD)==1 and HOLD not in result and
            result.replace(PRODUCTION_GUARD,HOLD,1)==source,'PRODUCTION_GENERATED_REVERSE')
    compile(result,'<CAP1 guarded generated>','exec')
    return result


WRAPPER_OLD = (
    '  from research.active_recovery.cap1.rollout_binding import validate_training_wrapper\n'
    '  validate_training_wrapper(env,environment,wrap_env_fn,randomization_fn,episode_length,action_repeat,num_envs)\n'
)
WRAPPER_NEW = (
    '  from research.active_recovery.cap1.production import production_bind_wrapper\n'
    '  production_bind_wrapper(env,environment,wrap_env_fn,randomization_fn,episode_length,action_repeat,num_envs)\n'
)


def production_wrapper_projection(source):
    """Production-only projection, preserving the historical held generator."""
    require(source.count(WRAPPER_OLD)==1 and WRAPPER_NEW not in source,'WRAPPER_ANCHOR')
    result=source.replace(WRAPPER_OLD,WRAPPER_NEW,1)
    require(result.count(WRAPPER_NEW)==1 and
            result.replace(WRAPPER_NEW,WRAPPER_OLD,1)==source,'WRAPPER_REVERSE')
    compile(result,'<CAP1 production wrapper>','exec')
    return result


def production_bind_wrapper(wrapped,environment,wrap_fn,randomization_fn,
                            episode_length,action_repeat,num_envs):
    """Bind the actual training wrapper after dispatch, before its first reset."""
    ctx=_PRODUCTION_CONTEXT
    production_ready()
    require(ctx is not None,'WRAPPER_CONTEXT')
    production_restore_dispatch(ctx)
    require(ctx['environment'] is environment and ctx['wrapper_binding'] is None
            and ctx['typed_restore_attempted'] is False and
            (episode_length,action_repeat,num_envs)==(1000,1,8192),'WRAPPER_BIND')
    from mujoco_playground import registry
    from paper_config import ENV
    from .rollout_binding import validate_training_wrapper
    require(randomization_fn is registry.get_domain_randomizer(ENV),'WRAPPER_RANDOMIZER')
    validate_training_wrapper(wrapped,environment,wrap_fn,randomization_fn,
                              episode_length,action_repeat,num_envs)
    episode=wrapped.env
    dr=episode.env
    ctx['wrapper_binding']=(wrapped,episode,dr,environment,dr._mjx_model_v,dr._in_axes)


def production_wrapper_audit(ctx,event,values):
    """Check retained DR identities at real audit edges, without extra steps.

    Original worker still verifies the exact model digest and reset RNG.
    These object witnesses are not full native trajectory equivalence.
    """
    binding=ctx.get('wrapper_binding')
    require(binding is not None,'WRAPPER_REQUIRED')
    wrapped,episode,dr,environment,model,axes=binding
    require(wrapped.env is episode and episode.env is dr and dr.env is environment
            and wrapped.unwrapped is environment and ctx['environment'] is environment
            and dr._mjx_model_v is model and dr._in_axes is axes
            and episode.episode_length==1000 and episode.action_repeat==1,'WRAPPER_IDENTITY')
    if event in ('template_reset_before','restore_reset_before','reset_before'):
        require(values['model'] is model and values['axes'] is axes,'WRAPPER_RESET_DR')
    if event in ('template_reset_after','restore_reset_after','reset_after'):
        state=values['env_state']
        require(state.done.shape==(1,8192) and state.info['steps'].shape==(1,8192)
                and not any(k.startswith('cap1_') for k in state.info)
                and set(state.obs)==set(state.info['first_obs'])
                and all(state.obs[k].shape==state.info['first_obs'][k].shape
                        and state.obs[k].dtype==state.info['first_obs'][k].dtype
                        for k in state.obs),'WRAPPER_RESET_SCHEMA')


LEARNING_OLD = '      statistics=running_statistics,linen=cap_linen,normalize_observations=normalize_observations)\n'
LEARNING_NEW = ('      statistics=running_statistics,linen=cap_linen,normalize_observations=normalize_observations,\n'
                '      production_integrity=True)\n')


def production_learning_projection(source):
    """Bind production-only learning guards without altering the historical generator."""
    require(source.count(LEARNING_OLD)==1 and LEARNING_NEW not in source,'LEARNING_ANCHOR')
    result=source.replace(LEARNING_OLD,LEARNING_NEW,1)
    require(result.count(LEARNING_NEW)==1 and result.replace(LEARNING_NEW,LEARNING_OLD,1)==source,
            'LEARNING_REVERSE')
    compile(result,'<CAP1 production learning>','exec')
    return result


EVIDENCE_EDITS=(
    ('        minibatch=cap1_mb)\n','        minibatch=cap1_mb,source_witness=True,\n'
     "        action_postprocess=loss_fn.keywords['ppo_network'].parametric_action_distribution.postprocess)\n"),
    ("        'cap1_first_failed_minibatch':cap_receipt['cap1_first_failed_minibatch'],\n",
     "        'cap1_first_failed_minibatch':cap_receipt['cap1_first_failed_minibatch'],\n"
     "        'cap1_online_bits':cap_receipt['cap1_online_bits'],\n"
     "        'cap1_online_mb':cap_receipt['cap1_online_mb'],\n"),
)


def production_evidence_projection(source):
    """Production-only compact witness; do not change historical held SHA."""
    result=source
    for old,new in EVIDENCE_EDITS:
        require(result.count(old)==1 and new not in result,'ONLINE_GENERATED_ANCHOR')
        result=result.replace(old,new,1)
    back=result
    for old,new in reversed(EVIDENCE_EDITS):
        require(back.count(new)==1,'ONLINE_GENERATED_REVERSE')
        back=back.replace(new,old,1)
    require(back==source,'ONLINE_GENERATED_IDENTITY')
    compile(result,'<CAP1 production online evidence>','exec')
    return result


def production_generated_source(raw):
    """Pure generation; does not authorize execution of the resulting train."""
    import hashlib
    from ..lc import held as h
    from .projection import generated_source
    require(type(raw) is bytes and h.git_blob(raw)==
            PRODUCTION_DEPENDENCIES['training/agents/ppo/train.py'],'PRODUCTION_TRAIN_SOURCE')
    source,original=generated_source(raw)
    require(hashlib.sha256(source.encode()).hexdigest()==PRODUCTION_HELD_GENERATED_SHA,
            'PRODUCTION_HELD_GENERATED_PIN')
    return production_evidence_projection(production_learning_projection(
        production_wrapper_projection(production_guard_projection(source)))),original


def production_dependency_source(root):
    """Bind all nine accepted Brax bytes, and loaded module paths if present."""
    import json
    import sys
    from importlib.machinery import PathFinder
    from ..lc import held as h
    accepted=read_integrated_evidence(root)
    report=json.loads((Path(root)/INTEGRATED_EVIDENCE/
        'm470_h4_m42_cap1_integrated_source_qual.json').read_bytes())
    require(report['dependency_blobs']==PRODUCTION_DEPENDENCIES and
            accepted['generated_sha256']==PRODUCTION_HELD_GENERATED_SHA,
            'PRODUCTION_DEPENDENCY_EVIDENCE')
    spec=PathFinder.find_spec('brax',sys.path)
    require(spec is not None and spec.origin is not None,'PRODUCTION_BRAX_SPEC')
    base=Path(spec.origin).resolve().parent
    raw={}
    for rel,pin in PRODUCTION_DEPENDENCIES.items():
        path=base/rel
        require(path.is_file() and not path.is_symlink() and path.resolve()==path,
                'PRODUCTION_DEPENDENCY_PATH '+rel)
        raw[rel]=path.read_bytes()
        require(h.git_blob(raw[rel])==pin,'PRODUCTION_DEPENDENCY '+rel)
        name='brax.'+rel[:-3].replace('/','.')
        if name in sys.modules:
            mod=sys.modules[name]
            require(mod is not None and getattr(mod,'__file__',None) is not None and
                    Path(mod.__file__).resolve()==path,'PRODUCTION_DEPENDENCY_MODULE '+name)
    playground=PathFinder.find_spec('mujoco_playground',sys.path)
    require(playground is not None and playground.origin is not None,'PRODUCTION_PLAYGROUND_SPEC')
    wrapper=Path(playground.origin).resolve().parent/'_src/wrapper.py'
    require(wrapper.is_file() and not wrapper.is_symlink() and wrapper.resolve()==wrapper and
            h.git_blob(wrapper.read_bytes())==report['playground_wrapper_blob']==
            '62e2823b80b692befe29e4640d0b7a816e52271c','PRODUCTION_PLAYGROUND_WRAPPER')
    loaded=sys.modules.get('mujoco_playground._src.wrapper')
    require(loaded is None or Path(loaded.__file__).resolve()==wrapper,'PRODUCTION_PLAYGROUND_MODULE')
    return raw['training/agents/ppo/train.py']


def production_generated_preflight(root,auth):
    import hashlib
    source,_=production_generated_source(production_dependency_source(root))
    raw=source.encode('utf8')
    require(hashlib.sha256(raw).hexdigest()==auth['generated_sha256'],
            'PRODUCTION_GUARDED_GENERATED_PIN')
    return raw


def production_generated_guard(audit,generated_file,environment,resume,abort_fn,
                               legacy_chunk,cap_chunk,epoch_guard):
    """One-use conditional dispatch; exact authorization and runtime checks remain mandatory."""
    import hashlib
    import m463_push_ppo_train as t
    from ..v3.admission import parent_evidence
    from .checkpoint import PARENT_SHA
    root=Path(__file__).resolve().parents[3]
    ctx=production_require_context(root)
    out=ctx['out'];auth=ctx['authorization']
    callbacks=(audit,abort_fn,legacy_chunk,cap_chunk,epoch_guard)
    require(ctx['environment'] is environment and type(environment) is ctx['env_type'] and
            ctx['constructor_attempted'] is True and ctx['callbacks'] is not None and
            len(ctx['callbacks'])==len(callbacks) and
            all(x is y for x,y in zip(ctx['callbacks'],callbacks)) and
            getattr(audit,'ptr_auth',None)==auth and ctx['dispatch_receipt'] is None and
            ctx['typed_restore_attempted'] is False and ctx['typed_restore_verified'] is False,
            'PRODUCTION_GENERATED_CALLBACKS')
    require(getattr(environment,'_iarl3_native_layout',None)==
            (environment._left_foot_geom_id,environment._right_foot_geom_id,environment._floor_geom_id)
            and getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl'
            and environment._r12_red_timing is True and environment._r12 is True
            and environment._h4_arm=='control' and environment._m463_stage=='easy_repeat_support'
            and not environment._ffe,'PRODUCTION_GENERATED_ENV')
    generated=Path(generated_file);parent=Path(resume)
    require(generated==out/'m463_brax_ppo_instrumented.py' and generated.is_file()
            and not generated.is_symlink() and generated.resolve()==generated and
            parent==root/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL and parent.is_file()
            and not parent.is_symlink() and parent.resolve()==parent,'PRODUCTION_GENERATED_PATH')
    require(generated.read_bytes()==production_generated_preflight(root,auth) and
            hashlib.sha256(parent.read_bytes()).hexdigest()==auth['parent_sha256']==PARENT_SHA,
            'PRODUCTION_GENERATED_BYTES')
    report=t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap'])
    expected_parent=parent_evidence(root)
    require(report['status']=='RUNNING' and report['authorization']==auth and
            report['spec']==spec() and report['parent']==expected_parent and
            report['dependencies']==expected_parent['dependencies'] and
            report['hardware_scaled_config']==dict(expected_parent['config'],num_timesteps=9961472,num_evals=3)
            and report['reward']==expected_parent['reward'] and
            report['budget']==t.PTRClearBudget().snapshot() and report['promotion_authorized'] is False
            and not report['operational_rows'] and not report['artifacts'] and not report['report_history']
            and not report.get('clear_chunks') and not report.get('clear_epochs'),
            'PRODUCTION_INITIAL_REPORT')
    production_worker_reservation(root,out,auth,require_worker=True)
    attempt=t.ssrpc_read_json(out/'attempt.json',65536)
    worker=t.ssrpc_read_json(out/'worker.started.json',65536)
    receipt=t.ptr_r4b_dispatch_receipt(attempt,worker)
    t.h4x_write_json(out/'dispatch.started.json',receipt,exclusive=True)
    require(t.ssrpc_read_json(out/'dispatch.started.json',65536)==receipt,
            'PRODUCTION_DISPATCH_RECEIPT')
    ctx['dispatch_receipt']=receipt


def production_restore_dispatch(ctx):
    """Do not reuse the pre-dispatch reservation after it has been consumed."""
    import os
    import m463_push_ppo_train as t
    production_ready()
    require(_PRODUCTION_CONTEXT is ctx and ctx['pid']==os.getpid() and
            t.ptr_head(ctx['root'])==ctx['release_head'] and
            production_authorization(ctx['root'])==ctx['authorization'] and
            ctx['dispatch_receipt'] is not None and
            t.ssrpc_read_json(ctx['out']/'dispatch.started.json',65536)==ctx['dispatch_receipt'],
            'PRODUCTION_RESTORE_DISPATCH')
    out=ctx['out'];auth=ctx['authorization'];boot=t.ssrpc_bootstrap_identity(ctx['root'])
    require(out==ctx['root']/OUT and out.is_dir() and not out.is_symlink() and
            out.resolve()==out and not out.parent.is_symlink() and
            os.environ.get(ROLE)=='producer' and os.environ.get(BOOT)==boot==t.PTR_R8A_STATIC_BOOT,
            'PRODUCTION_RESTORE_ROLE')
    att=t.ssrpc_read_json(out/'attempt.json',65536)
    worker=t.ssrpc_read_json(out/'worker.started.json',65536)
    require(att==dict(authorization=auth,authorization_head=ctx['release_head'],parent_pid=os.getppid()) and
            worker==dict(authorization=auth,pid=os.getpid()) and
            t.ptr_r4b_dispatch_receipt(att,worker)==ctx['dispatch_receipt'],'PRODUCTION_RESTORE_RESERVATION')


def production_inventory_gate(paths, baseline):
    require(len(paths)==len(baseline)==45 and paths==baseline and
            len(set(paths))==45,'RELEASE_COMPILE_INVENTORY')
    return paths


def production_module_inventory(root):
    """Require exact current module names, not just count."""
    import subprocess
    root=Path(root).resolve()
    g=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45).decode().splitlines()
    modules=lambda names:sorted(p for p in names if p.endswith('.py'))
    return production_inventory_gate(modules(g('ls-files',CAP_PREFIX)),
        modules(g('ls-tree','-r','--name-only',PRODUCTION_BASE,'--',CAP_PREFIX)))


def production_static_compile(root):
    """Compile exact tracked CAP1 modules and held launcher, without imports."""
    import subprocess
    root=Path(root).resolve()
    paths=production_module_inventory(root)
    for name in paths:
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve()==p,'RELEASE_COMPILE_PATH')
        compile(p.read_bytes(),name,'exec')
    launcher=root/PRODUCTION_LAUNCHER
    import os
    require(launcher.is_file() and not launcher.is_symlink() and launcher.resolve()==launcher
            and os.access(launcher,os.X_OK),'RELEASE_LAUNCHER_PATH')
    subprocess.run(['bash','-n',str(launcher)],check=True,timeout=45)
    return len(paths)


def production_receipt_preflight():
    """Execute the new V4 disk ABI checks only, on temporary host files."""
    import io
    import unittest
    from . import test_receipt
    suite=unittest.TestSuite((
        test_receipt.Tests('test_online_v4_support'),
        test_receipt.DiskTests('test_v4_disk_prefix'),
    ))
    output=io.StringIO()
    result=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    require(result.testsRun==2 and result.wasSuccessful() and not result.skipped
            and not result.expectedFailures and not result.unexpectedSuccesses,
            'RELEASE_V4_RECEIPT '+output.getvalue()[-4096:])
    return result.testsRun


R5G3_HOST_LOGS = {
    'm470_h4_m42_cap1_r5g3_host_Uq0Hpb.log': (15422,
        '5383ff4ad9af42344c4b65aa36084b9f29e85b2db4d94a3b8f5172b24c692758'),
    'm470_h4_m42_cap1_r5g3_learning_r1_VJyYnv.log': (4567,
        'b7bbb4301a3d81e2088b9dcec6f34522cca98c046b79160c366f183716ddad17'),
}
R5G3_TESTED_HEAD = 'c4fbfcf2dc1f1cf1fc1ba5a8a1176d119246205a'
R5G3_TESTED_TREE = '426d4818fbdfad4bb15195ff87c5a83e2d63fac9'


def r5g3_host_log_check(name, raw):
    """Admit only exact reviewed host log bytes, never a caller PASS flag."""
    import hashlib
    require(name in R5G3_HOST_LOGS,'R5G3_HOST_LOG_NAME')
    size,pin=R5G3_HOST_LOGS[name]
    require(type(raw) is bytes and len(raw)==size and
            hashlib.sha256(raw).hexdigest()==pin,'R5G3_HOST_LOG_PIN '+name)
    lines=raw.decode('utf8').splitlines()
    if name.endswith('_VJyYnv.log'):
        expected=('EXPECTED_HEAD='+R5G3_TESTED_HEAD,'JAX_VERSION 0.4.35',
            'OPTAX_VERSION 0.2.4','BACKEND cpu','CAP1_CPU_BOOTSTRAP_PASS',
            'EXPECTED_TESTS 37','CAP1_LEARNING_FIXTURE_BEGIN',
            'Ran 37 tests in 11.943s','OK','FIXTURE_TESTS_PASS 37',
            'CAP1_R5G3_LEARNING_FIXTURE_PASS','PRODUCTION_TRAINING_NOT_EXECUTED',
            'CAP1_R5G3_LEARNING_R1_HOST_EXIT_OK','HOST_RC=0','TEE_RC=0')
        require(all(lines.count(x)==1 for x in expected) and
                sum(x.endswith('... ok') for x in lines)==37,
                'R5G3_LEARNING_LOG')
        require([lines.index(x) for x in expected]==sorted(lines.index(x) for x in expected),
                'R5G3_LEARNING_CHRONOLOGY')
    else:
        require(lines.count('CAP1_R5G3_HOST_EXIT_OK')==1 and
                any('CAP1_RELEASE_PREFLIGHT_ONLY' in x for x in lines),
                'R5G3_PREFLIGHT_LOG')
    return pin


def r5g3_host_evidence(root, source_head):
    """Bind the accepted fixtures to unchanged tested learning source.

    Only subsequent release admission/launcher plumbing, tests of that
    plumbing and governance may differ; no learning math or fixture edits.
    """
    import subprocess
    root=Path(root).resolve()
    g=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45)
    require(g('rev-parse',R5G3_TESTED_HEAD+'^{tree}').decode().strip()==R5G3_TESTED_TREE
            and g('merge-base',R5G3_TESTED_HEAD,source_head).decode().strip()==R5G3_TESTED_HEAD,
            'R5G3_TESTED_LINEAGE')
    changed=set(g('diff','--name-only','--no-renames',R5G3_TESTED_HEAD,source_head).decode().splitlines())
    allowed=R5G3_DOCS|{CAP_PREFIX+'production.py',CAP_PREFIX+'test_production.py',PRODUCTION_LAUNCHER}
    require(changed<=allowed and not g('diff','--name-only','--no-renames','--diff-filter=D',
            R5G3_TESTED_HEAD,source_head),'R5G3_TESTED_DELTA')
    pins={}
    for name,(size,_) in R5G3_HOST_LOGS.items():
        path=root/'m463_runs'/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and path.stat().st_size==size,'R5G3_HOST_LOG_FILE '+name)
        pins[name]=r5g3_host_log_check(name,path.read_bytes())
    return dict(status='R5G3_HOST_FIXTURES_ACCEPTED',tested_head=R5G3_TESTED_HEAD,
        pins=pins,host_preflight_tests=8,v4_receipt_tests=2,learning_fixture_tests=37,
        host_preflight_exit_codes_supplied=False,learning_outer_rc=0,learning_tee_rc=0,
        jax='0.4.35',optax='0.2.4',backend='cpu',actual_ppo_verified=False,
        production_peak_vram_verified=False,training_authorized=False,promotion_authorized=False)


def production_prior_qualification(root, source_head, generated):
    """Read-only admission at both held preflight and future runtime entry.

    Replay existing raw evidence, not simulation or learning. Never mark
    production execution, learned capability, or full GPU resource PASS.
    """
    import hashlib
    from . import r5g2_admission as evidence, r5g2_scan as scan
    host=r5g3_host_evidence(root,source_head)
    scheduler=evidence.read_evidence(root)
    reduced=r5g_r4_evidence(root)
    prior_stop=scan.review_stop(root)
    collection=evidence.read_r3_evidence(root)
    require(hashlib.sha256(generated.encode()).hexdigest()==R5G3_GENERATED_SHA
            ==collection['generated_sha256'],'RELEASE_R3_GENERATED')
    projected=scan.static_preflight(root,generated)
    require(projected==collection['static_collection'],'RELEASE_R3_PROJECTION')
    return dict(host=host,scheduler_diagnostic=scheduler,reduced_scheduler_diagnostic=reduced,
        prior_stop=prior_stop,collection_diagnostic=collection,projection=projected)


def production_release_candidate(root,expected_head):
    """Read-only pre-marker identity check, not a release or training authority."""
    import hashlib
    import os
    import m463_push_ppo_train as t
    root=Path(root).resolve()
    require(t.ssrpc_static_no_native() and ROLE not in os.environ and BOOT not in os.environ,
            'RELEASE_CANDIDATE_ROLE')
    out=root/OUT
    require(all(not p.exists() and not p.is_symlink() for p in
                (out,Path(str(out)+'_outer.log'),Path(str(out)+'_outer.receipt.json'))),
            'RELEASE_CANDIDATE_NAMESPACE')
    admission=production_source_admission(root,expected_head)
    n=production_static_compile(root)
    from .storage import check as storage_check
    storage_check(out,t.H4X_SPEC,initial=True,extended=True)
    receipt_tests=production_receipt_preflight()
    source,_=production_generated_source(production_dependency_source(root))
    prior=production_prior_qualification(root,expected_head,source)
    ns,pins=build(root)
    require(pins==CAP_ADAPTER and ns['ptr_clear_lat_authorization'] is held and
            ns['ptr_clear_lat_prepare_environment'] is held and t.ssrpc_static_no_native(),
            'RELEASE_CANDIDATE_HELD')
    from ..v3.admission import parent_evidence
    parent=parent_evidence(root)
    from .checkpoint import PARENT_SHA
    require(parent['parent_pins']['m470_fullstate_step_025690112.msgpack']==PARENT_SHA,
            'RELEASE_CANDIDATE_PARENT')
    require(t.ssrpc_static_no_native() and PRODUCTION_RELEASE_READY is False and
            all(not p.exists() and not p.is_symlink() for p in
                (out,Path(str(out)+'_outer.log'),Path(str(out)+'_outer.receipt.json'))),
            'RELEASE_PREFLIGHT_FINAL_HOLD')
    return dict(admission,status='CAP1_RELEASE_PREFLIGHT_ONLY',compiled_modules=n,
        v4_receipt_tests=receipt_tests,storage_initial_verified=True,
        generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
        launcher_sha256=hashlib.sha256((root/PRODUCTION_LAUNCHER).read_bytes()).hexdigest(),
        parent_sha256=PARENT_SHA,production_release_ready=PRODUCTION_RELEASE_READY,
        native_execution=False,training_authorized=False,fit_authorized=False,
        **prior,learning_fixture_status='TARGET_SYNTHETIC_JAX_ACCEPTED',
        blockers=['production_learning_integrity','integrity_gate_release',
                  'target_production_resource_peak','A03_A07_alignment','L2_mastery',
                  'distinct_owner_training_authorization'])


def production_entry(root,argv):
    """Conditional R6 supervisor/producer/reader; no empirical gate is pre-passed."""
    production_ready()  # conditional source gate, before native import or reservation
    import os
    r5f_r2e_flag(os.environ)  # exact accepted deterministic scatter fallback
    import m463_push_ppo_train as t
    from ..v3 import runtime as v3
    from ..lc import production as lc
    root=Path(root).resolve()
    require(_R5F_CONTEXT is None and _PRODUCTION_CONTEXT is None and t.ssrpc_static_no_native(),'PRODUCTION_ENTRY')
    v3.role_conflicts()
    require(all(k not in os.environ for k in (lc.ROLE,lc.BOOT,v3.a.ROLE,v3.a.BOOT)),
            'PRODUCTION_ROLE_CONFLICT')
    role=os.environ.get(ROLE)
    require((role is None and BOOT not in os.environ) or
            (role in ('producer','reader') and os.environ.get(BOOT)==t.ssrpc_bootstrap_identity(root)
             and os.environ[BOOT]==t.PTR_R8A_STATIC_BOOT),'PRODUCTION_ENTRY_ROLE')
    auth=production_authorization(root)
    production_static_compile(root)
    generated=production_generated_preflight(root,auth)
    prior=production_prior_qualification(root,auth['source_head'],generated.decode('utf8'))
    require(t.ssrpc_static_no_native() and prior['host']['learning_fixture_tests']==37,
            'PRODUCTION_PRIOR_QUALIFICATION')
    ns,pins=build(root)
    require(pins==CAP_ADAPTER and t.ssrpc_static_no_native(),'PRODUCTION_RELEASE_ADAPTER')
    bind_production_namespace(ns,root,auth)
    print('CAP1_R6_CONDITIONAL_ENTRY',role or 'supervisor',
          'actual_learning=NOT_VERIFIED integrity=NOT_VERIFIED L2=HOLD promotion=False',flush=True)
    return ns['ptr_clear_lat_runtime_main'](argv)


def production_partial_reader(reader):
    """Preserve the verified STOP prefix in the existing bounded worker log.

    The historical supervisor discards the returned partial-reader object.
    Emit it once on the STOP path; never create or overwrite a run artifact.
    """
    import json
    def read(out,auth):
        report=reader(out,auth)
        require(type(report) is dict and report.get('promotion_authorized') is False and
                report.get('status') in ('STOP_BEFORE_REPORT','STOP_PARTIAL'),
                'PARTIAL_REPORT_STATUS')
        raw=json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)
        require(len(raw.encode())<=256*1024,'PARTIAL_REPORT_CAP')
        print('CAP1_STOP_PREFIX '+raw,flush=True)
        return report
    return read


def bind_production_namespace(ns,root,auth):
    """Bind prospective generated guard in the private namespace only."""
    production_ready()
    root=Path(root).resolve()
    require(production_authorization(root)==auth and
            all(ns[k] is held for k in ('ptr_clear_lat_authorization','ptr_clear_lat_validate_inputs',
                'ptr_clear_lat_reservation','ptr_clear_lat_prepare_environment','ptr_clear_lat_bind_callbacks')),
            'PRODUCTION_NAMESPACE_HELD')
    require(callable(ns.get('ptr_clear_lat_read_partial')),'PRODUCTION_PARTIAL_READER')
    ns.update(ptr_clear_lat_read_partial=production_partial_reader(ns['ptr_clear_lat_read_partial']),
              ptr_clear_lat_authorization=production_authorization,
              ptr_clear_lat_validate_inputs=production_validate_inputs,
              ptr_clear_lat_reservation=production_worker_reservation,
              ptr_clear_lat_prepare_environment=production_prepare_environment,
              ptr_clear_lat_guarded_generated_source=production_generated_source)
    # The projected worker uses cap_bind_callbacks, not the legacy callback binder.
    require(ns['cap_bind_callbacks'] is bind_callbacks and ns['ptr_clear_lat_bind_callbacks'] is held,
            'PRODUCTION_NAMESPACE_CALLBACK')
    return ns


def spec():
    import m463_push_ppo_train as t
    from .checkpoint import PARENT_SHA
    return dict(id=ID,arm='cand',output=str(OUT),rollouts=list(t.PTR_CLEAR_ROLLOUTS),
                budget=dict(t.PTR_CLEAR_CAP),parent_sha256=PARENT_SHA,
                objective='IARL-CAP1',promotion_authorized=False)


def artifact_names():
    return {f'cap1_{kind}_{i:02d}.{ext}' for i in range(1,9)
            for kind,ext in (('chunk','json'),('experience','npz'),('sidecar','npz'))}


def artifact_names_for_prefix(n):
    require(type(n) is int and 0<=n<=8,'PARTIAL_PREFIX_COUNT')
    return {f'cap1_{kind}_{i:02d}.{ext}' for i in range(1,n+1)
            for kind,ext in (('chunk','json'),('experience','npz'),('sidecar','npz'))}


def partial_evidence(out):
    from .receipt import read_prefix
    from .experience_store import read_all
    from .checkpoint import read_prefix as read_sidecars
    from . import checkpoint,experience_store as store
    import hashlib
    out=Path(out)
    numeric=read_prefix(out)
    families=[]
    for kind,ext in (('experience','npz'),('sidecar','npz')):
        names={p.name for p in out.glob('cap1_'+kind+'_*.'+ext)}
        expected={f'cap1_{kind}_{j:02d}.{ext}' for j in range(1,len(names)+1)}
        require(names==expected and len(names)<=len(numeric),'PARTIAL_PAIRING')
        families.append(len(names))
    ne,ns=families
    require(0<=ns<=ne<=len(numeric)<=ns+1,'PARTIAL_WRITE_ORDER')
    if ns!=len(numeric):
        # Preserve a verified complete prefix if interrupted between exclusive
        # writes. Do not fabricate missing evidence or claim a complete run.
        state=store._empty_state();previous=None;verified=[]
        for row in numeric[:ne]:
            j=row['index'];path=store._path(out,j)
            require(path.is_file() and not path.is_symlink() and path.stat().st_size<=store.CHUNK_CAP,'PARTIAL_EXPERIENCE')
            pin=store._sha_file(path)
            arrays=store._read_file(path,row['sha256'])
            state,_=store.replay(arrays,row,state)
            require(store._sha_file(path)==pin,'PARTIAL_EXPERIENCE_CHANGED')
            if j<=ns:
                sp=checkpoint._path(out,j)
                require(sp.is_file() and not sp.is_symlink() and sp.stat().st_size<=checkpoint.CAP,'PARTIAL_SIDECAR')
                pin_side=hashlib.sha256(sp.read_bytes()).hexdigest()
                previous=checkpoint.read(sp,row,pin,checkpoint.digest(state[0]),previous)
                require(hashlib.sha256(sp.read_bytes()).hexdigest()==pin_side,'PARTIAL_SIDECAR_CHANGED')
                verified.append(dict(index=j,receipt_sha256=row['sha256'],
                    experience_sha256=pin,sidecar_sha256=pin_side))
        missing=sorted(artifact_names_for_prefix(len(numeric))-
            {p.name for p in out.iterdir()})
        return dict(status='PREFIX_INCOMPLETE',numeric_chunks=len(numeric),experience_chunks=ne,
                    verified_triples=verified,missing=missing,promotion_authorized=False)
    experience=read_all(out)
    sidecars=read_sidecars(out,numeric,experience)
    return dict(status='PREFIX_ONLY',numeric_chunks=len(numeric),experience=experience,
                checkpoints=sidecars,promotion_authorized=False)


def project_worker(name,source):
    """Project the six exact R5D LC functions, preserve original math/reader."""
    import ast
    import hashlib
    from ..lc.held import project
    require(name in LC_ADAPTER and hashlib.sha256(source.encode()).hexdigest()==LC_ADAPTER[name],
            'LC_ADAPTER_PIN '+name)
    edits={
        'ptr_clear_lat_worker':(
            ("__name__=='research.active_recovery.lc.production'", "__name__=='research.active_recovery.cap1.production'"),
            ("'m463_iarl_lc1_generated'", "'m463_iarl_cap1_generated'"),
            ("    ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn)\n",
             "    cap_kwargs=cap_bind_callbacks(root,env,audit,ptr_abort,chunk_fn)\n"),
            ("                h4x_audit_fn=audit,h4_chunk_fn=chunk_fn,**cfg)\n",
             "                h4_chunk_fn=chunk_fn,**cap_kwargs,**cfg)\n"),
            ("        r.update(status='TECHNICAL_PASS',returned_policy_exact=True)\n",
             "        r['cap1_evidence']=cap_read_full(out,r)\n        r.update(status='TECHNICAL_PASS',returned_policy_exact=True)\n"),
        ),
        'ptr_clear_lat_read_complete':(
            ("    return exposure\n","    if cap_read_full(out,r)!=r['cap1_evidence']:raise RuntimeError('CAP1_READER_EVIDENCE')\n    return exposure\n"),
        ),
        'ptr_clear_lat_read_final':(
            ("    if require_terminal:\n","    names.update(cap_artifact_names())\n    if require_terminal:\n"),
        ),
        'ptr_clear_lat_read_partial':(
            ("    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),promotion_authorized=False)\n",
             "    return dict(status='STOP_PARTIAL',budget=budget.snapshot(),cap1=cap_partial_evidence(out),promotion_authorized=False)\n"),
        ),
        'ptr_clear_lat_runtime_main':(
            ('from research.active_recovery.lc.production import runtime_main;', 'from research.active_recovery.cap1.production import runtime_main;'),
            ("print('IARL_LC1_INDEPENDENT_READER_PASS',flush=True)", "print('IARL_CAP1_INDEPENDENT_READER_PASS',flush=True)"),
            ("b'IARL_LC1_INDEPENDENT_READER_PASS'", "b'IARL_CAP1_INDEPENDENT_READER_PASS'"),
            ("print('IARL_LC1_SUPERVISOR_COMPLETE',flush=True)", "print('IARL_CAP1_SUPERVISOR_COMPLETE',flush=True)"),
        ),
    }.get(name,())
    result=project(source,edits)
    require(hashlib.sha256(result.encode()).hexdigest()==CAP_ADAPTER[name],'CAP_ADAPTER_PIN '+name)
    tree=ast.parse(result)
    require(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef) and tree.body[0].name==name,'ADAPTER_AST')
    compile(result,'<CAP1 held '+name+'>','exec')
    return result


def build(root):
    """Construct a private static worker/reader namespace; no dispatch authority."""
    from ..lc import production as lc, held as h
    from ..v3 import binding as v3b, runtime as v3rt
    from .projection import generated_source
    from .gates import read_full
    root=Path(root).resolve()
    prior=dict(vars(v3b))
    def cap_project(name,source):
        return project_worker(name,lc.project_adapter(name,source))
    factory=h._build(lc,'build',LC_PRODUCTION_BLOB,(
        ("{'lc_project_adapter':project_adapter}", "{'lc_project_adapter':cap_project}"),
    ),{'cap_project':cap_project})
    ns,sources=factory(root)
    ns.update(__name__=MODULE,PTR_CLEAR_LAT_OUT=OUT,PTR_CLEAR_LAT_ROLE=ROLE,PTR_CLEAR_LAT_BOOT=BOOT,
              ptr_clear_lat_authorization=held,ptr_clear_lat_validate_inputs=held,
              ptr_clear_lat_reservation=held,ptr_clear_lat_prepare_environment=held,
              ptr_clear_lat_make_environment=lambda cfg:make_environment(root,cfg),
              ptr_clear_lat_bind_callbacks=held,ptr_clear_lat_guarded_generated_source=generated_source,
              ptr_clear_lat_spec=spec,cap_bind_callbacks=bind_callbacks,cap_read_full=read_full,
              cap_artifact_names=artifact_names,cap_partial_evidence=partial_evidence)
    from .storage import bind as bind_storage
    bind_storage(ns,extended=True)  # Owner-approved disk envelope; runtime remains held
    require(sources==CAP_ADAPTER and all(ns[n].__globals__ is ns for n in sources if n!='ptr_clear_lat_chunk_callback'),'NAMESPACE')
    require(vars(v3b)==prior and v3rt._CONTEXT is None and lc._CONTEXT is None,'HISTORICAL_UNCHANGED')
    return ns,sources



INTEGRATED_BASE = '136a2b187e711168340fe55879102ea0e885d159'
EDGE_RELEASE = 'fae27f92ad43f2ef14846ccac04f65cfa8337941'
CAP_PREFIX = 'research/active_recovery/cap1/'
INTEGRATED_CODE = frozenset(CAP_PREFIX+n for n in (
    'actor.py','production.py','projection.py','receipt.py','rollout_binding.py',
    'test_binding.py','test_production.py','test_receipt.py'))
INTEGRATED_LAUNCHER = 'm463_iarl_cap1_integrated_source_qual_launcher.sh'
INTEGRATED_DOCS = frozenset('docs/research_rules/'+n+'.md' for n in (
    'CURRENT_STATE','ACTIVE_EXPERIMENT','M41_IARL_RAC','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX'))


def integrated_delta(changed, recent):
    """Exact additive scope, not an authorization token."""
    expected=INTEGRATED_CODE|INTEGRATED_DOCS|{INTEGRATED_LAUNCHER}|{EDGE_R1_EVIDENCE+'/'+n for n in EDGE_R1_PINS}
    require(set(changed)==expected,'INTEGRATED_DELTA')
    require(set(recent)=={CAP_PREFIX+n for n in (
        'actor.py','rollout_binding.py','production.py','test_binding.py','test_production.py')}|INTEGRATED_DOCS|{INTEGRATED_LAUNCHER},
        'INTEGRATED_RECENT_DELTA')


def qualify_integrated_source(root,expected_head):
    """Read-only R5C/R5D source admission; never consumes a runtime marker.

    Reuse the two accepted native reports, not their old launchers. Expected
    HEAD is supplied by SA after review; no runtime permission follows.
    """
    import ast
    import hashlib
    import json
    import os
    import re
    import subprocess
    import sys
    from importlib.machinery import PathFinder
    from . import projection,adapters,qualification
    from ..lc import production as lc
    import m463_push_ppo_train as legacy
    root=Path(root).resolve()
    g=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45).decode().strip()
    require(re.fullmatch('[0-9a-f]{40}',expected_head) is not None and
            g('rev-parse','HEAD')==expected_head and
            g('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and
            not g('status','--porcelain','--untracked-files=no'),'INTEGRATED_HEAD')
    require(legacy.ssrpc_static_no_native() and all(k not in os.environ for k in
        (ROLE,BOOT,lc.ROLE,lc.BOOT,lc.v3rt.a.ROLE,lc.v3rt.a.BOOT)) and
        not (root/OUT).exists() and not (root/OUT).is_symlink(),'INTEGRATED_HOLD')
    require(g('rev-parse',expected_head+':G1_RESEARCH_RULES.md')==
            g('rev-parse',EDGE_RELEASE+':G1_RESEARCH_RULES.md'),'INTEGRATED_ROOT')
    integrated_delta(g('diff','--name-only',EDGE_RELEASE,expected_head).splitlines(),
        g('diff','--name-only',INTEGRATED_BASE,expected_head).splitlines())
    require(g('merge-base',EDGE_RELEASE,expected_head)==EDGE_RELEASE and
        g('merge-base',INTEGRATED_BASE,expected_head)==INTEGRATED_BASE,'INTEGRATED_ANCESTOR')
    r4=read_r4_evidence(root)
    edge=read_edge_r1_evidence(root)
    prior=json.loads((root/EDGE_R1_EVIDENCE/'report.json').read_bytes())['source']
    native=json.loads((root/R4_EVIDENCE/'report.json').read_bytes())['native']['source_delta']
    require(len(prior['source'])==128 and prior['dependency_blobs']==native['dependencies']
        and len(prior['dependency_blobs'])==9,'INTEGRATED_PRIOR')
    def read(name):
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve()==p,'INTEGRATED_FILE '+name)
        raw=p.read_bytes()
        require(qualification.blob(raw)==g('rev-parse',expected_head+':'+name),'INTEGRATED_TRACKED '+name)
        return raw
    pins={}
    for name,pin in sorted(prior['source'].items()):
        raw=read(name);digest=hashlib.sha256(raw).hexdigest()
        if name not in INTEGRATED_CODE:
            require(digest==pin,'INTEGRATED_PRIOR_SOURCE '+name)
        pins[name]=digest
    inventory=sorted(n for n in g('ls-files',CAP_PREFIX).splitlines() if n.endswith('.py'))
    require(len(inventory)==41 and set(inventory)<=set(pins),'INTEGRATED_INVENTORY')
    for name in inventory:compile(read(name),name,'exec')
    for name in sorted(INTEGRATED_DOCS|{INTEGRATED_LAUNCHER}|{EDGE_R1_EVIDENCE+'/'+n for n in EDGE_R1_PINS}):
        pins[name]=hashlib.sha256(read(name)).hexdigest()
    bs=PathFinder.find_spec('brax',sys.path)
    ms=PathFinder.find_spec('mujoco_playground',sys.path)
    require(bs is not None and bs.origin is not None and ms is not None and ms.origin is not None,
            'INTEGRATED_PACKAGE')
    b=Path(bs.origin).resolve().parent
    for name,pin in prior['dependency_blobs'].items():
        require(qualification.blob((b/name).read_bytes())==pin,'INTEGRATED_DEP '+name)
    playground=Path(ms.origin).resolve().parent/'_src/wrapper.py'
    require(qualification.blob(playground.read_bytes())=='62e2823b80b692befe29e4640d0b7a816e52271c',
            'INTEGRATED_PLAYGROUND_WRAPPER')
    source,_=projection.generated_source((b/'training/agents/ppo/train.py').read_bytes())
    require(source.count(projection.HOLD)==1 and projection.OLD_HOLD not in source,'INTEGRATED_GENERATED_HOLD')
    tree=ast.parse(source)
    train=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train']
    require(len(train)==1,'INTEGRATED_TRAIN_AST')
    anchors=('validate_training_wrapper(env,environment,wrap_env_fn,randomization_fn,episode_length,action_repeat,num_envs)',
             'reset_fn = jax.jit(jax.vmap(env.reset))','data,lc_bad,lc_tag,lc_reason=bind_credit(',
             'cap_out,cap_sidecar_next,metrics,cap_receipt=cap1_stage(')
    require(all(source.count(x)==1 for x in anchors) and
            [source.index(x) for x in anchors]==sorted(source.index(x) for x in anchors),'INTEGRATED_ORDER')
    require(source.count("'cap1_wrapper_invalid':cap_receipt['cap1_wrapper_invalid']")==1,'INTEGRATED_RECEIPT')
    scheduler=adapters.project_step(read('m463_coverage_env.py'))
    require(hashlib.sha256(scheduler.encode()).hexdigest()==prior['scheduler_projection_sha256'],
            'INTEGRATED_SCHEDULER')
    ns,worker=build(root)
    require(worker==native['adapters'] and ns['ptr_clear_lat_authorization'] is held and
        ns['ptr_clear_lat_prepare_environment'] is held and legacy.ssrpc_static_no_native(),'INTEGRATED_WORKER_HOLD')
    canonical=json.dumps(pins,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return dict(status='CAP1_INTEGRATED_SOURCE_PASS',source_head=expected_head,source=pins,
        source_sha256=hashlib.sha256(canonical).hexdigest(),compile_pass=len(inventory),
        dependency_blobs=prior['dependency_blobs'],playground_wrapper_blob='62e2823b80b692befe29e4640d0b7a816e52271c',
        generated_sha256=hashlib.sha256(source.encode()).hexdigest(),adapters=worker,
        scheduler_projection_sha256=prior['scheduler_projection_sha256'],
        r4_report_sha256=r4['report_sha256'],edge_report_sha256=edge['report_sha256'],
        zero_native_execution=True,zero_physical_transitions=True,zero_training_optimizer_updates=True,
        production_native_scheduler_verified=False,production_typed_restore_verified=False,
        production_peak_vram_verified=False,training_authorized=False,promotion_authorized=False)



def qualify_source(root,expected_head):
    """Run only static production generation on the pinned local environment.

    No module import of Brax/JAX/MuJoCo, native constructor, restore, optimizer
    update or rollout. This is a source qualification, never training GO.
    """
    import ast
    import hashlib
    import json
    import re
    import subprocess
    import sys
    from importlib.machinery import PathFinder
    from ..lc import production as lc, held as h, qualify as old
    from ..v3.admission import parent_evidence
    from .projection import generated_source,HOLD,OLD_HOLD
    from .checkpoint import PARENT_SHA
    import m463_push_ppo_train as t
    root=Path(root).resolve()
    git=lambda *a:subprocess.check_output(['git','-C',str(root),*a],timeout=45).decode().strip()
    require(re.fullmatch('[0-9a-f]{40}',expected_head) is not None and git('rev-parse','HEAD')==expected_head and git('symbolic-ref','--short','HEAD')=='experiment/b1-hardware-scaled' and not git('status','--porcelain','--untracked-files=no'),'QUAL_HEAD')
    require(git('rev-parse','HEAD:G1_RESEARCH_RULES.md')=='0b0cdb98fec91a1723274f8861305cdd9e7c1168','ROOT_RULES')
    require(t.ssrpc_static_no_native() and not (root/OUT).exists() and not (root/OUT).is_symlink(),'QUAL_HOLD')
    require(all(k not in __import__('os').environ for k in (ROLE,BOOT,lc.ROLE,lc.BOOT,lc.v3rt.a.ROLE,lc.v3rt.a.BOOT)),'QUAL_ROLE')
    bs=PathFinder.find_spec('brax',sys.path)
    require(bs is not None and bs.origin is not None,'BRAX_SPEC')
    b=Path(bs.origin).resolve().parent
    deps=dict(old.DEPS,**{'training/agents/ppo/train.py':'66ee2308cc015f51d6f3fc3d98fc1830b89cfe53',
        'training/networks.py':'ee63e0b5aa964ac9800b797d095a80a628eaf00e',
        'training/distribution.py':'971a4a9abd0a9145eecec387a203ab7be8261a98','envs/wrappers/training.py':'2c09c8268a29d14c832dd07050575e4541ee98af'})
    for rel,pin in deps.items():
        require(h.git_blob((b/rel).read_bytes())==pin,'DEPENDENCY '+rel)
    generated,original=generated_source((b/'training/agents/ppo/train.py').read_bytes())
    require(generated.count(HOLD)==1 and OLD_HOLD not in generated,'GENERATED_HOLD')
    tree=ast.parse(generated)
    trains=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train']
    require(len(trains)==1,'TRAIN_AST')
    train=trains[0]
    names={n.arg for n in train.args.args+train.args.kwonlyargs}
    require({'cap1_epoch_guard_fn','cap1_chunk_fn','h4x_audit_fn','h4_chunk_fn','r12_abort_fn'}<=names,'CALLBACK_ARGS')
    require(generated.index('data,lc_bad,lc_tag,lc_reason=bind_credit(')<generated.index('cap_out,cap_sidecar_next,metrics,cap_receipt=cap1_stage('),'LC_BEFORE_AUX')
    require("status='STOP', experience=cap_experience" in generated and "status='COMMITTED', experience=cap_experience" in generated,'CALLBACK_EDGES')
    ns,adapters=build(root)
    require(ns['ptr_clear_lat_authorization'] is held and ns['ptr_clear_lat_prepare_environment'] is held and ns['ptr_clear_lat_guarded_generated_source'] is generated_source,'WORKER_HOLD')
    for fn in (lambda:ns['ptr_clear_lat_authorization'](root),lambda:require_context(root),lambda:runtime_main([])):
        try:fn()
        except RuntimeError as e:require(str(e)=='CAP1_PRODUCTION_RUNTIME_HELD','HOLD_REASON')
        else:raise RuntimeError('CAP1_QUAL_UNEXPECTED_RELEASE')
    parent=parent_evidence(root)
    require(parent['parent_pins'][t.PTR_CLEAR_FULL]==PARENT_SHA and parent['historical_exposure']=='EXPOSURE_PASS','PARENT_BYTES')
    pins=lc.source_identity(root)
    launcher='m463_iarl_cap1_source_qual_launcher.sh'
    data=(root/launcher).read_bytes()
    require(h.git_blob(data)==git('rev-parse','HEAD:'+launcher),'LAUNCHER_PIN')
    pins[launcher]=hashlib.sha256(data).hexdigest()
    compiled=[]
    for rel in sorted(pins):
        if rel.startswith('research/active_recovery/cap1/') and rel.endswith('.py'):
            compile((root/rel).read_bytes(),rel,'exec');compiled.append(rel)
    require(len(compiled)>=20,'CAP_SOURCE_INVENTORY')
    require(t.ssrpc_static_no_native() and lc._CONTEXT is None and lc.v3rt._CONTEXT is None,'FINAL_HOLD')
    canonical=lambda v:json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return dict(status='CAP1_STATIC_PRODUCTION_QUALIFICATION_PASS',source_head=expected_head,
                source_sha256=hashlib.sha256(canonical(pins)).hexdigest(),source=pins,
                dependency_blobs=deps,original_train_sha256=original,
                held_generated_sha256=hashlib.sha256(generated.encode()).hexdigest(),
                adapters=adapters,adapter_sha256=hashlib.sha256(canonical(adapters)).hexdigest(),compiled_cap1=compiled,
                parent_sha256=PARENT_SHA,parent_pins=parent['parent_pins'],
                zero_native_execution=True,zero_physical_transitions=True,zero_training_optimizer_updates=True,
                runtime_held=True,typed_restore_verified=False,native_scheduler_verified=False,
                peak_vram_verified=False,training_authorized=False,promotion_authorized=False)


def main():
    import argparse
    import hashlib
    import json
    import os
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--qualify-source',action='store_true')
    mode.add_argument('--qualify-integrated-source',action='store_true')
    mode.add_argument('--release-preflight',action='store_true')
    parser.add_argument('--expected-head',required=True)
    a=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    if a.release_preflight:
        print(json.dumps(production_release_candidate(root,a.expected_head),sort_keys=True,allow_nan=False),flush=True)
        return
    out=root/('m463_runs/m470_h4_m42_cap1_integrated_source_qual.json' if a.qualify_integrated_source
              else 'm463_runs/m470_h4_m42_cap1_source_qual.json')
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink(),'QUAL_OUTPUT')
    report=(qualify_integrated_source if a.qualify_integrated_source else qualify_source)(root,a.expected_head)
    raw=(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(raw)<=256*1024,'QUAL_REPORT_CAP')
    with out.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    print(report['status']+' '+hashlib.sha256(raw).hexdigest(),flush=True)


if __name__=='__main__':main()
