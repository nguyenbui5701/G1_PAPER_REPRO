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
    # Only the separately admitted disposable qualification can use the
    # constructor. This does not grant production callback or train access.
    from . import qualification_admission, edge_admission
    if edge_admission._CONTEXT is not None:
        require(qualification_admission._CONTEXT is None,'CONTEXT_COLLISION')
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


def environment_class(root,legacy,xp):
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
    cls=projected_environment(raw,legacy,factory(legacy.PTRClearHeldCoverageJoystick,xp,legacy.r11_sample))
    binder.env_type=cls
    require(cls.__init__ is not legacy.PTRClearHeldCoverageJoystick.__init__ and cls.__mro__.count(legacy.CoverageJoystick)==1,'CONSTRUCTOR_MRO')
    return cls


def make_environment(root,config):
    ctx=require_context(root)  # distinct future CAP1 admission only
    require(ctx['config'] is config and ctx['env_type'] is None and ctx['environment'] is None and ctx['constructor_attempted'] is False,'ENV_CONTEXT')
    import m463_coverage_env as legacy
    import jax.numpy as xp
    ctx['env_type']=environment_class(root,legacy,xp)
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
    chunk=make_callback(out,include_experience=True,include_checkpoint=True)
    def guard(first_epoch_census):
        # The existing epoch_binding.epoch2_tiers independently consumes the
        # census after this guard; no labels from held predictor test are used.
        ok,_=first_half(out,read_report(),first_epoch_census)
        require(type(ok) is bool,'EPOCH_GUARD')
        return ok
    return chunk,guard


def _parent_audit(root,audit):
    """Bind the exact M30 restore verifier before the original audit event."""
    verified=False
    def wrapped(event,**v):
        nonlocal verified
        if event=='restore_payload':
            require(not verified,'PARENT_ONCE')
            import jax
            import numpy as np
            import optax
            from flax import serialization
            from .checkpoint import verify_m30
            verify_m30(root,jax,np,optax,serialization,v['template'],v['payload'])
            result=audit(event,**v)
            verified=True
            return result
        if event in ('initial','epoch','chunk_before','chunk_after','finish'):
            require(verified,'PARENT_REQUIRED')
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
    parent_audit=_parent_audit(root,audit)
    ctx['callbacks']=(parent_audit,abort,legacy_chunk,chunk,guard)
    return dict(h4x_audit_fn=parent_audit,cap1_chunk_fn=chunk,cap1_epoch_guard_fn=guard)


def runtime_main(*args,**kwargs):
    raise RuntimeError('CAP1_PRODUCTION_RUNTIME_HELD')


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


PRODUCTION_BASE = 'eca0d87c11f4eea4b5494704908f2674b59caaac'
PRODUCTION_ROOT = 'G1_RESEARCH_RULES.md'
PRODUCTION_ROOT_BLOB = 'ca01329f01796fccf3f2960453118feef2b4a4ee'
PRODUCTION_OLD = b'H4IARL_CAP1_NATIVE_EDGE_R1_GO: '
PRODUCTION_CLOSED = b'H4IARL_CAP1_NATIVE_EDGE_R1_CONSUMED: '
PRODUCTION_GO = b'H4IARL_CAP1_GO: '
PRODUCTION_LAUNCHER = 'm463_iarl_cap1_runtime_launcher.sh'
PRODUCTION_CODE = frozenset('research/active_recovery/cap1/'+n for n in (
    'production.py','projection.py','rollout_binding.py','receipt.py','gates.py',
    'test_production.py','test_binding.py','test_receipt.py','test_gates.py'))
PRODUCTION_DOCS = frozenset('docs/research_rules/'+n+'.md' for n in (
    'CURRENT_STATE','ACTIVE_EXPERIMENT','M41_IARL_RAC','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX'))


def production_delta(changed, deleted):
    """Allow only reviewed production wiring; never change frozen science."""
    paths=set(changed)
    require(not deleted and 'research/active_recovery/cap1/production.py' in paths
            and paths <= PRODUCTION_CODE|PRODUCTION_DOCS|{PRODUCTION_LAUNCHER},
            'RELEASE_SOURCE_DELTA')


def production_marker(old, new, auth):
    """Exact prospective consumed-edge closure and new CAP1 root-only release."""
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
            and auth['static_sha256']==INTEGRATED_PINS['m470_h4_m42_cap1_integrated_source_qual.json'],
            'RELEASE_MARKER_SCHEMA')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*
    import m463_push_ppo_train as t
    from .checkpoint import PARENT_SHA
    return dict(id=ID,arm='cand',output=str(OUT),rollouts=list(t.PTR_CLEAR_ROLLOUTS),
                budget=dict(t.PTR_CLEAR_CAP),parent_sha256=PARENT_SHA,
                objective='IARL-CAP1',promotion_authorized=False)


def artifact_names():
    return {f'cap1_{kind}_{i:02d}.{ext}' for i in range(1,9)
            for kind,ext in (('chunk','json'),('experience','npz'),('sidecar','npz'))}


def partial_evidence(out):
    from .receipt import read_prefix
    from .experience_store import read_all
    from .checkpoint import read_prefix as read_sidecars
    numeric=read_prefix(out);experience=read_all(out)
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
    bind_storage(ns)  # proposed CAP1 envelope; runtime remains held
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
    parser.add_argument('--expected-head',required=True)
    a=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    out=root/('m463_runs/m470_h4_m42_cap1_integrated_source_qual.json' if a.qualify_integrated_source
              else 'm463_runs/m470_h4_m42_cap1_source_qual.json')
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink(),'QUAL_OUTPUT')
    report=(qualify_integrated_source if a.qualify_integrated_source else qualify_source)(root,a.expected_head)
    raw=(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(raw)<=256*1024,'QUAL_REPORT_CAP')
    with out.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    print(report['status']+' '+hashlib.sha256(raw).hexdigest(),flush=True)


if __name__=='__main__':main()
,raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(PRODUCTION_OLD)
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
    require(s('merge-base',PRODUCTION_BASE,source_head)==PRODUCTION_BASE
            and s('rev-parse',source_head+':'+PRODUCTION_ROOT)==PRODUCTION_ROOT_BLOB,'RELEASE_LINEAGE')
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
    inventory=set(old['source'])|set(changed)|{INTEGRATED_EVIDENCE+'/'+n for n in INTEGRATED_PINS}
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
                edge_sha256=edge['report_sha256'],training_authorized=False,promotion_authorized=False)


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


def spec():
    import m463_push_ppo_train as t
    from .checkpoint import PARENT_SHA
    return dict(id=ID,arm='cand',output=str(OUT),rollouts=list(t.PTR_CLEAR_ROLLOUTS),
                budget=dict(t.PTR_CLEAR_CAP),parent_sha256=PARENT_SHA,
                objective='IARL-CAP1',promotion_authorized=False)


def artifact_names():
    return {f'cap1_{kind}_{i:02d}.{ext}' for i in range(1,9)
            for kind,ext in (('chunk','json'),('experience','npz'),('sidecar','npz'))}


def partial_evidence(out):
    from .receipt import read_prefix
    from .experience_store import read_all
    from .checkpoint import read_prefix as read_sidecars
    numeric=read_prefix(out);experience=read_all(out)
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
    bind_storage(ns)  # proposed CAP1 envelope; runtime remains held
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
    parser.add_argument('--expected-head',required=True)
    a=parser.parse_args()
    root=Path(__file__).resolve().parents[3]
    out=root/('m463_runs/m470_h4_m42_cap1_integrated_source_qual.json' if a.qualify_integrated_source
              else 'm463_runs/m470_h4_m42_cap1_source_qual.json')
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink(),'QUAL_OUTPUT')
    report=(qualify_integrated_source if a.qualify_integrated_source else qualify_source)(root,a.expected_head)
    raw=(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(raw)<=256*1024,'QUAL_REPORT_CAP')
    with out.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    print(report['status']+' '+hashlib.sha256(raw).hexdigest(),flush=True)


if __name__=='__main__':main()
