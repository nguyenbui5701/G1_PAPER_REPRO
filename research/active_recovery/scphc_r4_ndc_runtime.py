"""Distinct NDC1 route. No runtime without a reviewed final seal and new root marker."""
import ast
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from functools import partial
from . import scphc_r4_ndc_authority as authority, scphc_r4_ndc_live_sources as live
from . import scphc_r4_ndc_preflight as preflight, scphc_r4_private_graph as graph
from . import scphc_r4_l1_dispatch as historical, scphc_r4_supervisor_projection as sup
from . import scphc_r4_snapshot as snapshot, scphc_r4_l1_repair as repair
from . import scphc_r4_bridge_projection as bridge, scphc_r4_nominal as nominal

MODULE='research.active_recovery.scphc_r4_ndc_runtime'
OUT=live.OUTPUT
BOOT=preflight.BOOT
CAP=preflight.BUDGET
LOG_CAP=historical.LOG_CAP
OUTPUT_CAP=historical.OUTPUT_CAP
REPORT_CAP=historical.REPORT_CAP
WATCHDOG=historical.WATCHDOG
LIVE_GENERATED='74720d9e23d7f262a270d068d66ef6fc873179edb32f913bbcc43cf5bc055b56'


def req(ok,label):
    if not ok:raise ValueError('NDC1_RUNTIME_'+label)


def head(root):return authority.txt(root,'rev-parse','HEAD')
def sha(raw):return hashlib.sha256(raw).hexdigest()
def read_json(path,cap=65536):return historical.read_json(path,cap)
def file_sha(path,cap=OUTPUT_CAP):return historical.file_sha(path,cap)


def factory_source(root):
    """Extract only exact projected constructor factory, with private import edges."""
    src=nominal.project(bridge.read_pinned_sources(root))['scphc_r4_variant.py']
    tree=ast.parse(src);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='held_approved_native_type']
    req(len(nodes)==1,'FACTORY_SCOPE')
    node=nodes[0];node.name='ndc_native_type'
    pos=1 if ast.get_docstring(node) is not None else 0
    node.body.insert(pos,ast.parse('ndc_native_gate()').body[0])
    binder=graph.BindImports(graph.ORDER)
    tree=binder.visit(ast.Module(body=[node],type_ignores=[]));ast.fix_missing_locations(tree)
    s=ast.unparse(tree)+'\n';live.entry(s,'ndc_native_type','ndc_native_gate')
    return s


def native_model_witness(env,jax,np):
    """Check installed model in the actual admitted environment, no extra step."""
    m=env.mj_model; q=env.mjx_model
    tr=np.asarray(m.actuator_trnid);kind=np.asarray(m.actuator_trntype)
    req(m.nu==29 and tr.shape==(29,2) and kind.shape==(29,),'MODEL_SHAPE')
    ids=tr[:,0]
    req(np.all(kind==0) and np.all((ids>=0)&(ids<m.njnt)) and len(set(map(int,ids)))==29,'MODEL_TRANSMISSION')
    joints=[m.joint(int(i)).name for i in ids]
    req(joints[5]=='left_ankle_roll_joint' and joints[11]=='right_ankle_roll_joint','ANKLE_IDENTITY')
    r=np.asarray(m.actuator_ctrlrange,dtype=np.float32); lim=np.asarray(m.actuator_ctrllimited,dtype=np.int32)
    def uniform(v,shape):
        a=np.asarray(jax.device_get(v))
        if a.shape==shape:return a
        req(a.shape==(8192,)+shape and np.all(a==a[0]),'MODEL_UNIFORM')
        return a[0]
    req(r.shape==(29,2) and lim.shape==(29,) and np.isfinite(r).all() and np.all(r[:,0]<=r[:,1]) and np.isin(lim,(0,1)).all(),'MODEL_RANGE')
    req(np.array_equal(r,uniform(q.actuator_ctrlrange,(29,2))) and np.array_equal(lim,uniform(q.actuator_ctrllimited,(29,))),'MODEL_MJX_PARITY')
    req(np.all(lim[[5,11]]==1) and np.allclose(r[[5,11]],np.array([[-.261799,.261799]]*2,np.float32),rtol=0,atol=2e-6),'ANKLE_RANGE')
    return dict(joint_names=joints,ctrlrange=r.tolist(),limited=lim.tolist())


def verify_model_report(r):
    import numpy as np
    w=r['ndc_native_model']
    req(set(w)=={'joint_names','ctrlrange','limited'} and len(w['joint_names'])==29 and w['joint_names'][5]=='left_ankle_roll_joint' and w['joint_names'][11]=='right_ankle_roll_joint','READER_MODEL_ID')
    cr=np.asarray(w['ctrlrange']);lim=np.asarray(w['limited'])
    req(cr.shape==(29,2) and lim.shape==(29,) and np.isfinite(cr).all() and np.all(cr[:,0]<=cr[:,1]) and np.isin(lim,(0,1)).all(),'READER_MODEL_SCHEMA')
    req(np.all(lim[[5,11]]==1) and np.allclose(cr[[5,11]],[[-.261799,.261799]]*2,rtol=0,atol=2e-6),'READER_ANKLE_RANGE')
    model={k:w[k] for k in ('ctrlrange','limited')}
    req(len(r['r4_learning_records'])==24 and all(x['model']==model for x in r['r4_learning_records']),'READER_MODEL_CHAIN')
    restored=[x for x in r['operational_rows'] if x['event']=='restore_payload']
    req(len(restored)==1 and restored[0]['policy_exact'] is restored[0]['fullstate_exact'] is True,'READER_TYPED_RESTORE')


def global_inventory(source,namespace):
    """Fail before execution if projected code refers to an unbound global."""
    import builtins
    import symtable
    available=set(namespace)|set(vars(builtins))
    tree=symtable.symtable(source,'<NDC1 binding inventory>','exec')
    available.update(n for n in tree.get_identifiers() if tree.lookup(n).is_assigned() or tree.lookup(n).is_imported())
    missing=set()
    def walk(table):
        for name in table.get_identifiers():
            sym=table.lookup(name)
            if sym.is_global() and sym.is_referenced() and name not in available:
                missing.add(name)
        for child in table.get_children():walk(child)
    walk(tree)
    req(not missing,'UNBOUND_GLOBALS_'+','.join(sorted(missing)))


def compose(root,expected_head,auth=None):
    """Read-only exact target source composition. Never call producer or factory."""
    from importlib.machinery import PathFinder
    authority.owner(root);live.load_contract(root)
    current=preflight.run(root,expected_head,runtime_auth=auth)
    current['head']=current['admission']['head']=live.STATIC_HEAD
    raw=live.canonical(current);live.verify_receipt(raw)
    pg=PathFinder.find_spec('mujoco_playground',sys.path);br=PathFinder.find_spec('brax',sys.path)
    js=(Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py').read_text()
    brax=(Path(br.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    ns,workers,evidence=graph.held_repair_namespace(root,js,nominal_treatment=True)
    req(evidence==current['admission']['graph'],'GRAPH_CHANGED')
    generated,pin=ns['ptr_clear_lat_guarded_generated_source'](brax)
    held={'generated':generated,'worker':workers['ptr_clear_lat_worker'],'reader':workers['ptr_clear_lat_read_complete'],
          'supervisor':sup.project_pinned_dispatcher((root/'research/active_recovery/scphc_r4_l1_dispatch.py').read_bytes())}
    source,_=live.plan(raw,held)
    source['worker']=live.once(source['worker'],'    def persist():\n',
        "    r['ndc_native_model']=ndc_model_witness(env,jax,np)\n    def persist():\n")
    live.entry(source['worker'],'ptr_clear_lat_worker','ndc_worker_gate')
    source['factory']=factory_source(root)
    req(sha(source['generated'].encode())==LIVE_GENERATED,'GENERATED_DIGEST')
    # Bind in fresh private globals. Missing runtime gates always fail.
    def held_gate(*args,**kwargs):raise RuntimeError('NDC1_FINAL_ROUTE_HELD')
    learning=ns['held_approved_callback_bundle'].__globals__['_r4_resolve']('scphc_r4_learning')
    variant=learning.__dict__['_r4_resolve']('scphc_r4_variant')
    factory_ns=dict(vars(variant),ndc_native_gate=held_gate)
    global_inventory(source['factory'],factory_ns)
    exec(compile(source['factory'],'<NDC1 native factory>','exec'),factory_ns)
    original_generator=ns['ptr_clear_lat_guarded_generated_source']
    original_spec=ns['ptr_clear_lat_spec']
    ns['ptr_clear_lat_spec']=lambda:dict(original_spec(),id=authority.ID,output=OUT)
    ns['PTR_CLEAR_LAT_OUT']=Path(OUT);ns['PTR_CLEAR_LAT_ROLE']=live.ROLE;ns['PTR_CLEAR_LAT_BOOT']=live.BOOT_ROLE
    ctx=ns['r4_constructor_context'];ctx.out=root/OUT
    ns['ndc_live_generated_sha256']=LIVE_GENERATED
    global_inventory(source['reader'],ns)
    core=live.bind_reader(ns,source['reader'],LIVE_GENERATED,snapshot.read)
    def complete(out,report,authorization):
        result=core(out,report,authorization)
        verify_model_report(report)
        return result
    ns['ptr_clear_lat_read_complete']=complete
    ns.update(ndc_worker_gate=held_gate,ndc_generated_gate=held_gate,ndc_model_witness=native_model_witness,ndc_write_record=write_record)
    global_inventory(source['worker'],ns)
    exec(compile(source['worker'],'<NDC1 worker>','exec'),ns)
    supervisor_ns=dict(req=req,Path=Path,os=os,time=time,shutil=historical.shutil,signal=signal,
        LOG_CAP=LOG_CAP,OUTPUT_CAP=OUTPUT_CAP,REPORT_CAP=REPORT_CAP,WATCHDOG=WATCHDOG,
        NDC_OUTPUT=OUT,NDC_ROLE=live.ROLE,NDC_BOOT_ROLE=live.BOOT_ROLE,
        sync_dir=historical.sync_dir,write_record=write_record,read_json=read_json,file_sha=file_sha,
        txt=authority.txt,r4_review_inventory=sup.review_inventory,r4_review_stop=sup.review_stop,
        ndc_supervisor_gate=held_gate,ndc_run_child=held_gate,ndc_admitted_sources=held_gate,ndc_authorize=held_gate)
    global_inventory(source['supervisor'],supervisor_ns)
    exec(compile(source['supervisor'],'<NDC1 supervisor>','exec'),supervisor_ns)
    req(ns['ptr_clear_lat_worker'].__globals__ is ns and ns['ptr_clear_lat_read_complete'] is complete and
        factory_ns['ndc_native_type'].__globals__ is factory_ns and
        supervisor_ns['supervisor'].__globals__ is supervisor_ns,'CALLABLE_BINDING')
    paths={'authority':'research/active_recovery/scphc_r4_ndc_authority.py','runtime':'research/active_recovery/scphc_r4_ndc_runtime.py',
           'launcher':authority.LAUNCHER,'focused_tests':'research/active_recovery/test_scphc_r4_ndc_runtime.py'}
    proof=dict(status='NDC1_FINAL_LIVE_STATIC_HELD_PASS',source_head=expected_head,
               static_receipt_sha256=live.RECEIPT_SHA,projection_sha256={k:sha(v.encode()) for k,v in source.items()},
               runtime_sources={k:sha((root/p).read_bytes()) for k,p in paths.items()},
               numerical_approved=True,empirical_b8_exception_approved=True,b8_closed=False,native_verified=False,
               typed_restore_verified=False,marker_issued=False,production_authorized=False)
    if auth is not None:
        sealed=authority.seal_value((root/authority.SEAL).read_bytes())
        proof['source_head']=sealed['source_head'];req(proof==sealed,'FINAL_SEAL_REPLAY')
    req(preflight.pinned(root/preflight.L1_OUT/'report.json',preflight.L1_PINS['report.json'],REPORT_CAP) and head(root)==expected_head,'POST_BIND')
    return ns,source,pin,proof,factory_ns,supervisor_ns,original_generator


def write_record(out,name,value):
    # Preserve old per-file/cumulative storage caps; atomic exclusive publication.
    import m463_push_ppo_train as trainer
    raw=live.canonical(value)+b'\n';req(Path(name).name==name and len(raw)<=65536,'RECORD_SCHEMA')
    return repair.write_atomic(Path(out)/name,raw,storage_guard=trainer.h4x_storage)


def attempt(root,auth):return dict(authorization=auth,authorization_head=head(root),parent_pid=os.getppid())


def reservation(root,out,auth,*,require_worker):
    req(out==root/OUT and out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'RESERVATION_PATH')
    req(os.environ.get(live.ROLE)=='producer' and os.environ.get(live.BOOT_ROLE)==BOOT and read_json(out/'attempt.json')==attempt(root,auth),'RESERVATION_ROLE')
    p=out/'dispatch.started.json';req(not p.exists() and not p.is_symlink(),'DISPATCH_USED')
    p=out/'worker.started.json'
    if require_worker:req(read_json(p)==dict(authorization=auth,pid=os.getpid()),'WORKER_PID')
    else:req(not p.exists() and not p.is_symlink(),'WORKER_USED')


def admitted_sources(root,auth):
    req(authority.authorize(root)==auth,'AUTH')
    ns,s,pin,proof,factory,sup_ns,generator=compose(root,head(root),auth)
    receipt=dict(head=head(root),final_admission_sha256=auth['final_admission_sha256'],generated_sha256=LIVE_GENERATED,
                 projections=proof['projection_sha256'],runtime_sources=proof['runtime_sources'],brax_pin=pin,bootstrap=BOOT)
    return ns,s['worker'],s['generated'],pin,receipt



MJX_COLLISION_BLOB='465ec2bb323b7f06d48428a1368c912417dcaf04'
MJX_SENTINEL_OLD='dist = jp.where(jp.isinf(dist), jp.finfo(float).max, dist)'
MJX_SENTINEL_CANDIDATE='dist = jp.where(jp.isinf(dist), (jp.inf if not jax.config.x64_enabled and dist.dtype == jp.float32 else jp.finfo(float).max), dist)'


def project_mjx_collision_sentinel(raw):
    """HELD source candidate only; never imports/executes MJX or writes dependencies."""
    if type(raw) is not bytes or not 0<len(raw)<=262144:
        raise ValueError('NDC2_MJX_SOURCE_SIZE')
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if blob!=MJX_COLLISION_BLOB:
        raise ValueError('NDC2_MJX_SOURCE_PIN')
    source=raw.decode('utf-8')
    tree=ast.parse(source)
    expected={'_box_box','_convex_convex'}
    hits=[]
    anchor=ast.dump(ast.parse(MJX_SENTINEL_OLD).body[0],include_attributes=False)
    for node in tree.body:
        if isinstance(node,ast.FunctionDef):
            for stmt in ast.walk(node):
                if isinstance(stmt,ast.Assign) and ast.dump(stmt,include_attributes=False)==anchor:
                    hits.append(node.name)
    if len(hits)!=2 or set(hits)!=expected or source.count(MJX_SENTINEL_OLD)!=2 or MJX_SENTINEL_CANDIDATE in source:
        raise ValueError('NDC2_MJX_SENTINEL_ANCHORS')
    candidate=source.replace(MJX_SENTINEL_OLD,MJX_SENTINEL_CANDIDATE)
    if candidate.replace(MJX_SENTINEL_CANDIDATE,MJX_SENTINEL_OLD)!=source:
        raise ValueError('NDC2_MJX_REVERSE')
    compile(candidate,'<NDC2 held MJX candidate>','exec')
    return candidate,dict(status='HELD_MJX_SENTINEL_CANDIDATE',upstream_blob=blob,
        original_sha256=hashlib.sha256(raw).hexdigest(),candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
        functions=sorted(expected),native_verified=False,physical_parity_verified=False,production_authorized=False)


def child_environment(role, environ):
    env=dict(environ)
    if role=='producer':
        # Set before the child imports JAX, including transitive imports.
        env['JAX_TRACEBACK_FILTERING']='off'
    return env


def overflow_frame_witness(exc):
    """Bounded host metadata; never materialize JAX/device arrays."""
    frames=[]
    tb=exc.__traceback__
    np=sys.modules.get('numpy')
    roots=('jax','jaxlib','numpy','mujoco','mujoco_playground','brax')
    names=('x','a','obj','value','val','vals','dtype','dtypes','new_dtype','old_dtype','target_dtype','aval','literal')
    while tb is not None:
        f=tb.tb_frame
        module=f.f_globals.get('__name__','')
        if isinstance(module,str) and module.split('.')[0] in roots:
            local={}
            for name in names:
                if name not in f.f_locals:continue
                v=f.f_locals[name]
                if type(v) in (bool,int,float):
                    local[name]={'type':type(v).__name__,'value':str(v)[:128]}
                elif np is not None and isinstance(v,np.dtype):
                    local[name]={'dtype':str(v)[:128]}
                elif np is not None and type(v) is np.ndarray:
                    local[name]={'dtype':str(v.dtype)[:128],'shape':list(v.shape)}
                    if v.ndim==0 and v.dtype.kind in 'biuf':local[name]['value']=str(v.item())[:128]
                elif np is not None and isinstance(v,np.generic) and v.dtype.kind in 'biuf':
                    local[name]={'dtype':str(v.dtype)[:128],'value':str(v)[:128]}
                elif type(v) is str and 'dtype' in name:
                    local[name]={'dtype':v[:128]}
            frames.append(dict(module=module[:256],file=f.f_code.co_filename[-512:],line=tb.tb_lineno,
                               function=f.f_code.co_name[:128],operands=local))
        tb=tb.tb_next
    return dict(status='STOP_OVERFLOW_PROVENANCE',warning=str(exc)[:256],frames=frames[-16:],
                traceback_filtering=os.environ.get('JAX_TRACEBACK_FILTERING','UNSET'),promotion_authorized=False)


def producer(root,auth):
    from . import hard30 as h, hard30_admission as a
    out=root/OUT;reservation(root,out,auth,require_worker=False)
    ns,s,pin,proof,factory,_,original_generator=compose(root,head(root),auth)
    receipt=dict(head=head(root),final_admission_sha256=auth['final_admission_sha256'],generated_sha256=LIVE_GENERATED,
                 projections=proof['projection_sha256'],runtime_sources=proof['runtime_sources'],brax_pin=pin,bootstrap=BOOT)
    req(read_json(out/'admission.json')==receipt,'PRODUCER_ADMISSION')
    ctx=ns['r4_constructor_context']
    def gate():
        req(authority.authorize(root)==auth,'LIVE_AUTH');reservation(root,out,auth,require_worker=True)
    def worker_gate(r,o,z):
        req((r,o,z)==(root,out,auth) and authority.authorize(root)==auth,'WORKER_GATE')
        reservation(root,out,auth,require_worker=False)
    def generator(raw):
        gate();ctx._check()
        req(ns['ptr_clear_lat_guarded_generated_source'] is generator,'GENERATOR_ONCE')
        held,actual=original_generator(raw)
        req(actual==pin and live.generated(held)==s['generated'],'GENERATOR_CHANGED')
        ns['ptr_clear_lat_guarded_generated_source']=original_generator
        return s['generated'],pin
    def dispatch(environment,audit,generated_file,resume,abort,legacy,*callbacks):
        gate();ctx._check()
        req(ctx.environment is environment and type(environment) is ctx.native_type and ctx.callbacks is not None,'DISPATCH_ENV')
        aa,bb,cc,cb=ctx.callbacks;keys=('r4_collect_fn','r4_prepare_fn','r4_reduce_fn','r4_commit_fn','ext_epoch_fn')
        req(audit is aa and abort is bb and legacy is cc and len(callbacks)==len(keys) and all(x is cb[k] for x,k in zip(callbacks,keys)) and getattr(audit,'ptr_auth',None)==auth,'DISPATCH_CALLBACKS')
        req(Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py' and file_sha(out/'m463_brax_ppo_instrumented.py')==LIVE_GENERATED,'DISPATCH_SOURCE')
        req(Path(resume).resolve()==root/h.PARENT/h.FULL and file_sha(Path(resume))==auth['parent_sha256'],'DISPATCH_PARENT')
        req(ns['ptr_clear_lat_guarded_generated_source'] is original_generator,'DISPATCH_GENERATOR')
        r=read_json(out/'report.json',REPORT_CAP)
        req(r['authorization']==auth and r['status']=='RUNNING' and r['spec']==ns['ptr_clear_lat_spec']() and r['budget']==a.Budget().snapshot() and not r['operational_rows'] and not r['artifacts'] and not r['r4_records'] and not r['r4_learning_records'] and 'ndc_native_model' in r,'DISPATCH_REPORT')
        write_record(out,'dispatch.started.json',dict(**attempt(root,auth),pid=os.getpid(),sources=receipt))
    def validate(r,z):
        req(r==root and z==auth and authority.authorize(root)==auth,'INPUT_AUTH')
    factory['ndc_native_gate']=gate
    ctx.authorize=authority.authorize;ctx.reservation=reservation
    ctx.type_factory=partial(factory['ndc_native_type'],root,qualification=True,qualification_gate=gate)
    ns.update(ptr_clear_lat_authorization=authority.authorize,ptr_clear_lat_reservation=reservation,
        ptr_clear_lat_validate_inputs=validate,r4_native_type_factory=ctx.type_factory,
        ptr_clear_lat_guarded_generated_source=generator,ndc_worker_gate=worker_gate,ndc_generated_gate=dispatch)
    write_record(out,'dispatch.sources.json',receipt)
    try:
        with repair.overflow_trace_guard(lambda x:print(live.canonical(x).decode(),flush=True)):
            ns['ptr_clear_lat_worker'](historical.args_for(root),auth,root,out)
    except RuntimeWarning as exc:
        if str(exc)=='overflow encountered in cast':
            try:
                print(live.canonical(overflow_frame_witness(exc)).decode(),flush=True)
            except Exception:
                # Diagnostic failure must never replace or clear the original STOP.
                pass
        raise


def read_complete(root,auth):
    out=root/OUT;ns,_,_,_,receipt=admitted_sources(root,auth)
    req(read_json(out/'admission.json')==read_json(out/'dispatch.sources.json')==receipt,'READER_SOURCES')
    att=read_json(out/'attempt.json');w=read_json(out/'worker.started.json')
    req(att==attempt(root,auth) and w['authorization']==auth and type(w['pid']) is int and w['pid']>0 and w['pid'] not in (os.getpid(),os.getppid()),'READER_PIDS')
    req(read_json(out/'dispatch.started.json')==dict(**att,pid=w['pid'],sources=receipt),'READER_DISPATCH')
    digest=file_sha(out/'report.json',REPORT_CAP);r=read_json(out/'report.json',REPORT_CAP)
    req(read_json(out/'attempt_result.json')==dict(status='PRODUCER_COMPLETE',authorization=auth,producer_rc=0,report_sha256=digest),'READER_RESULT')
    req(r['spec']==ns['ptr_clear_lat_spec']() and r['parent']==ns['ptr_clear_lat_parent_evidence'](root),'READER_PARENT')
    req(r['hardware_scaled_config']==dict(r['parent']['config'],num_timesteps=CAP['training'],num_evals=7) and r['reward']==r['parent']['reward'] and r['dependencies']==r['parent']['dependencies'],'READER_CONFIG')
    ns['ptr_clear_lat_read_complete'](out,r,auth)
    link=ns['r4_checkpoint_prefix'](r,complete=True)
    req(r['budget']['attempted']==r['budget']['recorded']==CAP and link['learning']['receipt_count']==24,'READER_BUDGET')
    for n,p in r['artifacts'].items():req(file_sha(out/n)==p,'READER_ARTIFACT')
    import m463_push_ppo_train as t
    req(file_sha(out/'report.json',REPORT_CAP)==digest and file_sha(out/'m463_brax_ppo_instrumented.py')==LIVE_GENERATED and t.ssrpc_static_no_native(),'READER_NATIVE_OR_CHANGED')
    return dict(status='CONTROLLED_PPO_EVIDENCE_REPLAYED',report_sha256=digest,learning_sha256=link['learning']['last_sha256'],
                exposure=r['clear_exposure']['combined'],mastery=None,promotion_authorized=False)


def parent_death():
    import ctypes
    parent=os.getppid()
    req(parent>1 and ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0 and os.getppid()==parent,'PARENT_DEATH')


def run_logged(root,argv,env,log,deadline,*,pass_fds=()):
    import selectors
    p=subprocess.Popen(argv,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=pass_fds)
    done=False;count=0
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(p.stdout,selectors.EVENT_READ)
            while True:
                req(time.monotonic()<deadline,'WATCHDOG')
                if not sel.select(timeout=1):continue
                b=os.read(p.stdout.fileno(),65536)
                if not b:break
                count+=len(b);req(count<=LOG_CAP,'LOG_CAP')
                req(log.write(b)==len(b),'LOG_WRITE');log.flush()
        rc=p.wait(timeout=max(.001,deadline-time.monotonic()))
        req(rc==0,'CHILD_RC_'+str(rc));done=True
        return p.pid
    finally:
        if not done:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
        p.stdout.close();log.flush();os.fsync(log.fileno())


def run_child(root,out,auth,role,deadline):
    req(authority.authorize(root)==auth and role in ('focused','producer','reader'),'CHILD_ROLE')
    env=dict(child_environment(role,os.environ),**{live.ROLE:role,live.BOOT_ROLE:BOOT})
    with (out/(role+'.log')).open('xb') as log:
        return run_logged(root,[sys.executable,'-B','-u','-m',MODULE,role],env,log,deadline)


def focused(root):
    import m463_push_ppo_train as t
    pins=t.ptr_clear_bootstrap(historical.args_for(root))
    sys.path.insert(0,str(Path(pins['nvcc_compat']).parent))
    from nvcc_compat import apply
    print('NDC1_NVCC_COMPAT',apply(),flush=True)
    req(t.ssrpc_static_no_native(),'FOCUSED_PREIMPORT')
    os.environ['JAX_PLATFORMS']='cpu'
    import unittest,jax,jaxlib
    req(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu','FOCUSED_BACKEND')
    from . import test_scphc_r4_learning as lt,test_scphc_r4_l1_dispatch as dt,test_scphc_r4_nominal as nt,test_scphc_r4_ndc_runtime as rt
    from . import test_scphc_r4_commit_edges as et,test_scphc_r4_snapshot as st,test_scphc_r4_inventory as it
    from . import test_scphc_r4_supervisor_projection as sp,test_scphc_r4_reliability_gate as rg
    from . import test_scphc_r4_l1_repair as lr,test_scphc_r4_private_graph as pg,test_scphc_r4_repair_admission as ra
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(m) for m in (lt,dt,nt,rt,et,st,it,sp,rg)])
    # Archive-specific and exact-target tests already covered by compose and
    # the Owner-supplied static receipt, not silently skipped in this suite.
    exclusions={lr:{'test_actual_report'},pg:{'test_exact_held_namespace'},ra:{'test_exact_historical_generated','test_target_static_admission'}}
    def flatten(s):
        for item in s:
            if isinstance(item,unittest.TestSuite):yield from flatten(item)
            else:yield item
    for m,names in exclusions.items():
        cases=list(flatten(unittest.defaultTestLoader.loadTestsFromModule(m)))
        req({x._testMethodName for x in cases if x._testMethodName in names}==names,'FOCUSED_EXCLUSIONS')
        suite.addTests(x for x in cases if x._testMethodName not in names)
    expected=27+16+rt.FOCUSED_COUNT+12+8+9+6+6+10+24+3
    req(suite.countTestCases()==expected,'FOCUSED_INVENTORY')
    r=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
    req(r.wasSuccessful() and r.testsRun==expected and not r.skipped and not r.expectedFailures and not r.unexpectedSuccesses,'FOCUSED_RESULT')


OUTER_FDS=('R4_NDC1_OUTER_LOG_FD','R4_NDC1_OUTER_RECEIPT_FD')


def outer_reservation(root):
    """Bind supervisor to the live outer launcher, not stale disk files."""
    import fcntl
    import stat
    req(os.environ.get('R4_NDC1_LAUNCHER_PID')==str(os.getppid()),'OUTER_PARENT')
    out=root/OUT;fds=[]
    for key,suffix in zip(OUTER_FDS,('_outer.log','_outer.receipt.json')):
        value=os.environ.get(key,'')
        req(value.isdecimal() and int(value)>=3,'OUTER_FD_SCHEMA')
        fd=int(value);p=Path(str(out)+suffix)
        req(p.is_file() and not p.is_symlink(),'OUTER_FILE')
        a=os.fstat(fd);b=p.stat()
        req(stat.S_ISREG(a.st_mode) and (a.st_dev,a.st_ino)==(b.st_dev,b.st_ino) and
            fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_ACCMODE==os.O_WRONLY,'OUTER_FD_ID')
        req(a.st_size==0 if suffix.endswith('.json') else a.st_size<=LOG_CAP,'OUTER_FILE_SIZE')
        fds.append(fd)
    req(len(set(fds))==2,'OUTER_FD_ALIAS')
    for fd in fds:os.close(fd)
    for key in OUTER_FDS:del os.environ[key]


def supervisor(root,auth):
    parent_death()
    outer_reservation(root)
    _,_,_,_,_,ns,_=compose(root,head(root),auth)
    def gate(r,z):
        req(r==root and z==auth and authority.authorize(root)==auth,'SUPERVISOR_GATE')
    ns.update(ndc_supervisor_gate=gate,ndc_run_child=run_child,ndc_admitted_sources=admitted_sources,ndc_authorize=authority.authorize)
    ns['supervisor'](root,auth)


def outer(root,auth):
    out=root/OUT;log=Path(str(out)+'_outer.log');receipt=Path(str(out)+'_outer.receipt.json')
    require_unused_route(root)
    compose(root,head(root),auth) # no reservation before exact replay
    req(authority.authorize(root)==auth,'OUTER_AUTH')
    require_unused_route(root)
    # Exclusive log/receipt are one-use reservation, never removed on failure.
    with log.open('xb') as stream:
        with receipt.open('xb') as rec:
            historical.sync_dir(out.parent)
            rc=1;error=None
            try:
                fds=(stream.fileno(),rec.fileno())
                env=dict(os.environ,R4_NDC1_LAUNCHER_PID=str(os.getpid()),**dict(zip(OUTER_FDS,map(str,fds))))
                run_logged(root,[sys.executable,'-B','-u','-m',MODULE,'supervisor'],env,stream,time.monotonic()+WATCHDOG,pass_fds=fds)
                term=read_json(out/'supervisor.terminal.json')
                req(term['status']=='COMPLETE_PENDING_SA_REVIEW' and term['authorization']==auth and term['promotion_authorized'] is False,'OUTER_TERMINAL')
                rc=0
            except BaseException as exc:error=repr(exc)[:2048];raise
            finally:
                stream.flush();os.fsync(stream.fileno())
                record=dict(status='CAPTURE_COMPLETE' if rc==0 else 'STOP',authorization_head=head(root),
                    outer_rc=rc,stored_log_bytes=log.stat().st_size,outer_log_sha256=file_sha(log,LOG_CAP) if log.stat().st_size else sha(b''),
                    error=error,promotion_authorized=False)
                raw=live.canonical(record)+b'\n';req(rec.write(raw)==len(raw),'OUTER_RECEIPT');rec.flush();os.fsync(rec.fileno())
                historical.sync_dir(out.parent)
                print(live.canonical(record).decode(),flush=True)


def require_role_environment(role, environ):
    """Reject legacy roles in every CLI, including focused CPU and static."""
    permitted={live.ROLE,live.BOOT_ROLE} if role in ('focused','producer','reader') else set()
    foreign={k for k in environ if k.endswith(('_CHILD_ROLE','_BOOTSTRAP_SHA256')) or
             k.startswith(('IARL_V1_SCPHC_','IARL_SCPHC_','R4_L1_'))}-permitted
    req(not foreign,'LEGACY_ROLE_CONFLICT')
    if permitted:
        req(environ.get(live.ROLE)==role and environ.get(live.BOOT_ROLE)==BOOT,'ROLE_ENVIRONMENT')


def require_unused_route(root):
    out=root/OUT
    paths=(out,Path(str(out)+'_outer.log'),Path(str(out)+'_outer.receipt.json'))
    req(out.parent.is_dir() and not out.parent.is_symlink() and
        all(not p.exists() and not p.is_symlink() for p in paths),'UNUSED_OUTPUT')



def held_numerical_admission(root,expected):
    """CPU/source-only, decision-critical admission; no producer or reservation."""
    from importlib import metadata
    from importlib.machinery import PathFinder
    req(authority.txt(root,'branch','--show-current')=='review/iarl-v1-scphc-r4-ndc1-poststop-held'
        and head(root)==expected and not authority.txt(root,'status','--porcelain','--untracked-files=no'),'HELD_HEAD')
    req(authority.git(root,'show','HEAD:G1_RESEARCH_RULES.md')==
        authority.git(root,'show',preflight.NDC1_HEAD+':G1_RESEARCH_RULES.md'),'HELD_ROOT')
    require_role_environment('static',os.environ)
    req(not any(k in sys.modules for k in ('jax','jaxlib','mujoco','mujoco.mjx','brax','mujoco_playground')),'HELD_PREIMPORT')
    req(os.environ.get('JAX_PLATFORMS')=='cpu','HELD_CPU_ENV')
    versions={k:metadata.version(k) for k in ('jax','jaxlib','mujoco','mujoco-mjx')}
    req(versions=={'jax':'0.4.35','jaxlib':'0.4.35','mujoco':'3.2.7','mujoco-mjx':'3.2.7'},'HELD_PACKAGE_VERSIONS')
    historical_stop=preflight.verify_ndc1_stop(root)
    l1=preflight.verify_l1(root)
    pkg=PathFinder.find_spec('mujoco',sys.path)
    req(pkg is not None and pkg.origin,'HELD_MJX_PACKAGE')
    p=Path(pkg.origin).resolve().parent/'mjx/_src/collision_convex.py'
    dist=metadata.distribution('mujoco-mjx')
    req(p.is_file() and p.resolve()==Path(dist.locate_file('mujoco/mjx/_src/collision_convex.py')).resolve(),'HELD_MJX_LOCATION')
    raw=p.read_bytes()
    _,projection=project_mjx_collision_sentinel(raw)
    # Actual old report footprint, not a proof of future worst-case storage.
    old=json.loads((root/preflight.L1_OUT/'report.json').read_bytes())
    compact_bytes=len(repair.compact(old))
    # Use the exact pinned bootstrap and CPU-only JAX environment for fixtures.
    import m463_push_ppo_train as t
    pins=t.ptr_clear_bootstrap(historical.args_for(root))
    sys.path.insert(0,str(Path(pins['nvcc_compat']).parent))
    from nvcc_compat import apply
    print('NDC2_NVCC_COMPAT',apply(),flush=True)
    req(t.ssrpc_static_no_native(),'HELD_PREIMPORT_BOOT')
    import unittest,jax,jaxlib
    req(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu','HELD_BACKEND')
    from . import test_scphc_r4_ndc_runtime as rt
    names=sorted(x for x in unittest.defaultTestLoader.getTestCaseNames(rt.Tests) if x.startswith(('test_sentinel_','test_overflow_')))
    req(len(names)==12,'HELD_TEST_INVENTORY')
    suite=unittest.TestSuite(rt.Tests(n) for n in names)
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
    req(result.wasSuccessful() and result.testsRun==12 and not result.skipped and not result.expectedFailures and not result.unexpectedSuccesses,'HELD_TESTS')
    req(p.read_bytes()==raw and head(root)==expected and not authority.txt(root,'status','--porcelain','--untracked-files=no'),'HELD_POST')
    print(live.canonical(dict(status='NDC2_HELD_NUMERICAL_CPU_PASS',head=expected,versions=versions,
        projection=projection,ndc1=historical_stop,l1=l1,tests=12,
        historical_l1_compact_report_bytes=compact_bytes,
        historical_l1_double_report_plus_external_reserve_bytes=2*compact_bytes+16*1024**2,
        future_storage_certified=False,native_verified=False,marker_issued=False,production_authorized=False,promotion_authorized=False)).decode(),flush=True)


def main(argv):
    root=Path(__file__).resolve().parents[2]
    req(Path.cwd().resolve()==root and len(argv) in (1,2),'CLI')
    role=argv[0]
    req(role in ('static','outer','supervisor','focused','producer','reader','held-numerical'),'CLI_ROLE')
    require_role_environment(role,os.environ)
    if role=='held-numerical':
        req(len(argv)==2 and len(argv[1])==40 and all(k in '0123456789abcdef' for k in argv[1]),'HELD_HEAD_ARG')
        return held_numerical_admission(root,argv[1])
    if role=='static':
        req(len(argv)==2 and head(root)==argv[1] and live.ROLE not in os.environ and not (root/authority.SEAL).exists(),'STATIC_CLI')
        require_unused_route(root)
        _,_,_,proof,*_=compose(root,argv[1])
        require_unused_route(root)
        print(live.canonical(proof).decode(),flush=True);return
    auth=authority.authorize(root)
    if role=='outer':
        req(len(argv)==2 and head(root)==argv[1] and live.ROLE not in os.environ and live.BOOT_ROLE not in os.environ and 'R4_NDC1_LAUNCHER_PID' not in os.environ and not any(k in os.environ for k in OUTER_FDS),'OUTER_CLI')
        return outer(root,auth)
    req(len(argv)==1,'CHILD_CLI')
    if role=='supervisor':return supervisor(root,auth)
    req(role in ('focused','producer','reader') and os.environ.get(live.ROLE)==role and os.environ.get(live.BOOT_ROLE)==BOOT and read_json(root/OUT/'attempt.json')==attempt(root,auth),'CHILD_ADMISSION')
    parent_death()
    if role=='focused':return focused(root)
    if role=='producer':return producer(root,auth)
    write_record(root/OUT,'reader.decision.json',read_complete(root,auth))


if __name__=='__main__':
    from . import scphc_r4_ndc_runtime as canonical_module
    canonical_module.main(sys.argv[1:])
