"""R3 held admission and independent journal boundary. No executable native role.

The CUDA role wrappers are hard-held. The consumed R2 runtime is reused
as immutable source for private bindings, never for its authorization.
"""
import os
import sys
import json
from pathlib import Path
from . import lf1_r4_diagnostic_binding as b
from . import lf1_r4_diagnostic_runtime as old
from . import lf1_r4_r3_held as r
from .lf1_r4_solver_witness import need
from .lf1_p1_chain import directory, write_packet, read_packet, MANIFEST_CAP

INTERFACE_HEAD = 'dbeaa3feca6357868dfe361303b72fbdd417cc7f'
INTERFACE_TREE = 'b1d25842e7233c10cfc1117e27cdd0f4997e0afc'
INTERFACE_SHA = 'fc405b8953c442f35225be81143d20cc064cf6e15d485230e320f1dcc1d1e5a5'
INTERFACE_BYTES = 10574
SLOT = 'lf1_r4_historical_r3_' + old.PRIOR_STOP_SHA
CAP = r.PACKET_CAP
FORBIDDEN = {'jax','jaxlib','mujoco','mujoco_playground','brax','optax','flax'}

def interface_receipt(raw):
    need(type(raw) is bytes and len(raw)==INTERFACE_BYTES and b.sha(raw)==INTERFACE_SHA,
         'R3 actual CPU receipt identity')
    lines=raw.decode('utf-8').splitlines()
    markers=['SOURCE_HEAD='+INTERFACE_HEAD+' SOURCE_TREE='+INTERFACE_TREE,
             'R3_HOST_PREFLIGHT_EXACT_20_PASS','Ran 33 tests in 0.850s','OK',
             'R3_FOCUSED_CPU_EXACT_33_PASS']+[
             'R3_PROJECTION_COMPILE_PASS '+k for k in ('solver','adapter','forward')]
    need(all(lines.count(s)==1 for s in markers),'R3 CPU receipt markers')
    need(lines[-3:]==['STATUS=COMPLETE_HELD_R3_INTEGRATED_INTERFACE_ONLY',
         'ZERO_NEW_NATIVE=1 ZERO_NEW_RESET=1 ZERO_ACTOR_CALL=1 ZERO_FIT=1 ZERO_PPO_SGD=1',
         'BODY_RC=0 TEE_RC=0'],'R3 CPU terminal')
    return dict(bytes=len(raw),sha256=b.sha(raw),source=INTERFACE_HEAD,tree=INTERFACE_TREE,
                tests=33,runtime_authorized=False)

def plan(source,tree,archive=None):
    from .lf1_p0 import digest
    need(digest(source,40) and digest(tree,40),'R3 source identity')
    need(archive is None or (type(archive) is str and Path(archive).is_absolute()
         and str(Path(archive))==archive and '..' not in Path(archive).parts),'R3 archive path')
    return dict(schema='LF1_R4_R3_HELD_ADMISSION_1',source=source,tree=tree,archive=archive,
        interface_sha256=INTERFACE_SHA,old_proposal_sha256=old.ACCEPTED_PROPOSAL_SHA,
        slot=SLOT,rows=[list(row) for row in b.ROWS],controls=49,integrations=490,
        forwards=539,solver_records=539,iteration_cap=1617,search_point_cap=11319,
        model_constructions=1,templates=1,resets=0,actor_calls=0,optimizer_updates=0,
        packet_cap=CAP,packet_bytes_cap=49*CAP,resources=old.proposal()['resources'],
        historical_mismatch_policy='STOP_RETAIN_UNACCEPTED_PACKET',retry_allowed=False,
        batch_context_parity_verified=False,scientific_acceptance=False,
        runtime_authorized=False,production_authorized=False)

def require_held_plan(p):
    need(type(p) is dict and p==plan(p['source'],p['tree'],p['archive']),'R3 held plan drift')
    return b.sha(b.canon(p))

def host_admission(root,raw,archive=None):
    """Actual host input/seed-context preflight; never creates a slot or seal."""
    from . import native_qualification as nq
    from .source_inventory import host_bootstrap_identity
    root=Path(root).resolve()
    need(root==Path.cwd()==Path(__file__).resolve().parents[2],'R3 checkout')
    need(not any(k.split('.')[0] in FORBIDDEN for k in sys.modules),'R3 host preimport')
    boot=host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    need(not boot['reasons'] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'R3 host CPU context')
    def git(*a):return nq.git(root,*a).decode().strip()
    need(git('symbolic-ref','--short','HEAD')==nq.BRANCH
         and not git('status','--porcelain','--untracked-files=no')
         and git('rev-parse','HEAD:G1_RESEARCH_RULES.md')==nq.ROOT_BLOB,'R3 clean root ABI')
    p=plan(git('rev-parse','HEAD'),git('rev-parse','HEAD^{tree}'),archive)
    interface=interface_receipt(raw)
    ret=r.prior_retention(root)
    inputs=b.prepare_inputs(root,archive);old.historical_check(inputs)
    need(len(inputs['selected_rows'])==49 and set(inputs['candidates'])=={4,5,7},'R3 historical scope')
    slot=root/'m463_runs'/SLOT
    need(not slot.exists() and not slot.is_symlink(),'R3 reservation already consumed')
    need(not any(k.split('.')[0] in FORBIDDEN for k in sys.modules),'R3 host native import')
    need(git('rev-parse','HEAD')==p['source'] and not git('status','--porcelain','--untracked-files=no'),
         'R3 host source drift')
    return dict(plan=p,plan_sha256=require_held_plan(p),interface=interface,retention=ret,
        historical_controls=49,restored_lanes=[4,5,7],resource_admission_complete=False,
        seed_registry_admission_complete=False,actual_native_parity=False,runtime_authorized=False)

def _event(p,ledger,i,phase,artifact=None):
    lane,tick=b.ROWS[i]
    counts=ledger.begin(lane,tick) if phase=='begin' else ledger.end(lane,tick)
    return dict(plan=require_held_plan(p),index=i,lane=lane,tick=tick,phase=phase,
                counts=counts,artifact=artifact)

def _save(path,value):
    return write_packet(path,b.canon(value),MANIFEST_CAP)

def _load(path):
    from .lf1_p1_transaction import _stop_log_bytes
    raw=_stop_log_bytes(path)
    need(0<len(raw)<=MANIFEST_CAP,'R3 journal bound')
    v=json.loads(raw)
    need(type(v) is dict and b.canon(v)==raw,'R3 canonical journal')
    return v

def _accept(report):
    need(type(report) is dict and report['measurement_valid'] is True
         and report['logical_solve_records']==11 and len(report['solver_reports'])==11,
         'R3 measurement/solve inventory')
    for k in ('scientific_acceptance','runtime_authorized','production_authorized'):
        need(report[k] is False,'R3 separated acceptance')
    hist=report['physical']['historical']
    need(hist['historical_gate'] in ('PASS','FAIL')
         and hist['historical_identity'] is (hist['historical_gate']=='PASS')
         and hist['batch_context_parity_verified'] is False,'R3 historical classification')
    need(hist['historical_gate']=='PASS','R3 historical identity FAIL; retain pending packet')

def execute_prefix(out,p,step,validate):
    """Injected held orchestration only; actual worker authority is not implemented."""
    require_held_plan(p)
    out=directory(out);need(not any(out.iterdir()),'R3 consumed prefix')
    ledger=b.HeldLedger()
    for i,(lane,tick) in enumerate(b.ROWS):
        stem=out/('%02d'%i)
        _save(stem.with_suffix('.begin'),_event(p,ledger,i,'begin'))
        raw=step(lane,tick)
        receipt=write_packet(stem.with_suffix('.leaf'),raw,CAP)
        report=validate(i,read_packet(stem.with_suffix('.leaf'),receipt,CAP))
        _accept(report)
        _save(stem.with_suffix('.end'),_event(p,ledger,i,'end',receipt))
    return ledger.receipt()

def read_prefix(out,p,validate,*,complete):
    """Fresh independent prefix replay. Pending evidence never receives END."""
    from .lf1_r3_archive import regular,stream
    require_held_plan(p);need(type(complete) is bool,'R3 review mode')
    out=directory(out);names={q.name for q in out.iterdir()}
    ledger=b.HeldLedger();reports=[];receipts=[];pending=None
    for i,_ in enumerate(b.ROWS):
        stem='%02d'%i;begin,leaf,end=(stem+'.'+k for k in ('begin','leaf','end'))
        if begin not in names:break
        need(b.canon(_load(out/begin))==b.canon(_event(p,ledger,i,'begin')),'R3 BEGIN identity')
        names.remove(begin)
        if end not in names:
            if leaf in names:
                with regular(out/leaf) as (f,st):
                    need(0<st.st_size<=CAP,'R3 pending packet bound')
                    n,sha=stream(f,CAP)
                    need(n==st.st_size,'R3 pending length')
                pending=dict(bytes=n,sha256=sha,validated=False)
                names.remove(leaf)
            break
        need(leaf in names,'R3 missing completed packet')
        event=_load(out/end);receipt=event['artifact']
        report=validate(i,read_packet(out/leaf,receipt,CAP));_accept(report)
        need(b.canon(event)==b.canon(_event(p,ledger,i,'end',receipt)),'R3 END identity')
        reports.append(b.sha(b.canon(report)));receipts.append(receipt)
        names.remove(leaf);names.remove(end)
    need(not names,'R3 noncontiguous prefix')
    if complete:need(ledger.completed==49 and ledger.pending is None,'R3 incomplete prefix')
    counts=ledger.receipt() if complete else ledger.stop()
    return dict(counts=counts,packet_receipts_sha256=b.sha(b.canon(receipts)),
        independent_reports_sha256=b.sha(b.canon(reports)),pending_packet=pending,
        journal_completed_controls=ledger.completed,actual_completion=None,actual_dispatch_proven=False,
        historical_batch_parity_verified=False,scientific_acceptance=False,
        retry_allowed=False,runtime_authorized=False)

def validator(inputs,contract,metadata):
    """Separate reader state; no simulator imports or shared producer summaries."""
    old.inspect_setup(metadata,inputs)
    previous={};next_index=0
    def validate(i,raw):
        nonlocal next_index
        need(i==next_index,'R3 reader order')
        lane,tick=b.ROWS[i]
        packet=r.decode_packet(raw)
        start={k:inputs['candidates'][lane]['.'+k] if tick==0 else previous[lane][k]
               for k in ('qpos','qvel')}
        report=r.read_control(packet,inputs['selected_rows'][i],lane,tick,start,
                              inputs['model'],contract['limits'],metadata)
        previous[lane]={k:packet['physics']['integrated_'+k].copy() for k in ('qpos','qvel')}
        next_index+=1
        return report
    return validate

def require_grant():
    raise RuntimeError('R3 HELD: distinct worker, parity, resource/seed admission and Owner grant required')


def bind_kernel(api,root):
    """Prepare a private same-solve kernel in an already-bound future worker.

    No model creation, forward, integration, reset or dispatch here.
    The caller still needs a distinct worker and authorization.
    """
    import numpy as np
    from .lf1_r4_solver_witness import STEPS,DT
    from .source_inventory import file_witness
    jax,jp,env,forward=(api[k] for k in ('jax','jp','env','forward'))
    solver=forward.solver
    model=env.mjx_model
    need(env.n_substeps==STEPS and env.lf0_raw_trace and model.nv==35
         and int(model.opt.cone)==0 and int(model.opt.solver)==2
         and int(model.opt.iterations)==3 and int(model.opt.ls_iterations)==5
         and int(model.opt.disableflags)==16384
         and np.float32(model.opt.timestep)==np.float32(DT),'R3 kernel model scope')
    from .model_binding import SPATIAL_FORCE_PINS
    package=Path(api['mj'].__file__).resolve().parent
    old.pinned_mjx_sources(package)
    need(Path(forward.__file__).resolve()==package/'mjx'/'_src'/'forward.py'
         and Path(solver.__file__).resolve()==package/'mjx'/'_src'/'solver.py','R3 module origins')
    for name,pin in SPATIAL_FORCE_PINS.items():
        need(file_witness(package/'mjx'/'_src'/(name+'.py'),pin)['status']=='MATCH','R3 dependency '+name)
    adapter=Path(root)/'research'/'locomotion_foundation'/'model_binding.py'
    need(api['solver_adapter']['mode']=='LF0_CPU_STYLE_NEWTON_SEARCH_V1'
         and api['solver_adapter']['process_local'] is True,'R3 live adapter receipt')
    live=solver._linesearch
    need(solver.solve.__globals__.get('_linesearch') is live
         and Path(live.__code__.co_filename).resolve()==adapter.resolve(),'R3 active adapter origin')
    projected=r.bind_held_forward(solver,forward,adapter.read_bytes(),
                                  Path(solver.__file__).read_bytes(),Path(forward.__file__).read_bytes(),
                                  jax,jp,live)
    def contact(d):
        c=d.contact
        return dict(geom=c.geom,dist=c.dist,margin=c.includemargin,
                    address=jp.asarray(c.efc_address),dim=jp.asarray(c.dim))
    def control(initial,target):
        return r.control_capture(jax.lax.scan,projected,forward.euler,api['support'].full_m,
                   env._lf0_physical_sample,contact,jp,model,initial,target)
    return jax.jit(control)


def review_pending(out,p,validate):
    """Read a retained pending packet without accepting it or changing journal.

    Caller must establish process quiescence separately. This function makes
    no claim that a live process has stopped or that native dispatch occurred.
    """
    result=read_prefix(out,p,validate,complete=False)
    pending=result['pending_packet']
    need(pending is not None,'R3 no pending packet')
    i=result['counts']['completed_controls']
    receipt={k:pending[k] for k in ('bytes','sha256')}
    report=validate(i,read_packet(Path(out)/('%02d.leaf'%i),receipt,CAP))
    need(report['measurement_valid'] is True and report['scientific_acceptance'] is False
         and report['runtime_authorized'] is False,'R3 pending measurement classification')
    return dict(prefix=result,pending_report=report,accepted=False,quiescence_verified=False,
                actual_completion=None,scientific_acceptance=False,runtime_authorized=False)


# R3 integration reuses the consumed R2 implementation as a pinned source
# template, never its authorization, namespace or executable entrypoint.
R2_RUNTIME_BLOB = '8abc061882c486a545939c44f0f0aba788ba2f44'
BOUNDARY_SHA = 'f338e51c07998af6a13ffb72abbf59e8134af7b6c8125d7c1dfc48b0fdbd3015'
BOUNDARY_BYTES = 5488
BOUNDARY_HEAD = 'e1126a4faad62782f1dda30755180b4ef3efe0d5'
BOUNDARY_TREE = '3c9a92681a8d3f501028169b8559ff656992fac3'
EXIT_FILES = tuple(old.EXIT_FILES)+('warnings.json',)

def boundary_receipt(raw):
    need(type(raw) is bytes and len(raw)==BOUNDARY_BYTES and b.sha(raw)==BOUNDARY_SHA,
         'R3 boundary receipt bytes')
    lines=raw.decode().splitlines()
    need(lines.count('SOURCE_HEAD='+BOUNDARY_HEAD+' SOURCE_TREE='+BOUNDARY_TREE)==1
         and lines.count('R3_RUNTIME_HELD_6_PASS')==1 and lines.count('OK')==1
         and lines.count('Ran 6 tests in 4.741s')==1 and lines[-3:]==[
          'STATUS=COMPLETE_HELD_R3_RUNTIME_BOUNDARY_ONLY',
          'ZERO_NEW_NATIVE=1 ZERO_NEW_RESET=1 ZERO_ACTOR_CALL=1 ZERO_FIT=1 ZERO_PPO_SGD=1',
          'BODY_RC=0 TEE_RC=0'],'R3 boundary receipt status')
    return dict(bytes=len(raw),sha256=b.sha(raw),source=BOUNDARY_HEAD,tree=BOUNDARY_TREE,
                tests=6,runtime_authorized=False)

def prior_seed_metadata(root):
    """Exact archive-aware metadata bridge, no wildcard exclusion."""
    from .lf1_r3_archive import R2Archive,safe_path
    from . import lf1_r4_r2_stop_forensics as stopped
    root=Path(root).resolve()
    r.prior_retention(root)
    with R2Archive(root) as arc:
        arc.verify()
        extra=arc.seed_metadata()
    groups=[old.prior_stop_metadata(root),{
        k:read_packet(safe_path(root,k),dict(bytes=size,sha256=digest),old.CAP)
        for k,(size,digest) in stopped.PINS.items() if k.endswith('.json')}]
    for group in groups:
        need(not set(extra)&set(group),'R3 prior seed metadata collision')
        extra.update(group)
    return extra

def project_roles(raw):
    """Exact R2 source projection, compile only; no execution or role grants.

    Reuse the prior process monitor, adapter install, template restoration and
    journal STOP accounting. Only R3-specific binding points are replaced.
    """
    import ast,hashlib
    need(type(raw) is bytes and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
         ==R2_RUNTIME_BLOB,'R3 R2 runtime source pin')
    src=raw.decode()
    nodes={n.name:n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef)}
    def extract(name,replacements):
        out=ast.get_source_segment(src,nodes[name])
        for before,after in replacements:
            need(out.count(before)==1,'R3 role projection anchor '+name)
            out=out.replace(before,after)
        compile(out,'<R3 '+name+'>','exec',dont_inherit=True)
        return out
    return {
        'controls':extract('_run_controls',[
            ('kernel=_control_kernel(api)','kernel=bind_kernel(api,Path.cwd())'),
            ('validate,summaries=_validator(inputs,c,metadata)',
             'validate=validator(inputs,c,metadata)\n    report_digests=[]\n    def checked(i,raw):\n        report=validate(i,raw)\n        report_digests.append(b.sha(b.canon(report)))\n        return report'),
            ("counts=execute_prefix(_exclusive_directory(slot/'controls'),step,validate)",
             "counts=execute_prefix(_exclusive_directory(slot/'controls'),active_plan(),step,checked)"),
            ('summary=summaries','reports_sha256=b.sha(b.canon(report_digests))')]),
        'worker':extract('worker',[
            ("with warnings.catch_warnings():\n        warnings.simplefilter('always')",
             "with warning_scope(slot):"),
            ("scope='SERIAL_DIAGNOSTIC_SETUP'","scope='SERIAL_DIAGNOSTIC_SETUP_R3'")]),
        'supervisor':extract('supervise',[
            ('t.gradient_dependency_inventory(root)','t.gradient_dependency_inventory(root)\n    storage_preflight(root)'),
            ('R4_DIAGNOSTIC_EXIT_RECEIPT','R3_DIAGNOSTIC_EXIT_RECEIPT')]),
        'stop_prefix':extract('read_stop_prefix',[]),
    }

def storage_preflight(root):
    """Conservative filesystem availability screen, not a new resource grant."""
    import shutil
    parent=directory(Path(root)/'m463_runs')
    # Existing packet cap and monitor/manifest caps. Keep 2 GiB free as a
    # proposed pre-dispatch reserve; never interpret this as approved budget.
    bound=49*CAP+2*MANIFEST_CAP+100*MANIFEST_CAP
    free=shutil.disk_usage(parent).free
    need(free>=bound+2*1024**3,'R3 proposed storage reserve')
    return dict(free_bytes=free,conservative_bound_bytes=bound,
                proposed_reserve_bytes=2*1024**3,resource_admission_complete=False)

def _argv(role):
    need(role in ('supervise','worker'),'R3 role')
    return [sys.executable,'-B','-c','from '+__name__+' import '+role+'; '+role+'()']

def _context():
    from . import native_qualification as nq
    root=Path.cwd()
    raw=(root/nq.CONTRACT).read_bytes()
    need(b.sha(raw)==old.CONTRACT_SHA and root==Path(__file__).resolve().parents[2],
         'R3 checkout/contract')
    parent=directory(root/'m463_runs')
    need(parent.resolve()==parent and 'LF0_NATIVE_ROLE' not in os.environ,'R3 isolated context')
    return root,nq.validate_contract(nq.exact_json(raw)),parent/SLOT

def active_plan():
    # Hard-held until separately reviewed exact seal/Owner chain is implemented.
    return require_grant()['plan']

def _proposal():
    return active_plan()

def warning_scope(slot):
    from contextlib import contextmanager
    @contextmanager
    def capture():
        witness=r.WarningWitness()
        try:
            with witness:yield
        finally:
            _save(Path(slot)/'warnings.json',witness.receipt())
    return capture()

def _private_roles():
    """Private, source-pinned bindings; never mutate the consumed R2 module."""
    roles=project_roles(Path(old.__file__).read_bytes())
    scope=dict(vars(old),__name__=__name__,__package__=__package__,
        require_grant=require_grant,proposal=_proposal,active_plan=active_plan,
        _argv=_argv,_context=_context,SLOT=SLOT,CAP=CAP,EXIT_FILES=EXIT_FILES,
        execute_prefix=execute_prefix,validator=validator,bind_kernel=bind_kernel,
        warning_scope=warning_scope,storage_preflight=storage_preflight,
        _event=lambda ledger,i,phase,artifact=None:_event(active_plan(),ledger,i,phase,artifact))
    for text in roles.values():exec(compile(text,'<R3 private role>','exec',dont_inherit=True),scope)
    return scope

def worker():
    require_grant()
    return _private_roles()['worker']()

def supervise():
    require_grant()
    return _private_roles()['supervise']()

def full_static(root,interface_raw,boundary_raw,archive=None):
    """One integrated CPU static route; preserve the original R15 test runner.

    Bootstrap JAX only after historical metadata/seed preflight in the exact
    runner. No native dispatch, optimizer update or seal creation.
    """
    from . import native_qualification as nq
    from .lf1_seed_scope import _r15_function,verify_lf1_seeds
    from .lf1_r4_cpu import read_pinned_shim
    from .source_inventory import inventory
    from types import ModuleType
    root=Path(root).resolve()
    accepted=boundary_receipt(boundary_raw)
    host=host_admission(root,interface_raw,archive)
    need(not inventory()['reasons'],'R3 installed dependencies')
    roles=project_roles(Path(old.__file__).read_bytes())
    print('R3_REUSED_ROLE_PROJECTIONS '+b.canon({k:b.sha(v.encode()) for k,v in roles.items()}).decode(),flush=True)
    print('R3_ACCEPTED_BOUNDARY '+b.canon(accepted).decode(),flush=True)
    print('R3_FINAL_HELD_HOST '+b.canon(host).decode(),flush=True)
    extra=prior_seed_metadata(root)
    def verify(path,c):
        seed=verify_lf1_seeds(path,c,extra=extra)
        # Apply the already SHA-pinned process-local compatibility shim after
        # all host-only checks, before the first test can import JAX.
        need(not any(k.split('.')[0] in ('jax','jaxlib') for k in sys.modules),'R3 fresh JAX test process')
        shim,raw=read_pinned_shim(root)
        module=ModuleType('lf1_r3_static_nvcc_compat')
        module.__file__=str(shim)
        exec(compile(raw,str(shim),'exec'),module.__dict__)
        receipt=module.apply()
        need(type(receipt) is dict and receipt.get('process_memory_only') is True,'R3 pinned NVCC receipt')
        print('R3_STATIC_NVCC_COMPAT '+b.canon(receipt).decode(),flush=True)
        return seed
    _r15_function(nq.static_admission,verify_seeds=verify)(root)
    import jax,jaxlib
    need(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu'
         and all(d.platform=='cpu' for d in jax.devices()),'R3 static CPU backend')
    print('R3_FULL_STATIC_CPU_BACKEND_PASS',flush=True)
    print('R3_FULL_STATIC_HELD_ONLY',flush=True)


def review_candidate(root,p,receipt):
    """CPU independent successful-prefix replay, using existing monitor reader.

    This is a measurement review only: no authority acceptance until the
    distinct R3 seal/grant and actual process receipts have been reviewed.
    """
    from . import native_qualification as nq,lf1_p1_transaction as t
    from .lf1_p1_chain import manifest
    root=Path(root).resolve()
    require_held_plan(p)
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'R3 CPU reader')
    slot=directory(directory(root/'m463_runs')/SLOT)
    need({q.name for q in slot.iterdir()}=={k.split('/')[0] for k in EXIT_FILES}|{'controls','exit.json'},
         'R3 exit inventory')
    ex=manifest(slot/'exit.json',receipt,MANIFEST_CAP)
    raw={k:t._stop_log_bytes(slot/k) for k in EXIT_FILES}
    need(ex=={k:b.sha(v) for k,v in raw.items()},'R3 exit digests')
    claim=nq.exact_json(raw['claim.json'])
    worker=nq.exact_json(raw['worker_once.json'])
    need(set(claim)=={'proposal','grant','pid'} and claim['proposal']==p
         and type(claim['pid']) is int and claim['pid']>1
         and set(worker)=={'dispatch','pid'} and type(worker['pid']) is int and worker['pid']>1
         and worker['dispatch']==ex['monitor/dispatch.json']
         and nq.exact_json(raw['monitor/dispatch.json'])['supervisor_pid']==claim['pid'],
         'R3 process binding')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    monitor=t.read_gradient_monitor(slot/'monitor',_argv('worker'),c,
                                   ex['monitor/dispatch.json'],ex['monitor/child_result.json'])
    inputs=b.prepare_inputs(root,p['archive']);old.historical_check(inputs)
    need(raw['model.begin']==b.canon(dict(model_constructions=1,scope='SERIAL_DIAGNOSTIC_SETUP_R3',
                                         runtime_authorized=False)),'R3 model reservation')
    old.inspect_binding(nq.exact_json(raw['binding.json']),inputs)
    need(raw['setup.begin']==b.canon(dict(template=1,physics_forward=0,reset=0)),'R3 template reservation')
    metadata=nq.exact_json(raw['setup.json'])
    evidence=read_prefix(slot/'controls',p,validator(inputs,c,metadata),complete=True)
    need(raw['candidate.json']==b.canon(dict(counts=evidence['counts'],
         reports_sha256=evidence['independent_reports_sha256'],setup_sha256=ex['setup.json'],
         batch_context_parity_verified=False,reachability_certified=False,
         runtime_authorized=False,production_authorized=False)),'R3 independent candidate replay')
    warning=nq.exact_json(raw['warnings.json'])
    need(warning['warning_count']==len(warning['warnings'])<=r.WarningWitness.CAP
         and warning['overflow_operand_verified'] is False
         and warning['warning_origin_verified'] is False
         and warning['runtime_authorized'] is False,'R3 warning receipt')
    return dict(evidence=evidence,monitor=monitor,warnings=warning,
                owner_authority_chain_verified=False,actual_completion=None,
                scientific_acceptance=False,runtime_authorized=False)
