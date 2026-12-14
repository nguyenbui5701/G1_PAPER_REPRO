"""R3 diagnostic admission and independent journal boundary.

CUDA remains held unless a distinct exact static seal and Owner-only grant
are published. R2 source is reused, never its consumed authority.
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
SEAL = 'docs/research_rules/LF1_R4_DIAGNOSTIC_R3_STATIC_SEAL.json'
GRANT = 'docs/research_rules/LF1_R4_DIAGNOSTIC_R3_OWNER_ONCE.json'
STATIC_PREFIX = 'lf1_r4_r3_integrated_static_'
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
    """Injected bounded orchestration; only the enclosing worker may dispatch."""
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

def read_prefix(out,p,validate,*,complete,include_reports=False):
    """Fresh independent prefix replay. Pending evidence never receives END."""
    from .lf1_r3_archive import regular,stream
    require_held_plan(p);need(type(complete) is bool and type(include_reports) is bool,'R3 review mode')
    out=directory(out);names={q.name for q in out.iterdir()}
    ledger=b.HeldLedger();reports=[];receipts=[];pending=None
    details=[];detail_bytes=0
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
        report_raw=b.canon(report)
        reports.append(b.sha(report_raw));receipts.append(receipt)
        if include_reports:
            detail_bytes+=len(report_raw)
            need(detail_bytes<=MANIFEST_CAP,'R3 independent report detail bound')
            details.append(report)
        names.remove(leaf);names.remove(end)
    need(not names,'R3 noncontiguous prefix')
    if complete:need(ledger.completed==49 and ledger.pending is None,'R3 incomplete prefix')
    counts=ledger.receipt() if complete else ledger.stop()
    result=dict(counts=counts,packet_receipts_sha256=b.sha(b.canon(receipts)),
        independent_reports_sha256=b.sha(b.canon(reports)),pending_packet=pending,
        journal_completed_controls=ledger.completed,actual_completion=None,actual_dispatch_proven=False,
        historical_batch_parity_verified=False,scientific_acceptance=False,
        retry_allowed=False,runtime_authorized=False)
    if include_reports:result['control_reports']=details
    return result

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

def static_review(root,log,p):
    """Independent held receipt review: reuse the tracked test identity reader."""
    import re
    from .lf1_p1_transaction import gradient_test_inventory
    from . import native_qualification as nq
    require_held_plan(p)
    need(type(log) is bytes and 0<len(log)<=MANIFEST_CAP,'R3 static log bound')
    lines=log.decode('utf-8').splitlines()
    terminal=['STATUS=COMPLETE_HELD_R3_INTEGRATED_STATIC_ONLY',
              'ZERO_NEW_NATIVE=1 ZERO_NEW_RESET=1 ZERO_ACTOR_CALL=1 ZERO_FIT=1 ZERO_PPO_SGD=1',
              'BODY_RC=0 TEE_RC=0']
    need(lines[-3:]==terminal and all(lines.count(x)==1 for x in terminal)
         and lines.count('SOURCE_HEAD='+p['source']+' SOURCE_TREE='+p['tree'])==1
         and lines.count('R3_FULL_STATIC_CPU_BACKEND_PASS')==1
         and lines.count('R3_FULL_STATIC_HELD_ONLY')==1,'R3 static terminal/source')
    def one(tag,allow_empty=False):
        rows=[line[len(tag):] for line in lines if line.startswith(tag)]
        if allow_empty:rows=[raw for raw in rows if raw!='{}']
        need(len(rows)==1,'R3 static marker '+tag)
        v=json.loads(rows[0])
        need(type(v) is dict and b.canon(v)==rows[0].encode(),'R3 static canonical marker '+tag)
        return v
    host=one('R3_FINAL_HELD_HOST ',True)
    need(host['plan']==p and host['plan_sha256']==require_held_plan(p)
         and host['historical_controls']==49 and host['restored_lanes']==[4,5,7]
         and host['interface']['sha256']==INTERFACE_SHA
         and host['retention']['r1_consumed'] is True and host['retention']['r2_consumed'] is True
         and host['retention']['original_r2_actual_completion'] is None
         and all(host[k] is False for k in ('actual_native_parity','runtime_authorized',
                  'resource_admission_complete','seed_registry_admission_complete')),
         'R3 static host evidence')
    boundary=one('R3_ACCEPTED_BOUNDARY ',True)
    need(boundary==dict(bytes=BOUNDARY_BYTES,sha256=BOUNDARY_SHA,source=BOUNDARY_HEAD,
         tree=BOUNDARY_TREE,tests=6,runtime_authorized=False),'R3 static boundary')
    roles=project_roles(Path(old.__file__).read_bytes())
    need(one('R3_REUSED_ROLE_PROJECTIONS ',True)=={k:b.sha(v.encode()) for k,v in roles.items()},
         'R3 static role projections')
    count=gradient_test_inventory(root,log)
    need(count>0 and lines.count('R3_INTEGRATED_EXPECTED '+str(count))==1
         and sum(bool(re.fullmatch(r'Ran '+str(count)+r' tests? in [0-9.]+s',x)) for x in lines)==1
         and lines.count('OK')==1,'R3 static test completion')
    need(one('LF0_STATIC_ADMISSION_PASS ')==dict(source_head=p['source'],source_tree=p['tree'],
         contract_sha256=old.CONTRACT_SHA,focused_count=count),'R3 static R15 identity')
    seed=one('LF0_HISTORICAL_SEED_RECEIPT ')
    need(seed['disjoint'] is True and seed['candidate_count']==22 and seed['excluded_count']==159
         and seed['raw_source_count']==3802 and seed['verified_source_count']+len(seed['missing_historical_sources'])==3802
         and set(seed['missing_historical_sources'])<=nq.MISSING_HISTORICAL_ALLOWANCE
         and len(seed['missing_historical_sources'])==len(set(seed['missing_historical_sources']))
         and seed['excluded_sha256']==nq.SEED_REVIEW_FLOOR_SHA
         and seed['missing_historical_policy']=='LF0_R3_EXACT_ABSENCE_ONLY_35'
         and seed['complete_registry_approved'] is False and seed['runtime_authorized'] is False,
         'R3 static historical seed receipt')
    archived=one('LF0_R15_ARCHIVED_CPU_REPLAY ')
    need(set(archived)=={'N4','N5'},'R3 static archived inventory')
    for name,n in [('N4',512),('N5',262144)]:
        row=archived[name]
        need(row['rows']==n and row['pass'] is True and row['invalid_flat_ids']==[]
             and row['action_domain'] is True and 0<=row['action_max_error']<=1e-6,
             'R3 static archived action')
        for key in ('independent','matched','stacked'):
            v=row[key]
            need(v['violations']==v['nonfinite']==0 and v['first_failures']==[]
                 and 0<=v['max_error']<=1e-4,'R3 static archived density')
    return dict(source=p['source'],tree=p['tree'],tests=count,log_bytes=len(log),
                log_sha256=b.sha(log),seed_receipt_sha256=b.sha(b.canon(seed)),
                archived_behavior_rows=262656,runtime_authorized=False)


def seal_body(p,capture,static):
    """Prospective exact seal payload, never a runtime grant."""
    import re
    from .lf1_p0 import digest
    require_held_plan(p)
    need(type(capture) is str and re.fullmatch(STATIC_PREFIX+p['source'][:12]+r'_[A-Za-z0-9]{8}\.txt',capture),
         'R3 static capture name')
    need(type(static) is dict and set(static)=={'source','tree','tests','log_bytes','log_sha256',
         'archived_behavior_rows','seed_receipt_sha256','runtime_authorized'} and static['source']==p['source']
         and static['tree']==p['tree'] and type(static['tests']) is int and static['tests']>0
         and type(static['log_bytes']) is int and 0<static['log_bytes']<=MANIFEST_CAP
         and digest(static['log_sha256']) and digest(static['seed_receipt_sha256'])
         and static['archived_behavior_rows']==262656
         and static['runtime_authorized'] is False,'R3 static receipt')
    return dict(schema='LF1_R4_DIAGNOSTIC_R3_STATIC_SEAL_1',plan=p,capture=capture,
                static=static,runtime_authorized=False)


def grant_body(seal_commit,seal):
    """Prospective one-use diagnostic grant; only the Owner may approve issuance."""
    from .lf1_p0 import digest
    need(digest(seal_commit,40) and seal==seal_body(seal['plan'],seal['capture'],seal['static']),
         'R3 canonical seal')
    p=seal['plan']
    return dict(schema='LF1_R4_DIAGNOSTIC_R3_OWNER_ONCE_1',seal_commit=seal_commit,
                seal_sha256=b.sha(b.canon(seal)),plan_sha256=require_held_plan(p),
                scope='SERIAL_JIT_ARCHIVED_TARGETS_SAME_SOLVE',
                controls=p['controls'],integrations=p['integrations'],forwards=p['forwards'],
                solver_records=p['solver_records'],iteration_cap=p['iteration_cap'],
                search_point_cap=p['search_point_cap'],templates=1,model_constructions=1,
                resets=0,actor_calls=0,optimizer_updates=0,retry_allowed=False,
                historical_mismatch_policy=p['historical_mismatch_policy'],
                full_batch_replay_authorized=False,production_authorized=False)


def local_admission(root):
    """Read-only exact Git chain and retained static log; no process authorization."""
    from . import native_qualification as nq,lf1_p1_transaction as t
    root=Path(root).resolve()
    try:
        seal=nq.exact_json(t._stop_log_bytes(nq.seed_source_path(root,SEAL)))
        grant=nq.exact_json(t._stop_log_bytes(nq.seed_source_path(root,GRANT)))
    except (FileNotFoundError,ValueError) as exc:
        raise RuntimeError('R3 HELD: distinct static seal and Owner grant required') from exc
    need(root==Path.cwd()==Path(__file__).resolve().parents[2],'R3 authority checkout')
    def git(*args):return nq.git(root,*args)
    def rev(name):return git('rev-parse','--verify',name).decode().strip()
    need(git('symbolic-ref','--short','HEAD').decode().strip()==nq.BRANCH
         and not git('status','--porcelain','--untracked-files=no'),'R3 authority clean branch')
    head=rev('HEAD');seal_commit=rev('HEAD^')
    p=seal['plan']
    need(seal==seal_body(p,seal['capture'],seal['static'])
         and grant==grant_body(seal_commit,seal),'R3 canonical Owner authority')
    need(rev(p['source']+'^{tree}')==p['tree'] and rev(head+':G1_RESEARCH_RULES.md')==nq.ROOT_BLOB,
         'R3 authority source tree/root ABI')
    for parent,child,path,value in ((p['source'],seal_commit,SEAL,seal),(seal_commit,head,GRANT,grant)):
        old.verify_git_edge(git,parent,child,path,value)
    log=t._stop_log_bytes(Path.home()/seal['capture'])
    need(static_review(root,log,p)==seal['static'],'R3 independent static review')
    return dict(head=head,archive=p['archive'],plan=p,seal_commit=seal_commit,
                seal_sha256=b.sha(b.canon(seal)),grant_sha256=b.sha(b.canon(grant)),
                plan_sha256=require_held_plan(p),seed_receipt_sha256=seal['static']['seed_receipt_sha256'],
                owner_chain_verified=True,production_authorized=False)


def require_grant():
    from . import lf1_p1_transaction as t
    grant=local_admission(Path.cwd())
    try:
        t._gradient_cmdline(os.getpid(),_argv('supervise'))
    except (OSError,ValueError):
        t._gradient_cmdline(os.getpid(),_argv('worker'))
        t._gradient_cmdline(os.getppid(),_argv('supervise'))
        need(os.getppid()>1 and os.getsid(0)==os.getpid(),'R3 worker session')
    return grant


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


def review_pending(out,p,validate,*,retain_stop=False):
    """Replay the prefix once; optionally retain invalid/missing STOP measurement.

    Caller must establish process quiescence separately. No pending packet
    receives acceptance, END, retry, or actual dispatch credit.
    """
    need(type(retain_stop) is bool,'R3 pending review mode')
    result=read_prefix(out,p,validate,complete=False,include_reports=True)
    pending=result['pending_packet']
    report=None;error=None
    try:
        need(pending is not None,'R3 no pending packet')
        i=result['counts']['completed_controls']
        receipt={k:pending[k] for k in ('bytes','sha256')}
        candidate=validate(i,read_packet(Path(out)/('%02d.leaf'%i),receipt,CAP))
        need(candidate['measurement_valid'] is True and candidate['scientific_acceptance'] is False
             and candidate['runtime_authorized'] is False,'R3 pending measurement classification')
        report=candidate
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        if not retain_stop:raise
        if pending is not None:error=type(exc).__name__+': '+str(exc)[:512]
    return dict(prefix=result,pending_report=report,pending_error=error,accepted=False,
                quiescence_verified=False,actual_completion=None,
                scientific_acceptance=False,runtime_authorized=False)


# R3 integration reuses the consumed R2 implementation as a pinned source
# template, never its authorization, namespace or executable entrypoint.
R2_RUNTIME_BLOB = '8abc061882c486a545939c44f0f0aba788ba2f44'
BOUNDARY_SHA = 'f338e51c07998af6a13ffb72abbf59e8134af7b6c8125d7c1dfc48b0fdbd3015'
BOUNDARY_BYTES = 5488
BOUNDARY_HEAD = 'e1126a4faad62782f1dda30755180b4ef3efe0d5'
BOUNDARY_TREE = '3c9a92681a8d3f501028169b8559ff656992fac3'
EXIT_FILES = tuple(old.EXIT_FILES)+('warnings.json','seed.json')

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

# Owner-approved v2.4.7 scope: consumed rollout R2, not diagnostic R2.
R2_UNAVAILABLE_OUTER={
    'supervisor.log':(8799,'de0b69b2def030504f67f89bc4f576f6176aa4b9dc3f9385e309aed9dd05546e'),
    'outer.log':(9730,'a574679565f8b39fef061e932734c9ada7a7e81377d691c607c232023c9a62bf'),
    'outer.receipt.json':(613,'b7f0f69b7ad5e78998789666acedb34c33fdc4e3741f9d13fcf45ca95b0a90b4'),
}
R2_PARTIAL_ZIP=(4501,'4819966c432e27bbd77310c767d285c617ce2b5a3279e81b44140586e34ecbd1')
R2_UNAVAILABLE_DISPOSITION='R2_BINARY_UNAVAILABLE_RETAINED_METADATA_NO_HISTORICAL_REPLAY'

def prior_seed_metadata(root,*,r2_unavailable=False):
    """Exact metadata bridge; explicit v2.4.7 held CPU availability scope only."""
    import hashlib
    from .lf1_r3_archive import (R2Archive,safe_path,regular,OUT,SLOT,MARKERS,
                                 MANIFEST_SHA,LEAVES,CAP,parse_manifest,stream)
    from . import lf1_r4_r2_stop_forensics as stopped
    need(type(r2_unavailable) is bool,'R2 availability scope')
    root=Path(root).resolve()
    r.prior_retention(root)
    if not r2_unavailable:
        with R2Archive(root) as arc:
            arc.verify()
            extra=arc.seed_metadata()
    else:
        # A consumed reservation may survive deletion of its archived leaves.
        # Its existence alone proves neither completeness nor original identity.
        slot=safe_path(root,SLOT)
        manifest_path=safe_path(root,OUT+'.SHA256SUMS')
        if slot.exists():
            need(slot.is_dir() and manifest_path.is_file(),
                 'R2 slot present: original pinned SHA256SUMS sidecar required')
        archive=safe_path(root,OUT+'.zip')
        if archive.exists():
            size,digest=R2_PARTIAL_ZIP
            read_packet(archive,dict(bytes=size,sha256=digest),size)
        outer={}
        for name,(size,digest) in R2_UNAVAILABLE_OUTER.items():
            path=OUT+'/'+name
            outer[name]=read_packet(safe_path(root,path),dict(bytes=size,sha256=digest),size)
        receipt=json.loads(outer['outer.receipt.json'])
        need(receipt['status']=='STOP' and receipt['retry_allowed'] is False and
             receipt['actual_completion_verified'] is False and
             receipt['production_admission'] is False and receipt['optimizer_updates']==0 and
             receipt['outer_log']==dict(bytes=len(outer['outer.log']),sha256=b.sha(outer['outer.log'])),
             'R2 surviving STOP receipt')
        extra={OUT+'/outer.receipt.json':outer['outer.receipt.json']}
        for path,blob in MARKERS.items():
            with regular(safe_path(root,path)) as (f,st):
                need(0<st.st_size<=65536,'R2 marker bound')
                raw=f.read()
            need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==blob,
                 'R2 marker blob')
            extra[path]=raw
        need(len(extra)==3,'R2 available metadata inventory')
        present=[];missing=[];manifest_verified=False
        if slot.exists() or manifest_path.exists():
            # Authenticate the original 59-member manifest, not a newly
            # generated checksum list. No need for the lost ZIP/leaf bytes.
            with regular(manifest_path) as (f,st):
                need(0<st.st_size<=65536,'R2 original manifest bound')
                raw=f.read(65537)
            need(b.sha(raw)==MANIFEST_SHA,'R2 original manifest digest')
            pins=parse_manifest(raw)
            need(len(pins)==59 and {n for n in pins if n.endswith('.leaf')}==LEAVES
                 and len([n for n in pins if n.endswith('.json')])==12,
                 'R2 original manifest inventory')
            manifest_verified=True
            actual=set()
            for prefix,base in (('outer',OUT),('slot',SLOT)):
                directory=safe_path(root,base)
                if not directory.exists():continue
                need(directory.is_dir(),'R2 retained directory type')
                for path in directory.rglob('*'):
                    need(not path.is_symlink(),'R2 retained symlink')
                    if path.is_file():actual.add(prefix+'/'+path.relative_to(directory).as_posix())
                    else:need(path.is_dir(),'R2 retained nonregular')
            need(actual<=set(pins),'R2 retained member inventory drift')
            for member,digest in sorted(pins.items()):
                prefix,name=member.split('/',1)
                local=(OUT if prefix=='outer' else SLOT)+'/'+name
                path=safe_path(root,local)
                if member not in actual:
                    missing.append(member);continue
                cap=1073741824 if member=='slot/candidate/before.leaf' else CAP
                with regular(path) as (f,st):
                    need(0<=st.st_size<=cap,'R2 retained member bound '+member)
                    if member.endswith('.json'):
                        need(st.st_size>0,'R2 retained metadata empty '+member)
                        value=f.read(st.st_size+1)
                        need(len(value)==st.st_size and b.sha(value)==digest,
                             'R2 retained metadata digest '+member)
                        if local in extra:need(extra[local]==value,'R2 retained outer digest')
                        else:extra[local]=value
                    else:
                        need(stream(f,cap)==(st.st_size,digest),'R2 retained member digest '+member)
                present.append(member)
            need(len(present)+len(missing)==59,'R2 retained member accounting')
        print('LF1_R2_AVAILABILITY '+b.canon(dict(disposition=R2_UNAVAILABLE_DISPOSITION,
              surviving_outer_files=3,verified_metadata=len(extra),partial_zip_present=archive.exists(),
              original_manifest_verified=manifest_verified,present_members=present,missing_members=missing,
              historical_replay_verified=False,retry_allowed=False,runtime_authorized=False)).decode(),flush=True)
    # This exact held plan is metadata, not a historical seed source.
    # Reuse the existing plan verifier; do not exclude arbitrary JSON.
    from .lf1_r4_euler_attribution import verify_plan,PLAN_SHA
    name='research/locomotion_foundation/lf1_r4_historical_plan.json'
    plan_raw=read_packet(safe_path(root,name),dict(bytes=1659,sha256=PLAN_SHA),8192)
    verify_plan(plan_raw)
    groups=[{name:plan_raw},old.prior_stop_metadata(root),{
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
            ("scope='SERIAL_DIAGNOSTIC_SETUP'","scope='SERIAL_DIAGNOSTIC_SETUP_R3'"),
            ("    directory(slot)\n","    directory(slot)\n    need(b.sha(t._stop_log_bytes(slot/'seed.json'))==grant['seed_receipt_sha256'],'R3 worker seed receipt')\n")]),
        'supervisor':extract('supervise',[
            ('t.gradient_dependency_inventory(root)','t.gradient_dependency_inventory(root)\n    storage_preflight(root)\n    seed=seed_preflight(root,c,grant)'),
            ("t._exclusive_directory(slot)\n","t._exclusive_directory(slot)\n    _save(slot/'seed.json',seed)\n"),
            ("read_stop_prefix(slot/'controls')","read_stop_prefix(slot/'controls',grant['plan'])"),
            ('R4_DIAGNOSTIC_EXIT_RECEIPT','R3_DIAGNOSTIC_EXIT_RECEIPT')]),
        'stop_prefix':extract('read_stop_prefix',[
            ('def read_stop_prefix(out):','def read_stop_prefix(out,p):'),
            ("_event(ledger,i,'begin')","_event(p,ledger,i,'begin')"),
            ("_event(ledger,i,'end',artifact)","_event(p,ledger,i,'end',artifact)")]),
    }

def storage_preflight(root):
    """Respect frozen Owner-managed disk policy; retain per-file evidence caps."""
    directory(Path(root)/'m463_runs')
    res=old.proposal()['resources']
    need(res['free_reserve_bytes'] is None and res['attempt_bytes'] is None
         and 49*CAP<=res['artifact_bytes'] and MANIFEST_CAP<=res['log_bytes'],
         'R3 frozen resource policy')
    return dict(free_reserve_bytes=None,attempt_bytes=None,packet_bytes_cap=49*CAP,
                resource_admission_complete=False,runtime_authorized=False)


def seed_preflight(root,c,authority):
    """Run once before exclusive slot creation; authenticate new exact metadata."""
    from . import native_qualification as nq,lf1_p1_transaction as t
    from .lf1_seed_scope import verify_lf1_seeds
    extra=prior_seed_metadata(root)
    for path,key in ((SEAL,'seal_sha256'),(GRANT,'grant_sha256')):
        raw=t._stop_log_bytes(nq.seed_source_path(root,path))
        need(path not in extra and b.sha(raw)==authority[key],'R3 authority seed metadata')
        extra[path]=raw
    seed=verify_lf1_seeds(root,c,extra=extra)
    need(b.sha(b.canon(seed))==authority['seed_receipt_sha256'],'R3 static/native seed receipt drift')
    return seed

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
        warning_scope=warning_scope,storage_preflight=storage_preflight,seed_preflight=seed_preflight,
        _event=_event)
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

    Keep JAX unimported until ArrayBindingTest.setUpClass owns the pinned CPU
    bootstrap. No native dispatch, optimizer update or seal creation.
    """
    from . import native_qualification as nq
    from .lf1_seed_scope import _r15_function,verify_lf1_seeds
    from .source_inventory import inventory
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
        # R15's first array test owns the initial JAX import and NVCC shim.
        need(not any(k.split('.')[0] in FORBIDDEN for k in sys.modules),'R3 integrated pre-test native import')
        return seed
    _r15_function(nq.static_admission,verify_seeds=verify)(root)
    import jax,jaxlib
    need(jax.__version__==jaxlib.__version__=='0.4.35' and jax.default_backend()=='cpu'
         and all(d.platform=='cpu' for d in jax.devices()),'R3 static CPU backend')
    print('R3_FULL_STATIC_CPU_BACKEND_PASS',flush=True)
    print('R3_FULL_STATIC_HELD_ONLY',flush=True)


def review_candidate(root,p,receipt):
    """CPU independent successful-prefix replay, using existing monitor reader.

    Verify the distinct R3 chain and process artifacts without claiming
    batch parity, instantaneous peak memory, or scientific acceptance.
    """
    from . import native_qualification as nq,lf1_p1_transaction as t
    from .lf1_p1_chain import manifest
    root=Path(root).resolve()
    require_held_plan(p)
    authority=local_admission(root)
    need(authority['plan']==p,'R3 candidate authority plan')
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
         and claim['grant']==authority and type(claim['pid']) is int and claim['pid']>1
         and set(worker)=={'dispatch','pid'} and type(worker['pid']) is int and worker['pid']>1
         and worker['dispatch']==ex['monitor/dispatch.json']
         and nq.exact_json(raw['monitor/dispatch.json'])['supervisor_pid']==claim['pid'],
         'R3 process binding')
    need(b.sha(raw['seed.json'])==authority['seed_receipt_sha256'],'R3 reader seed receipt')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    monitor=t.read_gradient_monitor(slot/'monitor',_argv('worker'),c,
                                   ex['monitor/dispatch.json'],ex['monitor/child_result.json'])
    inputs=b.prepare_inputs(root,p['archive']);old.historical_check(inputs)
    need(raw['model.begin']==b.canon(dict(model_constructions=1,scope='SERIAL_DIAGNOSTIC_SETUP_R3',
                                         runtime_authorized=False)),'R3 model reservation')
    old.inspect_binding(nq.exact_json(raw['binding.json']),inputs)
    need(raw['setup.begin']==b.canon(dict(template=1,physics_forward=0,reset=0)),'R3 template reservation')
    metadata=nq.exact_json(raw['setup.json'])
    evidence=read_prefix(slot/'controls',p,validator(inputs,c,metadata),complete=True,include_reports=True)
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
                owner_authority_chain_verified=True,actual_completion=None,
                scientific_acceptance=False,runtime_authorized=False)


def review_stop(root,p):
    """Independent quiescent STOP review. Pending measurement is never accepted."""
    from . import native_qualification as nq,lf1_p1_transaction as t
    root=Path(root).resolve()
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'LF0_NATIVE_ROLE' not in os.environ,'R3 CPU STOP reader')
    authority=local_admission(root)
    need(authority['plan']==p,'R3 STOP authority plan')
    slot=directory(directory(root/'m463_runs')/SLOT)
    need(not (slot/'exit.json').exists() and not (slot/'exit.json').is_symlink(),'R3 STOP with exit')
    claim=_load(slot/'claim.json')
    need(set(claim)=={'proposal','grant','pid'} and claim['proposal']==p and claim['grant']==authority
         and type(claim['pid']) is int and claim['pid']>1,'R3 STOP claim')
    need(b.sha(t._stop_log_bytes(slot/'seed.json'))==authority['seed_receipt_sha256'],'R3 STOP seed receipt')
    stop=_load(slot/'stop.json')
    mon=directory(slot/'monitor')
    child=_load(mon/'child_result.json')
    need(set(stop)=={'child','diagnostic','prefix','prefix_error','actual_completion','retry_allowed'}
         and stop['actual_completion'] is None and stop['retry_allowed'] is False
         and stop['child']==child and child['schema']=='LF1_HELD_CHILD_RESULT_2'
         and child['committed'] is False and child['runtime_authorized'] is False
         and child['status']=='STOP','R3 STOP child')
    dispatch=t._stop_log_bytes(mon/'dispatch.json')
    need(dispatch==b.canon(dict(schema='LF1_HELD_CHILD_1',supervisor_pid=claim['pid'],
         argv_sha256=b.sha(b.canon(_argv('worker'))),runtime_authorized=False)),'R3 STOP dispatch')
    need(set(child['artifacts'])<={'worker.log','resource.jsonl'}
         and {q.name for q in mon.iterdir()}==set(child['artifacts'])|{'dispatch.json','child_result.json'},
         'R3 STOP monitor inventory')
    for name,receipt in child['artifacts'].items():
        raw=t._stop_log_bytes(mon/name)
        need(receipt==dict(bytes=len(raw),sha256=b.sha(raw)),'R3 STOP monitor digest')
    result=dict(owner_authority_chain_verified=True,child=child,measurement=None,
                pending_error=None,actual_completion=None,actual_dispatch_proven=False,
                retry_allowed=False,scientific_acceptance=False,runtime_authorized=False)
    if child['group_quiescent'] is not True:return result
    if not (slot/'controls').exists():return result
    worker=_load(slot/'worker_once.json')
    need(set(worker)=={'pid','dispatch'} and type(worker['pid']) is int and worker['pid']>1
         and worker['dispatch']==b.sha(dispatch),'R3 STOP worker binding')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    inputs=b.prepare_inputs(root,p['archive']);old.historical_check(inputs)
    need(t._stop_log_bytes(slot/'model.begin')==b.canon(dict(model_constructions=1,
         scope='SERIAL_DIAGNOSTIC_SETUP_R3',runtime_authorized=False)),'R3 STOP model reservation')
    old.inspect_binding(_load(slot/'binding.json'),inputs)
    need(t._stop_log_bytes(slot/'setup.begin')==b.canon(dict(template=1,physics_forward=0,reset=0)),
         'R3 STOP template reservation')
    metadata=_load(slot/'setup.json')
    out=directory(slot/'controls')
    measurement=review_pending(out,p,validator(inputs,c,metadata),retain_stop=True)
    prefix=measurement['prefix']
    if stop['prefix'] is not None:
        producer=stop['prefix']
        need(b.canon(producer['counts'])==b.canon(prefix['counts'])
             and producer['completed_packet_receipts_sha256']==prefix['packet_receipts_sha256']
             and producer['pending_packet']==prefix['pending_packet'],'R3 STOP producer/reader prefix')
    result['measurement']=measurement
    result['pending_error']=measurement['pending_error']
    return result
