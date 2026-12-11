"""Separate one-use LF1 native rollout admission, never production training.

No native imports at module load. Exact source/seal/grant edges, fixed namespace,
durable reservation, child process binding and independent CPU evidence review.
Repository markers are not human signatures; separate reviewed Owner GO required.
"""
import json
import os
import sys
from pathlib import Path
from contextlib import ExitStack, contextmanager
from . import lf1_p1_transaction as t
from . import native_qualification as nq
from .lf1_p0 import canonical, sha, need, digest, LF0_CONTRACT
from .lf1_p1_chain import directory, write_packet, read_packet, manifest, MANIFEST_CAP
from .lf1_seed_scope import verify_lf1_seeds, ROLLOUT_STOP_SLOT, ROLLOUT_STOP_OUT

SEAL='docs/research_rules/LF1_ROLLOUT_R2_STATIC_SEAL.json'
GRANT='docs/research_rules/LF1_ROLLOUT_R2_OWNER_ONCE.json'
R15_PRODUCER='b175d8b0a7425f09eeb187c709274c97f4ccd2e9700ad49f04af03b69c5b73e6'
R15_READER='3ab87406da6bad9e0fbe493d3c143f8c47052163787ee4767d3f0ccb4b0f0389'
GRADIENT_ARCHIVE='0a3ca2c93c030728e88034766e7994f1b798803a59419f44a75fad837b64985d'
STATIC_308_ARCHIVE='349d1d7e104968b7738f365f7c95e910b1d76432bcb3759cb866a6450db75b4b'
R1_ARCHIVE='6b1c6b8e7c51290969eb6ee32f9f24c02c6dc17aa7039e19e01e9bc8c0e60501'
R1_MANIFEST='1124b549c008f1e50d45d04b6866feac1994e8db38424a039e9a6ecf9c2fe7d9'
R1_GRANT='473243ffbed284927953af0505baf55479876842'
LINEAGE=sha(canonical(dict(domain='LF1/compact-rollout-admission/2',contract=LF0_CONTRACT,
                         seed=1534070408,prior_stop=R1_ARCHIVE)))
SLOT='lf1_rollout_admission_'+LINEAGE


def proposal():
    return dict(schema='LF1_ROLLOUT_R2_ADMISSION_GATES_1',contract=t.rollout_admission_contract(),
                prior_rollout_stop=R1_ARCHIVE,prior_rollout_manifest=R1_MANIFEST,prior_rollout_grant=R1_GRANT,
                prior_reservation_consumed=True,requalification_attempt=2,
                lineage=LINEAGE,r15_producer=R15_PRODUCER,r15_reader=R15_READER,
                prior_gradient_archive=GRADIENT_ARCHIVE,prior_static_archive=STATIC_308_ARCHIVE,
                model_binding='EXACT_R15_MODEL_COPY_CONFIG_ADAPTERS',
                gradient_disposition='POST_STOP_DIAGNOSTIC_PASS',
                independent_reader='COMPACT_NUMPY_CPU',retry_allowed=False,
                production_admission=False,runtime_authorized=False)


def read_small(path):
    return t._stop_log_bytes(path)


def receipt(raw):
    return dict(bytes=len(raw),sha256=sha(raw))


def save(path,obj):
    return write_packet(path,canonical(obj),MANIFEST_CAP)


def exact_doc(path):
    raw=read_small(path)
    return nq.exact_json(raw)


def plan(source,tree,static_receipt):
    need(digest(source,40) and digest(tree,40) and digest(static_receipt),'rollout plan identity')
    return dict(schema='LF1_ROLLOUT_R2_PLAN_1',lineage=LINEAGE,source=source,tree=tree,
                static_receipt=static_receipt,gates_sha256=sha(canonical(proposal())),
                runtime_authorized=False)


def claim(p):
    need(p==plan(p['source'],p['tree'],p['static_receipt']),'rollout plan drift')
    return dict(schema='LF1_ROLLOUT_R2_CLAIM_1',plan_sha256=sha(canonical(p)),
                reservation=t.rollout_admission_contract(),retry_allowed=False,runtime_authorized=False)


def seal_body(p,static,manifest_sha):
    need(digest(manifest_sha),'rollout static manifest digest')
    return dict(schema='LF1_ROLLOUT_R2_SEAL_1',plan=p,static=static,
                manifest_sha256=manifest_sha,optax_sha256=t.OPTAX_CANDIDATE_SHA)


def grant_body(seal,body):
    need(digest(seal,40),'rollout seal commit')
    return dict(schema='LF1_ROLLOUT_R2_OWNER_ONCE_1',seal_commit=seal,
                seal_sha256=sha(canonical(body)),plan_sha256=sha(canonical(body['plan'])),
                gates_sha256=sha(canonical(proposal())),scope='COMPACT_NATIVE_PRE_SGD_ONLY',
                rollouts=1,backward_cap=0,optimizer_updates=0,production_admission=False,
                prior_rollout_stop=R1_ARCHIVE,requalification_attempt=2)


def local_authority(root):
    root=Path(root)
    need(root==Path.cwd()==Path(__file__).resolve().parents[2],'rollout checkout identity')
    try:body=exact_doc(root/SEAL);grant=exact_doc(root/GRANT)
    except FileNotFoundError as exc:raise RuntimeError('LF1 rollout admission HELD: no seal/Owner grant') from exc
    p=body['plan'];claim(p)
    def git(*args):return nq.git(root,*args)
    def rev(r):return git('rev-parse','--verify',r).decode().strip()
    head=rev('HEAD');seal=rev('HEAD^')
    if grant.get('seal_commit')!=seal:raise RuntimeError('LF1 rollout admission HELD: inactive grant')
    need(body==seal_body(p,body['static'],body['manifest_sha256']) and grant==grant_body(seal,body),
         'rollout canonical authority')
    need(rev(p['source']+'^{tree}')==p['tree'],'rollout source tree')
    for parent,child,path,value in ((p['source'],seal,SEAL,body),(seal,head,GRANT,grant)):
        need(git('rev-list','--parents','-n','1',child).decode().split()==[child,parent]
             and git('diff','--no-renames','--name-status',parent,child,'--')==('A\t'+path+'\n').encode()
             and git('ls-tree',child,'--',path).startswith(b'100644 blob ')
             and git('show',child+':'+path)==canonical(value)==read_small(root/path),'rollout exact Git edge')
    need(rev(head+':G1_RESEARCH_RULES.md')==nq.ROOT_BLOB,'rollout root ABI')
    parent=t.canonical_evidence_parent(root,t.fresh_stage_plan(head,rev(head+'^{tree}'),p['static_receipt']))
    return p,body,grant,head,parent


def static_review(root,p,body,log,raw,sums):
    need(sums==(sha(log)+'  static.log\n'+sha(raw)+'  static.receipt\n').encode()
         and sha(sums)==body['manifest_sha256'],'rollout static manifest')
    count=t.gradient_test_inventory(root,log)
    static=t.verify_static_identity(log,raw,t.fresh_stage_plan(p['source'],p['tree'],p['static_receipt']),count)
    need(static==body['static'],'rollout static seal identity')
    t.verify_gradient_static(log)
    tag=b'LF1_ROLLOUT_SUPERVISOR_PROPOSAL '
    need([x[len(tag):] for x in log.splitlines() if x.startswith(tag)]==[canonical(proposal())],
         'rollout supervisor proposal marker')
    tag=b'LF1_ROLLOUT_R1_STOP_REFERENCE '
    need([x[len(tag):] for x in log.splitlines() if x.startswith(tag)]==[canonical(r1_reference(root))],
         'R2 prior STOP reference marker')
    return static


def static_inputs(root,p,body,parent):
    matches=[]
    for d in parent.glob('lf1_p1_production_admission_static_'+p['source'][:12]+'_????????'):
        d=directory(d)
        if (d/'static.receipt').is_file() and sha(read_small(d/'static.receipt'))==p['static_receipt']:
            matches.append(d)
    need(len(matches)==1,'rollout exact static capture')
    evidence={name:read_small(matches[0]/name) for name in ('static.log','static.receipt','SHA256SUMS')}
    static_review(root,p,body,evidence['static.log'],evidence['static.receipt'],evidence['SHA256SUMS'])
    return evidence


def authority_pins(body,grant):
    return {SEAL:canonical(body),GRANT:canonical(grant)}


def supervisor_argv():
    return [sys.executable,'-B','-c','from research.locomotion_foundation.lf1_rollout_supervisor import supervise; supervise()']


def worker_argv():
    return [sys.executable,'-B','-c','from research.locomotion_foundation.lf1_rollout_supervisor import worker; worker()']


def reserve(parent,p,body,grant,head,evidence):
    slot=t._exclusive_directory(directory(parent)/SLOT)
    save(slot/'plan.json',p)
    save(slot/'claim.json',claim(p))
    save(slot/'authority.json',dict(head=head,seal_sha256=sha(canonical(body)),grant_sha256=sha(canonical(grant))))
    st=t._exclusive_directory(slot/'static')
    for name in ('static.log','static.receipt','SHA256SUMS'):
        write_packet(st/name,evidence[name],MANIFEST_CAP)
    t._exclusive_directory(slot/'candidate')
    t._exclusive_directory(slot/'monitor')
    return slot


def reserved(root,p,body,grant,head,parent):
    slot=directory(parent/SLOT)
    need(read_small(slot/'plan.json')==canonical(p) and read_small(slot/'claim.json')==canonical(claim(p))
         and read_small(slot/'authority.json')==canonical(dict(head=head,seal_sha256=sha(canonical(body)),
         grant_sha256=sha(canonical(grant)))),'rollout reserved identity')
    st=directory(slot/'static')
    need({x.name for x in st.iterdir()}=={'static.log','static.receipt','SHA256SUMS'},'rollout reserved static inventory')
    static_review(root,p,body,read_small(st/'static.log'),read_small(st/'static.receipt'),read_small(st/'SHA256SUMS'))
    return slot


def live_pins(root,slot,p,body,grant,head):
    pins=authority_pins(body,grant)
    expected={'plan.json':p,'claim.json':claim(p),'authority.json':dict(head=head,seal_sha256=sha(canonical(body)),
              grant_sha256=sha(canonical(grant))),
              'monitor/dispatch.json':dict(schema='LF1_HELD_CHILD_1',argv_sha256=sha(canonical(worker_argv())),
                   supervisor_pid=os.getppid(),runtime_authorized=False),
              'worker_once.json':dict(pid=os.getpid(),dispatch=sha(read_small(slot/'monitor/dispatch.json')),
                   plan_sha256=sha(canonical(p)))}
    for name,v in expected.items():
        raw=canonical(v)
        need(read_small(slot/name)==raw,'rollout live metadata '+name)
        pins[(slot/name).relative_to(root).as_posix()]=raw
    return pins


def live_worker():
    root=Path.cwd()
    p,body,grant,head,parent=local_authority(root)
    slot=reserved(root,p,body,grant,head,parent)
    need(os.getppid()>1 and os.getsid(0)==os.getpid(),'rollout worker session')
    t._gradient_cmdline(os.getppid(),supervisor_argv())
    t._gradient_cmdline(os.getpid(),worker_argv())
    live_pins(root,slot,p,body,grant,head)
    return slot


def verify_worker_seeds(root,c,out):
    slot=live_worker()
    need(Path(root)==Path.cwd() and Path(out)==slot/'candidate','rollout candidate path')
    p,body,grant,head,_=local_authority(root)
    return verify_lf1_seeds(root,c,extra=live_pins(root,slot,p,body,grant,head))


def r1_reference(root):
    """Revalidate all 15 immutable R1 archived files against preserved lab bytes."""
    import io,zipfile
    root=Path(root)
    outer=directory(root/ROLLOUT_STOP_OUT)
    slot=directory(root/ROLLOUT_STOP_SLOT)
    raw=read_small(outer.with_suffix('.zip'))
    need(sha(raw)==R1_ARCHIVE,'R1 STOP archive identity')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        expected={'outer/outer.log','outer/outer.receipt.json','outer/supervisor.log',
                  'slot/authority.json','slot/claim.json','slot/monitor/child_result.json',
                  'slot/monitor/dispatch.json','slot/monitor/resource.jsonl','slot/monitor/worker.log',
                  'slot/plan.json','slot/static/SHA256SUMS','slot/static/static.log',
                  'slot/static/static.receipt','slot/stop.json','slot/worker_once.json'}
        need(len(names)==16 and set(names)==expected|{'SHA256SUMS'} and z.testzip() is None,
             'R1 STOP ZIP inventory/CRC')
        sums=z.read('SHA256SUMS')
        need(sha(sums)==R1_MANIFEST,'R1 STOP manifest identity')
        rows=[]
        for name in sorted(expected):
            data=z.read(name)
            prefix,relative=name.split('/',1)
            p=(outer if prefix=='outer' else slot)/relative
            need(p.parent.resolve()==p.parent and read_small(p)==data,'R1 preserved evidence '+name)
            rows.append(sha(data)+'  '+name+'\n')
        need(sums==''.join(rows).encode(),'R1 STOP manifest replay')
        child=nq.exact_json(z.read('slot/monitor/child_result.json'))
        stop=nq.exact_json(z.read('slot/stop.json'))
        outer_doc=nq.exact_json(z.read('outer/outer.receipt.json'))
        need(child['group_quiescent'] is True and child['worker_rc']==1 and child['status']=='STOP'
             and stop['actual_completion_verified'] is False and stop['operation_prefix'] is None
             and stop['retry_allowed'] is False and outer_doc['reservation_present'] is True
             and outer_doc['status']=='STOP' and outer_doc['retry_allowed'] is False,
             'R1 STOP disposition')
        need(not any(directory(slot/'candidate').iterdir()),'R1 candidate unexpectedly changed')
    return dict(archive_sha256=R1_ARCHIVE,manifest_sha256=R1_MANIFEST,artifacts=15,
                prior_reservation_consumed=True,actual_completion_verified=False,
                retry_allowed=False,runtime_authorized=False)


def r15_reference(root):
    out=directory(Path(root)/nq.OUT)
    producer=read_small(out/'producer.json');reader=read_small(out/'reader.json')
    need(sha(producer)==R15_PRODUCER and sha(reader)==R15_READER,'R15 closed evidence identity')
    a=nq.exact_json(producer)['artifacts']
    model=manifest(out/'model.json',a['model.json'],MANIFEST_CAP)
    ident=manifest(out/'identity.json',a['identity.json'],MANIFEST_CAP)
    return model,{k:ident[k] for k in ('model_copy','config','config_sha256','projection_sha256',
        'reset_projection','collision_adapter','solver_adapter','spatial_force_adapter')}


def model_check(root,model,identity):
    reference,expected=r15_reference(root)
    need(canonical(model)==canonical(reference) and canonical(identity)==canonical(expected),
         'rollout exact R15 model/config/adapter evidence')
    return True


@contextmanager
def _r15_adapter_install_role():
    """Compatibility role only inside an authenticated LF1 child.

    Never authorize LF0, never accept an inherited role, and do not leave the
    token in the environment while collecting or reviewing the rollout.
    """
    slot=live_worker()
    key='LF0_NATIVE_ROLE'
    need(key not in os.environ,'LF1 inherited LF0 role')
    os.environ[key]='worker'
    try:
        yield slot
        need(os.environ.get(key)=='worker','LF1 adapter role drift')
    finally:
        os.environ.pop(key,None)


def adapters(root,c,api):
    from .model_binding import install_plane_box_adapter,install_cpu_style_solver_adapter,install_spatial_force_adapter
    stack=ExitStack()
    try:
        with _r15_adapter_install_role() as slot:
            for name,install in (('collision_adapter',install_plane_box_adapter),
                                 ('solver_adapter',install_cpu_style_solver_adapter),
                                 ('spatial_force_adapter',install_spatial_force_adapter)):
                api[name],restore=install(root,c,api)
                stack.callback(restore)
        model=api['env'].lf0_model_witness
        ident={k:api[k] for k in ('model_copy','config_sha256','projection_sha256','reset_projection',
                                  'collision_adapter','solver_adapter','spatial_force_adapter')}
        ident['config']=api['env']._config.to_dict()
        need(live_worker()==slot,'LF1 adapter worker drift')
        save(slot/'model.json',dict(model=model,identity=ident))
        model_check(root,model,ident)
        return stack
    except BaseException:
        stack.close()
        raise


def worker():
    import ctypes,signal
    root=Path.cwd()
    p,body,grant,head,parent=local_authority(root)
    slot=reserved(root,p,body,grant,head,parent)
    t._gradient_cmdline(os.getppid(),supervisor_argv());t._gradient_cmdline(os.getpid(),worker_argv())
    parent_pid=os.getppid()
    need(parent_pid>1 and os.getsid(0)==os.getpid()
         and ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGKILL,0,0,0)==0
         and os.getppid()==parent_pid,'rollout parent death guard')
    need({x.name for x in slot.iterdir()}=={'plan.json','claim.json','authority.json','static','candidate','monitor'}
         and not any(directory(slot/'candidate').iterdir()),'rollout worker already consumed')
    save(slot/'worker_once.json',dict(pid=os.getpid(),dispatch=sha(read_small(slot/'monitor/dispatch.json')),
                                     plan_sha256=sha(canonical(p))))
    live_worker()
    need('LF0_NATIVE_ROLE' not in os.environ,'LF1 inherited LF0 role')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    t._rollout_admission_candidate(root,c,slot/'candidate')
    need(local_authority(root)==(p,body,grant,head,parent),'rollout worker authority drift')


def stop_accounting(slot,p):
    """Only after proven group quiescence or proven no child start."""
    result=None;error=None;operation_receipt=None
    try:
        raw=read_small(directory(slot/'candidate')/'operations.jsonl')
        operation_receipt=receipt(raw)
        result=t.account_operation_prefix(1,t.decode_operations(raw))
        cap=t.rollout_admission_contract()
        need(result['charged']['control']<=cap['control_cap'] and result['charged']['reset']<=cap['reset_cap'],
             'rollout STOP scope exceeded')
    except (OSError,ValueError,KeyError,TypeError) as exc:
        result=None;error=type(exc).__name__+': '+str(exc)[:512]
    return dict(schema='LF1_ROLLOUT_R2_STOP_1',plan_sha256=sha(canonical(p)),operation_prefix=result,
                error=error,operation_receipt=operation_receipt,reserved=t.rollout_admission_contract(),actual_completion_verified=False,
                retry_allowed=False,optimizer_updates=0,committed_training_transitions=0,runtime_authorized=False)


def supervise():
    root=Path.cwd()
    p,body,grant,head,parent=local_authority(root)
    t._gradient_remote_head(head);t._gradient_cmdline(os.getpid(),supervisor_argv())
    need('LF0_NATIVE_ROLE' not in os.environ,'LF1 inherited LF0 role')
    evidence=static_inputs(root,p,body,parent)
    t.gradient_dependency_inventory(root)
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    verify_lf1_seeds(root,c,extra=authority_pins(body,grant))
    r15_reference(root)
    r1_reference(root)
    slot=reserve(parent,p,body,grant,head,evidence)
    child=None
    try:
        reserved(root,p,body,grant,head,parent)
        res=t.rollout_admission_contract()['resources']
        child=t._run_monitored_child(slot/'monitor',worker_argv(),cwd=root,environ=dict(os.environ),
             sample=lambda:t.production_gpu_sample(c),deadline_seconds=res['rollout_deadline_seconds'],
             interval_seconds=res['sample_interval_seconds'],log_cap=res['log_bytes'])
        need(child['group_quiescent'] is True and child['status']=='CHILD_EXIT_ZERO','rollout worker STOP or quiescence unproven')
        need(local_authority(root)==(p,body,grant,head,parent),'rollout authority drift')
        t._gradient_remote_head(head)
        ex=dict(plan_sha256=sha(canonical(p)),child=sha(canonical(child)),
                dispatch=sha(read_small(slot/'monitor/dispatch.json')),
                worker=sha(read_small(slot/'worker_once.json')),
                model=receipt(read_small(slot/'model.json')),
                result=receipt(read_small(slot/'candidate/admission.json')))
        t.read_gradient_monitor(slot/'monitor',worker_argv(),c,ex['dispatch'],ex['child'])
        result=save(slot/'exit.json',ex)
        print('LF1_ROLLOUT_EXIT_RECEIPT '+canonical(result).decode(),flush=True)
        return result
    except BaseException:
        if child is not None and (child['group_quiescent'] is True or
            (child['group_quiescent'] is None and child['worker_rc'] is None and child['status']=='STOP')):
            save(slot/'stop.json',stop_accounting(slot,p))
        # Never infer quiescence from a missing child receipt.
        raise


def review_exit(root,exit_receipt):
    """Independent fresh CPU process. No environment, reset, backward or Adam."""
    root=Path(root)
    p,body,grant,head,parent=local_authority(root)
    t._gradient_remote_head(head)
    need('LF0_NATIVE_ROLE' not in os.environ,'LF1 reader inherited LF0 role')
    slot=reserved(root,p,body,grant,head,parent)
    need({x.name for x in slot.iterdir()}=={'plan.json','claim.json','authority.json','static','candidate',
           'monitor','worker_once.json','model.json','exit.json'},'rollout terminal inventory')
    ex=manifest(slot/'exit.json',exit_receipt,MANIFEST_CAP)
    need(set(ex)=={'plan_sha256','child','dispatch','worker','model','result'}
         and ex['plan_sha256']==sha(canonical(p)),'rollout exit identity')
    w=read_small(slot/'worker_once.json');worker_doc=nq.exact_json(w)
    need(ex['worker']==sha(w) and type(worker_doc['pid']) is int and worker_doc['pid']>0
         and worker_doc==dict(pid=worker_doc['pid'],dispatch=ex['dispatch'],plan_sha256=ex['plan_sha256']),
         'rollout terminal worker binding')
    c=nq.validate_contract(nq.exact_json((root/nq.CONTRACT).read_bytes()))
    monitor=t.read_gradient_monitor(slot/'monitor',worker_argv(),c,ex['dispatch'],ex['child'])
    from .source_inventory import host_bootstrap_identity,inventory
    boot=host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    need(not boot['reasons'] and not inventory()['reasons'],'rollout CPU reader source identity')
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and 'jax' not in sys.modules,'rollout reader CPU isolation')
    import numpy as np
    model=manifest(slot/'model.json',ex['model'],MANIFEST_CAP)
    need(set(model)=={'model','identity'} and model_check(root,model['model'],model['identity']),
         'rollout model receipt')
    result=t.read_rollout_admission(np,slot/'candidate',ex['result'],model['model'],c['limits'])
    # All JSON generated by this attempt is accounted for by exact paths and
    # validated receipts, not by excluding the namespace. The redundant
    # producer report must match independent replay. Unknown JSON stays STOP.
    report=read_small(slot/'candidate/rollout/report.json')
    need(report==canonical(result['pre_sgd']),'rollout redundant report drift')
    pins=authority_pins(body,grant)
    for name in ('plan.json','claim.json','authority.json','monitor/dispatch.json',
                 'monitor/child_result.json','worker_once.json','model.json','exit.json',
                 'candidate/admission.json','candidate/rollout/manifest.json',
                 'candidate/rollout/report.json'):
        pins[(slot/name).relative_to(root).as_posix()]=read_small(slot/name)
    admission=manifest(slot/'candidate/admission.json',ex['result'],MANIFEST_CAP)
    m=manifest(slot/'candidate/rollout/manifest.json',admission['pre_sgd'],t.PACKET_CAP)
    reset_path=slot/'candidate/rollout/resets.json'
    pins[reset_path.relative_to(root).as_posix()]=read_packet(reset_path,m['artifacts']['resets.json'],t.PACKET_CAP)
    # The validated pre-SGD reader binds every receipt including resets.json;
    # repeat historical seed verification against the terminal metadata inventory.
    verify_lf1_seeds(root,c,extra=pins)
    need(local_authority(root)==(p,body,grant,head,parent),'rollout reader authority drift')
    t._gradient_remote_head(head)
    return dict(schema='LF1_ROLLOUT_R2_TERMINAL_REVIEW_1',exit_sha256=exit_receipt['sha256'],
                model_exact_r15=True,monitor=monitor,rollout=result,review_required=True,
                retry_allowed=False,numerical_approved=False,production_admission=False,runtime_authorized=False)
