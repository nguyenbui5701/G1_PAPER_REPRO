"""Exact NDC1 live-source projection plan; no dispatcher or execution authority.
Only compile and hash. Runtime gates must be independently admitted before use.
"""
import ast
import hashlib
import json
from pathlib import Path

STATIC_HEAD='5bfc530d209012b6c738758e01cc5f4f93943058'
RECEIPT_SHA='fbe89477ec2951f55d6d90a507c07b5fb0bf67e5ed84064a37b3c0461fa75ad0'
CONTRACT_BLOB='f7c9d35b7cef48b3650b81b73731e0a0253ea2d8'
HELD_PINS={'generated':'e8426923ba267c7c65614542c9fee53880f0a5ed156c5ed771c854ac8b9e4e88',
           'worker':'a46eb3fa311340e48391f4ca5111b3173d28fcfd4222701de0ccf3f1ffb54ada',
           'reader':'c94e64f8d95fc8088bd5a259440cc15168c1edda635e4f8648ce0db782a219cc',
           'supervisor':'a0095b3efd4e31f9df90d4f11d57a39be3e6bb8a7e85021b08dca0fa8f3feb3b'}
OUTPUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc1'
ROLE='IARL_V1_SCPHC_R4_NDC1_CHILD_ROLE'
BOOT_ROLE='IARL_V1_SCPHC_R4_NDC1_BOOTSTRAP_SHA256'


def req(ok,label):
    if not ok:raise ValueError('R4_NDC_LIVE_SOURCE_'+label)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def verify_receipt(raw):
    """Canonical pin tolerates whitespace only; all semantic fields are bound."""
    def pairs(items):
        out={}
        for k,v in items:
            req(k not in out,'DUPLICATE_KEY');out[k]=v
        return out
    req(type(raw) is bytes and 0<len(raw)<=65536,'RECEIPT_SIZE')
    r=json.loads(raw,object_pairs_hook=pairs)
    req(sha(canonical(r))==RECEIPT_SHA,'RECEIPT_PIN')
    req(r['head']==STATIC_HEAD and r['status']=='R4_NDC_TARGET_STATIC_HELD_PASS' and all(r[k] is False for k in ('b8_closed','marker_issued','native_authorized','numerical_approved','production_authorized','promotion_authorized')),'RECEIPT_AUTH')
    a=r['admission'];req(a['generated_sha256']==HELD_PINS['generated'] and a['supervisor_source_sha256']==HELD_PINS['supervisor'] and a['graph']['worker_source_sha256']['ptr_clear_lat_worker']==HELD_PINS['worker'] and a['graph']['worker_source_sha256']['ptr_clear_lat_read_complete']==HELD_PINS['reader'],'RECEIPT_SOURCE')
    return r


def load_contract(root):
    raw=(Path(root)/'docs/research_rules/SCPHC_R4_NDC1_NUMERICAL_CONTRACT.json').read_bytes()
    req(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==CONTRACT_BLOB,'CONTRACT_PIN')
    r=json.loads(raw)
    req(r['output']==OUTPUT and r['state']=='PROPOSED_HELD' and all(r[k] is False for k in ('numerical_approved','empirical_b8_exception_approved','marker_issued','production_authorized')),'CONTRACT_AUTH')
    return r


def once(source,old,new):
    req(source.count(old)==1 and new not in source,'ANCHOR_'+old[:45])
    result=source.replace(old,new,1)
    req(result.replace(new,old,1)==source,'REVERSE')
    return result


def pin(kind,source):
    req(type(source) is str and sha(source.encode())==HELD_PINS[kind],'PIN_'+kind)


def entry(source,name,gate):
    tree=ast.parse(source);nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name]
    req(len(nodes)==1,'ENTRY_NAME')
    body=nodes[0].body[1:] if ast.get_docstring(nodes[0]) else nodes[0].body
    first=body[0]
    req(isinstance(first,ast.Expr) and isinstance(first.value,ast.Call) and isinstance(first.value.func,ast.Name) and first.value.func.id==gate,'ENTRY_GATE')
    compile(tree,'<NDC1 projected '+name+'>','exec')


def generated(held):
    pin('generated',held)
    result=once(held,"  raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')\n",
        '  _r4_ndc_generated_gate(environment,h4x_audit_fn,__file__,m470_resume_state_path,r12_abort_fn,h4_chunk_fn,r4_collect_fn,r4_prepare_fn,r4_reduce_fn,r4_commit_fn,ext_epoch_fn)\n')
    entry(result,'train','_r4_ndc_generated_gate')
    return result


def worker(held):
    pin('worker',held)
    edits=(
        ("    raise RuntimeError('SCPHC_R4_L1_WORKER_EXECUTION_HELD')\n","    ndc_worker_gate(root,out,auth)\n"),
        ("'m463_iarl_v1_scphc_r4_generated'","'m463_iarl_v1_scphc_r4_ndc1_generated'"),
        ("==auth['generated_sha256'],'GENERATED_SHA'","==ndc_live_generated_sha256,'GENERATED_SHA'"),
        ('    monitor=GPUMonitor()\n','    monitor=GPUMonitor()\n    monitor.samples.append(sample_gpu())\n'),
        ("    h4x_write_json(out/'worker.started.json',{'authorization':auth,'pid':os.getpid()},exclusive=True)\n",
         "    ndc_write_record(out,'worker.started.json',{'authorization':auth,'pid':os.getpid()})\n"),
        ('    mod._r4_private_atomic_batch_carry=r4_private_atomic_batch_carry\n',
         '    mod._r4_private_atomic_batch_carry=r4_private_atomic_batch_carry\n    mod._r4_ndc_generated_gate=ndc_generated_gate\n'),
    )
    result=held
    for a,b in edits:result=once(result,a,b)
    entry(result,'ptr_clear_lat_worker','ndc_worker_gate')
    return result


def reader(held):
    pin('reader',held)
    result=once(held,"h4x_file_pin(out/'m463_brax_ppo_instrumented.py',auth['generated_sha256'])",
        "h4x_file_pin(out/'m463_brax_ppo_instrumented.py',ndc_live_generated_sha256)")
    compile(result,'<NDC1 projected reader>','exec')
    return result


def bind_reader(ns,source,generated_sha,verify_snapshot):
    """Preserve snapshot verification when recompiling the complete reader."""
    req(callable(verify_snapshot) and callable(ns['r4_checkpoint_prefix']),'READER_CALLBACK')
    ns['ndc_live_generated_sha256']=generated_sha
    exec(compile(source,'<NDC1 projected reader>','exec'),ns)
    core=ns['ptr_clear_lat_read_complete']
    def complete(out,report,auth):
        result=core(out,report,auth)
        verify_snapshot(out,report,ns['r4_checkpoint_prefix'])
        return result
    ns['ptr_clear_lat_read_complete']=complete
    return complete


def supervisor(held):
    pin('supervisor',held)
    result=once(held,"    raise RuntimeError('SCPHC_R4_REPAIR_SUPERVISOR_HELD')\n","    ndc_supervisor_gate(root,auth)\n")
    result=once(result,'out=root/l.L1_OUTPUT','out=root/NDC_OUTPUT')
    result=once(result,"l.L1_ROLE not in os.environ and l.L1_BOOT not in os.environ and os.environ.get('R4_L1_LAUNCHER_PID')",
        "NDC_ROLE not in os.environ and NDC_BOOT_ROLE not in os.environ and os.environ.get('R4_NDC1_LAUNCHER_PID')")
    result=once(result,"print('R4_L1_EXACT_SOURCE_ADMISSION_PASS',flush=True)","print('R4_NDC1_EXACT_SOURCE_ADMISSION_PASS',flush=True)")
    for a,b in (('run_child(', 'ndc_run_child('),('admitted_sources(', 'ndc_admitted_sources('),('authorize(root)', 'ndc_authorize(root)')):
        req(result.count(a)==(3 if a=='run_child(' else 1),'SUPERVISOR_CALL_'+a)
        result=result.replace(a,b)
    entry(result,'supervisor','ndc_supervisor_gate')
    return result


def plan(receipt_raw,held):
    """No exec, no reservation, no marker. Exact target inputs or STOP."""
    verify_receipt(receipt_raw)
    req(set(held)==set(HELD_PINS),'SOURCE_INVENTORY')
    sources={k:f(held[k]) for k,f in (('generated',generated),('worker',worker),('reader',reader),('supervisor',supervisor))}
    return sources,dict(status='NDC1_LIVE_SOURCE_PLAN_HELD',source_sha256={k:sha(v.encode()) for k,v in sources.items()},marker_issued=False,production_authorized=False)
