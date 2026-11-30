"""M39-R6 candidate-only DEV; isolated projection of frozen M36 evaluator.
No native calls in admission or reader replay; no training or promotion.
"""
import inspect, ast, json, re
from pathlib import Path
from . import acceptance as a
from .binding import build as build_training
from ..binding import patch
from ..acceptance import tracked_sha

OUT=Path('m463_runs/m470_h4_m39_iarl_v3_dev')
MARKER='H4IARL_V3_DEV_GO'
ID='H4-M39-IARL-V3-DEV'
LABEL='IARL_V3'
LAUNCHER='m463_iarl_v3_dev_launcher.sh'
MODULE='research/active_recovery/v3/evaluate.py'
TRAIN_AUTH='1a3f2b0a170ff8433896b65c8ea4dd6f5351694c'
TRAIN_CLOSED='290d89256248c52b3261b83483e2633d480632c3'
TRAIN_SOURCE='dd404a91530d13e398b5a3da037cd07f1b0da964'
TRAIN_SOURCE_SHA='ecb6323d94aa43571dfaaef3bc0f0bbf350728c20f4c112df37552998a010b19'
HISTORICAL='8942acc3fcd1eaefb69206231a95dd7f1476bd68fb3cdcc0a6a36e5c23c27e52'
POLICY='m463_easy_repeat_support_longtrain_step_035651584.msgpack'
PINS={
    'attempt.json':'be523ddd3377fca082b5d6a3f90721ee41ff687b3c2b7e526807c80841d15d99',
    'attempt_result.json':'7bc674fcdc3324526848b47e5415edb96a4b13af108c844d0a9be6039bfdb595',
    'dispatch.started.json':'14ea373d82ec289600d01b8a42e9e362124c056dee1c99b46a32f67f79a1cc3b',
    'm463_brax_ppo_instrumented.py':'ee18db4c1059b9b87ddc8e40c4d9ffca9c49aace5ac684d4546d871cdcfa8753',
    'm463_easy_repeat_support_longtrain_step_035651584.msgpack':'dda8b3aadf22a22e5865acd6410fbf0456a603962bf2ed21481a8855386febda',
    'm470_fullstate_step_035651584.json':'b9b43c3572c4fa3b6570407613a0e0e3ab41cbd2328d7304e20a1db2e565b65c',
    'm470_fullstate_step_035651584.msgpack':'f4b115e7b0dbdbf4fe392c6bdbc3ba07882f3217d85a5ccc100c353a6c724209',
    'report.json':'4359b18c9103e118ed6391a9fb7759d9fb106d5a95f6d1cd67d9702564750fcd',
    'supervisor.terminal.json':'12d65da1383f96d560dd00e0a7b2782ca85d3fe7d34834680d7f4874eced730b',
    'worker.log':'e1bb4a0a5ef00967c1fc81f93c0a6ed7ec94f00caed7490ee74a9b43a0963909',
    'worker.started.json':'1a0304938e1c5fa62b68bb5395a472d32e4899c8d2ff7ce0a21870eb596027bb',
}
OUTER='37664e001ec394a92b9b5021b8a73650cc1a62a330e00149196adf336dbb3e9e'
RECEIPT='0d89155f3c059d08bcad460a97ed47ff85fadd27817d12743e7486bd2c8d03c3'
MEMORY='docs/research_rules/RESEARCH_MEMORY.md'
CONTRACT='docs/research_rules/M39_IARL_V3_R1.md'
MEMORY_SHA='cdd09c1afbfa94456f9849118e3b8da5affcf6b04fa713a1dff984aea2829883'
CONTRACT_SHA='e10a32a90dd36b4635072fa55a37a43014bece0cd203a85533f2ecb811a9ee0b'
FAILED_EXPOSURE=["iarl3_positive_transfer_half_2","iarl3_cycle_progress_marginal_pos_half_2","iarl3_cycle_reserve_marginal_pos_half_2"]

def digest(x):return a.sha(a.canon(x).encode())

def source_identity(root):
    pins=a.source_identity(root)
    a.req(digest(pins)==TRAIN_SOURCE_SHA,'DEV_LEGACY_SOURCE')
    pins[MODULE]=tracked_sha(root,MODULE)
    pins[LAUNCHER]=tracked_sha(root,LAUNCHER)
    return pins

def source_commitment(pins):
    base={k:v for k,v in pins.items() if k not in (MODULE,LAUNCHER)}
    a.req(digest(base)==TRAIN_SOURCE_SHA,'DEV_SOURCE_BASE')
    return digest(dict(training_source_sha256=TRAIN_SOURCE_SHA,adapter_sha256=pins[MODULE],launcher_sha256=pins[LAUNCHER]))

def provenance(inputs):
    return digest(dict(source_sha256=source_commitment(inputs['sources']),
        training_report_sha256=PINS['report.json'],historical_provenance_sha256=HISTORICAL,
        training_exposure='EXPOSURE_INCONCLUSIVE',failed_exposure=FAILED_EXPOSURE,owner_exception=True,
        promotion_authorized=False))

def authorize(root):
    import m463_push_ppo_train as t
    auth=t.ptr_clear_root_marker(root,MARKER)
    fields={'id','output','source_head','source_sha256','launcher_sha256','provenance_sha256',
        'training_report_sha256','training_terminal_sha256','policy_sha256','training_auth_head',
        'training_closure_head','training_outer_log_sha256','training_outer_receipt_sha256'}
    a.req(set(auth)==fields and all(type(v) is str for v in auth.values())
        and auth['id']==ID and auth['output']==str(OUT)
        and auth['training_auth_head']==TRAIN_AUTH and auth['training_closure_head']==TRAIN_CLOSED
        and auth['training_report_sha256']==PINS['report.json']
        and auth['training_terminal_sha256']==PINS['supervisor.terminal.json']
        and auth['policy_sha256']==PINS[POLICY] and auth['training_outer_log_sha256']==OUTER
        and auth['training_outer_receipt_sha256']==RECEIPT
        and re.fullmatch('[0-9a-f]{40}',auth['source_head']) is not None
        and all(re.fullmatch('[0-9a-f]{64}',auth[k]) is not None for k in fields-{'id','output','source_head','training_auth_head','training_closure_head'}),'DEV_AUTH_SCHEMA')
    pins=source_identity(root)
    a.req(auth['source_sha256']==source_commitment(pins) and auth['launcher_sha256']==pins[LAUNCHER]
        and auth['provenance_sha256']==provenance(dict(sources=pins)),'DEV_AUTH_SOURCE')
    return auth

def assert_live(root,auth):
    a.req(authorize(root)==auth,'DEV_AUTH_CHANGED')

def train_inputs(root,auth):
    import m463_push_ppo_train as t
    import m463_gate3_cp_eval as e
    root=Path(root).resolve()
    e.h4m3_no_runtime_imports()
    training=a.OUT;out=root/training
    a.req(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(PINS),'DEV_TRAIN_INVENTORY')
    pins={}
    for name,h in PINS.items():
        rel=training/name;e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    r=t.ssrpc_read_json(out/'report.json',983476);ta=r['authorization']
    a.req(ta['source_head']==TRAIN_SOURCE and ta['source_sha256']==TRAIN_SOURCE_SHA
        and ta['id']==a.ID and ta['arm']=='cand' and ta['output']==str(training)
        and ta['static_sha256']==a.BINDING_ACCEPTANCE['report_sha256']
        and ta['generated_sha256']==a.BINDING_ACCEPTANCE['generated_sha256'],'DEV_TRAIN_SOURCE')
    t.ptr_r10b_closed_marker(root,TRAIN_SOURCE,TRAIN_AUTH,TRAIN_CLOSED,a.MARKER,ta)
    _,old=a.binding_acceptance(root)
    a.req(digest(old)==TRAIN_SOURCE_SHA and all((root/n).read_bytes()==a.git(root,'show',TRAIN_SOURCE+':'+n) for n in old),'DEV_TRAIN_HISTORICAL_SOURCE')
    a.req(ta['launcher_sha256']==old[a.LAUNCHER],'DEV_TRAIN_LAUNCHER')
    evidence=[(str(training)+'_outer.log',OUTER),(str(training)+'_outer.receipt.json',RECEIPT)]
    # R4/R5A and prior STOP evidence are already verified by binding_acceptance/source_identity.
    evidence += [(str(a.QUAL),a.BINDING_ACCEPTANCE['report_sha256']),
        (str(a.QUAL.with_name(a.QUAL.stem+'_outer.log')),a.BINDING_ACCEPTANCE['log_sha256']),
        (str(a.QUAL.with_name(a.QUAL.stem+'_outer.receipt.json')),a.BINDING_ACCEPTANCE['receipt_sha256'])]
    for rel,h in evidence:
        e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    log=root/(str(training)+'_outer.log')
    a.req(a.read(root/(str(training)+'_outer.receipt.json'))==
        dict(status='CAPTURE_COMPLETE',authorization_head=TRAIN_AUTH,outer_rc=0,tee_rc=0,
            stored_log_bytes=6202,outer_log_sha256=OUTER,promotion_authorized=False)
        and log.stat().st_size==6202,'DEV_TRAIN_RECEIPT')
    ns,adapter=build_training(root)
    a.req(digest(adapter)==a.BINDING_ACCEPTANCE['adapter_sha256'],'DEV_TRAIN_READER_PIN')
    x=ns['ptr_clear_lat_read_complete'](out,r,ta)
    a.req(x['decision']=='EXPOSURE_INCONCLUSIVE' and len(x['checks'])==86
        and all(type(v) is bool for v in x['checks'].values())
        and {k for k,v in x['checks'].items() if not v}==set(FAILED_EXPOSURE)
        and sum(x['checks'].values())==83
        and [h['iarl3_final_marginal_pos'] for h in x['iarl3_halves']]==[3,7]
        and [h['iarl3_cycle_safe'] for h in x['iarl3_halves']]==[1,0],'DEV_TRAIN_EXPOSURE')
    tr=a.read(out/'supervisor.terminal.json')
    a.req(tr['status']=='COMPLETE' and tr['authorization']==ta and tr['producer_rc']==tr['reader_rc']==0
        and tr['report_sha256']==PINS['report.json'] and tr['worker_log_sha256']==PINS['worker.log']
        and tr['stored_log_bytes']==(out/'worker.log').stat().st_size
        and r['artifacts'][POLICY]==auth['policy_sha256'],'DEV_TRAIN_TERMINAL')
    for name,h in ((MEMORY,MEMORY_SHA),(CONTRACT,CONTRACT_SHA)):
        old=a.git(root,'show',TRAIN_SOURCE+':'+name)
        a.req(a.sha(old)==h and (root/name).read_bytes()==old,'DEV_DESCRIPTIVE_EVIDENCE')
        pins[name]=h
    return pins

def policy_paths(root):
    import m463_gate3_cp_eval as e
    auth=authorize(root)
    return {LABEL:e.ptr_red_dev_pin(root,a.OUT/POLICY,auth['policy_sha256'])}

def decision(official,r12,m12,clear,fresh):
    import m463_gate3_cp_eval as e
    a.req(all(g['policy']==LABEL for g in fresh['groups']),'DEV_LABEL')
    projected=dict(fresh,groups=[dict(g,policy='PTR_CLEAR_LAT') for g in fresh['groups']])
    d=e.ptr_clear_lat_dev_decision(official,r12,m12,clear,projected)
    a.req(len(d['checks'])==14,'DEV_GATE_COUNT')
    d.update(training_exposure='EXPOSURE_INCONCLUSIVE',exposure_passed=83,exposure_total=86,
        failed_exposure=FAILED_EXPOSURE,owner_exception=True,
        descriptive_only=dict(source=TRAIN_SOURCE+':'+MEMORY,m37_m38_source=TRAIN_SOURCE+':'+CONTRACT,
            columns=['survival','recovery5','forward_double_recovery5','gates_passed'],
            M31=[56,42,7,5],M32=[55,42,7,4],M33=[56,43,8,7],
            M34=[56,43,7,6],M35=[54,40,8,4],M36=[55,42,8,6],M37=[56,44,8,10],M38=[55,42,8,5]),
        promotion_authorized=False,holdout_authorized=False,further_training_authorized=False)
    return d

def build(root):
    import m463_gate3_cp_eval as e
    e.h4m3_no_runtime_imports()
    source_identity(root)
    a.req(e.PTR_CLEAR_SPRE_DEV_HISTORICAL_PROVENANCE==HISTORICAL,'DEV_HISTORICAL_PIN')
    ns=dict(vars(e))
    ns.update(PTR_CLEAR_SPRE_DEV_OUT=OUT,PTR_CLEAR_SPRE_DEV_MARKER=MARKER,
        PTR_CLEAR_SPRE_DEV_SPEC=dict(e.PTR_CLEAR_SPRE_DEV_SPEC,id=ID,policies=(LABEL,)),
        ptr_clear_spre_dev_authorize=authorize,ptr_clear_spre_dev_assert_live=assert_live,
        ptr_clear_spre_dev_source_identity=source_identity,ptr_clear_spre_dev_provenance=provenance,
        ptr_clear_spre_dev_policy_paths=policy_paths,ptr_clear_spre_dev_decision=decision,
        iarl_train_inputs=train_inputs)
    old=inspect.getsource(e.ptr_clear_spre_dev_inputs)
    start=old.index("    p=root/t.PTR_CLEAR_SPRE_OUT/'report.json'")
    end=old.index('    clear=root/PTR_CLEAR_DEV_OUT')
    # Only replace the M36 training-admission block; CLEAR/R12/Official/M12 and
    # historical dependency/provenance checks remain exactly the original body.
    pairs={'ptr_clear_spre_dev_inputs':((old[start:end],'    pins=iarl_train_inputs(root,a)\n    git=lambda *v:subprocess.check_output([\'git\',*v],cwd=root,timeout=30)\n'),),
        'ptr_clear_spre_dev_child':(("import sys;import m463_gate3_cp_eval as e;e.ptr_clear_spre_dev_main(sys.argv[1:])",
           "import sys;from research.active_recovery.v3.evaluate import main;main(sys.argv[1:])"),),
        'ptr_clear_spre_dev_main':(("print('SPRE_DEV_'+role.upper()+'_COMPLETE',flush=True)",
           "print('IARL_V3_DEV_'+role.upper()+'_COMPLETE',flush=True)"),
           ("b'SPRE_DEV_READER_COMPLETE'","b'IARL_V3_DEV_READER_COMPLETE'"))}
    # Rebind the original run() and only the M36 functions whose globals
    # include the experiment namespace. Existing physics/group functions are
    # called unchanged from the legacy module.
    names=('run','ptr_clear_spre_dev_inputs','ptr_clear_spre_dev_enter','ptr_clear_spre_dev_ledger',
        'ptr_clear_spre_dev_session','ptr_clear_spre_dev_worker','ptr_clear_spre_dev_read',
        'ptr_clear_spre_dev_child','ptr_clear_spre_dev_main')
    for name in names:
        raw=inspect.getsource(getattr(e,name))
        src=patch(raw,pairs.get(name,()))
        tree=ast.parse(src)
        a.req(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
            and tree.body[0].name==name,'DEV_PROJECTION_AST '+name)
        exec(compile(tree,'<IARL-V3 DEV '+name+'>','exec'),ns)
    a.req(all(ns[n].__globals__ is ns for n in names)
        and e.PTR_CLEAR_SPRE_DEV_OUT!=OUT,'DEV_ISOLATION')
    e.h4m3_no_runtime_imports()
    return ns

def main(argv):
    root=a.ROOT
    authorize(root)
    from .runtime import role_conflicts
    import os
    role_conflicts()
    a.req(not {a.ROLE,a.BOOT}.intersection(os.environ),'DEV_TRAIN_ROLE_CONFLICT')
    ns=build(root)
    # Admission before reservation: no native work if inputs mismatch.
    if argv==['supervisor']:ns['ptr_clear_spre_dev_inputs'](root)
    return ns['ptr_clear_spre_dev_main'](argv)
