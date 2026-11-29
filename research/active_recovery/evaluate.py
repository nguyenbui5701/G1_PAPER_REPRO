"""M37-R4 candidate-only exploratory DEV. Isolated M36 source projection.
No mutation of legacy evaluator globals; unchanged native evaluator and M31 gates.
"""
import inspect, ast, json, re
from pathlib import Path
from . import acceptance as a
from .binding import patch, build as build_training

OUT=Path('m463_runs/m470_h4_m37_iarl_v1_r2_dev')
MARKER='H4IARL_V1_R2_DEV_GO'
ID='H4-M37-IARL-V1-R2-EXPLORATORY-DEV'
LABEL='IARL_V1'
LAUNCHER='m463_iarl_dev_launcher.sh'
MODULE='research/active_recovery/evaluate.py'
TRAIN_AUTH='f153355d795b16d65bcacf86f16e56c8a1f8ddff'
TRAIN_CLOSED='62bfeb8ea0550ca595e11117ec316a256a5c579d'
TRAIN_SOURCE='7fb275611f5a54cc9ca190b8b64a03645c66b312'
TRAIN_SOURCE_SHA='0c12916aeb008e5721666df17efbf652abdecd88f9f02eb5328f181c660ba4b2'
HISTORICAL='8942acc3fcd1eaefb69206231a95dd7f1476bd68fb3cdcc0a6a36e5c23c27e52'
POLICY='m463_easy_repeat_support_longtrain_step_035651584.msgpack'
PINS={
 'attempt.json':'78d039f9128abf77b674a2c6948ed55d80e0e194827ee1bccfa60b2ed81f3618',
 'attempt_result.json':'938ea27da478d6a0bd5c3466361a0f78f202cb12c8c2b9e23f884bcc01e71f32',
 'dispatch.started.json':'ca018b7f1dd2d12ecd79e77ace6b10fe95f79569a33ece7525ad92e984d0b64e',
 'm463_brax_ppo_instrumented.py':'20ff6283d8f898284db4fe5d69aaf065648a235da45ddf4d37a1bcfb0e7c4da0',
 POLICY:'1a24ea02572b57e61f809bb035ca84f7e4e8f45714dc34708ade80c54df61c66',
 'm470_fullstate_step_035651584.json':'6551da8a0667570cca7f78bfa7312fdb78c4ab4bb48a4260beea08573f6f5f46',
 'm470_fullstate_step_035651584.msgpack':'e1d50ae82a1ace09ebc4c14767b51eae0adb7ff996e49050b23840d1fb54c7b7',
 'report.json':'04077ab7a1aaf0c29bad2e6c250aeda8e3c0975bbfcace458f788c96c1107d5e',
 'supervisor.terminal.json':'528019b02197cf9981078c7eff17de22e695f8d6992293197b9d15a97dd7dd0d',
 'worker.log':'23c7537bfbd4bc76eb3e3b98a05d67401819508cf41abc208b8b9f291c871094',
 'worker.started.json':'42c878f445c85de2bd5667f28a0b60bb5e52eb834467ad45dae0bfa6143d8b39'}
OUTER='52a260612d201570354b6b6888c9d85b0309d52e4269d3d03884d9a91e5d2ed3'
RECEIPT='fe61e9923e5a7322db094626d773fdadbd316e2690c03d0617c18f8d2ed155c5'
MEMORY='docs/research_rules/RESEARCH_MEMORY.md'

def digest(x):return a.sha(a.canon(x).encode())

def source_identity(root):
    pins=a.runtime_source_identity(root)
    a.req(digest(pins)==TRAIN_SOURCE_SHA,'DEV_LEGACY_SOURCE')
    pins[MODULE]=a.tracked_sha(root,MODULE)
    pins[LAUNCHER]=a.tracked_sha(root,LAUNCHER)
    return pins

def source_commitment(pins):
    base={k:v for k,v in pins.items() if k not in (MODULE,LAUNCHER)}
    a.req(digest(base)==TRAIN_SOURCE_SHA,'DEV_SOURCE_BASE')
    return digest(dict(training_source_sha256=TRAIN_SOURCE_SHA,adapter_sha256=pins[MODULE],launcher_sha256=pins[LAUNCHER]))

def provenance(inputs):
    return digest(dict(source_sha256=source_commitment(inputs['sources']),
        training_report_sha256=PINS['report.json'],historical_provenance_sha256=HISTORICAL,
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
    r=json.loads((out/'report.json').read_bytes());ta=r['authorization']
    a.req(ta['source_head']==TRAIN_SOURCE and ta['source_sha256']==TRAIN_SOURCE_SHA
        and ta['id']==a.ID and ta['output']==str(training),'DEV_TRAIN_SOURCE')
    t.ptr_r10b_closed_marker(root,TRAIN_SOURCE,TRAIN_AUTH,TRAIN_CLOSED,a.MARKER,ta)
    _,old=a.constructor_acceptance(root)
    a.req(digest(old)==TRAIN_SOURCE_SHA and all(a.sha(a.git(root,'show',TRAIN_SOURCE+':'+n))==h for n,h in old.items()),'DEV_TRAIN_HISTORICAL_SOURCE')
    for rel,h in ((str(training)+'_outer.log',OUTER),(str(training)+'_outer.receipt.json',RECEIPT),
                  ('m463_runs/'+a.R3R1_REPORT,ta['static_sha256'])):
        e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    log=root/(str(training)+'_outer.log')
    a.req(json.loads((root/(str(training)+'_outer.receipt.json')).read_bytes())==
        dict(status='CAPTURE_COMPLETE',authorization_head=TRAIN_AUTH,outer_rc=0,tee_rc=0,
        stored_log_bytes=log.stat().st_size,outer_log_sha256=OUTER,promotion_authorized=False),'DEV_TRAIN_RECEIPT')
    ns,adapter=build_training(root)
    a.req(digest(adapter)==a.R2B_ACCEPTANCE['adapter_sha256'],'DEV_TRAIN_READER_PIN')
    x=ns['ptr_clear_lat_read_complete'](out,r,ta)
    a.req(x['decision']=='EXPOSURE_INCONCLUSIVE' and len(x['checks'])==64
        and [k for k,v in x['checks'].items() if not v]==['iarl_completion_credit_half_2']
        and [h['iarl_completion_credit'] for h in x['iarl_halves']]==[1,0],'DEV_OWNER_EXCEPTION')
    tr=json.loads((out/'supervisor.terminal.json').read_bytes())
    a.req(tr['status']=='COMPLETE' and tr['authorization']==ta and tr['producer_rc']==tr['reader_rc']==0
        and tr['report_sha256']==PINS['report.json'] and tr['worker_log_sha256']==PINS['worker.log']
        and tr['stored_log_bytes']==(out/'worker.log').stat().st_size
        and r['artifacts'][POLICY]==auth['policy_sha256'],'DEV_TRAIN_TERMINAL')
    # Explicit immutable, descriptive-only prior results (not new scientific gates).
    mem=a.git(root,'show',TRAIN_SOURCE+':'+MEMORY)
    a.req((root/MEMORY).read_bytes()==mem,'DEV_DESCRIPTIVE_MEMORY')
    pins[MEMORY]=a.sha(mem)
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
    d.update(training_exposure='EXPOSURE_INCONCLUSIVE',exposure_passed=63,exposure_total=64,
        failed_exposure='iarl_completion_credit_half_2',owner_exception=True,
        descriptive_only=dict(source=TRAIN_SOURCE+':'+MEMORY,columns=['survival','recovery5','forward_double_recovery5','gates_passed'],
            M31=[56,42,7,5],M32=[55,42,7,4],M33=[56,43,8,7],
            M34=[56,43,7,6],M35=[54,40,8,4],M36=[55,42,8,6]),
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
           "import sys;from research.active_recovery.evaluate import main;main(sys.argv[1:])"),),
        'ptr_clear_spre_dev_main':(("print('SPRE_DEV_'+role.upper()+'_COMPLETE',flush=True)",
           "print('IARL_DEV_'+role.upper()+'_COMPLETE',flush=True)"),
           ("b'SPRE_DEV_READER_COMPLETE'","b'IARL_DEV_READER_COMPLETE'"))}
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
        exec(compile(tree,'<IARL DEV '+name+'>','exec'),ns)
    a.req(all(ns[n].__globals__ is ns for n in names)
        and e.PTR_CLEAR_SPRE_DEV_OUT!=OUT,'DEV_ISOLATION')
    e.h4m3_no_runtime_imports()
    return ns

def main(argv):
    root=a.ROOT
    authorize(root)
    from .runtime import role_conflicts
    role_conflicts()
    ns=build(root)
    # Admission before reservation: no native work if inputs mismatch.
    if argv==['supervisor']:ns['ptr_clear_spre_dev_inputs'](root)
    return ns['ptr_clear_spre_dev_main'](argv)
