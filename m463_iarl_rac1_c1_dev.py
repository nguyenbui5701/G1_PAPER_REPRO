"""M41-R7 RAC1-C1 candidate-only exploratory DEV; isolated frozen M36 evaluator.
No native calls in admission or reader replay; no training or promotion.
"""
import inspect, ast, json, re
from pathlib import Path
from research.active_recovery.v3 import acceptance as a
from research.active_recovery.rac import production as p
from research.active_recovery.binding import patch
from research.active_recovery.acceptance import tracked_sha

OUT=Path('m463_runs/m470_h4_m41_iarl_rac1_c1_dev')
MARKER='H4IARL_RAC1_C1_DEV_GO'
ID='H4-M41-IARL-RAC1-C1-DEV'
LABEL='IARL_RAC1_C1'
LAUNCHER='m463_iarl_rac1_c1_dev_launcher.sh'
MODULE='m463_iarl_rac1_c1_dev.py'
TRAIN_AUTH='acb50470391d8359ca6521396ac8f31e121db799'
TRAIN_REVIEW='f23dc1d0dc0b4e1d8e9c2013f072262e2a4f3719'
TRAIN_CLOSED='84d69ac4c4ca02629a964c42db987c74281969bf'
TRAIN_SOURCE='ec7b66700d0996384123c3c11bc8b63c9c55d8ef'
TRAIN_SOURCE_SHA='fbe6bee03449747e409f11e3cfb52c5ff5ca74578ccc5c915cee02eb939e134c'
HISTORICAL='8942acc3fcd1eaefb69206231a95dd7f1476bd68fb3cdcc0a6a36e5c23c27e52'
POLICY='m463_easy_repeat_support_longtrain_step_035651584.msgpack'
PINS={
    "attempt.json": "0dfb7970b95310931bfef600527f019ca52341711abc9b5a501c27725bc83c1f",
    "attempt_result.json": "c3eb899b9b52cc2cce82bd630c15838cb9d7a334c3f33b39e7bf2da104faf2eb",
    "dispatch.started.json": "680bbf5f7ac96c6d265e1ab9f1e779caa8370384f72a3a621fb928c97bf5e687",
    "m463_brax_ppo_instrumented.py": "e6fa1e34b849817da5d5ce56d8318f9183c14ecbf73172eedd6c815a409d59fe",
    "m463_easy_repeat_support_longtrain_step_035651584.msgpack": "50192c06ed8ed2db58a030fb2343a47f3b24924833b655cd6143933f210eeda6",
    "m470_fullstate_step_035651584.json": "99d7732d4debbb39592799c7cf0eb9684955e408662b9076d70c97bb294b3faf",
    "m470_fullstate_step_035651584.msgpack": "71ee1a699f7b5f4915a6d81a3cb492b8225da92382b8d37aa4a9f2b99578f5a7",
    "report.json": "f74754361ffbc95cbd9cc3fa28b613382f0b0e6951519ddd9486c5b203e04a15",
    "supervisor.terminal.json": "2a91182eb223e038db235761fc1907e75e88ed6dffa8b5a783e6d7fcbc2aad80",
    "worker.log": "a45d401cd8005e2328288244c59678590578a468e047cb181761091831e63888",
    "worker.started.json": "834142d791df9d8cdce5f4665859ebdc92a58a890637caa95de38c933ce73d6c"
}
OUTER='0f2eced7cc1d578df9d010b635f8cc35a85b789e6a468b4174441e09cee187a5'
RECEIPT='836884728fe076c7f86fd36632511db2be11efdb2b95c1f6201f62922b2ccff3'
FAILED_EXPOSURE=["rac_unsafe_rate_half_1","rac_ctrl_only_rate_half_1","rac_first_ctrl_rate_half_1","rac_unsafe_rate_half_2","rac_ctrl_only_rate_half_2","rac_first_ctrl_rate_half_2","rac_safe_half_2"]


def digest(x):return a.sha(a.canon(x).encode())

def source_identity(root):
    pins=p.c3_manifest(root)
    a.req(digest(pins)==TRAIN_SOURCE_SHA,'DEV_RAC_TRAIN_SOURCE')
    a.req(all((root/n).read_bytes()==a.git(root,'show',TRAIN_SOURCE+':'+n) for n in pins),'DEV_TRAIN_HISTORICAL_SOURCE')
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
    training=p.C3_OUT;out=root/training
    a.req(out.is_dir() and not out.is_symlink() and {v.name for v in out.iterdir()}==set(PINS),'DEV_TRAIN_INVENTORY')
    pins={}
    for name,h in PINS.items():
        rel=training/name;e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    r=t.ssrpc_read_json(out/'report.json',1546341);ta=p.auth_schema(r['authorization'])
    old=p.c3_manifest(root)
    a.req(ta==dict(arm='cand',id=p.C3_ID,output=str(training),source_head=TRAIN_SOURCE,
        source_sha256=TRAIN_SOURCE_SHA,generated_sha256=p.C3_GENERATED_SHA,
        static_sha256=p.C2_PINS['.json'],parent_sha256=p.PARENT,
        launcher_sha256=old[p.C3_LAUNCHER]),'DEV_TRAIN_SOURCE')
    # The exact SA review commit intervenes between consumed authorization
    # and root-only closure. Do not call the historical immediate-child helper.
    git=lambda *args:a.git(root,*args)
    rules='G1_RESEARCH_RULES.md'
    clean=git('show',TRAIN_SOURCE+':'+rules)
    marker=clean+(p.C3_MARKER+': '+a.canon(ta)+'\n').encode()
    a.req(git('rev-parse',TRAIN_SOURCE+':'+rules).decode().strip()=='e09c35a82f06a97fe5406ba36bb3fd9664913583'
        and git('show',TRAIN_AUTH+':'+rules)==git('show',TRAIN_REVIEW+':'+rules)==marker
        and git('show',TRAIN_CLOSED+':'+rules)==clean
        and git('rev-list','--parents','-n','1',TRAIN_AUTH).decode().split()==[TRAIN_AUTH,TRAIN_SOURCE]
        and git('rev-list','--parents','-n','1',TRAIN_REVIEW).decode().split()==[TRAIN_REVIEW,TRAIN_AUTH]
        and git('rev-list','--parents','-n','1',TRAIN_CLOSED).decode().split()==[TRAIN_CLOSED,TRAIN_REVIEW]
        and all(git('diff','--name-only',h+'^',h).splitlines()==[rules.encode()]
                for h in (TRAIN_AUTH,TRAIN_CLOSED)), 'DEV_TRAIN_HISTORICAL_MARKER')
    t.ptr_r4b_lineage(root,TRAIN_CLOSED,t.ptr_head(root))
    a.req(digest(old)==TRAIN_SOURCE_SHA and all((root/n).read_bytes()==git('show',TRAIN_SOURCE+':'+n) for n in old),'DEV_TRAIN_HISTORICAL_SOURCE')
    for rel,h in old.items():
        e.ptr_red_dev_pin(root,Path(rel),h);pins[rel]=h
    for rel,h in ((str(training)+'_outer.log',OUTER),(str(training)+'_outer.receipt.json',RECEIPT)):
        e.ptr_red_dev_pin(root,rel,h);pins[rel]=h
    log=root/(str(training)+'_outer.log')
    a.req(a.read(root/(str(training)+'_outer.receipt.json'))==
        dict(status='CAPTURE_COMPLETE',authorization_head=TRAIN_AUTH,outer_rc=0,tee_rc=0,
            stored_log_bytes=4871,outer_log_sha256=OUTER,promotion_authorized=False)
        and log.stat().st_size==4871,'DEV_TRAIN_RECEIPT')
    ns,adapter=p.build(root)
    a.req(digest(adapter)==p.R5C_ADAPTER_SHA,'DEV_TRAIN_READER_PIN')
    x=ns['ptr_clear_lat_read_complete'](out,r,ta)
    a.req(x['decision']=='EXPOSURE_INCONCLUSIVE' and len(x['checks'])==110
        and all(type(v) is bool for v in x['checks'].values())
        and {k for k,v in x['checks'].items() if not v}==set(FAILED_EXPOSURE)
        and sum(x['checks'].values())==103
        and [h['iarl3_positive_transfer'] for h in x['iarl3_halves']]==[3,2]
        and [h['iarl3_final_marginal_pos'] for h in x['iarl3_halves']]==[3,9]
        and [h['iarl3_cycle_safe'] for h in x['iarl3_halves']]==[4,2]
        and x['lc']['lc_loss_all_visits']==49807360,'DEV_TRAIN_EXPOSURE')
    tr=a.read(out/'supervisor.terminal.json')
    a.req(tr['status']=='COMPLETE' and tr['authorization']==ta and tr['producer_rc']==tr['reader_rc']==0
        and tr['report_sha256']==PINS['report.json'] and tr['worker_log_sha256']==PINS['worker.log']
        and tr['stored_log_bytes']==(out/'worker.log').stat().st_size
        and r['artifacts'][POLICY]==auth['policy_sha256'],'DEV_TRAIN_TERMINAL')
    e.h4m3_no_runtime_imports()
    return pins


def policy_paths(root):
    import m463_gate3_cp_eval as e
    auth=authorize(root)
    return {LABEL:e.ptr_red_dev_pin(root,p.C3_OUT/POLICY,auth['policy_sha256'])}

def decision(official,r12,m12,clear,fresh):
    import m463_gate3_cp_eval as e
    a.req(all(g['policy']==LABEL for g in fresh['groups']),'DEV_LABEL')
    projected=dict(fresh,groups=[dict(g,policy='PTR_CLEAR_LAT') for g in fresh['groups']])
    d=e.ptr_clear_lat_dev_decision(official,r12,m12,clear,projected)
    a.req(len(d['checks'])==14,'DEV_GATE_COUNT')
    d.update(training_exposure='EXPOSURE_INCONCLUSIVE',exposure_passed=103,exposure_total=110,
        failed_exposure=FAILED_EXPOSURE,owner_exception=True,
        descriptive_only=dict(source=TRAIN_SOURCE+':docs/research_rules/M41_IARL_RAC.md',
            columns=['survival','recovery5','forward_double_recovery5','gates_passed'],
            M31=[56,42,7,5],M32=[55,42,7,4],M33=[56,43,8,7],
            M34=[56,43,7,6],M35=[54,40,8,4],M36=[55,42,8,6],M37=[56,44,8,10],M38=[55,42,8,5],M39=[54,42,8,5],M40=[56,44,8,8]),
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
           "import sys;from m463_iarl_rac1_c1_dev import main;main(sys.argv[1:])"),),
        'ptr_clear_spre_dev_main':(("print('SPRE_DEV_'+role.upper()+'_COMPLETE',flush=True)",
           "print('IARL_RAC1_C1_DEV_'+role.upper()+'_COMPLETE',flush=True)"),
           ("b'SPRE_DEV_READER_COMPLETE'","b'IARL_RAC1_C1_DEV_READER_COMPLETE'"))}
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
        exec(compile(tree,'<IARL-RAC1-C1 DEV '+name+'>','exec'),ns)
    a.req(all(ns[n].__globals__ is ns for n in names)
        and e.PTR_CLEAR_SPRE_DEV_OUT!=OUT,'DEV_ISOLATION')
    e.h4m3_no_runtime_imports()
    return ns

def main(argv):
    root=a.ROOT
    authorize(root)
    from research.active_recovery.v3.runtime import role_conflicts
    import os
    role_conflicts()
    a.req(not {a.ROLE,a.BOOT,p.C3_ROLE,p.C3_BOOT,p.lc.ROLE,p.lc.BOOT,'IARL_RAC1_CHILD_ROLE','IARL_RAC1_BOOTSTRAP_SHA256'}.intersection(os.environ),'DEV_TRAIN_ROLE_CONFLICT')
    ns=build(root)
    # Admission before reservation: no native work if inputs mismatch.
    if argv==['supervisor']:ns['ptr_clear_spre_dev_inputs'](root)
    return ns['ptr_clear_spre_dev_main'](argv)
