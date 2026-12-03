"""M40-R7 LC1 candidate-only exploratory DEV; isolated frozen M36 evaluator.
No native calls in admission or reader replay; no training or promotion.
"""
import inspect, ast, json, re
from pathlib import Path
from research.active_recovery.v3 import acceptance as a
from research.active_recovery.lc import production as p
from research.active_recovery.binding import patch
from research.active_recovery.acceptance import tracked_sha

OUT=Path('m463_runs/m470_h4_m40_iarl_lc1_dev')
MARKER='H4IARL_LC1_DEV_GO'
ID='H4-M40-IARL-LC1-DEV'
LABEL='IARL_LC1'
LAUNCHER='m463_iarl_lc1_dev_launcher.sh'
MODULE='m463_iarl_lc1_dev.py'
TRAIN_AUTH='c383585421ac413cedc14b08077726f500ebb6bb'
TRAIN_CLOSED='ecb59ae5320baf469215d17c5cf0b341b8ed385c'
TRAIN_SOURCE='b2d9dda11abe4fbf978fbdcc7dde3d3a31f6ac5b'
TRAIN_SOURCE_SHA='d426f81c468bf5b22b32b4a516fade46eaff02ae3737afa433fe7ad68a785f0d'
HISTORICAL='8942acc3fcd1eaefb69206231a95dd7f1476bd68fb3cdcc0a6a36e5c23c27e52'
POLICY='m463_easy_repeat_support_longtrain_step_035651584.msgpack'
PINS={
    'attempt.json':'43fc02bcda3faf40ff40807768f07ca15544da9eb9823218b0734f6fcc41dde0',
    'attempt_result.json':'c30101f6e7929b51ce730a5c2995fc0e4ec87eaa433c5e9564081eebe875cbf6',
    'dispatch.started.json':'366cad7a19b923b83341ba1bd41814f32205991ad87a222fff491319e666fe83',
    'm463_brax_ppo_instrumented.py':'1107b31d5a5f53329be161bdc1e72d8559418ba9548d0d28d07e433cdac5e59f',
    'm463_easy_repeat_support_longtrain_step_035651584.msgpack':'d3251e06543cee112742fc26a520222201aec827dce92458db35144ea98476e5',
    'm470_fullstate_step_035651584.json':'f73a31379e0092bdc161eaf5494555d4d8b89e3998a14d73b26b5f01b340ba4b',
    'm470_fullstate_step_035651584.msgpack':'f8fe29487843c5365e50343ad95a136717e74b161e4f83f77236075f82496f10',
    'report.json':'913555d8730d78e52f54c8d76165a1ca32d1db7d59a520326bad8e92fa26bdb9',
    'supervisor.terminal.json':'a58c8f319fbb9172cd6a4e6e63a14fa5ea73ade1e8fa61de23cc9d0f1898967f',
    'worker.log':'0e4efe8b2cee5996f19962b1ffed48325abcd149df64e8d898e023c834bb662f',
    'worker.started.json':'3323f9df24fa223971b760a191cf4895d6798b9005a591e5cfa881c2d767e8f3',
}
OUTER='8f3208039cf951bf0f041c46a8dd2fcacd6f71d38a35b50f93a659873205e7d9'
RECEIPT='ac137e7818a0d0c59aa3c8b6102e98b828f19250ae6b5e15e55fc662335d7bb6'
FAILED_EXPOSURE=['lc_positive_transfer_half_2']


def digest(x):return a.sha(a.canon(x).encode())

def source_identity(root):
    _,pins=p.binding_acceptance(root)
    a.req(digest(pins)==TRAIN_SOURCE_SHA,'DEV_LC_TRAIN_SOURCE')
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
    training=p.OUT;out=root/training
    a.req(out.is_dir() and not out.is_symlink() and {v.name for v in out.iterdir()}==set(PINS),'DEV_TRAIN_INVENTORY')
    pins={}
    for name,h in PINS.items():
        rel=training/name;e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    r=t.ssrpc_read_json(out/'report.json',1180002);ta=r['authorization']
    q,old=p.binding_acceptance(root)
    a.req(ta==dict(arm='cand',id=p.ID,output=str(training),source_head=TRAIN_SOURCE,
        source_sha256=TRAIN_SOURCE_SHA,generated_sha256=q['generated_sha256'],
        static_sha256=p.BINDING_ACCEPTANCE['report_sha256'],
        parent_sha256='1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a',
        launcher_sha256=old[p.LAUNCHER]),'DEV_TRAIN_SOURCE')
    t.ptr_r10b_closed_marker(root,TRAIN_SOURCE,TRAIN_AUTH,TRAIN_CLOSED,p.MARKER,ta)
    a.req(digest(old)==TRAIN_SOURCE_SHA and all((root/n).read_bytes()==a.git(root,'show',TRAIN_SOURCE+':'+n) for n in old),'DEV_TRAIN_HISTORICAL_SOURCE')
    evidence=[(str(training)+'_outer.log',OUTER),(str(training)+'_outer.receipt.json',RECEIPT)]
    for k,suffix in (('report_sha256','.json'),('log_sha256','_outer.log'),('receipt_sha256','_outer.receipt.json')):
        evidence.append((str(p.QUAL_EVIDENCE/(p.QUAL_STEM+suffix)),p.BINDING_ACCEPTANCE[k]))
    for suffix,h in p.PINS.items():
        evidence.append((str(p.EVIDENCE/(p.STEM+suffix)),h))
    for rel,h in evidence:
        e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    log=root/(str(training)+'_outer.log')
    a.req(a.read(root/(str(training)+'_outer.receipt.json'))==
        dict(status='CAPTURE_COMPLETE',authorization_head=TRAIN_AUTH,outer_rc=0,tee_rc=0,
            stored_log_bytes=4804,outer_log_sha256=OUTER,promotion_authorized=False)
        and log.stat().st_size==4804,'DEV_TRAIN_RECEIPT')
    ns,adapter=p.build(root)
    a.req(adapter==q['adapter'] and digest(adapter)==q['adapter_sha256'],'DEV_TRAIN_READER_PIN')
    x=ns['ptr_clear_lat_read_complete'](out,r,ta)
    a.req(x['decision']=='EXPOSURE_INCONCLUSIVE' and len(x['checks'])==90
        and all(type(v) is bool for v in x['checks'].values())
        and {k for k,v in x['checks'].items() if not v}==set(FAILED_EXPOSURE)
        and sum(x['checks'].values())==89
        and [h['iarl3_positive_transfer'] for h in x['iarl3_halves']]==[2,0]
        and [h['iarl3_final_marginal_pos'] for h in x['iarl3_halves']]==[4,12]
        and [h['iarl3_cycle_safe'] for h in x['iarl3_halves']]==[3,0]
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
    return {LABEL:e.ptr_red_dev_pin(root,p.OUT/POLICY,auth['policy_sha256'])}

def decision(official,r12,m12,clear,fresh):
    import m463_gate3_cp_eval as e
    a.req(all(g['policy']==LABEL for g in fresh['groups']),'DEV_LABEL')
    projected=dict(fresh,groups=[dict(g,policy='PTR_CLEAR_LAT') for g in fresh['groups']])
    d=e.ptr_clear_lat_dev_decision(official,r12,m12,clear,projected)
    a.req(len(d['checks'])==14,'DEV_GATE_COUNT')
    d.update(training_exposure='EXPOSURE_INCONCLUSIVE',exposure_passed=89,exposure_total=90,
        failed_exposure=FAILED_EXPOSURE,owner_exception=True,
        descriptive_only=dict(source=TRAIN_SOURCE+':docs/research_rules/M40_IARL_LC.md',
            columns=['survival','recovery5','forward_double_recovery5','gates_passed'],
            M31=[56,42,7,5],M32=[55,42,7,4],M33=[56,43,8,7],
            M34=[56,43,7,6],M35=[54,40,8,4],M36=[55,42,8,6],M37=[56,44,8,10],M38=[55,42,8,5],M39=[54,42,8,5]),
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
           "import sys;from m463_iarl_lc1_dev import main;main(sys.argv[1:])"),),
        'ptr_clear_spre_dev_main':(("print('SPRE_DEV_'+role.upper()+'_COMPLETE',flush=True)",
           "print('IARL_LC1_DEV_'+role.upper()+'_COMPLETE',flush=True)"),
           ("b'SPRE_DEV_READER_COMPLETE'","b'IARL_LC1_DEV_READER_COMPLETE'"))}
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
        exec(compile(tree,'<IARL-LC1 DEV '+name+'>','exec'),ns)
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
    a.req(not {a.ROLE,a.BOOT,p.ROLE,p.BOOT}.intersection(os.environ),'DEV_TRAIN_ROLE_CONFLICT')
    ns=build(root)
    # Admission before reservation: no native work if inputs mismatch.
    if argv==['supervisor']:ns['ptr_clear_spre_dev_inputs'](root)
    return ns['ptr_clear_spre_dev_main'](argv)
