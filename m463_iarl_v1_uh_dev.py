"""V1-UH R1 candidate-only exploratory DEV; distinct exact root GO required."""
import inspect, ast, json, re
from pathlib import Path
from research.active_recovery import acceptance as a
from research.active_recovery.binding import patch, build as build_training
from research.active_recovery.evaluate import digest

OUT=Path('m463_runs/m470_h4_iarl_v1_uh_h_budget_r1_dev')
TRAIN=Path('m463_runs/m470_h4_iarl_v1_uh_h_budget_r1')
MARKER='H4IARL_V1_UH_DEV_GO'
TRAIN_MARKER='H4IARL_V1_UH_PPO_R1_GO'
ID='H4-IARL-V1-UH-R1-EXPLORATORY-DEV'
LABEL='IARL_V1_UH'
LAUNCHER='m463_iarl_v1_uh_dev_launcher.sh'
MODULE='m463_iarl_v1_uh_dev.py'
TRAIN_AUTH='78a3fdd3434996111f032f07dd36bf5810b42d34'
TRAIN_SOURCE='7d5babdc0c19c3be9360dd50d5bf618c46f24ee7'
TRAIN_CONTRACT='7475b307330c5a05c5904bc84bfbb9811c84964c1ed40fc8115204dc873b05dd'
PAIR='34cc0b0d489145c1e93e9286ccac7adc7adb17ac4cb3a14dac7d3532b429b78d'
HISTORICAL='8942acc3fcd1eaefb69206231a95dd7f1476bd68fb3cdcc0a6a36e5c23c27e52'
POLICY='m463_easy_repeat_support_longtrain_step_035651584.msgpack'
PINS={
  "attempt.json": "e5cd181dc5605d07941159327ed9d95e1d97123bb4afd06127dc0c99a9af5082",
  "worker.log": "40f1205c5aebbd31088fda802e561e3f8a2fa662136546da531092ee491abacd",
  "worker.started.json": "179fd51521574b4736afafda2178bae2d97c2b982720232b820cb35863fe61cb",
  "m463_brax_ppo_instrumented.py": "1c3d5e74ef2902aa063471e26844c3577b36dd460c9a44e8ed954e790b01758e",
  "m463_easy_repeat_support_longtrain_step_035651584.msgpack": "97c99943608e8f816eeeb19ee1c2f683793667327c679af77a2e0bdc045a64bb",
  "dispatch.started.json": "068f69895858b69935abe45a615549c845db399efe3a134bdc44e1d4367983e7",
  "m470_fullstate_step_035651584.msgpack": "fd893039af086d3462ad3db9926ae64199f529ea3667c5e3168ad8a19b9b483d",
  "m470_fullstate_step_035651584.json": "5cd8676e1cc5fec599faa6e1742288049d92eec58f811ab045d881adec6cf70c",
  "attempt_result.json": "38c81b3c1f0f11a1ed368a1aa76d09aa5b2234b1d53f81456302d188056baf0d",
  "report.json": "d93cc2454c75c6c4ff18e048efb6e975599ff658973bd939b51029c90fcd3bef",
  "supervisor.terminal.json": "c8925108f5cb4a7c6fed5f12c78690cd2d7374ff089bb1d1b93127ebf97ea85a"
}
OUTER='eba885b263e3ee3726dde1da336eae982d2c5cf5577e5577cfe669a0c036da50'
RECEIPT='fc37f5d6a5534301b8854b78bf533e76b348de2700c65e0917fb85012d4ef76a'
REGRESSION='9ecc84b0ff8effe8236e1531064cb7811ca9fc8372c53d00b5962f5d99e373dc'
FAILED=['iarl_completion_credit_half_1','iarl_completion_credit_half_2']

def source_identity(root):
    root=Path(root).resolve()
    changes=a.git(root,'diff','--name-only',TRAIN_AUTH,'HEAD').decode().splitlines()
    a.req(all(n in (MODULE,LAUNCHER,'G1_RESEARCH_RULES.md') or n.startswith('docs/research_rules/') for n in changes),'UHDEV_SOURCE_SCOPE')
    pins=a.runtime_source_identity(root)
    names=[n for n in a.git(root,'ls-files','research/active_recovery').decode().splitlines() if n.endswith('.py')]
    for n in (*names,MODULE,LAUNCHER,'m463_gate3_cp_eval.py','m463_iarl_v1_uh_ppo_launcher.sh'):
        pins[n]=a.tracked_sha(root,n)
    return pins

def source_commitment(pins):
    return digest(pins)

def provenance(inputs):
    return digest(dict(source_sha256=source_commitment(inputs['sources']),
        training_pins=PINS,training_outer=OUTER,training_receipt=RECEIPT,training_regression=REGRESSION,
        historical_provenance_sha256=HISTORICAL,promotion_authorized=False))

def authorize(root):
    root=Path(root).resolve();raw=(root/'G1_RESEARCH_RULES.md').read_bytes()
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw);prefix=(MARKER+': ').encode()
    a.req(len(lines)==1 and lines[0].startswith(prefix),'UHDEV_HELD')
    auth=json.loads(lines[0][len(prefix):])
    fields={'id','output','source_head','source_sha256','launcher_sha256','provenance_sha256',
        'training_report_sha256','training_terminal_sha256','policy_sha256','training_auth_head',
        'training_closure_head','training_outer_log_sha256','training_outer_receipt_sha256'}
    a.req(set(auth)==fields and all(type(v) is str for v in auth.values())
        and auth['id']==ID and auth['output']==str(OUT) and auth['training_auth_head']==TRAIN_AUTH
        and auth['training_report_sha256']==PINS['report.json'] and auth['training_terminal_sha256']==PINS['supervisor.terminal.json']
        and auth['policy_sha256']==PINS[POLICY] and auth['training_outer_log_sha256']==OUTER and auth['training_outer_receipt_sha256']==RECEIPT
        and all(re.fullmatch('[0-9a-f]{40}',auth[k]) for k in ('source_head','training_auth_head','training_closure_head'))
        and all(re.fullmatch('[0-9a-f]{64}',auth[k]) for k in fields-{'id','output','source_head','training_auth_head','training_closure_head'}),'UHDEV_AUTH_SCHEMA')
    before=a.git(root,'show','HEAD^:G1_RESEARCH_RULES.md')
    a.req(raw==before+prefix+a.canon(auth).encode()+b'\n'
        and a.git(root,'symbolic-ref','--short','HEAD').strip()==b'experiment/iarl-v1-recovery'
        and a.git(root,'rev-parse','HEAD^').decode().strip()==auth['source_head']
        and a.git(root,'diff','--name-only','HEAD^','HEAD').splitlines()==[b'G1_RESEARCH_RULES.md']
        and not a.git(root,'status','--porcelain','--untracked-files=no'),'UHDEV_ROOT_CHILD')
    pins=source_identity(root)
    a.req(auth['source_sha256']==source_commitment(pins) and auth['launcher_sha256']==pins[LAUNCHER]
        and auth['provenance_sha256']==provenance(dict(sources=pins)),'UHDEV_AUTH_SOURCE')
    return auth

def assert_live(root,auth):
    a.req(authorize(root)==auth,'UHDEV_AUTH_CHANGED')

def check_training_closure(root,closure,pair):
    """Exact root-only closure after held DEV preparation; no historical helper edits."""
    import m463_push_ppo_train as t
    p='G1_RESEARCH_RULES.md'
    old=a.git(root,'show',TRAIN_SOURCE+':'+p)
    # R1 was admitted using its authored JSON order, not sorted serialization.
    # Verify the exact immutable historical bytes and the canonical pair separately.
    marked=a.git(root,'show',TRAIN_AUTH+':'+p)
    line=marked[len(old):]
    prefix=(TRAIN_MARKER+': ').encode()
    a.req(marked.startswith(old) and line.startswith(prefix) and line.endswith(b'\n')
        and len(line.splitlines())==1 and json.loads(line[len(prefix):])==pair
        and digest(pair)==PAIR,'UHDEV_HISTORICAL_MARKER_BYTES')
    a.req(a.git(root,'rev-parse',TRAIN_SOURCE+':'+p).strip()==b'e09c35a82f06a97fe5406ba36bb3fd9664913583'
        and a.git(root,'rev-list','--parents','-n','1',TRAIN_AUTH).decode().split()==[TRAIN_AUTH,TRAIN_SOURCE]
        and a.git(root,'diff','--name-only',TRAIN_SOURCE,TRAIN_AUTH).splitlines()==[p.encode()]
        and a.git(root,'show',TRAIN_AUTH+':'+p)==marked,'UHDEV_HISTORICAL_MARKER')
    chain=a.git(root,'rev-list','--parents','-n','1',closure).decode().split()
    a.req(len(chain)==2 and chain[0]==closure,'UHDEV_CLOSURE_PARENT')
    parent=chain[1]
    t.ptr_r4b_lineage(root,TRAIN_AUTH,parent)
    t.ptr_r4b_lineage(root,closure,a.git(root,'rev-parse','HEAD').decode().strip())
    a.req(a.git(root,'show',parent+':'+p)==marked and a.git(root,'show',closure+':'+p)==old
        and a.git(root,'diff','--name-only',parent,closure).splitlines()==[p.encode()]
        and not a.git(root,'log','--format=%H',TRAIN_AUTH+'..'+parent,'--',p).strip(),'UHDEV_ROOT_ONLY_CLOSURE')
    # Intervening commits may only prepare this held evaluator/governance; no
    # runtime source drift or root-marker edit before the distinct closure.
    current=parent
    while current!=TRAIN_AUTH:
        row=a.git(root,'rev-list','--parents','-n','1',current).decode().split()
        a.req(len(row)==2 and row[0]==current,'UHDEV_HELD_LINEAGE')
        changes=a.git(root,'diff','--name-only',row[1],current).decode().splitlines()
        a.req(all(n in (MODULE,LAUNCHER) or n.startswith('docs/research_rules/') for n in changes),
            'UHDEV_HELD_SCOPE')
        current=row[1]

def historical_pair(root,auth):
    import m463_push_ppo_train as t
    from research.active_recovery.train import uhp_matched_contract
    raw=a.git(root,'show',TRAIN_AUTH+':G1_RESEARCH_RULES.md')
    prefix=(TRAIN_MARKER+': ').encode()
    lines=[v for v in raw.splitlines() if v.startswith(prefix)]
    a.req(len(lines)==1,'UHDEV_TRAIN_MARKER')
    pair=json.loads(lines[0][len(prefix):])
    a.req(digest(pair)==PAIR and pair['source_head']==TRAIN_SOURCE
        and pair['contract_sha256']==TRAIN_CONTRACT==digest(uhp_matched_contract())
        and set(pair['arms'])=={'cand'},'UHDEV_TRAIN_CONTRACT')
    check_training_closure(root,auth['training_closure_head'],pair)
    return dict(id=pair['id']+'-CAND',arm='cand',output=str(TRAIN),
        source_head=TRAIN_SOURCE,contract_sha256=TRAIN_CONTRACT,
        launcher_sha256=pair['launcher_sha256'],pair_sha256=PAIR,
        parent_sha256=uhp_matched_contract()['parent_sha256'],**pair['arms']['cand'])

def train_inputs(root,auth):
    import m463_push_ppo_train as t
    import m463_gate3_cp_eval as e
    from research.active_recovery import runtime as rt
    from research.active_recovery.train import uhp_matched_contract
    root=Path(root).resolve();e.h4m3_no_runtime_imports();out=root/TRAIN
    a.req(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(PINS),'UHDEV_TRAIN_INVENTORY')
    pins={}
    for name,h in PINS.items():
        rel=TRAIN/name;e.ptr_red_dev_pin(root,rel,h);pins[str(rel)]=h
    for suffix,h in (('_outer.log',OUTER),('_outer.receipt.json',RECEIPT),('_regression.json',REGRESSION)):
        rel=str(TRAIN)+suffix;e.ptr_red_dev_pin(root,rel,h);pins[rel]=h
    r=json.loads((out/'report.json').read_bytes());ta=historical_pair(root,auth)
    a.req(r['authorization']==ta,'UHDEV_TRAIN_AUTH')
    contract=uhp_matched_contract()
    a.req(r['spec']==dict(id=ta['id'],arm='cand',output=str(TRAIN),rollouts=list(t.PTR_CLEAR_ROLLOUTS),
        budget=dict(t.PTR_CLEAR_CAP),parent_sha256=ta['parent_sha256'],objective='V1_H_BUDGET',
        historical_control=contract['historical_control'],regression_sha256=REGRESSION,promotion_authorized=False)
        and r['parent']==rt.uhp_parent_match(root)
        and r['hardware_scaled_config']==dict(r['parent']['config'],num_timesteps=9961472,num_evals=3)
        and r['reward']==r['parent']['reward'] and r['dependencies']==r['parent']['dependencies'],'UHDEV_TRAIN_SPEC')
    rt.uhp_historical_reference(root,ta)
    a.req(rt.uhp_regression_receipt(root,ta)==REGRESSION,'UHDEV_REGRESSION')
    log=root/(str(TRAIN)+'_outer.log')
    a.req(json.loads((root/(str(TRAIN)+'_outer.receipt.json')).read_bytes())==
        dict(status='CAPTURE_COMPLETE',authorization_head=TRAIN_AUTH,arm='cand',outer_rc=0,tee_rc=0,
        stored_log_bytes=log.stat().st_size,outer_log_sha256=OUTER,promotion_authorized=False),'UHDEV_TRAIN_RECEIPT')
    ns,adapter=build_training(root,uhp_arm='cand')
    a.req(digest(adapter)==ta['adapter_sha256'],'UHDEV_TRAIN_ADAPTER')
    x=ns['ptr_clear_lat_read_complete'](out,r,ta)
    a.req(x['decision']=='EXPOSURE_INCONCLUSIVE' and len(x['checks'])==64
        and sorted(k for k,v in x['checks'].items() if not v)==FAILED
        and [h['uhp_finish_marginal'] for h in x['uhp_halves']]==[0,0],'UHDEV_OWNER_EXCEPTION')
    tr=json.loads((out/'supervisor.terminal.json').read_bytes())
    a.req(tr==dict(status='COMPLETE',authorization=ta,report_sha256=PINS['report.json'],producer_rc=0,reader_rc=0,
        worker_log_sha256=PINS['worker.log'],stored_log_bytes=(out/'worker.log').stat().st_size)
        and r['artifacts'][POLICY]==PINS[POLICY],'UHDEV_TRAIN_TERMINAL')
    att=json.loads((out/'attempt.json').read_bytes());w=json.loads((out/'worker.started.json').read_bytes())
    a.req(att['authorization']==ta and att['authorization_head']==TRAIN_AUTH and w['authorization']==ta
        and type(att['parent_pid']) is int and type(w['pid']) is int and att['parent_pid']>0 and w['pid']>0
        and att['parent_pid']!=w['pid']
        and json.loads((out/'dispatch.started.json').read_bytes())==t.ptr_r4b_dispatch_receipt(att,w)
        and json.loads((out/'attempt_result.json').read_bytes())==dict(status='COMPLETE',authorization=ta,
            report_sha256=PINS['report.json'],producer_rc=0),'UHDEV_TRAIN_DISPATCH')
    return pins

def policy_paths(root):
    import m463_gate3_cp_eval as e
    auth=authorize(root)
    return {LABEL:e.ptr_red_dev_pin(root,TRAIN/POLICY,auth['policy_sha256'])}

def decision(official,r12,m12,clear,fresh):
    import m463_gate3_cp_eval as e
    from research.active_recovery.train import uhp_matched_contract
    a.req(all(g['policy']==LABEL for g in fresh['groups']),'UHDEV_LABEL')
    projected=dict(fresh,groups=[dict(g,policy='PTR_CLEAR_LAT') for g in fresh['groups']])
    d=e.ptr_clear_lat_dev_decision(official,r12,m12,clear,projected)
    contract=uhp_matched_contract()['evaluation_contract']
    a.req(len(d['checks'])==14 and set(d['checks'])==set(contract['frozen_gates']),'UHDEV_GATE_COUNT')
    d.update(training_exposure='EXPOSURE_INCONCLUSIVE',exposure_passed=62,exposure_total=64,
        failed_exposure=list(FAILED),owner_exception=True,
        descriptive_only=dict(reference='M37-R4 historical same-case; no fresh replication',
            M37=contract['historical_counts'],M37_failed=contract['historical_failed'],
            M37_report_sha256=contract['historical_report_sha256']),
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
           "import sys;from m463_iarl_v1_uh_dev import main;main(sys.argv[1:])"),),
        'ptr_clear_spre_dev_main':(("print('SPRE_DEV_'+role.upper()+'_COMPLETE',flush=True)",
           "print('IARL_UHDEV_'+role.upper()+'_COMPLETE',flush=True)"),
           ("b'SPRE_DEV_READER_COMPLETE'","b'IARL_UHDEV_READER_COMPLETE'"))}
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
    from research.active_recovery.runtime import role_conflicts
    role_conflicts()
    ns=build(root)
    # Admission before reservation: no native work if inputs mismatch.
    if argv==['supervisor']:ns['ptr_clear_spre_dev_inputs'](root)
    return ns['ptr_clear_spre_dev_main'](argv)
