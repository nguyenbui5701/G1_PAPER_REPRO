"""NDC3 exact future authority. Source GO is not execution GO. No writes."""
import json
import re
from pathlib import Path
from . import scphc_r4_ndc_authority as prior
from . import scphc_r4_ndc_live_sources as old
from . import scphc_r4_ndc3_live_sources as live
from . import scphc_r4_ndc2_held as adapter
from . import scphc_r4_ndc3_preflight as history
from . import scphc_r4_ndc2_authority as ndc2
from . import scphc_r4_ndc3_inventory as inventory
from .scphc_r4_ndc_authority import git,txt,sha,blob

ROOT=prior.ROOT
OLD=ndc2.MARKER
MARKER='H4IARL_V1_SCPHC_R4_NDC3_GO'
ID='H4-IARL-V1-SCPHC-R4-NDC3'
BRANCH='experiment/iarl-v1-scphc-r4-ndc3'
REVIEW='review/iarl-v1-scphc-r4-ndc3-held'
LAUNCHER='m463_iarl_v1_scphc_r4_ndc3_launcher.sh'
SEAL='docs/research_rules/SCPHC_R4_NDC3_FINAL_LIVE_ADMISSION.json'
OWNER='docs/research_rules/SCPHC_R4_NDC3_OWNER_DECISION.json'
CPU=ndc2.CPU
CPU_BLOB='703d152ed46c5e7b164fac07d21dbe9734e60f9c'
OLD_ROOT_BLOB='f48b9d587a6ee993602a276d9bc1f4f0439611e9'
FOCUSED_COUNT=inventory.EXPECTED_COUNT
PATHS={k:'research/active_recovery/'+v+'.py' for k,v in {
    'authority':'scphc_r4_ndc3_authority','runtime':'scphc_r4_ndc3_runtime',
    'live':'scphc_r4_ndc3_live_sources','preflight':'scphc_r4_ndc3_preflight',
    'adapter':'scphc_r4_ndc2_held','adapter_tests':'test_scphc_r4_ndc2_held',
    'route_tests':'test_scphc_r4_ndc3_runtime','inherited_tests':'test_scphc_r4_ndc_runtime',
    'inherited_runtime':'scphc_r4_ndc_runtime','inherited_preflight':'scphc_r4_ndc_preflight',
    'inherited_live':'scphc_r4_ndc_live_sources'}.items()}
PATHS['launcher']=LAUNCHER
PATHS['inventory']='research/active_recovery/scphc_r4_ndc3_inventory.py'
PATHS.update({'focused_'+n:'research/active_recovery/test_scphc_r4_'+n+'.py' for n in inventory.SPECS})
PATHS.update({'previous_'+k:v for k,v in ndc2.PATHS.items()})


def req(ok,why):
    if not ok:raise ValueError('NDC3_AUTH_'+why)


def exact_json(raw):
    req(type(raw) is bytes and 0<len(raw)<=65536,'JSON_SIZE')
    value=json.loads(raw)
    req(raw==live.canonical(value)+b'\n','JSON_CANONICAL')
    return value


def contract(root):
    root=Path(root)
    c=old.load_contract(root)
    raw=(root/CPU).read_bytes()
    req(blob(raw)==CPU_BLOB,'CPU_PIN')
    p=json.loads(raw)
    req(p['status']=='NDC2_HELD_NUMERICAL_CPU_PASS' and p['tests']==12 and
        p['projection']['candidate_sha256']==adapter.CANDIDATE_SHA and
        p['projection']['original_sha256']==adapter.ORIGINAL_SHA and
        p['native_verified'] is p['production_authorized'] is False,'CPU_SCOPE')
    return dict(c,id=ID,output=live.OUTPUT,prior_marker=OLD,proposed_marker=MARKER,
                prior_authorized_head=history.NDC2_HEAD,cpu_receipt_sha256=sha(raw),
                collision_candidate_sha256=adapter.CANDIDATE_SHA,collision_driver_blob=adapter.DRIVER_BLOB,
                focused_count=FOCUSED_COUNT,inherited_focused_count=inventory.INHERITED_COUNT,
                prior_stop_evidence=history.NDC2_PINS,prior_stop_outer=history.NDC2_OUTER)


def proof_fields(root,source_head,projection):
    c=contract(root)
    return dict(status='NDC3_FINAL_LIVE_STATIC_HELD_PASS',source_head=source_head,
        static_receipt_sha256=old.RECEIPT_SHA,cpu_receipt_sha256=c['cpu_receipt_sha256'],
        numerical_contract_sha256=sha(live.canonical(c)),projection_sha256=projection,
        runtime_sources={k:sha((Path(root)/p).read_bytes()) for k,p in PATHS.items()},
        numerical_approved=False,empirical_b8_exception_approved=False,b8_closed=False,
        native_verified=False,typed_restore_verified=False,marker_issued=False,production_authorized=False)


def seal_value(raw):
    r=exact_json(raw)
    req(set(r)=={'status','source_head','static_receipt_sha256','cpu_receipt_sha256',
        'numerical_contract_sha256','projection_sha256','runtime_sources','numerical_approved',
        'empirical_b8_exception_approved','b8_closed','native_verified','typed_restore_verified',
        'marker_issued','production_authorized'},'SEAL_SCHEMA')
    req(r['status']=='NDC3_FINAL_LIVE_STATIC_HELD_PASS' and re.fullmatch('[0-9a-f]{40}',r['source_head'])
        and r['static_receipt_sha256']==old.RECEIPT_SHA and
        all(r[k] is False for k in ('numerical_approved','empirical_b8_exception_approved','b8_closed',
        'native_verified','typed_restore_verified','marker_issued','production_authorized')),'SEAL_SCOPE')
    req(set(r['projection_sha256'])=={'worker','reader','generated','supervisor','factory','collision'} and
        r['projection_sha256']['collision']==adapter.CANDIDATE_SHA and set(r['runtime_sources'])==set(PATHS),'SEAL_INVENTORY')
    req(all(type(v) is str and re.fullmatch('[0-9a-f]{64}',v) for v in
        [r['cpu_receipt_sha256'],r['numerical_contract_sha256'],*r['projection_sha256'].values(),*r['runtime_sources'].values()]),'SEAL_DIGEST')
    return r


def root_transition(prior_bytes,closed,opened,auth):
    req(blob(prior_bytes)==OLD_ROOT_BLOB,'OLD_ROOT')
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',prior_bytes)
    req(len(lines)==1 and lines[0].startswith((OLD+': ').encode()),'OLD_MARKER')
    line=lines[0]+b'\n'
    req(prior_bytes.count(line)==1 and closed==prior_bytes.replace(line,b'',1),'EXACT_CLOSE')
    req(opened==closed+(MARKER+': ').encode()+live.canonical(auth)+b'\n','EXACT_OPEN')


def one_edge(root,parent,child,path):
    req(txt(root,'rev-list','--parents','-n','1',child).split()[1:]==[parent] and
        txt(root,'diff','--name-only',parent,child)==path,'EXACT_EDGE_'+path)


def owner_value(raw,seal_raw,source_head,contract_sha):
    d=exact_json(raw)
    req(d==dict(decision='OWNER_APPROVED_NDC3_ONE_USE_CANDIDATE_ONLY_BEFORE_B8',
        source_head=source_head,final_admission_sha256=sha(seal_raw),
        numerical_contract_sha256=contract_sha,numerical_approved=True,
        empirical_b8_exception_approved=True,production_authorized=True,promotion_authorized=False),
        'OWNER_SCOPE')
    return d


def payload(root,approved_head):
    """Requires a future seal-only commit and explicit separate owner-only commit."""
    root=Path(root).resolve();c=contract(root)
    sealed=txt(root,'rev-parse',approved_head+'^')
    raw=git(root,'show',sealed+':'+SEAL);s=seal_value(raw)
    one_edge(root,s['source_head'],sealed,SEAL);one_edge(root,sealed,approved_head,OWNER)
    req(txt(root,'rev-parse',approved_head+':'+ROOT)==OLD_ROOT_BLOB,'SEALED_ROOT')
    req(s==proof_fields(root,s['source_head'],s['projection_sha256']),'SEALED_SOURCE')
    for k,p in PATHS.items():
        req(sha(git(root,'show',sealed+':'+p))==s['runtime_sources'][k],'RUNTIME_PIN_'+k)
    owner_raw=git(root,'show',approved_head+':'+OWNER)
    owner_value(owner_raw,raw,s['source_head'],s['numerical_contract_sha256'])
    req((root/SEAL).read_bytes()==raw and (root/OWNER).read_bytes()==owner_raw,'ADMISSION_WORKTREE')
    return dict(id=ID,arm='cand',output=live.OUTPUT,authority='OWNER_APPROVED_NDC3_BOUNDED_CANDIDATE_ONLY_BEFORE_B8',
        source_head=approved_head,source_tree=txt(root,'rev-parse',approved_head+'^{tree}'),
        final_admission_sha256=sha(raw),numerical_contract_sha256=s['numerical_contract_sha256'],
        owner_decision_blob=blob(owner_raw),generated_sha256=s['projection_sha256']['generated'],
        parent_sha256=c['parent_fullstate_sha256'],policy_sha256=c['parent_policy_sha256'],
        bootstrap_sha256=c['static_evidence']['bootstrap_sha256'],collision_candidate_sha256=adapter.CANDIDATE_SHA,
        empirical_b8_exception_approved=True,promotion_authorized=False)


def authorize(root):
    root=Path(root).resolve()
    req(txt(root,'branch','--show-current')==BRANCH and not txt(root,'status','--porcelain','--untracked-files=no'),'BRANCH_CLEAN')
    h=txt(root,'rev-parse','HEAD');closed=txt(root,'rev-parse','HEAD^');approved=txt(root,'rev-parse','HEAD^^')
    one_edge(root,approved,closed,ROOT);one_edge(root,closed,h,ROOT)
    a=payload(root,approved)
    root_transition(git(root,'show',approved+':'+ROOT),git(root,'show',closed+':'+ROOT),(root/ROOT).read_bytes(),a)
    return a
