"""NDC4 exact future authority. Source GO is not execution GO. No writes."""
import json
import re
from pathlib import Path
from . import scphc_r4_ndc3_authority as ndc3
from . import scphc_r4_ndc4_live_sources as live
from . import scphc_r4_ndc2_held as adapter
from . import scphc_r4_ndc4_static as history
from . import scphc_r4_ndc4_inventory as inventory
from .scphc_r4_ndc_authority import git,txt,sha,blob

ROOT=ndc3.ROOT
OLD=ndc3.MARKER
MARKER='H4IARL_V1_SCPHC_R4_NDC4_GO'
ID='H4-IARL-V1-SCPHC-R4-NDC4'
BRANCH='experiment/iarl-v1-scphc-r4-ndc4'
REVIEW='review/iarl-v1-scphc-r4-ndc4-held'
LAUNCHER='m463_iarl_v1_scphc_r4_ndc4_launcher.sh'
SEAL='docs/research_rules/SCPHC_R4_NDC4_FINAL_LIVE_ADMISSION.json'
OWNER='docs/research_rules/SCPHC_R4_NDC4_OWNER_DECISION.json'
OLD_ROOT_BLOB='7bd490eb0ef7324b6661fdd8d7373745fc14c448'
FOCUSED_COUNT=inventory.EXPECTED_COUNT
PATHS={'inherited_'+k:v for k,v in ndc3.PATHS.items()}
PATHS.update({n:'research/active_recovery/scphc_r4_ndc4_'+n+'.py' for n in
             ('authority','runtime','live_sources','inventory','static','graph','guard_evidence','preflight')})
PATHS.update({'delta_'+n:'research/active_recovery/test_scphc_r4_ndc4_'+n+'.py' for n in ('temporal','guard_evidence','route')})
PATHS.update({'launcher':LAUNCHER,'static_launcher':'m463_iarl_v1_scphc_r4_ndc4_static.sh',
              'historical_temporal':'research/active_recovery/scphc_r4a.py',
              'historical_graph':'research/active_recovery/scphc_r4_private_graph.py',
              'historical_nominal':'research/active_recovery/scphc_r4_nominal.py',
              'ndc3_seal':ndc3.SEAL,'ndc3_owner':ndc3.OWNER})


def req(ok,why):
    if not ok:raise ValueError('NDC4_AUTH_'+why)


def exact_json(raw):
    req(type(raw) is bytes and 0<len(raw)<=65536,'JSON_SIZE')
    value=json.loads(raw)
    req(raw==live.canonical(value)+b'\n','JSON_CANONICAL')
    return value


def contract(root):
    root=Path(root)
    c=ndc3.contract(root)
    req(sha(live.canonical(c))==history.CONTRACT_SHA,'INHERITED_NUMERICAL_CONTRACT')
    return dict(c,id=ID,output=live.OUTPUT,prior_marker=OLD,proposed_marker=MARKER,
                prior_authorized_head=history.NDC3_HEAD,focused_count=FOCUSED_COUNT,
                inherited_focused_count=163,prior_stop_evidence=history.PINS,
                prior_stop_outer=history.OUTER,inherited_numerical_contract_sha256=history.CONTRACT_SHA)


def proof_fields(root,source_head,projection):
    c=contract(root)
    return dict(status='NDC4_FINAL_LIVE_STATIC_HELD_PASS',source_head=source_head,
        static_receipt_sha256=ndc3.old.RECEIPT_SHA,cpu_receipt_sha256=c['cpu_receipt_sha256'],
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
    req(r['status']=='NDC4_FINAL_LIVE_STATIC_HELD_PASS' and re.fullmatch('[0-9a-f]{40}',r['source_head'])
        and r['static_receipt_sha256']==ndc3.old.RECEIPT_SHA and
        all(r[k] is False for k in ('numerical_approved','empirical_b8_exception_approved','b8_closed',
        'native_verified','typed_restore_verified','marker_issued','production_authorized')),'SEAL_SCOPE')
    req(set(r['projection_sha256'])=={'worker','reader','generated','supervisor','factory','collision','private_graph'} and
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
    req(d==dict(decision='OWNER_APPROVED_NDC4_ONE_USE_CANDIDATE_ONLY_BEFORE_B8',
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
    return dict(id=ID,arm='cand',output=live.OUTPUT,authority='OWNER_APPROVED_NDC4_BOUNDED_CANDIDATE_ONLY_BEFORE_B8',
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
