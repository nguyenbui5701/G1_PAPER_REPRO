"""NDC1 owner decision and future exact one-use authority. No root writes."""
import hashlib
import json
import re
import subprocess
from pathlib import Path
from . import scphc_r4_ndc_live_sources as sources

ROOT='G1_RESEARCH_RULES.md'
OLD='H4IARL_V1_SCPHC_R4_L1_GO'
MARKER='H4IARL_V1_SCPHC_R4_NDC1_GO'
BRANCH='experiment/iarl-v1-scphc-r4-ndc1'
OWNER='docs/research_rules/SCPHC_R4_NDC1_OWNER_DECISION.json'
OWNER_BLOB='7f38dcdada3e2493d3abf24a19b1da9efe66cc29'
SEAL='docs/research_rules/SCPHC_R4_NDC1_FINAL_LIVE_ADMISSION.json'
LAUNCHER='m463_iarl_v1_scphc_r4_ndc1_launcher.sh'
OLD_ROOT_BLOB='9650b5d31a65f1484a1af2d0dffd1ec6d637af3d'
ID='H4-IARL-V1-SCPHC-R4-NDC1'
AUTHORITY='OWNER_APPROVED_NDC1_BOUNDED_CANDIDATE_ONLY_BEFORE_B8'


def req(ok,why):
    if not ok:raise ValueError('NDC1_AUTH_'+why)


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],timeout=30)


def txt(root,*args):return git(root,*args).decode().strip()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def blob(raw):return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()


def owner(root):
    raw=(Path(root)/OWNER).read_bytes()
    req(blob(raw)==OWNER_BLOB,'OWNER_PIN')
    d=json.loads(raw)
    req(d['numerical_approved'] is d['empirical_b8_exception_approved'] is True and
        d['b8_closed'] is d['training_marker_issued'] is d['production_authorized'] is False,'OWNER_SCOPE')
    return d


def seal_value(raw):
    req(type(raw) is bytes and 0<len(raw)<=65536,'SEAL_SIZE')
    r=json.loads(raw)
    req(raw==sources.canonical(r)+b'\n','SEAL_CANONICAL')
    req(set(r)=={'status','source_head','static_receipt_sha256','projection_sha256','runtime_sources','numerical_approved','empirical_b8_exception_approved','b8_closed','native_verified','typed_restore_verified','marker_issued','production_authorized'},'SEAL_SCHEMA')
    req(r['status']=='NDC1_FINAL_LIVE_STATIC_HELD_PASS' and
        bool(re.fullmatch('[0-9a-f]{40}',r['source_head'])) and r['static_receipt_sha256']==sources.RECEIPT_SHA and
        r['numerical_approved'] is r['empirical_b8_exception_approved'] is True and
        all(r[k] is False for k in ('b8_closed','native_verified','typed_restore_verified','marker_issued','production_authorized')),'SEAL_SCOPE')
    req(set(r['projection_sha256'])=={'worker','reader','generated','supervisor','factory'} and
        all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in r['projection_sha256'].values()),'PROJECTIONS')
    req(set(r['runtime_sources'])=={'authority','runtime','launcher','focused_tests'} and
        all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) for v in r['runtime_sources'].values()),'RUNTIME_SOURCES')
    return r


def root_transition(prior,closed,opened,auth):
    req(blob(prior)==OLD_ROOT_BLOB,'OLD_ROOT')
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',prior)
    req(len(lines)==1 and lines[0].startswith((OLD+': ').encode()),'OLD_MARKER')
    line=lines[0]+b'\n';req(prior.count(line)==1 and closed==prior.replace(line,b'',1),'EXACT_CLOSE')
    req(opened==closed+(MARKER+': ').encode()+sources.canonical(auth)+b'\n','EXACT_OPEN')


def payload(root,sealed_head):
    """Pure prospective marker payload; requires an already reviewed seal commit."""
    root=Path(root).resolve()
    owner(root);c=sources.load_contract(root)
    raw=git(root,'show',sealed_head+':'+SEAL);s=seal_value(raw)
    req(txt(root,'rev-list','--parents','-n','1',sealed_head).split()[1:]==[s['source_head']] and
        txt(root,'diff','--name-only',s['source_head'],sealed_head)==SEAL,'SEAL_ONLY')
    req(txt(root,'rev-parse',sealed_head+':'+ROOT)==OLD_ROOT_BLOB,'SEAL_ROOT')
    paths={'authority':'research/active_recovery/scphc_r4_ndc_authority.py',
           'runtime':'research/active_recovery/scphc_r4_ndc_runtime.py',
           'launcher':LAUNCHER,'focused_tests':'research/active_recovery/test_scphc_r4_ndc_runtime.py'}
    for k,p in paths.items():
        req(sha(git(root,'show',sealed_head+':'+p))==s['runtime_sources'][k],'RUNTIME_PIN_'+k)
    return dict(id=ID,arm='cand',output=sources.OUTPUT,authority=AUTHORITY,
                source_head=sealed_head,source_tree=txt(root,'rev-parse',sealed_head+'^{tree}'),
                final_admission_sha256=sha(raw),numerical_contract_blob=sources.CONTRACT_BLOB,
                owner_decision_blob=OWNER_BLOB,generated_sha256=s['projection_sha256']['generated'],
                parent_sha256=c['parent_fullstate_sha256'],policy_sha256=c['parent_policy_sha256'],
                bootstrap_sha256=c['static_evidence']['bootstrap_sha256'],
                empirical_b8_exception_approved=True,promotion_authorized=False)


def authorize(root):
    root=Path(root).resolve()
    req(txt(root,'branch','--show-current')==BRANCH and not txt(root,'status','--porcelain','--untracked-files=no'),'BRANCH_CLEAN')
    head=txt(root,'rev-parse','HEAD');closed=txt(root,'rev-parse','HEAD^');sealed=txt(root,'rev-parse','HEAD^^')
    req(txt(root,'rev-list','--parents','-n','1',head).split()[1:]==[closed] and
        txt(root,'rev-list','--parents','-n','1',closed).split()[1:]==[sealed],'LINEAR')
    req(txt(root,'diff','--name-only',sealed,closed)==txt(root,'diff','--name-only',closed,head)==ROOT,'ROOT_ONLY')
    auth=payload(root,sealed)
    root_transition(git(root,'show',sealed+':'+ROOT),git(root,'show',closed+':'+ROOT),(root/ROOT).read_bytes(),auth)
    req((root/SEAL).read_bytes()==git(root,'show',sealed+':'+SEAL),'SEAL_WORKTREE')
    return auth
