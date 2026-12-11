"""LF1-only historical seed-scope bridge for the consumed gradient evidence.

R15 verifier and loader bytes stay immutable. Exact post-LF0 artifacts are
classified separately, never deleted or treated as historical seed sources.
Unknown paths and any mutated reviewed bytes remain fail-closed.
"""
import hashlib
from pathlib import Path
from types import FunctionType
from . import native_qualification as nq
from .lf1_p0 import canonical,need

R15_BLOB='44b121c8de96db29abc26fb0835e1c802e472a01'
SLOT='m463_runs/lf1_gradient_54e4935a831bb89864ac63906908c44df52543ab065cce68c6071b373a3a5396/'
OUT='m463_runs/lf1_p1_gradient_native_965ead0de14d/'
# Exact paths and bytes from the reviewed 23/23 manifest and Git marker chain.
# No namespace prefix exclusion, no glob, no allowance for unknown JSON.
POST_LF0={
    'docs/research_rules/LF1_GRADIENT_STATIC_SEAL.json':(619,'a66715ad781f0b9ff22fbd57b022d28cb2a5d1e759918ed475c20b5726865afe'),
    'docs/research_rules/LF1_GRADIENT_OWNER_ONCE.json':(476,'c2da07c6035139e6a8aaf799158b32c6290cac88cadf28e6310d49ec94777d4a'),
    OUT+'outer.receipt.json':(3070,'6b556b507ef819b4eb046c3513b749e6c3211544f2882a2eb01606235ed0079e'),
    SLOT+'candidate/backward_begin.json':(263,'8422918bd1536f306cce74c9f15ac56ff6bb34aff18d838de15d09a704f2526f'),
    SLOT+'candidate/gradient_result.json':(1339,'17bcfd5eb6d419f778de7a489ab778eb0e56ed285c7c58ce2652672017235703'),
    SLOT+'claim.json':(228,'7c509718ad86b3a66a145905402abbc7824f7cb11575d92f853052304ef722e5'),
    SLOT+'exit.json':(490,'a6fba2f3724d886cbe27822b3734f0fc936e5665079436b92ad0be7cacabe543'),
    SLOT+'monitor/child_result.json':(413,'dceb23cae30425600fd0443a6bd90edba93bb9e747edb95041727af1211bfa70'),
    SLOT+'monitor/dispatch.json':(162,'bf28031a7126c6328b9cab7f77149a329b88686e1325d9f38c482367876318cd'),
    SLOT+'plan.json':(818,'871403684674d861f8c082503a196dd5f3c21eccdd0e072306b773d139a5e609'),
    SLOT+'preflight.json':(1036,'df77c25920e254a86d2b1059bcc1635fb84e7c00517f7aa4c2f9524225dd07d9'),
    SLOT+'worker_once.json':(174,'8a7ce23dccac0f954ccee12d1e9f6aa1b39192994c451b37a099d7da8abc60e5'),
}


def classify_scope(root,pins,*,extra=None):
    """Exact per-root inventory; hash all encountered post-LF0 copies."""
    root=Path(root).resolve()
    need(len(POST_LF0)==12 and not (set(pins)&set(POST_LF0)),
         'LF1 post-LF0 evidence disjointness')
    # Extra metadata is passed only by the distinct rollout supervisor after
    # authenticating the canonical authority and exact live/terminal records.
    # No wildcard/prefix exclusion and no historical-pin collision.
    extra={} if extra is None else extra
    need(type(extra) is dict and not(set(extra)&(set(pins)|set(POST_LF0))),
         'LF1 current metadata disjointness')
    raw=set(nq.seed_scope_paths(root))
    current=sorted(raw&set(extra))
    for name in current:
        value=extra[name]
        # Use the existing compact artifact bound, not the historical
        # source-file cap (large resets.json is a current measurement).
        from .lf1_p1_chain import read_packet,PACKET_CAP
        need(type(value) is bytes and 0<len(value)<=PACKET_CAP,'LF1 metadata bound')
        p=nq.seed_source_path(root,name)
        need(read_packet(p,dict(bytes=len(value),sha256=hashlib.sha256(value).hexdigest()),
                         PACKET_CAP)==value,'LF1 current metadata drift '+name)
    present=sorted(raw&set(POST_LF0))
    historical=raw-set(present)-set(current)
    report=dict(root=str(root),raw_count=len(raw),historical_count=len(historical),
                reviewed_post_lf0=present,missing_post_lf0=sorted(set(POST_LF0)-raw),
                unknown=sorted(historical-set(pins)),missing_historical=sorted(set(pins)-historical),
                runtime_authorized=False)
    if extra:report.update(current_metadata=current,missing_current_metadata=sorted(set(extra)-raw))
    # Report paths before digest checks; no contents, seeds, or runtime data altered.
    print('LF1_SEED_SCOPE_DELTA '+canonical(report).decode(),flush=True)
    for name in present:
        size,digest=POST_LF0[name]
        p=nq.seed_source_path(root,name)
        need(nq.reviewed_seed_digest(p,size)==digest,'LF1 post-LF0 evidence drift '+name)
    return sorted(historical),report


def _r15_function(function,**bindings):
    """Private exact function binding; no process-global patch to LF0."""
    raw=Path(nq.__file__).read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    need(blob==R15_BLOB and function.__globals__ is vars(nq),'R15 exact seed/static source')
    return FunctionType(function.__code__,dict(vars(nq),**bindings),function.__name__,
                        function.__defaults__,function.__closure__)


def verify_lf1_seeds(root,c,*,extra=None):
    """Invoke unchanged R15 historical verifier with exact LF1 scope classification."""
    c=nq.validate_contract(c)
    root=Path(root).resolve()
    def scan(p):
        paths,report=classify_scope(p,c['seed_sources'],extra=extra)
        if Path(p).resolve()==root:
            need(not report['missing_post_lf0'],'consumed LF1 evidence missing')
            need(not report.get('missing_current_metadata'),'LF1 current metadata missing')
        return paths
    result=_r15_function(nq.verify_seeds,seed_scope_paths=scan)(root,c)
    print('LF1_SEED_SCOPE_REVIEW '+canonical(dict(reviewed_post_lf0_count=12,
          historical_pin_count=len(c['seed_sources']),historical_verifier='R15_EXACT',
          runtime_authorized=False)).decode(),flush=True)
    return result


def static_admission(root):
    """Same integrated R15 host tests, with the LF1-only seed scope bridge."""
    return _r15_function(nq.static_admission,verify_seeds=verify_lf1_seeds)(root)


if __name__=='__main__':
    import sys
    need(sys.argv[1:]==['static'],'LF1 seed scope: static only')
    static_admission(Path(__file__).resolve().parents[2])
