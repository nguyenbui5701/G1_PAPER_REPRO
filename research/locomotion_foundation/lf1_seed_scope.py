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

# Retired one-use native rollout STOP; immutable reviewed artifact identity.
# The old reservation and markers remain on disk and in Git. No retry.
ROLLOUT_STOP_SLOT='m463_runs/lf1_rollout_admission_4136107d7c6d8a4e1820ee62ba9cf57d9c69dab9b6a65dc2b04a3f099693ec9e/'
ROLLOUT_STOP_OUT='m463_runs/lf1_p1_rollout_native_473243ffbed2/'
RETIRED_ROLLOUT={
    'docs/research_rules/LF1_ROLLOUT_STATIC_SEAL.json':(948,'1beeb374002050dfd2ef05ad91919891eff6c08015c59199b254978ac984a691'),
    'docs/research_rules/LF1_ROLLOUT_OWNER_ONCE.json':(457,'9d3b2a6d72d435e4e94b596a616b78d4e84a37db90963399bf8e9874511cead9'),
    ROLLOUT_STOP_OUT+'outer.receipt.json':(2149,'b9330367f67efae79fc3d7345f219af1244927aeecb209a1eb50fc0a84c2a232'),
    ROLLOUT_STOP_SLOT+'authority.json':(214,'f557272829e626cfcf44320f85c41cdc6357b8ebc461642d2fec2626ed2f9f53'),
    ROLLOUT_STOP_SLOT+'claim.json':(943,'ab4ce990865fe789e51742cb496fd2c82c0e6958c0b348fd964c14a04cea5195'),
    ROLLOUT_STOP_SLOT+'monitor/child_result.json':(433,'11a0537d501e35e2ee05caf29c4ca47094438ccba8957f3b41d2c4f2c757d624'),
    ROLLOUT_STOP_SLOT+'monitor/dispatch.json':(162,'afb7008a1ed9d6332341bb31be4aff6611ec72d2bd0da41b3217a24167ed0a42'),
    ROLLOUT_STOP_SLOT+'plan.json':(403,'43c457fea8601dc3e270a6f63693d57d65471104754ff5bbd662a0d46364bae2'),
    ROLLOUT_STOP_SLOT+'stop.json':(1321,'f2ffd8091a64e31869e5a321597039bd892ddbbb2bd101dc1f0b9dbb8885fea6'),
    ROLLOUT_STOP_SLOT+'worker_once.json':(174,'af04432b47c0b5bef3bcce5c695d4ffc080c573df27292c6173c5ac1d69fb55e'),
}


def classify_scope(root,pins,*,extra=None):
    """Exact per-root inventory; hash all encountered post-LF0 copies."""
    root=Path(root).resolve()
    need(len(POST_LF0)==12 and not (set(pins)&set(POST_LF0)),
         'LF1 post-LF0 evidence disjointness')
    need(len(RETIRED_ROLLOUT)==10 and not(set(RETIRED_ROLLOUT)&(set(pins)|set(POST_LF0))),
         'LF1 retired rollout evidence disjointness')
    # Extra metadata is passed only by the distinct rollout supervisor after
    # authenticating the canonical authority and exact live/terminal records.
    # No wildcard/prefix exclusion and no historical-pin collision.
    extra={} if extra is None else extra
    need(type(extra) is dict and not(set(extra)&(set(pins)|set(POST_LF0)|set(RETIRED_ROLLOUT))),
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
    retired=sorted(raw&set(RETIRED_ROLLOUT))
    historical=raw-set(present)-set(current)-set(retired)
    report=dict(root=str(root),raw_count=len(raw),historical_count=len(historical),
                reviewed_post_lf0=present,missing_post_lf0=sorted(set(POST_LF0)-raw),
                reviewed_retired_rollout=retired,missing_retired_rollout=sorted(set(RETIRED_ROLLOUT)-raw),
                unknown=sorted(historical-set(pins)),missing_historical=sorted(set(pins)-historical),
                runtime_authorized=False)
    if extra:report.update(current_metadata=current,missing_current_metadata=sorted(set(extra)-raw))
    # Report paths before digest checks; no contents, seeds, or runtime data altered.
    print('LF1_SEED_SCOPE_DELTA '+canonical(report).decode(),flush=True)
    for name in present:
        size,digest=POST_LF0[name]
        p=nq.seed_source_path(root,name)
        need(nq.reviewed_seed_digest(p,size)==digest,'LF1 post-LF0 evidence drift '+name)
    for name in retired:
        size,digest=RETIRED_ROLLOUT[name]
        p=nq.seed_source_path(root,name)
        need(nq.reviewed_seed_digest(p,size)==digest,'LF1 retired rollout evidence drift '+name)
    return sorted(historical),report


def _r15_function(function,**bindings):
    """Private exact function binding; no process-global patch to LF0."""
    raw=Path(nq.__file__).read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    need(blob==R15_BLOB and function.__globals__ is vars(nq),'R15 exact seed/static source')
    return FunctionType(function.__code__,dict(vars(nq),**bindings),function.__name__,
                        function.__defaults__,function.__closure__)


# Proposed exact v2.4.7 LF1 fresh CPU exception; separate Owner approval
# required before dispatch. Digest of both identical observed scope scans,
# including the 35 already-approved LF0 paths. No wildcard or new seed.
FRESH_MISSING_COUNT=2540
FRESH_MISSING_SHA='f7307afd125a143a8632af092f33120f7be4f0b7fbd266de682eaa98aa88d5ff'
FRESH_MISSING_POLICY='LF1_V247_EXACT_2540_ABSENT_NONCONTRIBUTING'


def validate_fresh_missing_allowance(pins,required,missing):
    """Exact reviewed missing inventory; never waive selected/text sources."""
    old=nq.validate_missing_allowance(pins,required)
    need(type(missing) in (set,frozenset) and len(missing)==FRESH_MISSING_COUNT
         and nq.sha(nq.canon(sorted(missing)))==FRESH_MISSING_SHA
         and old<=missing<=set(pins),'LF1 fresh exact missing inventory')
    need(not (missing&(set(required)|set(nq.TEXT_SEED_SOURCES))),
         'LF1 fresh required seed source unavailable')
    for name in missing:
        pin=pins[name]
        need(pin['disposition']=='REVIEWED_NO_NEW_SEED' and pin['selectors']==[]
             and pin['normalized_sha256'] is None,'LF1 fresh noncontributing source only '+name)
    return frozenset(missing)


def verify_lf1_seeds(root,c,*,extra=None,fresh_seed_availability=False,pilot_seed=None):
    """Use unchanged R15 arithmetic and exact, explicit LF1 availability scope."""
    need(type(fresh_seed_availability) is bool,'LF1 fresh seed availability scope')
    c=nq.validate_contract(c)
    root=Path(root).resolve()
    scans=[]
    def scan(p):
        paths,report=classify_scope(p,c['seed_sources'],extra=extra)
        if Path(p).resolve()==root:
            need(not report['missing_post_lf0'],'consumed LF1 evidence missing')
            need(not report['missing_retired_rollout'],'consumed LF1 rollout evidence missing')
            need(not report.get('missing_current_metadata'),'LF1 current metadata missing')
        if fresh_seed_availability:scans.append(set(paths))
        return paths
    if fresh_seed_availability:
        def allowance(pins,required):
            need(len(scans)==2 and not ((scans[0]|scans[1])-set(pins)),
                 'LF1 fresh scope scan inventory')
            return validate_fresh_missing_allowance(pins,required,set(pins)-(scans[0]|scans[1]))
        checked=c
        if pilot_seed is not None:
            need(type(pilot_seed) is int and 0<=pilot_seed<2**32 and
                 all(pilot_seed not in values for values in c['seeds'].values()),
                 'LF1 pilot seed collision')
            checked=dict(c,seeds=dict(c['seeds'],N1=c['seeds']['N1']+[pilot_seed]))
        result=_r15_function(nq.verify_seeds,seed_scope_paths=scan,
                             validate_missing_allowance=allowance)(root,checked)
        # Original historical_copies checked lstat and every surviving digest.
        # Require actual filesystem absence, not merely absence from the scan.
        missing=result['missing_historical_sources']
        need(type(missing) is list and missing==sorted(set(missing))
             and len(missing)==FRESH_MISSING_COUNT
             and nq.sha(nq.canon(missing))==FRESH_MISSING_SHA
             and result['raw_source_count']==3802 and result['verified_source_count']==1262
             and result['selected_source_count']==6 and result['text_seed_rows']==32
             and result['excluded_count']==159 and result['excluded_sha256']==nq.SEED_REVIEW_FLOOR_SHA
             and result['disjoint'] is True,'LF1 fresh actual seed evidence')
        result=dict(result,missing_historical_policy=FRESH_MISSING_POLICY)
    else:
        need(pilot_seed is None,'LF1 pilot seed requires reviewed availability scope')
        result=_r15_function(nq.verify_seeds,seed_scope_paths=scan)(root,c)
    print('LF1_SEED_SCOPE_REVIEW '+canonical(dict(reviewed_post_lf0_count=12,reviewed_retired_rollout_count=10,
          historical_pin_count=len(c['seed_sources']),
          historical_verifier='R15_EXACT_WITH_LF1_AVAILABILITY' if fresh_seed_availability else 'R15_EXACT',
          runtime_authorized=False)).decode(),flush=True)
    return result


def static_admission(root):
    """Same integrated R15 host tests, with the LF1-only seed scope bridge."""
    return _r15_function(nq.static_admission,verify_seeds=verify_lf1_seeds)(root)


if __name__=='__main__':
    import sys
    need(sys.argv[1:]==['static'],'LF1 seed scope: static only')
    static_admission(Path(__file__).resolve().parents[2])
