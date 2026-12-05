"""Held exact R6B12 admission: source-only unless distinct root release exists."""
import inspect
import json
from pathlib import Path
from . import r6b11_admission as base, r6b11_r1_admission as r1
from . import r6b11_curriculum as q, r6b12_native as n, r6b12_binding as binding

BASE='d8bcfd7b605f923ff08b390e7c9f7a0331424f74'
ROOT=base.ROOT
BASE_ROOT_BLOB='6ae41f29393c4b6bc1661d515e11da1aeaace254'
PREFIX=base.PREFIX
OUT='m463_runs/m470_h4_m42_cap_r6b12_native'
LAUNCHER='m463_iarl_cap1_r6b12_launcher.sh'
OLD=r1.MARKER
CLOSED=b'H4IARL_CAP1_R6B11_R1_NATIVE_CONSUMED: '
MARKER=n.ID.encode()+b': '
MODIFIED=set()
ADDED={PREFIX+k for k in ('r6b12_native.py','r6b12_admission.py','test_r6b12_admission.py')}|{LAUNCHER}
FILES=ADDED.copy()
PINS=dict(r1.PINS,**{'r6b11_r1_native.py':'19cad21dc188dc2016d7a2c346a5421ec5cfefc1',
    'r6b11_r1_admission.py':'c827b3b21a5ed0d4c17cec9211a9b65c8826b87c',
    'test_r6b11_r1_admission.py':'204942f2356a29f28c740e7f38c19db768423825',
    'test_r6b11_curriculum.py':'722bdb33be254092e08471ebafa49bec2dae9a99',
    'r6b12_association.py':'ebc91760e9e9c6d1b20bd68110b928db65f1046b',
    'r6b12_binding.py':'50c8020c7644b7f33cd068fc290721bba347b833',
    'test_r6b12_binding.py':'a2442dca78a2427b1908441a101582ed796d0757'})
PRIOR_RELEASE='bc5443d85b1be16c2cb03215b26874ced029b1e5'
PRIOR_PINS={'_outer.receipt.json':'c7b54ffc0e9c7ed1d9cc1073d7865cc868555b4dcafcb8d2f25d2566b886cf7c',
    '_outer.log':'af22ffb37796496cd28c6bb18f65e0bc39cc264c366e970c05a1b3e3019030f5',
    'attempt.json':'d4bff43a352b2d131b1b0cd42960d1080b385bf313d4de7dac2f29bc0179a8fc',
    'report.json':'ff3292e1b622db9324ba147aa43d18d036649f1f5ddf20cbcc50ae24a1e844a5',
    'r6b11_experience.npz':'bbdbe6d4e48fd7fb05c6303dd72e904daf6e2f629c81d011d4a13a66333729d9'}
CAPS={k.replace('r6b11_','r6b12_'):v for k,v in base.CAPS.items()}
DISK_CAP=base.DISK_CAP
require=base.require
canonical=base.canonical


def marker_payload(source,launcher):
    auth=base.marker_payload(source,launcher)
    auth.update(id=n.ID,output=OUT,prior_release=PRIOR_RELEASE,prior_pins=PRIOR_PINS.copy(),
                event_chain_fields=list(binding.FIELDS),storage_caps=CAPS.copy())
    return auth


def prior_inputs(root):
    out=root/r1.OUT
    raw={k:base.read_pin(Path(str(out)+k) if k.startswith('_') else out/k,v,
        q.CAP if k.endswith('.npz') else 256*1024) for k,v in PRIOR_PINS.items()}
    a,r,o=(json.loads(raw[k]) for k in ('attempt.json','report.json','_outer.receipt.json'))
    require(a['release_head']==r['release_head']==o['release_head']==PRIOR_RELEASE
        and r['authorization']==a['authorization'] and r['authorization']['id']==r1.n.ID
        and r['attempt_sha256']==PRIOR_PINS['attempt.json'] and r['artifact_sha256']==PRIOR_PINS['r6b11_experience.npz']
        and o['status']=='CAPTURE_COMPLETE' and o['mode']=='native' and o['outer_rc']==o['tee_rc']==0
        and o['outer_log_sha256']==PRIOR_PINS['_outer.log'] and o['stored_log_bytes']==len(raw['_outer.log'])
        and o['files']=={**{k:PRIOR_PINS[k] for k in ('attempt.json','report.json','r6b11_experience.npz')},
                         'stop.json':None,'r6b11_lc_failure.npz':None}
        and r['status']=='FEASIBLE_SUPPORT_HOLD' and r['physical_transitions']==77824
        and r['diagnostic_floor_met'] is False and r['typed_parent_verified'] is r['typed_parent_unchanged'] is True
        and all(r[k] is False for k in q.DENIALS|dict(D01=False,D02=False,D03=False,D04=False))
        and all(r[k]==0 for k in ('probe_optimizer_updates','ppo_optimizer_updates','normalizer_updates','production_committed_rollouts'))
        and all(o[k] is False for k in ('fit_authorized','training_authorized','promotion_authorized')),'PRIOR_R1')
    del raw
    # Reuse previously qualified scale chain; no head fitting or inference.
    return r1.prior_inputs(root)


def regression(suite,t):
    r1.regression(suite,t)


_scope=dict(vars(base),**{k:v for k,v in globals().copy().items() if not k.startswith('__')})
_scope['__file__']=__file__


def _bind(fn,source=None):
    src=inspect.getsource(fn) if source is None else source
    exec(compile(src,'<R6B12 admission>','exec'),_scope)
    return _scope[fn.__name__]


closed_root=_bind(base.closed_root)
release_marker=_bind(base.release_marker)
_source_admit=_bind(base.source_admit)
storage=_bind(base.storage)


def source_admit(root,head,*,native=False):
    auth,evidence=_source_admit(root,head,native=native)
    from . import qualification_admission as qa
    checks={'m463_push_ppo_train.py':'1b9dbbeb5720ef74d48f2999c724d88f5dee767c',
        'm463_iarl_cap1_r6b11_launcher.sh':'502237288863c871658c2f0a084fc25364deb579',
        'm463_iarl_cap1_r6b11_r1_launcher.sh':'95381d5fddcadc389f85365dc9c63aa2ebb5cabb',
        'research/active_recovery/v3/reward.py':'4b12ad082c9ae8808d680bf52cc01a79d5469c68',
        'research/active_recovery/v3/config.py':'75ad2c97665bedc1c3c9cbea5ac83c513f5e8581',
        'research/active_recovery/lc/held.py':'1b7a2878a90d38e248807aa1114a32ad008737f0'}
    for name,pin in checks.items():
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and path.read_bytes()==qa.git(root,'show',head+':'+name)
                and base.blob(path.read_bytes())==pin,'FROZEN_DEPENDENCY')
    evidence['dependency_blobs'].update(checks)
    return auth,evidence


def verify_result(r,expected,ctx):
    base.verify_result(r,expected,ctx)
    require(r['event_chain_learning_authorized'] is False and r['diagnostic_rows_not_ppo'] is True
        and 0<=r['diagnostic_positive_targets']<=r['diagnostic_known_targets']<=r['diagnostic_example_count']
        <=len(r['event_chain_association'])<=q.LANES
        and sum(r['chain_census'].values())==len(r['event_chain_association'])
        and all(x['causal_effect_verified'] is x['learning_credit_authorized'] is False
                for x in r['event_chain_association']),'ASSOCIATION_RESULT')


_scope.update(source_admit=source_admit,verify_result=verify_result,storage=storage)
source=inspect.getsource(base.main)
source=n.base.replace(source,"'test_r6b11_curriculum','test_r6b11_admission'",
                      "'test_r6b11_curriculum','test_r6b12_binding','test_r6b12_admission'")
source=n.base.replace(source,"require(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() and t.ssrpc_static_no_native(),'REGRESSION')","regression(suite,t)")
source=source.replace('CAP1_R6B11_SOURCE_PASS','CAP1_R6B12_SOURCE_PASS').replace('CAP1_R6B11_RESULT','CAP1_R6B12_RESULT')
source=source.replace('r6b11_experience.npz',n.ARTIFACT)
main=_bind(base.main,source)

if __name__=='__main__':main()
