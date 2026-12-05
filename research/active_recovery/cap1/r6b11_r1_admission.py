"""R6B11-R1 exact held successor; original release/output remain immutable."""
import inspect
import json
import sys
from pathlib import Path
from . import r6b11_admission as base, r6b11_r1_native as n
from . import r6b11_curriculum as q

BASE='7ec1eadbcfb4777dded7b7de843c00c45e94f1e2'
ROOT=base.ROOT
BASE_ROOT_BLOB='b5c92571e5715b7b9ad38b924c3b61493dad5919'
PREFIX=base.PREFIX
OUT='m463_runs/m470_h4_m42_cap_r6b11_r1_native'
LAUNCHER='m463_iarl_cap1_r6b11_r1_launcher.sh'
OLD=base.MARKER
CLOSED=b'H4IARL_CAP1_R6B11_NATIVE_CONSUMED: '
MARKER=n.ID.encode()+b': '
MODIFIED=set()
ADDED={PREFIX+x for x in ('r6b11_r1_native.py','r6b11_r1_admission.py','test_r6b11_r1_admission.py')}|{LAUNCHER}
FILES=ADDED.copy()
PINS=dict(base.PINS,**{'r6b11_curriculum.py':'e1eebc30722715fca82947a610ac5313f413ba78',
    'r6b11_native.py':'6f0f4defbf36472314df317f2a7856ccee8a1c77',
    'r6b11_admission.py':'09714af876401f989a281fe01510f9ff7470f423',
    'test_r6b11_admission.py':'446c8e539c5ff5727be583a7dd87a49077e4f177'})
PRIOR_RELEASE=base.PRIOR_RELEASE
CAPS=base.CAPS
require=base.require
canonical=base.canonical
FAILED_PINS={'_outer.log':'e18d35565b50ef0e485f8a0ef2d9bb091f5d04c0ecdf8a6f989e9d4aa0958236',
             '_outer.receipt.json':'d34dd05cc57fd50ae07c47d07109788a8ae6a999ab2524be94b081155dca5e31'}
FORBIDDEN={'jax','jaxlib','mujoco','brax','mujoco_playground','torch','tensorflow'}

def forbidden_modules():
    return sorted({k.split('.')[0] for k in sys.modules}&FORBIDDEN)

def marker_payload(source,launcher):
    auth=base.marker_payload(source,launcher)
    auth.update(id=n.ID,output=OUT,failed_release=BASE,failed_pins=FAILED_PINS.copy())
    return auth

def prior_inputs(root):
    # The original invocation is consumed; preserve and rehash its outer files.
    raw={k:base.read_pin(Path(str(root/base.OUT)+k),v,65536) for k,v in FAILED_PINS.items()}
    receipt=json.loads(raw['_outer.receipt.json'])
    require(receipt['release_head']==BASE and receipt['status']=='STOP' and receipt['mode']=='native'
            and receipt['outer_rc']==1 and receipt['tee_rc']==0
            and receipt['outer_log_sha256']==FAILED_PINS['_outer.log']
            and receipt['stored_log_bytes']==len(raw['_outer.log'])
            and receipt['files']=={k:None for k in CAPS}
            and all(receipt[k] is False for k in ('fit_authorized','training_authorized','promotion_authorized'))
            and b'CAP1_R6B11_REGRESSION' in raw['_outer.log']
            and b'CAP1_R6B11_SOURCE_PASS' not in raw['_outer.log'],'R1_FAILED_EVIDENCE')
    return base.prior_inputs(root)

def regression(suite,t):
    import unittest
    require(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful(),'R1_UNIT_REGRESSION')
    loaded=forbidden_modules()
    print('CAP1_R6B11_R1_STATIC_MODULES '+json.dumps(loaded),flush=True)
    require(not loaded and t.ssrpc_static_no_native(),'R1_STATIC_NO_NATIVE')

# Bind frozen admission functions into private globals with a new marker,
# exact base, dependency pins and namespace. No mutation of old modules.
_scope=dict(vars(base),**{k:v for k,v in globals().copy().items() if not k.startswith('__')})
_scope['__file__']=__file__

def _bind(fn,source=None):
    src=inspect.getsource(fn) if source is None else source
    exec(compile(src,'<R6B11 R1 admission>','exec'),_scope)
    return _scope[fn.__name__]

closed_root=_bind(base.closed_root)
release_marker=_bind(base.release_marker)
_source_admit=_bind(base.source_admit)

def source_admit(root,head,*,native=False):
    auth,evidence=_source_admit(root,head,native=native)
    from . import qualification_admission as qa
    checks={'m463_push_ppo_train.py':'1b9dbbeb5720ef74d48f2999c724d88f5dee767c',
            'm463_iarl_cap1_r6b11_launcher.sh':'502237288863c871658c2f0a084fc25364deb579',
            PREFIX+'test_r6b11_curriculum.py':'722bdb33be254092e08471ebafa49bec2dae9a99'}
    for name,pin in checks.items():
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and path.read_bytes()==qa.git(root,'show',head+':'+name)
                and base.blob(path.read_bytes())==pin,'R1_FROZEN_DEPENDENCY')
    evidence['dependency_blobs'].update(checks)
    return auth,evidence

_scope['source_admit']=source_admit
source=inspect.getsource(base.main)
source=n.replace(source,"'test_r6b11_curriculum','test_r6b11_admission'","'test_r6b11_curriculum','test_r6b11_r1_admission'")
source=n.replace(source,"require(unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() and t.ssrpc_static_no_native(),'REGRESSION')","regression(suite,t)")
source=source.replace('CAP1_R6B11_SOURCE_PASS','CAP1_R6B11_R1_SOURCE_PASS').replace('CAP1_R6B11_RESULT','CAP1_R6B11_R1_RESULT')
main=_bind(base.main,source)

if __name__=='__main__':main()
