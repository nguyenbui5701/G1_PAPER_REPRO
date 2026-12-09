"""NDC2 process-local collision import plan. No runtime entrypoint or authority."""
import hashlib
import importlib.abc
import importlib.machinery
import sys
import types
from pathlib import Path

COLLISION = 'mujoco.mjx._src.collision_convex'
DRIVER = 'mujoco.mjx._src.collision_driver'
DRIVER_BLOB = '7b947ce103ac76b7f6d6a72b760119f1814a28b8'
ORIGINAL_SHA = '0e53cb7453fc7f681bb1145469942c7bd18fbc123c616e70b70ea52d799006fa'
CANDIDATE_SHA = '47fc8f6d4c8b94b9e70b4a3946fe997b8732975fe7cfe8d89728ff0f9696515c'


def require(ok, label):
    if not ok:
        raise ValueError('NDC2_HELD_' + label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def blob(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()


def preimport_check(modules):
    require(not any(n == 'mujoco' or n.startswith('mujoco.') for n in modules), 'ALREADY_IMPORTED')


class CollisionLoader(importlib.abc.Loader):
    """Use admitted in-memory source only; never write source or bytecode."""
    def __init__(self, path, original, candidate, gate):
        self.path = Path(path).resolve()
        self.original = original
        self.candidate = candidate
        self.gate = gate
        self.loaded = False
        self.code = compile(candidate, str(self.path), 'exec', dont_inherit=True)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        require(self.gate() is True, 'LIVE_GATE')
        require(not self.loaded and module.__name__ == COLLISION and module.__spec__.loader is self,
                'LOAD_IDENTITY')
        require(self.path.read_bytes() == self.original and sha(self.original) == ORIGINAL_SHA
                and sha(self.candidate) == CANDIDATE_SHA, 'LOAD_SOURCE')
        self.loaded = True  # irreversible, even when execution fails
        exec(self.code, module.__dict__)
        require(self.path.read_bytes() == self.original, 'POST_LOAD_SOURCE')


class CollisionFinder(importlib.abc.MetaPathFinder):
    """An unregistered finder; future distinct producer must supply live gate."""
    def __init__(self, path, original, candidate, gate):
        self.loader = CollisionLoader(path, original, candidate, gate)
        self.resolved = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != COLLISION:
            return None
        require(self.loader.gate() is True, 'LIVE_GATE')
        require(not self.resolved and target is None, 'RELOAD_OR_REPEAT')
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        require(spec is not None and spec.origin is not None
                and type(spec.loader) is importlib.machinery.SourceFileLoader
                and Path(spec.origin).resolve() == self.loader.path, 'IMPORT_LOCATION')
        require(self.loader.path.read_bytes() == self.loader.original, 'IMPORT_SOURCE')
        self.resolved = True
        spec.loader = self.loader
        spec.cached = None
        return spec


def prepare_finder(path, projection, *, gate):
    """Plan only. No import hook registration; no native/SGD authorization."""
    preimport_check(sys.modules)
    require(callable(gate), 'GATE_SCHEMA')
    p = Path(path).resolve()
    raw = p.read_bytes()
    driver = (p.parent / 'collision_driver.py').read_bytes()
    require(sha(raw) == ORIGINAL_SHA and blob(driver) == DRIVER_BLOB, 'DEPENDENCY_PIN')
    candidate, proof = projection(raw)
    candidate = candidate.encode('utf-8')
    require(sha(candidate) == CANDIDATE_SHA and proof['candidate_sha256'] == CANDIDATE_SHA,
            'CANDIDATE_PIN')
    return CollisionFinder(p, raw, candidate, gate)


def verify_binding(finder, modules):
    """Check actual imported wrapper/driver identity, not numerical native parity."""
    m, d = modules[COLLISION], modules[DRIVER]
    require(finder.resolved and finder.loader.loaded and m.__spec__.loader is finder.loader,
            'LOADER_WITNESS')
    require(Path(m.__file__).resolve() == finder.loader.path
            and Path(d.__file__).resolve() == finder.loader.path.parent / 'collision_driver.py'
            and blob(Path(d.__file__).read_bytes()) == DRIVER_BLOB
            and finder.loader.path.read_bytes() == finder.loader.original, 'BIND_SOURCE')
    expected={c.co_name:c for c in finder.loader.code.co_consts if isinstance(c,types.CodeType)}
    for name in ('_box_box', '_convex_convex'):
        fn=getattr(m,name)
        require(type(fn) is types.FunctionType and fn.__globals__ is vars(m)
                and fn.__code__==expected.get(name),'PRIVATE_CODE_IDENTITY')
    g = d.GeomType
    for a, b, n in ((g.BOX, g.BOX, 'box_box'), (g.BOX, g.MESH, 'convex_convex'),
                    (g.MESH, g.MESH, 'convex_convex'), (g.HFIELD, g.BOX, 'hfield_convex'),
                    (g.HFIELD, g.MESH, 'hfield_convex')):
        require(d._COLLISION_FUNC[(a, b)] is getattr(m, n) is getattr(d, n), 'DRIVER_IDENTITY')
    return dict(status='NDC2_COLLISION_BINDING_VERIFIED', candidate_sha256=CANDIDATE_SHA,
                driver_blob=DRIVER_BLOB, native_verified=False, promotion_authorized=False)


def storage_estimate(compact_bytes, committed_chunks):
    """Planning only: assume linear report growth and 2 MiB other metadata."""
    require(type(compact_bytes) is int and compact_bytes > 0 and type(committed_chunks) is int
            and 0 < committed_chunks <= 24, 'STORAGE_INPUT')
    mib = 2**20
    report = (compact_bytes * 24 + committed_chunks - 1) // committed_chunks
    # Three inner logs, one external reserve; no assumption about actual log sizes.
    other = 2 * report + 4 * 16 * mib + 2 * mib
    return dict(projected_report_bytes=report, projected_other_bytes=other,
                other_cap_bytes=128*mib, projected_total_bytes=other + 2*64*mib + 128*mib,
                total_cap_bytes=512*mib, future_storage_certified=False)
