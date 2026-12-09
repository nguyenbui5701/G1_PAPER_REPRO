"""Retain all NDC3 exact tests; extend with actual NDC4 regressions."""
import os
import hashlib
import importlib
import unittest
from pathlib import Path
from . import scphc_r4_ndc3_inventory as prior

DELTA={'temporal':5,'guard_evidence':4,'route':4}
EXPECTED_COUNT=prior.EXPECTED_COUNT+sum(DELTA.values())

def delta_manifest(root):
    root=Path(root).resolve()
    out={}
    for name,count in DELTA.items():
        path=root/prior.DIRECTORY/('test_scphc_r4_ndc4_'+name+'.py')
        prior.req(path.is_file() and not path.is_symlink() and path.resolve()==path,'NDC4_DELTA_PATH')
        raw=path.read_bytes()
        ids=prior.source_ids(raw)
        prior.req(len(ids)==count,'NDC4_DELTA_COUNT_'+name)
        prefix=prior.PREFIX+'ndc4_'+name
        out[prefix]=dict(ids=[prefix+'.'+i for i in ids],sha256=hashlib.sha256(raw).hexdigest())
    return out

def verify_source_inventory(root):
    return dict(inherited=prior.verify_source_inventory(root),delta=delta_manifest(root),total=EXPECTED_COUNT)

def build_suite(root):
    from .scphc_r4_ndc4_static import verify_stop
    archive=verify_stop(root)
    os.environ['NDC3_GENERATED_EVIDENCE']=str(archive)
    root=Path(root).resolve()
    suite=prior.build_suite(root)
    for name,spec in delta_manifest(root).items():
        module=importlib.import_module(name)
        prior.req(Path(module.__file__).resolve()==root/prior.DIRECTORY/(name.rsplit('.',1)[1]+'.py'),'NDC4_DELTA_ORIGIN')
        loader=unittest.TestLoader()
        loaded=list(prior.flatten(loader.loadTestsFromModule(module)))
        prior.req(not loader.errors,'NDC4_DELTA_LOADER')
        prior.validate_ids([x.id() for x in loaded],spec['ids'])
        suite.addTests(loaded)
    prior.req(suite.countTestCases()==EXPECTED_COUNT,'NDC4_TOTAL_COUNT')
    print('NDC4_FOCUSED_INVENTORY',verify_source_inventory(root),flush=True)
    return suite
