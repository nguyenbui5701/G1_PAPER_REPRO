"""Source-pinned focused inventory, checked before reservation and against actual unittest IDs."""
import ast
import hashlib
from collections import Counter
from pathlib import Path

PREFIX='research.active_recovery.test_scphc_r4_'
DIRECTORY=Path('research/active_recovery')
INHERITED_COUNT=158
NEW_COUNT=5
EXPECTED_COUNT=163
# Exact inherited source blobs at consumed NDC2 HEAD; retained case counts and explicit exclusions.
SPECS={
    'learning':('e75b2a589e7d6905e24241890b87ca9697ebc4ef',19,()),
    'l1_dispatch':('a3cce7b252e19533548ad399a28c82fcb5f4d71d',8,()),
    'nominal':('13ca76f833c15411953f2f3a7d01c6a12a089f7b',16,()),
    'ndc_runtime':('237255458a7f16d25320d74de3c277773d702213',26,()),
    'commit_edges':('08ba7be7288f768661fffedbb364523a759066d7',12,()),
    'snapshot':('2c8bc57fed7a969cdae84cc10561d9a85b6e3a78',8,()),
    'inventory':('7f77e6ba4bfe0b457c83351c62beb63b5ad691c6',9,()),
    'supervisor_projection':('ed698afc7d8d18e4b591c661056054cbc5a27673',6,()),
    'reliability_gate':('160b1b0d948b2a8bdb06c1b97470e8bcf5a48ef1',6,()),
    'l1_repair':('ef9b242f4272f7b59265848cfe265f770aa7c33c',10,('RepairTests.test_actual_report',)),
    'private_graph':('4535a217788bf1bbf599d67d5741e65e8beb44f1',24,('TestPrivateGraph.test_exact_held_namespace',)),
    'repair_admission':('d58f293b8de58ec1aaf62b8ee46f3734cad8b1f2',3,('TestAdmission.test_exact_historical_generated','TestAdmission.test_target_static_admission')),
    'ndc2_held':('2698613212c0adac464a825c19d99cc6729da305',6,()),
    'ndc2_runtime':('1b3d7aeeea14a3909bc66df7a33a0b41d33c31f8',5,()),
    'ndc3_runtime':(None,5,()),
}

def req(ok,label):
    if not ok:raise ValueError('NDC3_INVENTORY_'+label)

def validate_ids(actual,expected):
    a=Counter(actual);e=Counter(expected)
    missing=sorted((e-a).elements());extra=sorted((a-e).elements())
    duplicate=sorted(k for k,n in a.items() if n!=1)
    req(not missing and not extra and not duplicate and all(n==1 for n in e.values()),
        'MISMATCH actual='+str(sum(a.values()))+' expected='+str(sum(e.values()))+
        ' missing='+repr(missing)+' extra='+repr(extra)+' duplicate='+repr(duplicate))

def source_ids(raw):
    tree=ast.parse(raw)
    req(not any(isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and x.name=='load_tests'
                for x in tree.body),'DYNAMIC_LOAD_TESTS')
    ids=[cls.name+'.'+m.name for cls in tree.body if isinstance(cls,ast.ClassDef)
         for m in cls.body if isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef)) and m.name.startswith('test_')]
    req(len(ids)==len(set(ids)),'DUPLICATE_SOURCE_METHOD')
    return ids

def source_manifest(root):
    root=Path(root).resolve();manifest={}
    for n,(pin,count,excluded) in SPECS.items():
        p=root/DIRECTORY/('test_scphc_r4_'+n+'.py')
        req(p.is_file() and not p.is_symlink() and p.resolve()==p,'SOURCE_'+n)
        raw=p.read_bytes()
        if pin is not None:
            actual=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
            req(actual==pin,'BLOB_'+n)
        ids=source_ids(raw)
        req(len(set(excluded))==len(excluded) and set(excluded)<=set(ids),'EXCLUSION_'+n)
        req(len(ids)-len(excluded)==count,'COUNT_'+n+' actual='+str(len(ids)-len(excluded))+' expected='+str(count))
        manifest[n]=tuple(PREFIX+n+'.'+case for case in ids)
    kept=sum(len(ids)-len(SPECS[n][2]) for n,ids in manifest.items())
    req(kept==EXPECTED_COUNT and kept-NEW_COUNT==INHERITED_COUNT,'CONTRACT')
    return manifest

def verify_source_inventory(root):
    manifest=source_manifest(root)
    return dict(inherited=INHERITED_COUNT,additional=NEW_COUNT,total=EXPECTED_COUNT,
                modules={n:len(ids)-len(SPECS[n][2]) for n,ids in manifest.items()})

def flatten(suite):
    import unittest
    for item in suite:
        if isinstance(item,unittest.TestSuite):yield from flatten(item)
        else:yield item

def build_suite(root):
    import importlib
    import unittest
    root=Path(root).resolve();manifest=source_manifest(root);cases=[];expected=[]
    for n,ids in manifest.items():
        module=importlib.import_module(PREFIX+n)
        req(Path(module.__file__).resolve()==root/DIRECTORY/('test_scphc_r4_'+n+'.py'),'MODULE_'+n)
        loader=unittest.TestLoader()
        loaded=list(flatten(loader.loadTestsFromModule(module)))
        req(not loader.errors,'LOADER_'+n+' '+repr(loader.errors))
        validate_ids([x.id() for x in loaded],ids)
        excluded={PREFIX+n+'.'+case for case in SPECS[n][2]}
        cases.extend(x for x in loaded if x.id() not in excluded)
        expected.extend(x for x in ids if x not in excluded)
    validate_ids([x.id() for x in cases],expected)
    suite=unittest.TestSuite(cases)
    req(suite.countTestCases()==EXPECTED_COUNT,'COUNT')
    print('NDC3_FOCUSED_INVENTORY',verify_source_inventory(root),flush=True)
    return suite
