"""R1 exact held source preparation. No native mode until a separate Owner GO."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import subprocess
import sys
import unittest
from . import r6b13_admission as prev, r6b13_qualification as q
from . import r6b13r1_native as r

BASE='a172abb755bd908f1616130d76e5748cfffe8a1f'
PREFIX='research/active_recovery/cap1/'
SOURCE={PREFIX+x for x in ('r6b13r1_native.py','r6b13r1_admission.py','test_r6b13r1_native.py')}
OLD={PREFIX+'r6b13r1_duplicate.py':'2640b9f417164e014221e82a740032a115da8b68',
     PREFIX+'test_r6b13r1_duplicate.py':'b8a723bb522354e6d2456d13f5f4ffffb3db9a74',
     PREFIX+'r6b13_native.py':r.NATIVE_PIN,PREFIX+'r6b13_bootstrap.py':r.BOOT_PIN,
     PREFIX+'r6b13_admission.py':'06cdf680126f41bd872fbecaf7dee14a938eb919',
     PREFIX+'r6b13_artifacts.py':'8261f34e5e7505e781dc0f57a53d5e6193b18059',
     PREFIX+'r6b13_binding.py':'d9df0aefe58924ec0c1d5bd3333f55e926667ccc'}
FORBIDDEN=prev.FORBIDDEN

def source_admit(root,head):
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git',*args],cwd=root,timeout=60)
    q.require(re.fullmatch('[0-9a-f]{40}',head) is not None
              and git('rev-parse','HEAD').decode().strip()==head
              and git('rev-parse','refs/remotes/origin/experiment/b1-hardware-scaled').decode().strip()==head
              and git('symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
              and not git('status','--porcelain','--untracked-files=no')
              and not git('ls-files','--others','--exclude-standard','--','research/active_recovery')
              and git('merge-base',BASE,head).decode().strip()==BASE,'R1_HEAD')
    delta=set(git('diff','--name-only',BASE,head).decode().splitlines())
    q.require(SOURCE<=delta<=SOURCE|prev.DOCS,'R1_DELTA')
    pins={}
    for path,pin in dict(prev.HISTORICAL,**OLD).items():
        p=root/path;raw=p.read_bytes()
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p
                  and q.blob(raw)==pin and raw==git('show',head+':'+path),'R1_PIN_'+path)
    for path in sorted(SOURCE):
        p=root/path;raw=p.read_bytes()
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p
                  and raw==git('show',head+':'+path),'R1_SOURCE_BYTES')
        compile(raw,path,'exec');pins[path]=dict(blob=q.blob(raw),sha256=sha256(raw).hexdigest())
    q.require(not re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',(root/'G1_RESEARCH_RULES.md').read_bytes()),'R1_ACTIVE_MARKER')
    _,_,projection=r.held_bindings()
    return dict(source_head=head,source_pins=pins,projection=projection,native_steps_max=r.CAP,
                runtime_authorized=False,**q.DENIALS)

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    parser.add_argument('--mode',choices=('source',),required=True)
    parser.add_argument('--retained-prefix',type=Path,required=True)
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[3]
    q.require(Path.cwd().resolve()==root and not ({k.split('.')[0] for k in sys.modules}&FORBIDDEN),'R1_ENTRY')
    evidence=source_admit(root,args.expected_head)
    r.prior_prefix(args.retained_prefix.resolve())
    from . import test_r6b13r1_duplicate,test_r6b13r1_native
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                            for m in (test_r6b13r1_duplicate,test_r6b13r1_native))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    q.require(result.wasSuccessful() and not ({k.split('.')[0] for k in sys.modules}&FORBIDDEN),'R1_FOCUSED')
    evidence.update(tests=result.testsRun,physical_transitions=0,fit_updates=0,ppo_optimizer_updates=0)
    print('CAP1_R6B13R1_SOURCE_PASS '+json.dumps(evidence,sort_keys=True),flush=True)

if __name__=='__main__':main()
