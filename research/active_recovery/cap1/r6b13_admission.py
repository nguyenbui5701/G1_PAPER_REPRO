"""Held exact R6B13 source admission. No native route or marker issuance."""
from pathlib import Path
from hashlib import sha256
import subprocess
import unittest
from . import r6b13_binding as b,r6b13_qualification as q

BASE='890288a9bf566a03bb05e53c36aa7ffc9da50506'
PREFIX=b.PREFIX
DOCS={'docs/research_rules/'+x for x in (
    'ACTIVE_EXPERIMENT.md','CURRENT_STATE.md','EVIDENCE_INDEX.md','M41_IARL_RAC.md',
    'TASK_LEDGER.md','CHANGELOG.md','M42_CAP_R6B12_REVIEW_R6B13.md')}
SOURCE={PREFIX+x for x in ('r6b13_binding.py','r6b13_native.py','r6b13_integrated.py',
    'r6b13_admission.py','test_r6b13_integrated.py')}
HISTORICAL=dict(b.PINS,**{
    PREFIX+'r6b13_qualification.py':'60f06e0d81031fc01dff6a2fea81e9ac01ec5031',
    PREFIX+'test_r6b13_binding.py':'9767d1e9459b5853654aa0dd0cb0311353786e90',
    PREFIX+'test_r6b13_qualification.py':'265bddfa0fef11e6561b9b6afb6add2e0cf6cbc5',
    'm463_push_ppo_train.py':'1b9dbbeb5720ef74d48f2999c724d88f5dee767c',
    'research/active_recovery/v3/reward.py':'4b12ad082c9ae8808d680bf52cc01a79d5469c68',
    'research/active_recovery/v3/config.py':'75ad2c97665bedc1c3c9cbea5ac83c513f5e8581',
    'research/active_recovery/lc/held.py':'1b7a2878a90d38e248807aa1114a32ad008737f0'})


def source_admit(root,head):
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git',*args],cwd=root,timeout=60)
    projected=b.held_sources(root,head)
    q.require(git('merge-base',BASE,head).decode().strip()==BASE,'SOURCE_ANCESTRY')
    delta=set(git('diff','--name-only',BASE,head).decode().splitlines())
    q.require(SOURCE<=delta<=SOURCE|DOCS,'SOURCE_DELTA')
    for name,pin in HISTORICAL.items():
        p=root/name
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p,'PATH')
        data=p.read_bytes()
        q.require(q.blob(data)==pin and data==git('show',head+':'+name),'FROZEN_'+name)
    pins={}
    for name in sorted(SOURCE):
        path=root/name
        q.require(path.is_file() and not path.is_symlink() and path.resolve()==path,'SOURCE_PATH')
        raw=path.read_bytes()
        q.require(raw==git('show',head+':'+name),'SOURCE_BYTES')
        compile(raw,name,'exec')
        pins[name]=dict(blob=q.blob(raw),sha256=sha256(raw).hexdigest())
    return dict(source_head=head,source_delta=sorted(delta),source_pins=pins,
                frozen_pins=HISTORICAL.copy(),projection_pins=projected['source_sha256'],
                source_only=True,runtime_authorized=False,**q.DENIALS)


def focused_regression():
    """No historical broad suite, predictor replay or native step."""
    from . import test_r6b13_binding,test_r6b13_qualification,test_r6b13_integrated
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
        for m in (test_r6b13_binding,test_r6b13_qualification,test_r6b13_integrated))
    r=unittest.TextTestRunner(verbosity=2).run(suite)
    q.require(r.wasSuccessful(),'FOCUSED_REGRESSION')
    return dict(tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),
                runtime_authorized=False,physical_transitions=0,fit_updates=0,ppo_optimizer_updates=0)


def runtime(*args,**kwargs):
    raise RuntimeError('R6B13_NUMERIC_RESOURCE_BOOTSTRAP_RECEIPT_AND_OWNER_GO_HOLD')
