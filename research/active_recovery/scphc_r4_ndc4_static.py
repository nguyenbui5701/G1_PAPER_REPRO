"""NDC4 target HELD admission only. No native reset, reservation, SGD or marker authority."""
import hashlib
import json
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path
from importlib.machinery import PathFinder

from . import scphc_r4_ndc3_preflight as prior
from . import scphc_r4_ndc3_runtime as runtime
from . import scphc_r4_ndc3_authority as authority
from . import scphc_r4_ndc3_live_sources as live
from . import scphc_r4_ndc4_graph as graph
from . import scphc_r4_ndc4_guard_evidence as guards

REVIEW='review/iarl-v1-scphc-r4-ndc4-held'
NDC3_HEAD='9029bc49b5b1d81d7ce1daf8faaf83bf3a3eeef5'
NDC3_OUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc3'
NDC4_OUT='m463_runs/m470_h4_iarl_v1_scphc_r4_ndc4'
PRIOR_PREFLIGHT_BLOB='c58e287e28df33e61c71170c1075c67980bc006d'
PINS={
    'attempt.json':(1136,'f4760d7afe6f900268983b742a050f19af988092bef3aebf00a94951befa3007'),
    'focused.log':(16221,'5019fef58a46118fa2471bffa78af7439313009841ac0a1f500eb80bc10baf56'),
    'admission.json':(4367,'6c194bafcf98b87c28482b69fdd26e88cd0cc17ad014087d5ba851ad07a9253d'),
    'producer.log':(1724,'68dccfd4d815dc51c07e5001c087555ae3d5437cc05c9fba8c66396080eeaed4'),
    'dispatch.sources.json':(4367,'6c194bafcf98b87c28482b69fdd26e88cd0cc17ad014087d5ba851ad07a9253d'),
    'worker.started.json':(1065,'b011f26a315305404949bbaa4e27e08bafb9a3c543340b7e14a1eea9c28f7440'),
    'm463_brax_ppo_instrumented.py':(50352,guards.NDC3_GENERATED_SHA),
    'report.json':(40694,'5693ce94dfc74515bb831d0785ed9f8d6f3f6a1017fc156b8fb68f51b023dd10'),
    'dispatch.started.json':(5780,'a6c6f009e1e77cd8d506925783e8b38fd24bd01313552b30932e69a9283c0480'),
    'supervisor.failed.json':(218,'cbc1bdc10ae13a545814e1f13ce6d7634d8d66c4a428d4b84c8305150688b393')}
OUTER={
    '_outer.log':(1462,'d95421b479be635e5eb58523ab71054c33248591943b9b3c4082f36d64941f29'),
    '_outer.receipt.json':(282,'e1232fc2a64167d230473277891649ed7fd019fb49134f73e45959f660026552')}
CONTRACT_SHA='27a20a67987f5dac90c3d042ff269eed4857397bd4669017ffdaa02b0bb2eac1'

def req(ok,reason):
    if not ok: raise ValueError('NDC4_STATIC_'+reason)

def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],timeout=30)

def clean(root,expected):
    req(git(root,'rev-parse','HEAD').decode().strip()==expected and
        git(root,'branch','--show-current').decode().strip()==REVIEW and
        not git(root,'status','--porcelain','--untracked-files=no'),'HEAD_BRANCH_DIRTY')
    req(git(root,'show','HEAD:G1_RESEARCH_RULES.md')==git(root,'show',NDC3_HEAD+':G1_RESEARCH_RULES.md'),'ROOT_CHANGED')
    req(not any(k.startswith(('IARL_V1_SCPHC_','IARL_SCPHC_','R4_L1_','R4_NDC3_','R4_NDC4_')) for k in os.environ),'STALE_ROLE')
    for suffix in ('','_outer.log','_outer.receipt.json'):
        p=root/(NDC4_OUT+suffix);req(not p.exists() and not p.is_symlink(),'OUTPUT_RESERVED')

def pin(p,pair):
    size,digest=pair
    req(p.is_file() and not p.is_symlink() and p.stat().st_size==size,'FILE_'+p.name)
    req(hashlib.sha256(p.read_bytes()).hexdigest()==digest,'DIGEST_'+p.name)

def verify_stop(root):
    out=root/NDC3_OUT
    req(out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(),'HISTORY_PATH')
    req({p.name for p in out.iterdir()}==set(PINS),'HISTORY_INVENTORY')
    for n,pair in PINS.items():pin(out/n,pair)
    for suffix,pair in OUTER.items():pin(Path(str(out)+suffix),pair)
    r=json.loads(Path(str(out)+'_outer.receipt.json').read_bytes())
    req(r['status']=='STOP' and r['authorization_head']==NDC3_HEAD and r['outer_rc']==1 and r['promotion_authorized'] is False,'HISTORY_STOP')
    return out/'m463_brax_ppo_instrumented.py'

def main(argv):
    root=Path(__file__).resolve().parents[2]
    req(len(argv)==1 and Path.cwd().resolve()==root,'CLI')
    expected=argv[0];clean(root,expected)
    archive=verify_stop(root)
    req(graph.blob(Path(prior.__file__).read_bytes())==PRIOR_PREFLIGHT_BLOB,'PRIOR_PREFLIGHT_PIN')
    req(hashlib.sha256(live.canonical(authority.contract(root))).hexdigest()==CONTRACT_SHA,'NDC3_CONTRACT')
    # Only the frozen root comparison is redirected. NDC2 evidence verification
    # keeps its original function globals and therefore its original pins.
    fn=prior.run
    check=types.FunctionType(fn.__code__,dict(fn.__globals__,NDC2_HEAD=NDC3_HEAD),
                             fn.__name__,fn.__defaults__,fn.__closure__)
    check.__kwdefaults__=fn.__kwdefaults__
    current=check(root,expected)
    current['head']=current['admission']['head']=live.STATIC_HEAD
    live.verify_receipt(live.canonical(current))
    finder=runtime.prepare_collision(lambda:False)
    req(not finder.resolved and not finder.loader.loaded and finder not in sys.meta_path,'COLLISION_HELD')
    pg=PathFinder.find_spec('mujoco_playground',sys.path);br=PathFinder.find_spec('brax',sys.path)
    req(pg is not None and pg.origin and br is not None and br.origin,'PACKAGE_PATH')
    js=(Path(pg.origin).resolve().parent/'_src/locomotion/g1/joystick.py').read_text()
    brax=(Path(br.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    ns,workers,evidence=graph.held_repair_namespace(root,js)
    held,_=ns['ptr_clear_lat_guarded_generated_source'](brax)
    old=live.generated(held)
    req(old.encode()==archive.read_bytes(),'ARCHIVE_GENERATED_MISMATCH')
    new=guards.project_generated(old)
    compile(new,'<NDC4 candidate generated; NEVER EXECUTE>','exec')
    req(evidence['worker_source_sha256']==current['admission']['graph']['worker_source_sha256'],'HELD_WORKER_DRIFT')
    import m463_push_ppo_train as trainer
    req(trainer.ssrpc_static_no_native(),'PRE_FOCUSED_NATIVE')
    runtime.focused(root)
    from . import test_scphc_r4_ndc4_temporal as t
    from . import test_scphc_r4_ndc4_guard_evidence as g
    os.environ['NDC3_GENERATED_EVIDENCE']=str(archive)
    loader=unittest.TestLoader()
    suite=unittest.TestSuite([loader.loadTestsFromModule(t),loader.loadTestsFromModule(g)])
    req(suite.countTestCases()==9,'DELTA_INVENTORY')
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
    req(result.wasSuccessful() and result.testsRun==9 and not result.skipped and not result.expectedFailures and not result.unexpectedSuccesses,'DELTA_RESULT')
    clean(root,expected);verify_stop(root)
    proof=dict(status='NDC4_HELD_SOURCE_STATIC_PASS',source_head=expected,
        previous_head=NDC3_HEAD,prior_evidence_files=12,focused_pass=163,delta_pass=9,
        numerical_contract_sha256=CONTRACT_SHA,graph=evidence,
        generated_source_sha256=hashlib.sha256(new.encode()).hexdigest(),
        native_reset_executed=False,ppo_executed=False,final_live_admission=False,
        marker_issued=False,production_authorized=False,promotion_authorized=False)
    print(live.canonical(proof).decode(),flush=True)

if __name__=='__main__':
    main(sys.argv[1:])
