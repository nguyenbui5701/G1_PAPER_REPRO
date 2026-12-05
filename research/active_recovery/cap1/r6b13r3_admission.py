"""R3 held CLI and native entry integration correction. No active marker issued."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import shutil
import re
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from . import r6b13_admission as prev, r6b13_qualification as q
from . import r6b13r3_native as r,r6b13_artifacts as a
from . import r6b13r1_admission as failed, r6b13r2_admission as failed_r2

BASE='a172abb755bd908f1616130d76e5748cfffe8a1f'
PREFIX='research/active_recovery/cap1/'
SOURCE={PREFIX+x for x in ('r6b13r3_native.py','r6b13r3_admission.py')}|{'m463_iarl_cap1_r6b13r3_launcher.sh'}
OLD={PREFIX+'r6b13r1_duplicate.py':'2640b9f417164e014221e82a740032a115da8b68',
     PREFIX+'test_r6b13r1_duplicate.py':'b8a723bb522354e6d2456d13f5f4ffffb3db9a74',
     PREFIX+'r6b13_native.py':r.NATIVE_PIN,PREFIX+'r6b13_bootstrap.py':r.BOOT_PIN,
     PREFIX+'r6b13_admission.py':'06cdf680126f41bd872fbecaf7dee14a938eb919',
     PREFIX+'r6b13_artifacts.py':'8261f34e5e7505e781dc0f57a53d5e6193b18059',
     PREFIX+'r6b13_binding.py':'d9df0aefe58924ec0c1d5bd3333f55e926667ccc'}
R2_HEAD='182e5f514fe3afa8fb0b8d7e941b5a2c4a36f4cc'
R2_SOURCE_PINS={
    PREFIX+'r6b13r2_admission.py':'07a5638967983f7d6512b9ee247b24d010598c0a',
    PREFIX+'r6b13r2_native.py':'0499cbbc8068adfb0d4c44eb8b6b70f4971510b8',
    'm463_iarl_cap1_r6b13r2_launcher.sh':'8db00b143c28eb50c810ee6d45303bea7da79ce7',
}
R2_PINS={
    'outer.log':'3aefa041f753f24a983217ed974609a798db5659c0853eb4b4fa817d24d65c82',
    'outer.receipt.json':'a16bc829e6b2cae3b2725801cc81769106bc12c92ca9d28d48396103e6bd71f9',
}
FORBIDDEN=prev.FORBIDDEN
FAILED_HEAD='4c1ca2e15e67f003c77676e52cf9fc172d7d4d88'
FAILED_SOURCE_PINS={
    PREFIX+'r6b13r1_admission.py':'b87c33475a3c941f2ea1ec1854d8d87dadb2531c',
    PREFIX+'r6b13r1_native.py':'1b0acab5ccd4332f87f420e09ac88b368e43fd17',
    PREFIX+'test_r6b13r1_native.py':'d8a8f6d5197bb5ac0abfa91a7319f2b333dc85db',
    'm463_iarl_cap1_r6b13r1_launcher.sh':'569a4680e7a14d15baea48ed7fb895fb8f236d1c',
}
FAILED_OUT=Path('m463_runs/m470_h4_m42_cap_r6b13r1_native')
FAILED_PINS={
    'outer.log':'dd36e5df4afa125eb925aca00678a556de9199e6cec55a9a8c53988d8f920243',
    'outer.receipt.json':'728a7201c3ab7360f0d165490e3d5a41b44747ab04a047d95652cc6623b9f237',
}

def source_admit(root,head,*,native=False):
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git',*args],cwd=root,timeout=60)
    q.require(re.fullmatch('[0-9a-f]{40}',head) is not None
              and git('rev-parse','HEAD').decode().strip()==head
              and git('rev-parse','refs/remotes/origin/experiment/b1-hardware-scaled').decode().strip()==head
              and git('symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
              and not git('status','--porcelain','--untracked-files=no')
              and not git('ls-files','--others','--exclude-standard','--','research/active_recovery')
              and git('merge-base',BASE,head).decode().strip()==BASE,'R1_HEAD')
    source=head
    if native:
        pp=git('rev-list','--parents','-n','1',head).decode().split()
        q.require(len(pp)==2 and pp[0]==head,'R1_RELEASE_PARENT')
        source=pp[1]
        q.require(git('diff','--name-only',source,head).decode().splitlines()==['G1_RESEARCH_RULES.md'],'R1_ROOT_ONLY')
    q.require(git('merge-base',FAILED_HEAD,source).decode().strip()==FAILED_HEAD,'R2_FAILED_ANCESTRY')
    q.require(git('merge-base',R2_HEAD,source).decode().strip()==R2_HEAD,'R3_FAILED_ANCESTRY')
    validate_pins(PRIOR_PINS);validate_pins(FAILED_PINS);validate_pins(R2_PINS)
    delta=set(git('diff','--name-only',BASE,source).decode().splitlines())
    required=SOURCE|failed.SOURCE|failed_r2.SOURCE
    q.require(required<=delta<=required|prev.DOCS,'R2_DELTA')
    pins={}
    for path,pin in dict(prev.HISTORICAL,**OLD,**FAILED_SOURCE_PINS,**R2_SOURCE_PINS).items():
        p=root/path;raw=p.read_bytes()
        frozen=git('show',source+':'+path) if path=='G1_RESEARCH_RULES.md' else raw
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p
                  and q.blob(frozen)==pin and raw==git('show',head+':'+path),'R1_PIN_'+path)
    for path in prev.SOURCE:
        p=root/path
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p
                  and p.read_bytes()==git('show',BASE+':'+path),'R1_CONSUMED_SOURCE_'+path)
    for path in sorted(SOURCE):
        p=root/path;raw=p.read_bytes()
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p
                  and raw==git('show',head+':'+path),'R1_SOURCE_BYTES')
        if path.endswith('.py'):compile(raw,path,'exec')
        else:subprocess.run(['bash','-n',str(p)],cwd=root,check=True,timeout=30)
        pins[path]=dict(blob=q.blob(raw),sha256=sha256(raw).hexdigest())
    closed=git('show',source+':G1_RESEARCH_RULES.md')
    q.require(q.blob(closed)==prev.b.ROOT_BLOB and not re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',closed),'R1_CLOSED_ROOT')
    _,_,projection=r.held_bindings()
    evidence=dict(source_head=source,source_pins=pins,projection=projection,native_steps_max=r.CAP,
                  runtime_authorized=False,**q.DENIALS)
    if native:
        auth=marker_payload(evidence)
        marker=r.ID.encode()+b': '+a.canonical(auth)
        actual=(root/'G1_RESEARCH_RULES.md').read_bytes()
        q.require(actual==closed+marker and re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',actual)==[marker.rstrip(b'\n')],'R1_EXACT_MARKER')
    else:q.require((root/'G1_RESEARCH_RULES.md').read_bytes()==closed,'R1_NO_ACTIVE_MARKER')
    return evidence

MIB=1024**2
PRIOR=Path('m463_runs/m470_h4_m42_cap_r6b13_native')
PRIOR_HEAD='024d9ae68d3b45282a56f0887047e7f9f69d3c69'
PRIOR_PINS={
    'attempt.json':'092006dcb8155cad18cce3d2818eadff01a55650458c42c903b1cd26e1d26992',
    'stop.json':'383f3e8ad80327b3fa37d21976dd81980b61374535b88916e13df5a6c6789e56',
    'charge.jsonl':'384a30f1c6a0722c21cafdf61723fec0d4ba6d4b26a89794dc195f353cb96da4',
    'prefix_O.zip':r.O_PIN,
    'prefix_F.zip':'6a68a4156d15985729f87814e79df3886d01f3fda799b3eee2f04c3715fcf0aa',
    'outer.receipt.json':'ece6563c5e9f0d015c5615aa0a6e38ccbd729fae3f91d3d1d2b7f8f6b17be658',
    'outer.log':'11bdfbce1633f98c67a9c7d01aee6d043f3c8579c9f0a542a878c9a8dd5df79e'}
CAPS={'attempt.json':65536,'report.json':256*1024,'stop.json':256*1024,
      'charge.jsonl':16*MIB,'r6b13_lc_failure.npz':4*MIB}

def marker_payload(evidence):
    from . import r6b4_diagnostic as d,r6b11_curriculum as curriculum
    return dict(id=r.ID,source_head=evidence['source_head'],output=r.OUT,
        source_pins=evidence['source_pins'],projection_sha256=evidence['projection'],
        launcher_sha256=evidence['source_pins']['m463_iarl_cap1_r6b13r3_launcher.sh']['sha256'],
        parent_sha256=d.PARENT_SHA,numeric=dict(band=.02,sha256=d.numeric_digest(.02)),
        curriculum=curriculum.CONTRACT.copy(),
        on_projection_sha256='df81f57948945f24f58486266019092995762d02eb5b5c35b16978b4d0b24525',
        off_projection_sha256='7dcb0323ce42621d453cf54230a731a888eb6aeb38b50715f2ac6039b4155833',
        prior_head=PRIOR_HEAD,prior_pins=PRIOR_PINS.copy(),
        failed_head=FAILED_HEAD,failed_pins=FAILED_PINS.copy(),
        r2_failed_head=R2_HEAD,r2_failed_pins=R2_PINS.copy(),
        diagnostic=dict(policy='O',lane=5,event_tick=99,prefix_ticks=100,stream=131,
                        same_shape=128,compact=1,recorded_action=1,bitwise=True),
        scope=dict(native_steps_max=r.CAP,constructor_calls=1,abstract_reset_traces=1,actual_resets=1,
                   probe_optimizer_updates=0,ppo_optimizer_updates=0,normalizer_updates=0,
                   production_committed_rollouts=0,watchdog_seconds=3600),
        resource=dict(disk_cap=152*MIB,outer_log_max=16*MIB,journal_max=16*MIB,
                      free_reserve=2*1024**3,gpu_total_mib=12288,graph_cache_max=6),
        **q.DENIALS)

def validate_pins(pins):
    q.require(all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) is not None
                  for v in pins.values()),'R2_PIN_FORMAT')

def validate_log_receipt(receipt,pin,size):
    q.require(receipt.get('outer_log_sha256')==pin
              and type(receipt.get('stored_log_bytes')) is int
              and receipt['stored_log_bytes']==size,'R2_LOG_RECEIPT_BINDING')

def failed_inputs(root):
    validate_pins(FAILED_PINS)
    old=root/FAILED_OUT
    q.require(not old.exists() and not old.is_symlink(),'R2_FAILED_OUTPUT_PRESENT')
    for k,pin in FAILED_PINS.items():
        path=Path(str(old)+'_'+k)
        q.require(a.digest(path,16*MIB)==pin,'R2_FAILED_'+k)
    receipt=json.loads(Path(str(old)+'_outer.receipt.json').read_bytes())
    log=Path(str(old)+'_outer.log')
    validate_log_receipt(receipt,FAILED_PINS['outer.log'],log.stat().st_size)
    q.require(receipt['status']=='STOP' and receipt['mode']=='native'
              and receipt['release_head']==FAILED_HEAD and receipt['outer_rc']==1
              and receipt['tee_rc']==0 and set(receipt['files'])==set(CAPS)
              and all(v is None for v in receipt['files'].values())
              and all(receipt[k] is False for k in ('fit_authorized','training_authorized','promotion_authorized'))
              and b'ValueError: R6B13_R1_PRIOR_outer.log' in log.read_bytes(),
              'R2_FAILED_PRE_NATIVE_STOP')

def failed_r2_inputs(root):
    validate_pins(R2_PINS)
    old=root/failed_r2.r.OUT
    q.require(not old.exists() and not old.is_symlink(),'R3_FAILED_OUTPUT_PRESENT')
    for k,pin in R2_PINS.items():
        q.require(a.digest(Path(str(old)+'_'+k),16*MIB)==pin,'R3_FAILED_'+k)
    receipt=json.loads(Path(str(old)+'_outer.receipt.json').read_bytes())
    log=Path(str(old)+'_outer.log')
    validate_log_receipt(receipt,R2_PINS['outer.log'],log.stat().st_size)
    raw=log.read_bytes()
    q.require(receipt['status']=='STOP' and receipt['mode']=='native'
              and receipt['release_head']==R2_HEAD and receipt['outer_rc']==1
              and receipt['tee_rc']==0 and set(receipt['files'])==set(CAPS)
              and all(v is None for v in receipt['files'].values())
              and all(receipt[k] is False for k in ('fit_authorized','training_authorized','promotion_authorized'))
              and b'CAP1_R6B13R2_SOURCE_PASS ' in raw
              and b"AttributeError: 'Namespace' object has no attribute 'restore-report'" in raw,
              'R3_FAILED_PRE_NATIVE_STOP')

class TestPinRepair(unittest.TestCase):
    def test_pin_schema(self):
        validate_pins(PRIOR_PINS);validate_pins(FAILED_PINS)
        with self.assertRaisesRegex(ValueError,'R2_PIN_FORMAT'):
            validate_pins({'outer.log':failed.PRIOR_PINS['outer.log']})
        for bad in ('a'*63,'a'*65,'G'*64,None):
            with self.assertRaisesRegex(ValueError,'R2_PIN_FORMAT'):
                validate_pins({'x':bad})

    def test_log_receipt_binding(self):
        pin=PRIOR_PINS['outer.log']
        rec=dict(outer_log_sha256=pin,stored_log_bytes=123)
        validate_log_receipt(rec,pin,123)
        with self.assertRaisesRegex(ValueError,'R2_LOG_RECEIPT_BINDING'):
            validate_log_receipt(dict(rec,outer_log_sha256='0'*64),pin,123)
        with self.assertRaisesRegex(ValueError,'R2_LOG_RECEIPT_BINDING'):
            validate_log_receipt(rec,pin,124)

    def test_successor_identity(self):
        self.assertNotEqual(r.ID,failed.r.ID)
        self.assertNotEqual(r.OUT,failed.r.OUT)
        self.assertEqual(r.CAP,failed.r.CAP)
        self.assertEqual((r.TICKS,r.LANE,r.STREAM),(100,5,131))

def prior_inputs(root):
    validate_pins(PRIOR_PINS)
    old=root/PRIOR
    for k,pin in PRIOR_PINS.items():
        path=Path(str(old)+'_'+k) if k.startswith('outer.') else old/k
        q.require(a.digest(path,24*MIB)==pin,'R1_PRIOR_'+k)
    receipt=json.loads(Path(str(old)+'_outer.receipt.json').read_bytes())
    validate_log_receipt(receipt,PRIOR_PINS['outer.log'],Path(str(old)+'_outer.log').stat().st_size)
    stop=json.loads((old/'stop.json').read_bytes())
    q.require(receipt['status']=='STOP' and receipt['outer_rc']==1 and receipt['tee_rc']==0
              and receipt['release_head']==stop['release_head']==PRIOR_HEAD
              and stop['charged_steps']==155649 and stop['error']=="ValueError('R6B13_FULLSTATE_DUPLICATE')"
              and all(receipt['files'][k]==PRIOR_PINS[k] for k in ('attempt.json','stop.json','charge.jsonl','prefix_O.zip','prefix_F.zip')),'R1_PRIOR_STOP')
    calls,used=a.read_journal(old/'charge.jsonl',PRIOR_PINS['charge.jsonl'],227552)
    q.require(used==155649 and len(calls)==1217 and calls[-1]['indices']==[5]
              and calls[-1]['policy']=='O' and calls[-1]['tick']==99 and not calls[-1]['off'],'R1_PRIOR_JOURNAL')
    r.prior_prefix(old/'prefix_O.zip')
    return old/'prefix_O.zip'

def storage(out,final=False):
    names={p.name for p in out.iterdir()}
    q.require(names<=CAPS.keys(),'R1_STORAGE_NAMES')
    for p in out.iterdir():a.digest(p,CAPS[p.name])
    q.require(sum(p.stat().st_size for p in out.iterdir())<=152*MIB
              and shutil.disk_usage(out).free>=2*1024**3,'R1_STORAGE')
    if final:q.require(names=={'attempt.json','report.json','charge.jsonl'},'R1_FINAL_INVENTORY')

def native_inputs(args):
    # CLI option names are not Namespace attribute names. Validate before any output.
    q.require(all(isinstance(value,Path) for value in
                  (args.checkpoint,args.restore_report,args.reward_report)),'R1_INPUTS')
    return args

def parse_cli(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    parser.add_argument('--mode',choices=('source','native'),required=True)
    for option,dest in (('checkpoint','checkpoint'),('restore-report','restore_report'),
                        ('reward-report','reward_report')):
        parser.add_argument('--'+option,dest=dest,type=Path)
    args=parser.parse_args(argv)
    if args.mode=='native':native_inputs(args)
    return args

def main(argv=None):
    args=parse_cli(argv)
    from . import production as p,qualification_admission as qa,edge_admission
    import m463_push_ppo_train as t
    root=Path(__file__).resolve().parents[3]
    native=args.mode=='native'
    q.require(Path.cwd().resolve()==root and not ({k.split('.')[0] for k in sys.modules}&FORBIDDEN)
              and all(x is None for x in (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
              and t.ssrpc_static_no_native(),'R1_ENTRY')
    evidence=source_admit(root,args.expected_head,native=native)
    runner,cls,projection=r.held_bindings()
    q.require(projection==evidence['projection'],'R1_PROJECTION_REGEN')
    failed_inputs(root)
    failed_r2_inputs(root)
    retained=prior_inputs(root)
    from . import test_r6b13r1_duplicate,test_r6b13r1_native
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                            for m in (test_r6b13r1_duplicate,test_r6b13r1_native))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestPinRepair))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestNativeEntry))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    q.require(result.wasSuccessful() and not ({k.split('.')[0] for k in sys.modules}&FORBIDDEN)
              and t.ssrpc_static_no_native(),'R1_FOCUSED')
    focused=dict(tests_run=result.testsRun,physical_transitions=0,fit_updates=0,ppo_optimizer_updates=0)
    print('CAP1_R6B13R3_SOURCE_PASS '+sha256(a.canonical(evidence)).hexdigest(),flush=True)
    if not native:return
    run_native(root,args,evidence,runner,cls,retained,focused,p,qa)

def run_native(root,args,evidence,runner,cls,retained,focused,p,qa):
    native_inputs(args)
    auth=marker_payload(evidence)
    p.r5f_r2e_flag(os.environ)
    q.require(p._R5F_CONTEXT is None,'R3_CONTEXT_BUSY')
    out=root/r.OUT
    q.require(out.parent.is_dir() and out.parent.resolve()==out.parent
              and not out.exists() and not out.is_symlink()
              and shutil.disk_usage(out.parent).free>=2*1024**3+(152+17)*MIB,'R1_RESERVATION')
    out.mkdir(exist_ok=False)
    pin=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,
                       pid=os.getpid(),source=evidence,focused=focused))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=pin,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
        training_authorized=False,run_attempted=False,constructor_attempted=False,reset_attempted=False,
        r5f_attempted=False,r5f_scope=auth['scope'],r5f_revision='G1',r5f_typed_parent_verified=False,
        environment=None,env_type=None,config=None,r6b13r1_admitted=True,charged_steps=0,
        r6b13r1_class=cls,r6b13r1_retained=retained)
    p._R5F_CONTEXT=ctx
    try:
        report=runner(root,args,ctx,evidence)
        q.require(report['status'] in ('SAME_SHAPE_MISMATCH_HOLD','DUPLICATE_REPRODUCED_EXACT_HOLD',
                    'INFERENCE_PATH_ISOLATED_HOLD','COMPACT_NATIVE_OR_CAPTURE_MISMATCH_HOLD')
                  and report['actual_transitions']==ctx['charged_steps'] in (12928,12930)
                  and report['actual_transitions']==(12928 if report['status']=='SAME_SHAPE_MISMATCH_HOLD' else 12930)
                  and report['typed_parent_sha256']==auth['parent_sha256']
                  and report['typed_parent_verified'] is report['typed_parent_unchanged'] is True
                  and report['constructor_calls']==report['abstract_reset_traces']==report['actual_resets']==1
                  and report['duplicate_gate_closed'] is False and report['diagnostic_only'] is True
                  and all(report[k] is False for k in q.DENIALS)
                  and all(type(report[k]) is int and report[k]==0 for k in
                    ('probe_optimizer_updates','ppo_optimizer_updates','normalizer_updates','production_committed_rollouts'))
                  and p.r5f_require_context(root) is ctx,'R1_FINAL_RESULT')
        storage(out)
        report.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin)
        digest=qa.write_once(out/'report.json',report);storage(out,final=True)
        print('CAP1_R6B13R3_RESULT '+digest,flush=True)
    except BaseException as exc:
        from . import r6b4_diagnostic as d
        stop=dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,
                  charged_steps=ctx['charged_steps'],error=repr(exc)[:2048],**q.DENIALS)
        if isinstance(exc,d.LCRowReplayError):stop['lc_row_replay']=exc.witness
        qa.write_once(out/'stop.json',stop)
        raise
    finally:p._R5F_CONTEXT=None

class TestNativeEntry(unittest.TestCase):
    def argv(self,mode='native'):
        return ['--expected-head','a'*40,'--mode',mode,
                '--checkpoint','checkpoint.msgpack','--restore-report','restore.json',
                '--reward-report','reward.json']

    def test_cli_native_and_source(self):
        args=parse_cli(self.argv())
        self.assertEqual((args.checkpoint,args.restore_report,args.reward_report),
                         tuple(map(Path,('checkpoint.msgpack','restore.json','reward.json'))))
        self.assertIs(native_inputs(args),args)
        self.assertIsNone(parse_cli(self.argv('source')[:4]).restore_report)

    def test_missing_each_native_input(self):
        argv=self.argv()
        for i in (4,6,8):
            with self.subTest(option=argv[i]):
                with self.assertRaisesRegex(ValueError,'R1_INPUTS'):
                    parse_cli(argv[:i]+argv[i+2:])

    def test_native_boundary_and_outer_reader(self):
        # Real parser, exclusive attempt/report writer, final inventory and actual
        # launcher receipt code. Synthetic runner only: no constructor or dispatch.
        from . import qualification_admission as qa
        args=parse_cli(self.argv())
        auth=dict(id=r.ID,output=r.OUT,parent_sha256='b'*64,
                  scope=dict(native_steps_max=r.CAP),**q.DENIALS)
        p=SimpleNamespace(_R5F_CONTEXT=None,r5f_r2e_flag=lambda _:None)
        p.r5f_require_context=lambda _:p._R5F_CONTEXT
        focused=dict(tests_run=0,physical_transitions=0,fit_updates=0,ppo_optimizer_updates=0)
        for status,steps in (('SAME_SHAPE_MISMATCH_HOLD',12928),
                             ('INFERENCE_PATH_ISOLATED_HOLD',12930),('STOP',0)):
            with self.subTest(status=status), TemporaryDirectory() as tmp:
                root=Path(tmp).resolve()
                (root/'m463_runs').mkdir()
                out=root/r.OUT
                def synthetic(root_,args_,ctx,evidence):
                    self.assertIs(args_,args)
                    self.assertIs(p._R5F_CONTEXT,ctx)
                    self.assertEqual(ctx['r6b13r1_retained'],'synthetic-retained')
                    self.assertTrue((out/'attempt.json').is_file())
                    if status=='STOP':raise ValueError('SYNTHETIC_STOP')
                    ctx['charged_steps']=steps
                    (out/'charge.jsonl').write_bytes(b'fixture-only\n')
                    return dict(status=status,actual_transitions=steps,
                        typed_parent_sha256=auth['parent_sha256'],
                        typed_parent_verified=True,typed_parent_unchanged=True,
                        constructor_calls=1,abstract_reset_traces=1,actual_resets=1,
                        duplicate_gate_closed=False,diagnostic_only=True,
                        journal_sha256=a.digest(out/'charge.jsonl',16*MIB),
                        gpu=dict(sampled=dict(samples=1,total_mib=12288,sampler_errors=[],peak_used_mib=1)),
                        probe_optimizer_updates=0,ppo_optimizer_updates=0,normalizer_updates=0,
                        production_committed_rollouts=0,**q.DENIALS)
                # Only synthetic marker and disk capacity are mocked; production
                # entry and writer use the same code as real invocation.
                import contextlib,io
                with patch(__name__+'.marker_payload',return_value=auth), \
                     patch.object(shutil,'disk_usage',return_value=SimpleNamespace(free=8*1024**3)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    if status=='STOP':
                        with self.assertRaisesRegex(ValueError,'SYNTHETIC_STOP'):
                            run_native(root,args,{},synthetic,object,'synthetic-retained',focused,p,qa)
                        self.assertEqual(json.loads((out/'stop.json').read_bytes())['charged_steps'],0)
                        self.assertFalse((out/'report.json').exists())
                    else:
                        run_native(root,args,{},synthetic,object,'synthetic-retained',focused,p,qa)
                self.assertIsNone(p._R5F_CONTEXT)
                if status=='STOP':continue
                # Exercise the actual embedded outer receipt reader, not a copy.
                launcher=(Path(__file__).resolve().parents[3]/'m463_iarl_cap1_r6b13r3_launcher.sh').read_text()
                reader=launcher.split("<<'PY'\n",1)[1].split('\nPY\n',1)[0]
                log=Path(str(out)+'_outer.log')
                report_pin=a.digest(out/'report.json',256*1024)
                log.write_text('CAP1_R6B13R3_SOURCE_PASS fixture\nCAP1_R6B13R3_RESULT '+report_pin+
                               '\nCAP1_R6B13R3_HOST_EXIT_OK\n')
                command=[sys.executable,'-c',reader,r.OUT,str(log),args.expected_head,'native','0','0']
                # Launcher writes to an exclusive regular receipt file; stdout
                # must not be a pipe because the reader fsyncs its descriptor.
                for label,argv,rc,expected in (
                    ('complete',command,0,'CAPTURE_COMPLETE'),
                    ('bad_tee',command[:-1]+['1'],1,'STOP')):
                    receipt=root/(label+'.receipt.json')
                    with receipt.open('xb') as output:
                        got=subprocess.run(argv,cwd=root,stdout=output,stderr=subprocess.PIPE,
                                           text=True,timeout=30)
                    self.assertEqual(got.returncode,rc,got.stderr+receipt.read_text())
                    self.assertEqual(json.loads(receipt.read_bytes())['status'],expected)

if __name__=='__main__':main()
