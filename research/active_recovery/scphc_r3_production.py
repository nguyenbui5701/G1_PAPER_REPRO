"""One-use SCPHC R3 production route. No native import before exact GO.
Raw dependency pins plus exact source_head bind deterministic target projection;
actual generated/projection digests are independently derived before reservation.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

try:
    from . import scphc_r3_binding as b
except ImportError:
    import scphc_r3_binding as b

MARKER='H4IARL_V1_SCPHC_R3_GO'
OLD_MARKER='H4IARL_V1_SCPHC_R1R2_DIAG_A2_GO'
OLD_HEAD='c6891c7d1875e73227933cf675442ed659befcb8'
ROOT_RULE='G1_RESEARCH_RULES.md'
LAUNCHER='m463_iarl_v1_scphc_r3_launcher.sh'
ROLE='IARL_V1_SCPHC_R3_CHILD_ROLE'
BOOT='IARL_V1_SCPHC_R3_BOOTSTRAP_SHA256'
OUT='m463_runs/m470_h4_iarl_v1_scphc_r3'
CONTRACT_SHA='926e3119423f7dbaae8b707008d298cfdcca4e9af0894469c2cf8cdcbdac3036'
BRAX_SHA='e20613d42bf0868a13003e0312998816cc8d3593bb5ccaf9f1d070fd09c44bd7'
JOYSTICK_BLOB='561a18948e3467ab924468eaf362150dadb9d4a6'
WRAPPER_BLOB='62e2823b80b692befe29e4640d0b7a816e52271c'
A2='m463_runs/m470_h4_iarl_v1_scphc_r1r2_diag_a2'
A2_PINS={'attempt.json':'e20c9bee7002492813acb8aa178893332764a7541e1be3fef6098369462efc65',
 'worker.log':'5bf7296f3cd44b615a1fd0c6287be3f9a698b459d0e5db3713622d51c5318581',
 'dispatch.started.json':'599d1dfcd903270cae3f0b864f4cc4469e7b41c493f29ca04332f1cff449d61c',
 'groups.jsonl':'c242bb355b087b166660bb9f290055fa4f3de7b9ead9b4f675b3e31f255b0915',
 'reader.log':'e05e6f79ac22a5e6bd1b6eb9f4fba0164dabbecdc2877a6320766c30b4a6edde',
 'report.json':'4f7dbdf55d38b460ff7c116e89bd74134cd5c11c525c94d49114e872788a09fd',
 'partial.log':'91f779892e9cde4d28d2ffccaaeed71ee81900cdbe74cea7a675a0ef0aba9ca1',
 'partial.json':'cd76dae66cba01779ea17103360b5847e32750c33713ca9743617fd289f08239',
 'supervisor.failed.json':'fef84c025725793ae27eef5e57b322c692e6082cfa253c3160a1a6dad3ba8dc8'}
A2_OUTER={'_outer.log':'4d486bd7aa00f822e6ed6d24d8705106237eb3748d1801d2b55f71bb90829714',
 '_outer.receipt.json':'36d2f68920a83f2e2eed6b950cc5e6ab349a74e6d6038a39a9352a2dcc045d1d'}
_CTX=None


def req(ok,label):
    if not ok:raise RuntimeError('SCPHC_R3_'+label)


def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(x).hexdigest()
def git(root,*args):return subprocess.check_output(['git',*args],cwd=root,timeout=30)
def markers(raw):return re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)


def closure(old):
    lines=old.splitlines(keepends=True);hits=[x for x in lines if x.startswith((OLD_MARKER+': ').encode())]
    req(len(hits)==1 and len(markers(old))==1,'OLD_MARKER');return old.replace(hits[0],b'',1)


def marker_payload(root,source_head):
    """Canonical prospective payload from committed bytes; no target import."""
    q=b.numerical_contract();req(b._json_sha(q)==CONTRACT_SHA,'CONTRACT_SHA')
    req(re.fullmatch('[0-9a-f]{40}',source_head) is not None,'SOURCE_HEAD')
    return dict(id=q['id'],arm='cand',output=OUT,source_head=source_head,contract_sha256=CONTRACT_SHA,
                parent_sha256=q['parent_sha256'],launcher_sha256=sha(git(root,'show',source_head+':'+LAUNCHER)),
                brax_sha256=BRAX_SHA,joystick_blob=JOYSTICK_BLOB,wrapper_blob=WRAPPER_BLOB,
                projection_mode='EXACT_PINNED_SOURCE_DERIVED_V1')


def marker_read(root):
    root=Path(root).resolve();raw=(root/ROOT_RULE).read_bytes();lines=markers(raw);prefix=(MARKER+': ').encode()
    req(len(lines)==1 and lines[0].startswith(prefix),'AUTH_HELD')
    marker=json.loads(lines[0][len(prefix):]);head=git(root,'rev-parse','HEAD').decode().strip();parent=git(root,'rev-parse','HEAD^').decode().strip()
    req(marker==marker_payload(root,parent),'AUTH_PAYLOAD')
    old=git(root,'show',OLD_HEAD+':'+ROOT_RULE);closed=closure(old)
    req(git(root,'symbolic-ref','--short','HEAD').strip()==b'experiment/iarl-v1-recovery' and not git(root,'status','--porcelain','--untracked-files=no'),'AUTH_BRANCH_CLEAN')
    req(git(root,'diff','--name-only',parent,head).splitlines()==[ROOT_RULE.encode()] and git(root,'diff','--name-only',parent+'^',parent).splitlines()==[ROOT_RULE.encode()],'ROOT_ONLY_DIFF')
    req(git(root,'show',parent+'^:'+ROOT_RULE)==old and git(root,'show',parent+':'+ROOT_RULE)==closed and raw==closed+prefix+canon(marker).encode()+b'\n','ROOT_ONLY_BYTES')
    req(sha((root/LAUNCHER).read_bytes())==marker['launcher_sha256'],'LAUNCHER_PIN')
    return head,marker


def file_pin(path,digest):
    req(path.is_file() and not path.is_symlink(),'EVIDENCE_PATH '+str(path));h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    req(h.hexdigest()==digest,'EVIDENCE_SHA '+str(path))


def validate_a2(root):
    out=Path(root)/A2;req(out.is_dir() and not out.is_symlink() and not out.parent.is_symlink() and {p.name for p in out.iterdir()}==set(A2_PINS),'A2_INVENTORY')
    for name,digest in A2_PINS.items():file_pin(out/name,digest)
    for suffix,digest in A2_OUTER.items():file_pin(Path(str(out)+suffix),digest)


def generated_projection(held):
    return b.patch(held,(("  raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')\n",
        "  from research.active_recovery.scphc_r3_production import generated_guard\n  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn, ext_epoch_fn, sc3_controller)\n"),))


def generated_source(raw):
    req(sha(raw)==BRAX_SHA,'BRAX_PIN');held,original=b.generated_held_source(raw)
    req(original==BRAX_SHA,'BRAX_ORIGINAL');result=generated_projection(held)
    req(result.count('jax.lax.cond(r12_valid,r12_update,r12_reject,None)')==1,'PRE_SGD_GUARD');return result,original


def worker_projection(src):
    src=dict(src)
    src['ptr_clear_lat_worker']=b.patch(src['ptr_clear_lat_worker'],(
        ("    raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')\n","    production_worker_gate(root,out,auth)\n"),
        ("ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn)","ptr_clear_lat_bind_callbacks(env,audit,ptr_abort,chunk_fn,cfg['ext_epoch_fn'],cfg['sc3_controller'])"),
        ("'m463_iarl_v1_hard30m_generated'","'m463_iarl_v1_scphc_r3_generated'"),
        ("k.startswith(('r12_','ptr_','iarl_','hard30_')) or k=='h4x_finite'","k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_')) or k=='h4x_finite'")))
    src['ptr_clear_lat_runtime_main']=b.patch(src['ptr_clear_lat_runtime_main'],(
        ("    raise RuntimeError('HARD30_SUPERVISOR_EXECUTION_HELD')\n","    production_entry_gate()\n"),
        ("from research.active_recovery.hard30_admission import production_main;production_main(sys.argv[1:])","from research.active_recovery.scphc_r3_production import production_main;production_main(sys.argv[1:])"),
        ("print('HARD30_INDEPENDENT_READER_PASS',flush=True)","print('SCPHC_R3_INDEPENDENT_READER_PASS',flush=True)"),
        ("b'HARD30_INDEPENDENT_READER_PASS'","b'SCPHC_R3_INDEPENDENT_READER_PASS'"),
        ("print('HARD30_SUPERVISOR_COMPLETE',flush=True)","print('SCPHC_R3_SUPERVISOR_COMPLETE',flush=True)")))
    return src


def worker_sources(root):return worker_projection(b.held_worker_sources(root,b.initial_levels()))


def constructor_sources(root):
    from . import runtime
    from .hard30_e2_binding import patch
    defs=runtime.constructor_definitions(runtime.constructor_source(root))
    return {'CoverageJoystick':patch(defs['CoverageJoystick'],(("        from m463_push_ppo_train import ptr_r12_red_environment_claim\n        ptr_r12_red_environment_claim(self,config)","        _iarl_constructor_claim(self,config)"),("super().__init__(task=task, config=config)","super(CoverageJoystick,self).__init__(task=task, config=config)"))),
            'PTRRedHeldCoverageJoystick':patch(defs['PTRRedHeldCoverageJoystick'],(("CoverageJoystick.__init__(self,stage=","_iarl_coverage_init(self,stage="),))}


def describe(root):
    """Host-only exact source and input preflight; no preparation run."""
    import m463_push_ppo_train as t
    from importlib.machinery import PathFinder
    req(t.ssrpc_static_no_native(),'DESCRIBE_PREIMPORT')
    manifest=b.held_admission_manifest(root,sys.path)
    req(manifest['contract_sha256']==CONTRACT_SHA and manifest['brax_sha256']==BRAX_SHA,'MANIFEST_PINS')
    spec=PathFinder.find_spec('brax',sys.path);req(spec is not None and spec.origin is not None,'BRAX_ORIGIN')
    raw=(Path(spec.origin).resolve().parent/'training/agents/ppo/train.py').read_bytes()
    generated,_=generated_source(raw);workers=worker_sources(root);constructors=constructor_sources(root)
    sh=lambda s:sha(s.encode())
    projection=dict(steps=manifest['steps'],workers={k:sh(v) for k,v in workers.items()},constructors={k:sh(v) for k,v in constructors.items()})
    # Build the exact private host namespace without native import.
    b.held_worker_namespace(root,b.initial_levels());req(t.ssrpc_static_no_native(),'DESCRIBE_POSTIMPORT')
    return dict(generated_sha256=sh(generated),projection_sha256=sha(canon(projection).encode()),projection=projection,bootstrap=manifest['bootstrap'])


@lru_cache(maxsize=1)
def effective(root,head,raw):
    # Recomputed in each fresh supervisor/producer/reader before reservation.
    marker=json.loads(raw);validate_a2(root);pins=describe(Path(root))
    return dict(marker,generated_sha256=pins['generated_sha256'],projection_sha256=pins['projection_sha256'])


def authorization(root):
    root=Path(root).resolve();head,marker=marker_read(root);return effective(str(root),head,canon(marker)).copy()


def validate_inputs(root,auth):req(authorization(root)==auth,'INPUT_AUTH')


def native_type(root,claim):
    """Called only by admitted one-use producer; never reuse E2 context."""
    ctx=_CTX;req(ctx is not None and ctx['claim'] is claim and ctx['env'] is None and ctx['root']==root and not ctx['dispatched'],'NATIVE_CONTEXT')
    ctx['reservation'](root,ctx['out'],ctx['auth'],require_worker=True)
    import inspect,textwrap
    import m463_coverage_env as legacy
    from . import runtime
    defs=runtime.constructor_definitions(runtime.constructor_source(root))
    for name,definition in defs.items():req(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),'CONSTRUCTOR_SOURCE '+name)
    base=b.held_native_type(root);init=runtime.project_constructors(defs,vars(legacy),legacy.CoverageJoystick,claim)
    class ProductionSCPHCJoystick(base):
        def __init__(self,*,config):init(self,arm='ctrl',config=config)
    return ProductionSCPHCJoystick


def namespace(root,auth):
    import copy
    from . import hard30_admission as a
    root=Path(root).resolve();req(authorization(root)==auth,'NAMESPACE_AUTH')
    ns=b.held_worker_namespace(root,b.initial_levels())
    legacy=a.source(root,'m463_push_ppo_train.py',a.LEGACY['m463_push_ppo_train.py'])
    exec(compile(a.definition(legacy,'ptr_clear_lat_reservation'),'<R3 reservation>','exec'),ns)
    reservation=ns['ptr_clear_lat_reservation']
    def entry():req(authorization(root)==auth,'ENTRY_AUTH')
    def worker(r,out,got):
        entry();req(Path(r)==root and out==root/OUT and got==auth and os.environ.get(ROLE)=='producer','WORKER_ROLE')
    def prepare(r,out,got,config):
        global _CTX
        worker(r,out,got);reservation(r,out,got,require_worker=True)
        req(_CTX is None and all(v is None for k,v in vars(ns['legacy_module']).items() if k.startswith('_PTR') and k.endswith('_CONTEXT')),'CONTEXT_REUSE')
        _CTX=dict(root=root,out=out,auth=copy.deepcopy(got),config=config,env=None,typ=None,claim=claim,reservation=reservation,callbacks=None,dispatched=False)
    def claim(env,config):
        ctx=_CTX;req(ctx is not None and ctx['env'] is None and type(env) is ctx['typ'] and config is ctx['config'] and getattr(env,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl','CLAIM')
        entry();reservation(root,ctx['out'],auth,require_worker=True);ctx['env']=env
    def make(config):
        ctx=_CTX;req(ctx is not None and ctx['env'] is None and ctx['typ'] is None and config is ctx['config'],'MAKE_CONTEXT')
        ctx['typ']=native_type(root,claim);env=ctx['typ'](config=config);req(ctx['env'] is env,'ENV_ID');return env
    def bind(env,audit,abort,chunk,epoch,controller):
        ctx=_CTX;req(ctx is not None and ctx['env'] is env and ctx['callbacks'] is None and all(callable(v) for v in (audit,abort,chunk,epoch)) and type(controller) is b.HeldController,'CALLBACK_BIND')
        ctx['callbacks']=(audit,abort,chunk,epoch,controller)
    ns.update(ptr_clear_lat_authorization=authorization,ptr_clear_lat_validate_inputs=validate_inputs,ptr_clear_lat_prepare_environment=prepare,
              ptr_clear_lat_make_environment=make,ptr_clear_lat_bind_callbacks=bind,ptr_clear_lat_guarded_generated_source=generated_source,
              production_worker_gate=worker,production_entry_gate=entry)
    for name,code in worker_sources(root).items():exec(compile(code,'<R3 production '+name+'>','exec'),ns)
    return ns


def generated_guard(audit,generated_file,environment,resume,abort_fn,chunk_fn,epoch_fn,controller):
    import m463_push_ppo_train as t
    from . import hard30 as h,hard30_admission as a
    ctx=_CTX;req(ctx is not None and not ctx['dispatched'] and ctx['callbacks'] is not None,'GENERATED_CONTEXT')
    root,out,auth=(ctx[k] for k in ('root','out','auth'));req(authorization(root)==auth,'GENERATED_AUTH')
    ctx['reservation'](root,out,auth,require_worker=True)
    req(ctx['env'] is environment and type(environment) is ctx['typ'] and all(x is y for x,y in zip(ctx['callbacks'],(audit,abort_fn,chunk_fn,epoch_fn,controller))) and getattr(audit,'ptr_auth',None)==auth,'GENERATED_CALLBACKS')
    req(type(controller) is b.HeldController and controller.rows==[] and controller.pending is None,'CONTROLLER_REUSE')
    req(getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl' and getattr(environment,'_r12_red_timing',False) is True and getattr(environment,'_r12',False) is True and getattr(environment,'_h4_arm',None)=='control','GENERATED_FLAGS')
    req(Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py' and Path(resume).resolve()==root/h.PARENT/h.FULL,'GENERATED_PATH')
    file_pin(Path(generated_file),auth['generated_sha256']);file_pin(Path(resume),h.PINS[h.FULL])
    r=t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap'])
    req(r['status']=='RUNNING' and r['authorization']==auth and r['parent']==h.parent_evidence(root) and r['budget']==a.Budget().snapshot() and not r['operational_rows'] and not r['artifacts'] and not r['clear_chunks'] and not r['clear_epochs'],'GENERATED_REPORT')
    req(r['scphc_r3']==dict(initial=[b.initial_levels()[k] for k in b._keys()],rows=[],summary=None,contract_sha256=CONTRACT_SHA),'R3_REPORT')
    att=t.ssrpc_read_json(out/'attempt.json',65536);w=t.ssrpc_read_json(out/'worker.started.json',65536)
    t.h4x_write_json(out/'dispatch.started.json',t.ptr_r4b_dispatch_receipt(att,w),exclusive=True);ctx['dispatched']=True


def production_main(argv):
    import m463_push_ppo_train as t
    import unittest
    root=Path(__file__).resolve().parents[2];req(t.ssrpc_static_no_native(),'PREIMPORT');auth=authorization(root)
    forbidden={k for k in os.environ if (k.endswith('_CHILD_ROLE') or k.endswith('_BOOTSTRAP_SHA256')) and k not in (ROLE,BOOT)}
    req(not forbidden,'ROLE_CONFLICT')
    if ROLE not in os.environ:
        req(BOOT not in os.environ,'BOOT_WITHOUT_ROLE')
        suite=unittest.defaultTestLoader.loadTestsFromName('research.active_recovery.test_scphc_r3_binding')
        req(suite.countTestCases()==30,'FOCUSED_INVENTORY');result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
        req(result.wasSuccessful() and result.testsRun==30 and not result.skipped and not result.expectedFailures,'FOCUSED_TESTS')
        print('SCPHC_R3_FOCUSED_PASS 30/30',flush=True)
        delta=unittest.defaultTestLoader.loadTestsFromName('research.active_recovery.test_scphc_r3_production')
        req(delta.countTestCases()==8,'PRODUCTION_DELTA_INVENTORY');result=unittest.TextTestRunner(verbosity=2,failfast=True).run(delta)
        req(result.wasSuccessful() and result.testsRun==8 and not result.skipped and not result.expectedFailures,'PRODUCTION_DELTA_TESTS')
        print('SCPHC_R3_PRODUCTION_DELTA_PASS 8/8',flush=True)
        print('SCPHC_R3_TARGET_SOURCE_PASS',canon(auth),flush=True)
    ns=namespace(root,auth);req(t.ssrpc_static_no_native(),'PRE_DISPATCH');return ns['ptr_clear_lat_runtime_main'](argv)
