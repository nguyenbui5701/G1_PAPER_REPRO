"""M40 LC1 held production namespace and independent report replay.

No runtime authority: all admission/dispatch edges remain hard held. This module
never edits historical modules or installs a marker. A separate reviewed change
must qualify the projected constructor and guard, and bind one-use authorization.
"""
import copy
import hashlib
import inspect
import os
import textwrap
import json
import math
import re
import subprocess
from pathlib import Path
from . import held as h, integration as lc, binding as bridge
from ..v3 import binding as v3b, ledger as v3l, runtime as v3rt

HEAD = 'c04537203cd2302dacf442a238830d8eabb6a300'
EVIDENCE = Path('docs/research_rules/evidence/M40_R5C')
STEM = 'm470_h4_m40_lc_r5c_qual'
PINS = {
    '.json': 'c8253a92d96bec0609c70f0edc3dd1d5c8c13f860f83d879e1e66e72b27ffedf',
    '_outer.log': 'e1c279ae400c63f929678aaad7d00010fe46681d5b1147793f38a2ae7e3ab87f',
    '_outer.receipt.json': 'c63537022d7bc0553e64023e869bc0c7accb360a9671748820c2f78472edf6fb',
}
QUALIFIED_FILES = {
    'm463_iarl_lc_qual_launcher.sh',
    *('research/active_recovery/lc/'+n+'.py' for n in ('__init__','held','integration','binding','qualify')),
}
ADAPTER = {
    'ptr_clear_lat_chunk_callback':'3618754a2455a1066cc7e1735a306b20d505428438e653310488a1ea20134e24',
    'ptr_clear_lat_read_complete':'ece2995545e9c4a0fb6cb6ec026e1e2899f2deb879f53f5ddf6f6ec37b2e316c',
    'ptr_clear_lat_read_final':'1e07904161fdb63c473af3f182c525422a9c92899fb672e9167204f7af814b93',
    'ptr_clear_lat_read_partial':'c709acd777cba8166b66505e8f7f5c56f55503b96edf77666519dc57a261ce7e',
    'ptr_clear_lat_runtime_main':'968da893d6dc07a32c3fc78b3e13a64308cc5ed1ea77d8bc4ab3c13a0081628d',
    'ptr_clear_lat_worker':'a8bd467871957e4ead4fbeced2338a7ee6666d9b111bacf1727cdc35476b04da',
}
HELD_SHA = '50805c2f4ad077aea94effc4467303103a9c2baea23e4f8d437d62de9aa08e75'
V3_BINDING_BLOB = '34663805b897fbb0d78a79510c833db9b0c0a894'
OUT = Path('m463_runs/m470_h4_m40_iarl_lc1')
ROLE = 'IARL_LC1_CHILD_ROLE'
BOOT = 'IARL_LC1_BOOTSTRAP_SHA256'
MODULE = 'research.active_recovery.lc.production'
ID = 'H4-M40-IARL-LC1'
MARKER = 'H4IARL_LC1_GO'
LAUNCHER = 'm463_iarl_lc1_runtime_launcher.sh'
QUAL_LAUNCHER = 'm463_iarl_lc_r5d_launcher.sh'
QUAL_EVIDENCE = Path('docs/research_rules/evidence/M40_R5D')
QUAL_STEM = 'm470_h4_m40_lc_r5d_qual'
BINDING_ACCEPTANCE={'source_head': '189c618880f37b93fae0e0a674ee50763d6444ef', 'report_sha256': '225e74a290b9ea178e3712a38345fbfa381322c6cbaaf3e2316a843a5a51826f', 'log_sha256': '66b7027ad39eac86bfb8639f448de30b2dde8af319003d276d4bf39d44428f59', 'receipt_sha256': 'a84f83c3acd16ccc20d58ba2ae20249f6ae01cc21cda904bdc7318ea46457fed', 'source_sha256': 'd426f81c468bf5b22b32b4a516fade46eaff02ae3737afa433fe7ad68a785f0d', 'generated_sha256': '1107b31d5a5f53329be161bdc1e72d8559418ba9548d0d28d07e433cdac5e59f', 'adapter_sha256': '7b5f9c419eba1bfbd21928e25ef19efda917b4180a90edc29fdedeb6e5cea7a9'}
ROOT = Path(__file__).resolve().parents[3]
_CONTEXT = None


def req(ok, name):
    if not bool(ok):
        raise RuntimeError('LC_PRODUCTION_'+name)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def qualification(root):
    """Byte-pinned acceptance of R5C only, not production or training GO."""
    root = Path(root)
    raw = {}
    for suffix, pin in PINS.items():
        p = root/EVIDENCE/(STEM+suffix)
        req(p.is_file() and not p.is_symlink(), 'EVIDENCE_PATH '+suffix)
        raw[suffix] = p.read_bytes()
        req(sha(raw[suffix]) == pin, 'EVIDENCE_PIN '+suffix)
    q = json.loads(raw['.json'])
    o = json.loads(raw['_outer.receipt.json'])
    log = raw['_outer.log'].splitlines()
    req(q['source_head']==o['source_head']==HEAD and q['status']=='LC_FOCUSED_QUALIFICATION_PASS'
        and o['status']=='CAPTURE_COMPLETE' and o['outer_rc']==o['tee_rc']==0
        and o['stored_log_bytes']==len(raw['_outer.log'])
        and o['host_report_sha256']==PINS['.json'] and o['outer_log_sha256']==PINS['_outer.log'], 'RECEIPT')
    req(log.count(('LC_FOCUSED_QUALIFICATION_PASS '+PINS['.json']).encode())==1
        and log[-1:]==[b'LC_QUAL_HOST_EXIT_OK'], 'TERMINAL')
    cb=q['callback']; loss=q['loss']
    req(q['adapter']==ADAPTER and q['generated_v3_sha256']==lc.V3_GENERATED_SHA
        and q['generated_lc_sha256']==HELD_SHA and q['raw_extra_bytes']==125*1024**2
        and cb['chunks']==8 and cb['epochs']==2 and cb['exposure_checks']==90
        and cb['legacy_checks']==35 and cb['legacy_totals_exact'] is True
        and cb['metric_keys']==1254 and len(set(cb['mutations']))==9
        and cb['zero_exposure_decision']=='EXPOSURE_INCONCLUSIVE', 'CALLBACK')
    req(loss['backend']=='gpu' and loss['bitwise'] is True and loss['actual_training'] is False
        and loss['synthetic_batch']==[8,32] and loss['synthetic_action']==29
        and loss['synthetic_privileged_width']==200 and loss['disposable_update_pairs']==6
        and [x['case'] for x in loss['cases']]==['normalized','zero_delta','unnormalized']
        and all(x['loss_leaves']==5 and x['gradient_leaves']==18 and x['visits']==256
                and x['synthetic_update_pairs']==[dict(adam=37,params=18)]*2 for x in loss['cases']), 'LOSS')
    req(all(q[k] is True for k in ('runtime_held','zero_native_execution','zero_physical_transitions','zero_training_optimizer_updates'))
        and all(q[k] is False for k in ('typed_restore_verified','production_worker_verified','peak_vram_verified','promotion_authorized'))
        and o['zero_native_execution'] is True and o['zero_training_optimizer_updates'] is True
        and o['promotion_authorized'] is False, 'HOLD_FLAGS')
    req(set(q['source'])==QUALIFIED_FILES, 'SOURCE_INVENTORY')
    for name,pin in q['source'].items():
        p=root/name
        req(p.is_file() and not p.is_symlink() and sha(p.read_bytes())==pin, 'SOURCE_PIN '+name)
    return q


def held(*args, **kwargs):
    raise RuntimeError('LC_PRODUCTION_RUNTIME_HELD')


def generated_source(raw):
    source, original = v3rt.generated_source(raw)
    result = lc.make_held_source(source)
    req(sha(result.encode())==HELD_SHA, 'GENERATED_PIN')
    return result, original


def guarded_source(raw):
    source, original = generated_source(raw)
    result = h.project(source, ((
        "  raise RuntimeError('IARL_LC_GENERATED_EXECUTION_HOLD')\n",
        '  from research.active_recovery.lc.production import generated_guard\n'
        '  generated_guard(h4x_audit_fn, __file__, environment, m470_resume_state_path, r12_abort_fn, h4_chunk_fn)\n',
    ),))
    compile(result, '<LC1 guarded generated>', 'exec')
    return result, original


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def source_identity(root):
    """Exact tracked-byte manifest; normalize only the future acceptance line."""
    import m463_push_ppo_train as t
    root=Path(root)
    fixed=set(t.PTR_SOURCE_NAMES)|QUALIFIED_FILES|{LAUNCHER,QUAL_LAUNCHER}
    fixed.update(str(EVIDENCE/(STEM+suffix)) for suffix in PINS)
    raw=subprocess.check_output(['git','ls-tree','-r','-z','HEAD','--',
        'research/active_recovery',*sorted(fixed)],cwd=root,timeout=45)
    inventory={}
    for entry in raw.split(b'\0'):
        if not entry:
            continue
        meta, name=entry.split(b'\t',1); mode,kind,blob=meta.decode().split()
        name=name.decode()
        if name not in fixed and not (name.startswith('research/active_recovery/') and name.endswith('.py')):
            continue
        req(kind=='blob' and mode in ('100644','100755') and name not in inventory,'SOURCE_TREE '+name)
        path=root/name
        req(path.is_file() and not path.is_symlink(),'SOURCE_PATH '+name)
        data=path.read_bytes()
        req(h.git_blob(data)==blob,'SOURCE_TRACKED '+name)
        if name=='research/active_recovery/lc/production.py' and BINDING_ACCEPTANCE is not None:
            line=('BINDING_ACCEPTANCE='+repr(BINDING_ACCEPTANCE)+'\n').encode()
            req(data.count(line)==1,'ACCEPTANCE_LINE')
            data=data.replace(line,b'BINDING_ACCEPTANCE=None\n',1)
        inventory[name]=sha(data)
    req(fixed.issubset(inventory) and {'research/active_recovery/lc/production.py',
        'research/active_recovery/lc/qualify_production.py'}.issubset(inventory),'SOURCE_INVENTORY')
    return inventory


def binding_acceptance(root):
    """Future accepted R5D report, never a substitute for the root-only GO."""
    b=BINDING_ACCEPTANCE
    if b is None:
        held()
    req(type(b) is dict and set(b)=={'source_head','report_sha256','log_sha256',
        'receipt_sha256','source_sha256','generated_sha256','adapter_sha256'},'ACCEPTANCE_SCHEMA')
    root=Path(root)
    paths={k:root/QUAL_EVIDENCE/(QUAL_STEM+suffix) for k,suffix in
           (('report_sha256','.json'),('log_sha256','_outer.log'),('receipt_sha256','_outer.receipt.json'))}
    for k,path in paths.items():
        v3rt.a.pin(path,b[k])
    q=v3rt.a.read(paths['report_sha256']); o=v3rt.a.read(paths['receipt_sha256'])
    log=paths['log_sha256'].read_bytes().splitlines()
    req(q['status']=='LC_PRODUCTION_QUALIFICATION_PASS'
        and all(q[k]==b[k] for k in ('source_head','source_sha256','generated_sha256','adapter_sha256'))
        and q['r5c_report_sha256']==PINS['.json'] and q['runtime_held'] is True
        and q['zero_native_execution'] is True and q['zero_physical_transitions'] is True
        and q['zero_training_optimizer_updates'] is True and q['promotion_authorized'] is False,
        'ACCEPTANCE_REPORT')
    req(o['status']=='CAPTURE_COMPLETE' and o['source_head']==b['source_head']
        and o['outer_rc']==o['tee_rc']==0 and o['host_report_sha256']==b['report_sha256']
        and o['outer_log_sha256']==b['log_sha256'] and o['stored_log_bytes']==paths['log_sha256'].stat().st_size
        and log.count(('LC_PRODUCTION_QUALIFICATION_PASS '+b['report_sha256']).encode())==1
        and log[-1:]==[b'LC_R5D_HOST_EXIT_OK'],'ACCEPTANCE_RECEIPT')
    pins=source_identity(root)
    req(pins==q['source'] and sha(canonical(pins).encode())==b['source_sha256']
        and set(q['adapter'])==set(ADAPTER)
        and sha(canonical(q['adapter']).encode())==b['adapter_sha256'],'ACCEPTANCE_SOURCE')
    return q,pins


def authorization(root):
    if BINDING_ACCEPTANCE is None:
        held()
    import m463_push_ppo_train as t
    from ..v3.config import PARENT_SHA
    root=Path(root).resolve()
    a=t.ptr_clear_root_marker(root,MARKER)
    fields={'id','arm','output','source_head','source_sha256','generated_sha256',
            'parent_sha256','launcher_sha256','static_sha256'}
    req(set(a)==fields and all(type(v) is str for v in a.values())
        and a['id']==ID and a['arm']=='cand' and a['output']==str(OUT)
        and re.fullmatch('[0-9a-f]{40}',a['source_head'])
        and all(re.fullmatch('[0-9a-f]{64}',a[k]) for k in fields-{'id','arm','output','source_head'})
        and a['parent_sha256']==PARENT_SHA,'AUTH_SCHEMA')
    q,pins=binding_acceptance(root)
    req(a['generated_sha256']==q['generated_sha256'] and a['source_sha256']==q['source_sha256']
        and a['launcher_sha256']==pins[LAUNCHER] and a['static_sha256']==BINDING_ACCEPTANCE['report_sha256'],
        'AUTH_SOURCE')
    return a


def validate_inputs(root, auth):
    from ..v3.admission import parent_evidence
    from ..v3.config import PARENT_SHA
    req(authorization(root)==auth and parent_evidence(root)['parent_pins']['m470_fullstate_step_025690112.msgpack']==PARENT_SHA, 'INPUTS')


def reservation(root, out, auth, *, require_worker):
    import m463_push_ppo_train as t
    root=Path(root).resolve(); out=Path(out)
    req(out==root/OUT and out.is_dir() and not out.is_symlink() and not out.parent.is_symlink(), 'RESERVATION')
    req(v3rt.a.read(out/'attempt.json')==dict(authorization=auth,authorization_head=t.ptr_head(root),parent_pid=os.getppid())
        and os.getpid()!=os.getppid() and os.environ.get(ROLE)=='producer'
        and os.environ.get(BOOT)==t.ssrpc_bootstrap_identity(root), 'RESERVATION_PID')
    w=out/'worker.started.json'; d=out/'dispatch.started.json'
    req(not d.exists() and not d.is_symlink(), 'DISPATCH_USED')
    if require_worker:
        req(v3rt.a.read(w)==dict(authorization=auth,pid=os.getpid()), 'WORKER_PID')
    else:
        req(not w.exists() and not w.is_symlink(), 'WORKER_USED')


def prepare_environment(root, out, auth, config):
    import m463_push_ppo_train as t
    from .. import runtime as v1rt
    from ..v2 import runtime as v2rt
    global _CONTEXT
    req(_CONTEXT is None and all(m._CONTEXT is None for m in (v1rt,v2rt,v3rt))
        and all(v is None for k,v in vars(t).items() if k.startswith('_PTR') and k.endswith('_CONTEXT'))
        and authorization(root)==auth, 'CONTEXT')
    reservation(root,out,auth,require_worker=True)
    _CONTEXT=dict(root=root,out=out,auth=copy.deepcopy(auth),config=config,environment=None,callbacks=None,env_type=None)


def require_context():
    ctx=_CONTEXT
    if ctx is None:
        held()
    req(authorization(ctx['root'])==ctx['auth'], 'CONTEXT_AUTH')
    reservation(ctx['root'],ctx['out'],ctx['auth'],require_worker=True)
    return ctx


def constructor_admission(environment, config):
    ctx=require_context()
    req(type(environment) is ctx['env_type'] and ctx['environment'] is None and ctx['config'] is config
        and getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl', 'CONSTRUCTOR')
    ctx['environment']=environment


def initialize(environment, config):
    ctx=require_context()
    req(type(environment) is ctx['env_type'], 'CONSTRUCTOR_TYPE')
    import m463_coverage_env as legacy
    from ..runtime import constructor_source,constructor_definitions,project_constructors
    from ..v3.env import bind_native_layout
    defs=constructor_definitions(constructor_source(ctx['root']))
    for name, definition in defs.items():
        req(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(), 'CONSTRUCTOR_SOURCE')
    init=project_constructors(defs,vars(legacy),legacy.CoverageJoystick,constructor_admission)
    init(environment,arm='ctrl',config=config)
    bind_native_layout(environment,environment._mj_model)


def bound_factory():
    from ..v3 import env
    return h._build(env,'make_environment',lc.ENV_BLOB,(
        ("            raise RuntimeError('IARL_V3_CONSTRUCTOR_HOLD')\n", '            initialize_lc(self,config)\n'),
    ), {'initialize_lc':initialize, 'transition':lc.transition()})


def environment_class():
    require_context()
    import m463_coverage_env as legacy
    import jax.numpy as xp
    return bound_factory()(legacy.PTRClearHeldCoverageJoystick,xp,legacy.r11_sample)


def make_environment(config):
    ctx=require_context()
    req(ctx['environment'] is None and ctx['config'] is config, 'ENV_CONTEXT')
    ctx['env_type']=environment_class()
    env=ctx['env_type'](config=config)
    req(ctx['environment'] is env and type(env) is ctx['env_type'], 'ENV_ID')
    return env


def bind_callbacks(env, audit, abort, chunk):
    ctx=require_context()
    req(ctx['environment'] is env and ctx['callbacks'] is None and all(callable(x) for x in (audit,abort,chunk)), 'CALLBACK_BIND')
    ctx['callbacks']=(audit,abort,chunk)


def generated_guard(audit, generated_file, environment, resume, abort_fn, chunk_fn):
    ctx=require_context()
    import m463_push_ppo_train as t
    from ..v3.admission import parent_evidence
    from ..v3.config import PARENT_SHA
    root=ctx['root']; out=ctx['out']; auth=ctx['auth']
    req(ctx['environment'] is environment and type(environment) is ctx['env_type']
        and ctx['callbacks'] is not None and all(x is y for x,y in zip(ctx['callbacks'],(audit,abort_fn,chunk_fn))), 'GENERATED_BIND')
    req(getattr(environment,'_iarl3_native_layout',None)==(environment._left_foot_geom_id,environment._right_foot_geom_id,environment._floor_geom_id), 'NATIVE_LAYOUT')
    req(getattr(environment,'_PTRHeldCoverageJoystick__ptr_arm',None)=='ctrl' and getattr(environment,'_r12_red_timing',False) is True
        and getattr(environment,'_r12',False) is True and getattr(environment,'_h4_arm',None)=='control', 'ENV_FLAGS')
    req(getattr(audit,'ptr_auth',None)==auth and Path(generated_file).resolve()==out/'m463_brax_ppo_instrumented.py'
        and Path(resume).resolve()==root/t.PTR_CLEAR_LAT_PARENT/t.PTR_CLEAR_FULL, 'GENERATED_PATH')
    v3rt.a.pin(Path(generated_file),auth['generated_sha256']); v3rt.a.pin(Path(resume),PARENT_SHA)
    r=t.ssrpc_read_json(out/'report.json',t.H4X_SPEC['other_cap'])
    req(r['status']=='RUNNING' and r['authorization']==auth and r['spec']==spec() and r['parent']==parent_evidence(root)
        and r['budget']==t.PTRClearBudget().snapshot() and not r['operational_rows'] and not r['artifacts']
        and not r['clear_chunks'] and not r['clear_epochs'], 'INITIAL_REPORT')
    t.h4x_write_json(out/'dispatch.started.json',t.ptr_r4b_dispatch_receipt(v3rt.a.read(out/'attempt.json'),v3rt.a.read(out/'worker.started.json')),exclusive=True)


def spec():
    import m463_push_ppo_train as t
    from ..v3.config import PARENT_SHA
    return dict(id=ID,arm='cand',output=str(OUT),rollouts=list(t.PTR_CLEAR_ROLLOUTS),
                budget=dict(t.PTR_CLEAR_CAP),parent_sha256=PARENT_SHA,objective='IARL-LC1',promotion_authorized=False)


def aggregate(rows):
    keys=sorted(lc.lc_schema())
    req(all(set(row['lc'])==set(keys) for row in rows), 'AGGREGATE_SCHEMA')
    return {k: (math.fsum(float(r['lc'][k]) for r in rows) if k.endswith('_sum')
                else sum(int(r['lc'][k]) for r in rows)) for k in keys}


def check_prefix(report):
    """Check persisted complete LC chunks on STOP without claiming full exposure."""
    rows=report.get('clear_chunks',[])
    req(isinstance(rows,list) and len(rows)<=8, 'PREFIX_COUNT')
    for i,row in enumerate(rows):
        n=(5,5,5,4)[i%4]
        req(row['index']==i+1 and row['rollouts']==n, 'PREFIX_ORDER')
        before=rows[i-1] if i%4 else None
        req(row['iarl3_before']==(before['iarl3_after'] if before else 0)
            and row['iarl3_cycle_before']==(before['iarl3_cycle_after'] if before else 0), 'PREFIX_CARRY')
        v3l.check_chunk(row)
        req('lc' in row and all(type(v) in (int,float) for v in row['lc'].values()), 'PREFIX_LC_TYPES')
        lc.validate_lc(row['lc'],row['iarl3'],n)
    return rows


def read_ledgers(rows, epochs):
    check_prefix({'clear_chunks':rows})
    report=lc.exposure(rows,epochs)
    total=aggregate(rows); halves=[aggregate(rows[:4]),aggregate(rows[4:])]
    req(total['lc_loss_all_visits']==49807360
        and all(x['lc_loss_all_visits']==24903680 for x in halves), 'FULL_VISITS')
    for k,v in total.items():
        if not k.endswith('_sum'):
            req(v==sum(x[k] for x in halves), 'HALF_COUNT '+k)
    report.update(lc=total,lc_halves=halves)
    return report


def project_adapter(name, source):
    """Reversible LC delta applied only after exact qualified V3 projection."""
    req(name in ADAPTER and sha(source.encode())==ADAPTER[name], 'V3_ADAPTER_PIN '+name)
    pairs={
        'ptr_clear_lat_worker': (
            ("__name__=='research.active_recovery.v3.binding'", "__name__=='research.active_recovery.lc.production'"),
            ("'m463_iarl3_v3_generated'", "'m463_iarl_lc1_generated'"),
        ),
        'ptr_clear_lat_runtime_main': (
            ('from research.active_recovery.v3.runtime import runtime_main;', 'from research.active_recovery.lc.production import runtime_main;'),
            ("print('IARL_V3_INDEPENDENT_READER_PASS',flush=True)", "print('IARL_LC1_INDEPENDENT_READER_PASS',flush=True)"),
            ("b'IARL_V3_INDEPENDENT_READER_PASS'", "b'IARL_LC1_INDEPENDENT_READER_PASS'"),
            ("print('IARL_V3_SUPERVISOR_COMPLETE',flush=True)", "print('IARL_LC1_SUPERVISOR_COMPLETE',flush=True)"),
        ),
        'ptr_clear_lat_read_partial': (
            ("    r=ssrpc_read_json(p,H4X_SPEC['other_cap'])\n", "    r=ssrpc_read_json(p,H4X_SPEC['other_cap'])\n    lc_check_prefix(r)\n"),
        ),
    }.get(name, ())
    return h.project(source,pairs)


def build(root):
    """One namespace for worker, supervisor and readers, with hard HOLD edges."""
    qualification(root)
    original_globals=dict(vars(v3b))
    factory=h._build(v3b,'build',V3_BINDING_BLOB,(
        ('        result=patch(src,pairs)\n', '        result=lc_project_adapter(name,patch(src,pairs))\n'),
    ), {'lc_project_adapter':project_adapter})
    ns, sources=factory(Path(root))
    req(set(sources)==set(ADAPTER), 'ADAPTER_INVENTORY')
    ns.update(__name__=MODULE, PTR_CLEAR_LAT_OUT=OUT, PTR_CLEAR_LAT_ROLE=ROLE, PTR_CLEAR_LAT_BOOT=BOOT,
        ptr_clear_lat_authorization=authorization, ptr_clear_lat_validate_inputs=validate_inputs,
        ptr_clear_lat_reservation=reservation, ptr_clear_lat_prepare_environment=prepare_environment,
        ptr_clear_lat_make_environment=make_environment, ptr_clear_lat_bind_callbacks=bind_callbacks,
        ptr_clear_lat_guarded_generated_source=guarded_source, ptr_clear_lat_spec=spec,
        ptr_clear_lat_read_ledgers=read_ledgers, lc_check_prefix=check_prefix)
    ns['ptr_clear_lat_chunk_callback']=bridge.callback_factory(ns)
    req(all(ns[n].__globals__ is ns for n in ADAPTER if n!='ptr_clear_lat_chunk_callback'), 'NAMESPACE')
    req(vars(v3b)==original_globals and v3rt._CONTEXT is None, 'HISTORICAL_UNCHANGED')
    return ns,sources


def runtime_main(argv):
    auth=authorization(ROOT)  # hard HOLD before any dispatch or native import
    v3rt.role_conflicts()
    req(v3rt.a.ROLE not in os.environ and v3rt.a.BOOT not in os.environ, 'V3_ROLE_CONFLICT')
    ns, sources=build(ROOT)
    q,_=binding_acceptance(ROOT)
    req(sources==q['adapter'] and sha(canonical(sources).encode())==q['adapter_sha256'],'ADAPTER_PIN')
    import sys
    from importlib.machinery import PathFinder
    brax=PathFinder.find_spec('brax',sys.path)
    req(brax is not None and brax.origin is not None, 'BRAX_SPEC')
    brax_root=Path(brax.origin).resolve().parent
    for rel,blob in qualification(ROOT)['dependency_blobs'].items():
        req(h.git_blob((brax_root/rel).read_bytes())==blob,'DEPENDENCY '+rel)
    raw=(brax_root/'training/agents/ppo/train.py').read_bytes()
    generated,_=guarded_source(raw)
    req(sha(generated.encode())==auth['generated_sha256'], 'GUARDED_GENERATED_PIN')
    return ns['ptr_clear_lat_runtime_main'](argv)
