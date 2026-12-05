"""Held exact R6B13 source admission. No native route or marker issuance."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import unittest
from . import r6b13_binding as b,r6b13_qualification as q
from . import r6b13_artifacts as artifact,r6b13_integrated as i,r6b13_bootstrap as boot

BASE='890288a9bf566a03bb05e53c36aa7ffc9da50506'
PREFIX=b.PREFIX
DOCS={'docs/research_rules/'+x for x in (
    'ACTIVE_EXPERIMENT.md','CURRENT_STATE.md','EVIDENCE_INDEX.md','M41_IARL_RAC.md',
    'TASK_LEDGER.md','CHANGELOG.md','M42_CAP_R6B12_REVIEW_R6B13.md')}
SOURCE={PREFIX+x for x in ('r6b13_binding.py','r6b13_native.py','r6b13_integrated.py',
    'r6b13_admission.py','test_r6b13_integrated.py','r6b13_artifacts.py','r6b13_replay.py',
    'r6b13_bootstrap.py','test_r6b13_release.py')}|{'m463_iarl_cap1_r6b13_launcher.sh'}
HISTORICAL=dict(b.PINS,**{
    PREFIX+'r6b11_native.py':'6f0f4defbf36472314df317f2a7856ccee8a1c77',
    PREFIX+'qualification.py':'10e3c4905912b6d6d427b50d05039742e832f22a',
    PREFIX+'core.py':'d01f68033723aa8ddc387d1fae2b55fdc1ec9c2d',
    PREFIX+'checkpoint.py':'4f43b45501bd34b259927fd861eb5c273d5bcb3f',
    PREFIX+'qualification_admission.py':'f0ebf245907134924fb153fe73216ab55207fda5',
    PREFIX+'r6b13_qualification.py':'60f06e0d81031fc01dff6a2fea81e9ac01ec5031',
    PREFIX+'test_r6b13_binding.py':'9767d1e9459b5853654aa0dd0cb0311353786e90',
    PREFIX+'test_r6b13_qualification.py':'265bddfa0fef11e6561b9b6afb6add2e0cf6cbc5',
    'm463_push_ppo_train.py':'1b9dbbeb5720ef74d48f2999c724d88f5dee767c',
    'research/active_recovery/v3/reward.py':'4b12ad082c9ae8808d680bf52cc01a79d5469c68',
    'research/active_recovery/v3/config.py':'75ad2c97665bedc1c3c9cbea5ac83c513f5e8581',
    'research/active_recovery/lc/held.py':'1b7a2878a90d38e248807aa1114a32ad008737f0'})


def source_admit(root,head,*,native=False):
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git',*args],cwd=root,timeout=60)
    q.require(git('rev-parse','refs/remotes/origin/experiment/b1-hardware-scaled').decode().strip()==head
              and not git('ls-files','--others','--exclude-standard','--','research/active_recovery'),'REMOTE_OR_UNTRACKED')
    source=head
    if native:
        pp=git('rev-list','--parents','-n','1',head).decode().split()
        q.require(len(pp)==2 and pp[0]==head,'RELEASE_PARENT');source=pp[1]
        q.require(git('diff','--name-only',source,head).decode().splitlines()==['G1_RESEARCH_RULES.md'],'ROOT_ONLY')
    projected=b.held_sources(root,head,source_head=source)
    q.require(git('merge-base',BASE,source).decode().strip()==BASE,'SOURCE_ANCESTRY')
    delta=set(git('diff','--name-only',BASE,source).decode().splitlines())
    q.require(SOURCE<=delta<=SOURCE|DOCS,'SOURCE_DELTA')
    for name,pin in HISTORICAL.items():
        p=root/name
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p,'PATH')
        data=p.read_bytes()
        if native and name=='G1_RESEARCH_RULES.md':
            q.require(q.blob(git('show',source+':'+name))==pin and data==git('show',head+':'+name),'ROOT_FROZEN')
        else:q.require(q.blob(data)==pin and data==git('show',head+':'+name),'FROZEN_'+name)
    pins={}
    for name in sorted(SOURCE):
        path=root/name
        q.require(path.is_file() and not path.is_symlink() and path.resolve()==path,'SOURCE_PATH')
        raw=path.read_bytes()
        q.require(raw==git('show',head+':'+name),'SOURCE_BYTES')
        if name.endswith('.py'):compile(raw,name,'exec')
        else:subprocess.run(['bash','-n',str(path)],cwd=root,check=True,timeout=30)
        pins[name]=dict(blob=q.blob(raw),sha256=sha256(raw).hexdigest())
    evidence=dict(source_head=source,source_delta=sorted(delta),source_pins=pins,
                frozen_pins=HISTORICAL.copy(),projection_pins=projected['source_sha256'],
                source_only=not native,runtime_authorized=False,**q.DENIALS)
    _,projection=boot.held_bindings();evidence['bootstrap_projection']=projection
    if native:
        q.require(APPROVED_SEARCH is not None and APPROVED_DECISION is not None,'OWNER_NUMERIC_CONTRACT_HOLD')
        auth=marker_payload(evidence,APPROVED_SEARCH,APPROVED_DECISION)
        validate_release(git('show',source+':G1_RESEARCH_RULES.md'),git('show',head+':G1_RESEARCH_RULES.md'),auth)
    return evidence


def focused_regression():
    """No historical broad suite, predictor replay or native step."""
    from . import test_r6b13_binding,test_r6b13_qualification,test_r6b13_integrated,test_r6b13_release
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
        for m in (test_r6b13_binding,test_r6b13_qualification,test_r6b13_integrated,test_r6b13_release))
    r=unittest.TextTestRunner(verbosity=2).run(suite)
    q.require(r.wasSuccessful(),'FOCUSED_REGRESSION')
    return dict(tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),
                runtime_authorized=False,physical_transitions=0,fit_updates=0,ppo_optimizer_updates=0)


# Owner GO 2026-12-05: exact R6B13 diagnostic numerical contract. No fit/PPO.
# Runtime additionally requires the distinct root-only release.
APPROVED_SEARCH=dict(prefix_ticks=608,rounds=2,candidates=8,elites=2,intervention=8,
    radius=.20,initial_std=.10,std_floor=.01,linear_limit=.50,yaw_limit=.50,seed=42013)
APPROVED_DECISION=dict(min_recovery_gain_ticks=2,max_transport_delay_ticks=2,
    linear_noninferiority=.02,yaw_noninferiority=.02,relative_error_noninferiority=.05,
    min_relative_error_gain=.05,min_material_cells_total=3,min_material_cells_per_group=1,
    min_material_cells_per_tier=1)
OUT='m463_runs/m470_h4_m42_cap_r6b13_native'
ID='H4IARL_CAP1_R6B13_NATIVE_GO'
LAUNCHER='m463_iarl_cap1_r6b13_launcher.sh'
MARKER=ID.encode()+b': '
FORBIDDEN={'jax','jaxlib','mujoco','brax','mujoco_playground','torch','tensorflow'}
MIB=1024**2

def validate_search(c):
    keys={'prefix_ticks','rounds','candidates','elites','intervention','radius','initial_std',
          'std_floor','linear_limit','yaw_limit','seed'}
    q.require(isinstance(c,dict) and set(c)==keys,'SEARCH_KEYS')
    q.require(all(type(c[k]) is int for k in ('prefix_ticks','rounds','candidates','elites','intervention','seed'))
              and (c['prefix_ticks'],c['rounds'],c['candidates'],c['elites'],c['intervention'])==(608,2,8,2,8)
              and 0<=c['seed']<2**32-256,'SEARCH_FIXED_SHAPE')
    import math
    q.require(all(type(c[k]) in (int,float) and math.isfinite(c[k]) for k in
                  ('radius','initial_std','std_floor','linear_limit','yaw_limit'))
              and 0<c['std_floor']<=c['initial_std']<=c['radius']
              and min(c['linear_limit'],c['yaw_limit'])>=0,'SEARCH_NUMERIC')
    return dict(c)

def validate_decision(c):
    ints={'min_recovery_gain_ticks','max_transport_delay_ticks','min_material_cells_total',
          'min_material_cells_per_group','min_material_cells_per_tier'}
    floats={'linear_noninferiority','yaw_noninferiority','relative_error_noninferiority','min_relative_error_gain'}
    import math
    q.require(isinstance(c,dict) and set(c)==ints|floats,'DECISION_KEYS')
    q.require(all(type(c[k]) is int and c[k]>=0 for k in ints)
              and 1<=c['min_recovery_gain_ticks']<=250 and c['max_transport_delay_ticks']<=250
              and 1<=c['min_material_cells_total']<=12
              and 1<=c['min_material_cells_per_group']<=6
              and 1<=c['min_material_cells_per_tier']<=4,'DECISION_COUNTS')
    q.require(all(type(c[k]) in (int,float) and math.isfinite(c[k]) and c[k]>=0 for k in floats)
              and 0<c['min_relative_error_gain']<=1 and c['relative_error_noninferiority']<=1,'DECISION_MARGINS')
    return dict(c)

def marker_payload(evidence,search,decision):
    from . import r6b4_diagnostic as d,r6b11_curriculum as curriculum
    search=validate_search(search);decision=validate_decision(decision)
    cap=i.maximum_charge(608,12,2,8,8)['total']
    return dict(id=ID,source_head=evidence['source_head'],output=OUT,
        launcher_sha256=evidence['source_pins'][LAUNCHER]['sha256'],
        source_pins=evidence['source_pins'],projection_sha256=evidence['bootstrap_projection'],
        on_projection_sha256=evidence['projection_pins']['on'],
        off_projection_sha256=evidence['projection_pins']['off'],
        parent_sha256=d.PARENT_SHA,numeric=dict(band=.02,sha256=d.numeric_digest(.02)),
        curriculum=curriculum.CONTRACT.copy(),search=search,decision=decision,
        scope=dict(native_steps_max=cap,constructor_calls=1,abstract_reset_traces=1,actual_resets=1,
                   probe_optimizer_updates=0,ppo_optimizer_updates=0,normalizer_updates=0,
                   production_committed_rollouts=0,watchdog_seconds=3600),
        resource=dict(bundle_max=artifact.BUNDLE_CAP,total_raw_max=artifact.TOTAL_CAP,
                      journal_max=artifact.JOURNAL_CAP,disk_cap=artifact.DISK_CAP,outer_log_max=16*MIB,
                      free_reserve=artifact.RESERVE,gpu_total_mib=12288,graph_cache_max=6),
        **q.DENIALS)

def validate_release(closed,new,auth):
    q.require(q.blob(closed)==b.ROOT_BLOB and closed.endswith(b'\n')
              and not re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',closed),'CLOSED_ROOT')
    row=MARKER+artifact.canonical(auth)
    q.require(new==closed+row and re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',new)==[row.rstrip(b'\n')],'ROOT_RELEASE')

def storage(out,final=False):
    caps={'attempt.json':65536,'report.json':256*1024,'stop.json':256*1024,
          'charge.jsonl':artifact.JOURNAL_CAP,'r6b13_lc_failure.npz':4*MIB}
    caps.update({k+'.zip':artifact.BUNDLE_CAP for k in artifact.NAMES})
    names=set();total=0
    for path in out.iterdir():
        q.require(path.name in caps,'STORAGE_NAME')
        artifact.digest(path,caps[path.name]);names.add(path.name);total+=path.stat().st_size
    q.require(total<=artifact.DISK_CAP and shutil.disk_usage(out).free>=artifact.RESERVE,'STORAGE_TOTAL')
    if final:q.require(names=={'attempt.json','report.json','charge.jsonl'}|{k+'.zip' for k in artifact.NAMES},'FINAL_INVENTORY')
    return total

def main(argv=None):
    from . import production as p,qualification_admission as qa,edge_admission
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    parser.add_argument('--mode',required=True,choices=('source','native'))
    for k in ('checkpoint','restore-report','reward-report'):parser.add_argument('--'+k,type=Path)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    native=args.mode=='native'
    q.require(Path.cwd().resolve()==root and all(x is None for x in
              (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
              and t.ssrpc_static_no_native(),'ENTRY')
    if native:q.require(APPROVED_SEARCH is not None and APPROVED_DECISION is not None,'OWNER_NUMERIC_CONTRACT_HOLD')
    evidence=source_admit(root,args.expected_head,native=native)
    bootstrap,projection=boot.held_bindings()
    q.require(evidence['bootstrap_projection']==projection,'BOOTSTRAP_REGEN')
    tests=focused_regression()
    q.require(not ({k.split('.')[0] for k in sys.modules}&FORBIDDEN)
              and t.ssrpc_static_no_native(),'NO_NATIVE_STATIC')
    print('CAP1_R6B13_SOURCE_PASS '+sha256(artifact.canonical(evidence)).hexdigest(),flush=True)
    if not native:return
    auth=marker_payload(evidence,APPROVED_SEARCH,APPROVED_DECISION)
    p.r5f_r2e_flag(os.environ)
    q.require(all(getattr(args,k) is not None for k in ('checkpoint','restore_report','reward_report')),'INPUTS')
    out=root/OUT
    q.require(out.parent.is_dir() and out.parent.resolve()==out.parent
              and not out.exists() and not out.is_symlink()
              and shutil.disk_usage(out.parent).free>=artifact.RESERVE+artifact.DISK_CAP+17*MIB,'RESERVATION')
    out.mkdir(exist_ok=False)
    pin=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,
        pid=os.getpid(),source=evidence,focused=tests))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=pin,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
        training_authorized=False,run_attempted=False,constructor_attempted=False,reset_attempted=False,
        r5f_attempted=False,r5f_scope=auth['scope'],r5f_revision='G1',r5f_typed_parent_verified=False,
        environment=None,env_type=None,config=None,r6b13_admitted=True,charged_steps=0)
    p._R5F_CONTEXT=ctx
    try:
        result=bootstrap(root,args,ctx,evidence)
        q.require(result['status']=='PHYSICAL_UTILITY_DIAGNOSTIC_HOLD'
                  and result['actual_transitions']==ctx['charged_steps']<=auth['scope']['native_steps_max']
                  and result['typed_parent_sha256']==auth['parent_sha256']
                  and result['typed_parent_verified'] is result['typed_parent_unchanged'] is True
                  and result['constructor_calls']==result['abstract_reset_traces']==result['actual_resets']==1
                  and all(result[k] is False for k in q.DENIALS)
                  and all(type(result[k]) is int and result[k]==0 for k in
                          ('probe_optimizer_updates','ppo_optimizer_updates','normalizer_updates','production_committed_rollouts'))
                  and set(result['artifact_pins'])==artifact.NAMES
                  and p.r5f_require_context(root) is ctx,'FINAL_RESULT')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=pin,bytes_before_report=storage(out))
        digest=qa.write_once(out/'report.json',result);storage(out,final=True)
        print('CAP1_R6B13_RESULT '+digest,flush=True)
    except BaseException as exc:
        from . import r6b4_diagnostic as d
        stop=dict(status='STOP',release_head=args.expected_head,attempt_sha256=pin,
                  charged_steps=ctx['charged_steps'],error=repr(exc)[:2048],**q.DENIALS)
        if isinstance(exc,d.LCRowReplayError):stop['lc_row_replay']=exc.witness
        qa.write_once(out/'stop.json',stop)
        raise
    finally:p._R5F_CONTEXT=None

if __name__=='__main__':main()

