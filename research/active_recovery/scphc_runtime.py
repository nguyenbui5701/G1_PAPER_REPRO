"""SCPHC R1/R2 inference-only adapter. Exact separate root GO required.

Private projection of frozen run() and bounded supervisor; independent host
reader consumes journal rows, not worker outcomes. No PPO training entry.
"""
import argparse
import ast
from dataclasses import asdict
import inspect
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

from . import scphc_diagnostic as c, hard30 as h, acceptance as a

MODULE = 'research/active_recovery/scphc_runtime.py'
LEGACY_LAUNCHER = 'm463_iarl_v1_scphc_diag_launcher.sh'
LAUNCHER = 'm463_iarl_v1_scphc_diag_a2_launcher.sh'
BASE = 'b363c0d2159de6a69e24c7d19cc535ca2594935f'
OLD_AUTH = 'c4e87ed7808734c4985db558781fed683be71fe9'
OLD_MARKER = (c.MARKER+': ').encode()
ID = c.ID+'-A2'
OUT_NAME = c.OUT+'_a2'
MARKER = 'H4IARL_V1_SCPHC_R1R2_DIAG_A2_GO'
OUT = Path(OUT_NAME)
LABEL = 'IARL_V1'
HIST = Path('m463_runs/m470_h4_m37_iarl_v1_r2_dev')
HIST_PINS = {
    'report.json': 'f952d09bec7211ff8b75163d9bbfd72142ae5e90e3d70930d427e3e3722abde9',
    'decision.json': '3ccff22732f98ffd55649879b83829b0f828e18330e6717153fd903512e79bcc',
    'supervisor.terminal.json': 'c197213fb7cbaa7d8a6ac285692032519d7aac0cbd8dd50f90325f504f0fbe59',
}
WORKER_SECONDS = 14400
READER_SECONDS = 1200
META_CAP = 4 * 1024**2
JOURNAL = 'groups.jsonl'
ROOT_RULE = 'G1_RESEARCH_RULES.md'
SRC_NAMES = ('m463_gate3_cp_eval.py', 'm463_coverage_env.py',
    'm463_push_ppo_train.py', 'train.py', 'paper_config.py', 'paper_config_preflight.json',
    'm462_ppo_warmstart_run.py', 'm462_typed_orbax_stage.py',
    'research/active_recovery/scphc_diagnostic.py',
    'research/active_recovery/hard30.py', 'research/active_recovery/acceptance.py',
    'research/active_recovery/evaluate.py', 'research/active_recovery/binding.py',
    'research/active_recovery/runtime.py', 'research/active_recovery/state.py',
    'research/active_recovery/stability.py', 'research/active_recovery/config.py', 'research/active_recovery/__init__.py',
    'research/active_recovery/train.py', MODULE, LEGACY_LAUNCHER, LAUNCHER)
SAMPLE_KEYS = tuple('sc_sample_%02d' % i for i in range(20))
QUAT_KEYS = tuple('sc_quat_%d' % i for i in range(4))
CMD_KEYS = tuple('sc_command_%d' % i for i in range(3))
EXTRA = SAMPLE_KEYS + QUAT_KEYS + CMD_KEYS + (
    'sc_valid', 'sc_safe', 'sc_speed', 'sc_qvel_x', 'sc_qvel_y', 'sc_pre_sync', 'sc_command_sync')


def req(ok, label):
    c.require(ok, label)


def digest(x):
    return a.sha(a.canon(x).encode())


def spec():
    return dict(id=ID, policy=LABEL, output=OUT_NAME, groups=c.GROUPS,
        logical=c.LOGICAL, resets=c.RESETS, physical_cap=c.PHYSICAL_CAP,
        horizon=c.HORIZON, dt=c.DT, worker_seconds=WORKER_SECONDS,
        reader_seconds=READER_SECONDS, journal_cap=c.REPORT_CAP,
        scenarios=[asdict(s) for s in c.scenarios()], optimizer_updates=0,
        training_performed=False, promotion_authorized=False)


def source_identity(root):
    root=Path(root).resolve()
    changes=a.git(root,'diff','--name-only',BASE,'HEAD').decode().splitlines()
    req(all(n in (MODULE,LEGACY_LAUNCHER,LAUNCHER,ROOT_RULE) or n.startswith('docs/research_rules/')
        for n in changes),'SOURCE_SCOPE')
    pins={n:a.tracked_sha(root,n) for n in SRC_NAMES}
    for n in SRC_NAMES:
        if n == LEGACY_LAUNCHER:
            req(a.sha(a.git(root,'show',OLD_AUTH+':'+n))==pins[n], 'FROZEN_SOURCE '+n)
        elif n not in (MODULE,LAUNCHER):
            req(a.sha(a.git(root,'show',BASE+':'+n))==pins[n], 'FROZEN_SOURCE '+n)
    return pins


def provenance(pins):
    return digest(dict(sources=pins, spec=spec(), parent=h.PINS,
        parent_outer=h.OUTER, m37_dev=HIST_PINS, promotion_authorized=False))


def marker_payload(root, source_head):
    """Single canonical payload builder; source_head is the root-only GO parent.

    Read-only; does not issue a marker or dispatch native code.
    """
    pins=source_identity(root)
    return dict(id=ID, output=OUT_NAME, source_head=source_head,
        source_sha256=digest(pins), launcher_sha256=pins[LAUNCHER],
        contract_sha256=digest(spec()), provenance_sha256=provenance(pins),
        policy_sha256=h.PINS[h.POLICY], seed_registry='OWNER_CONFIRMED_DIAGNOSTIC_ONLY')


def compare_payload(auth, expected):
    req(set(auth)==set(expected), 'AUTH_SCHEMA')
    for field in ('id','output','source_head','policy_sha256','seed_registry',
                  'source_sha256','launcher_sha256','contract_sha256','provenance_sha256'):
        req(auth[field]==expected[field], 'AUTH_'+field.upper()+
            ' expected='+str(expected[field])+' actual='+str(auth[field]))


def authorize(root):
    root=Path(root).resolve()
    raw=(root/ROOT_RULE).read_bytes()
    prefix=(MARKER+': ').encode()
    lines=re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    req(len(lines)==1 and lines[0].startswith(prefix),'HELD')
    auth=json.loads(lines[0][len(prefix):])
    fields={'id','output','source_head','source_sha256','launcher_sha256',
            'provenance_sha256','contract_sha256','policy_sha256','seed_registry'}
    req(set(auth)==fields and all(type(v) is str for v in auth.values())
        and auth['id']==ID and auth['output']==OUT_NAME
        and auth['policy_sha256']==h.PINS[h.POLICY]
        and auth['seed_registry']=='OWNER_CONFIRMED_DIAGNOSTIC_ONLY','AUTH_SCHEMA')
    old=a.git(root,'show',OLD_AUTH+':'+ROOT_RULE)
    old_lines=[v for v in old.splitlines(keepends=True) if v.startswith(OLD_MARKER)]
    req(len(old_lines)==1,'OLD_MARKER')
    closed=old.replace(old_lines[0],b'',1)
    parent=a.git(root,'rev-parse','HEAD^').decode().strip()
    req(parent==auth['source_head'] and a.git(root,'symbolic-ref','--short','HEAD').strip()
        ==b'experiment/iarl-v1-recovery'
        and not a.git(root,'status','--porcelain','--untracked-files=no')
        and a.git(root,'diff','--name-only','HEAD^','HEAD').splitlines()==[ROOT_RULE.encode()]
        and a.git(root,'diff','--name-only',parent+'^',parent).splitlines()==[ROOT_RULE.encode()]
        and a.git(root,'show',parent+'^:'+ROOT_RULE)==old
        and a.git(root,'show',parent+':'+ROOT_RULE)==closed
        and raw==closed+prefix+a.canon(auth).encode()+b'\n','ROOT_ONLY_AUTH')
    compare_payload(auth,marker_payload(root,parent))
    return auth


def assert_live(root,auth):
    # Full tracked identity per seed/motion block, not each physics step.
    req(authorize(root)==auth,'AUTH_CHANGED')


def inputs(root,auth):
    import m463_gate3_cp_eval as e
    import m463_push_ppo_train as t
    e.h4m3_no_runtime_imports()
    pins=source_identity(root)
    req(provenance(pins)==auth['provenance_sha256'],'PROVENANCE')
    reserved=set()
    for mod in (e,t):
        for k,v in vars(mod).items():
            if 'SEED' in k and type(v) in (list,tuple,set,frozenset):
                reserved.update(x for x in v if type(x) is int)
    req(not reserved.intersection(c.SEEDS),'HISTORICAL_SEED_COLLISION')
    # Historical original M37 policy and all parent receipts, no optimizer restore.
    h.parent_evidence(root)
    for name,v in HIST_PINS.items():
        e.ptr_red_dev_pin(root,HIST/name,v)
    old=json.loads((root/HIST/'report.json').read_bytes())
    terminal=json.loads((root/HIST/'supervisor.terminal.json').read_bytes())
    decision=json.loads((root/HIST/'decision.json').read_bytes())
    req(old['status']=='RAW_COMPLETE' and old['training_performed'] is False
        and old['optimizer_updates']==0 and old['deterministic_actor'] is True
        and all(g['policy']==LABEL for g in old['groups'])
        and terminal['status']=='COMPLETE' and terminal['producer_rc']==terminal['reader_rc']==0
        and all(terminal['files'][k]==HIST_PINS[k] for k in ('report.json','decision.json'))
        and decision['report_sha256']==HIST_PINS['report.json'],'M37_REFERENCE')
    official=e.ptr_red_dev_pin(root,e.H4_EVAL_OUTPUT,e.H4CC_ARCHIVE_SHA)
    archive=json.loads(official.read_bytes())
    e.ptr_red_dev_pin(root,Path('m463_runs/m470_h4_m1_2r_control_v1/report.json'),
        e.H4_EVAL_ARTIFACTS['report.json'][0])
    req(old['brax_source_verification']==archive['brax_source_verification'],'BRAX_REFERENCE')
    for name in ('train.py','paper_config.py','m462_ppo_warmstart_run.py','m462_typed_orbax_stage.py'):
        req(pins[name]==archive['input_sha256']['source/'+name],'BOOTSTRAP_SOURCE '+name)
    req(pins['paper_config_preflight.json']==t.H4R_CONFIG_SHA,'PAPER_CONFIG_PIN')
    ext=e.h4m3_external_sources(root)
    req(ext['mjx']==old['mjx_sources'] and ext['nvcc_compat']['sha256']==t.H4R_LOCAL_SHA['nvcc_compat'],
        'EXTERNAL_PIN')
    train=Path(old['brax_source_verification']['path'])
    req(train.is_file() and e.sha256(train)==e.TRAIN_SHA,'BRAX_TRAIN_PIN')
    deps=old['input_sha256']
    req(bool(deps) and all(k.startswith('dependency/') for k in deps),'DEPENDENCY_KEYS')
    br=train.resolve().parents[3]
    for key,expected in deps.items():
        name=key.split('/',1)[1]
        mod='brax.envs.wrappers.training' if name=='episode_wrapper' else name
        p=br.joinpath(*mod.split('.')[1:]).with_suffix('.py')
        req(p.is_file() and not p.is_symlink() and e.sha256(p)==expected,'DEP '+name)
    e.h4m3_no_runtime_imports()
    return dict(sources=pins,dependencies=deps,external=ext,archive=archive)


def fresh_session(auth,inp):
    import m463_gate3_cp_eval as e
    return dict(status='RUNNING',authorization=auth,spec=spec(),
        source_commit=e.PIN,brax_train_sha256=e.TRAIN_SHA,
        evaluator_sha256=inp['sources']['m463_gate3_cp_eval.py'],policy_sha256=h.PINS[h.POLICY],
        sources=inp['sources'],input_sha256=inp['dependencies'],
        provenance_sha256=auth['provenance_sha256'],
        training_performed=False,optimizer_updates=0,deterministic_actor=True,
        random_source_push_enabled=False,domain_randomization_enabled=False,
        original_reward_PD_termination=True,promotion_authorized=False,
        holdout_authorized=False,further_training_authorized=False,
        physical_transitions_attempted=0,physical_transitions_recorded=0,
        logical_trajectories_completed=0,reset_lanes_attempted=0,
        reset_lanes_recorded=0,groups=[],active=None,frame_columns=None,
        journal_bytes=0,journal_sha256=None)


def write(path,value,*,initial=False):
    import m463_gate3_cp_eval as e
    return e.h4m6_write_bounded(path,value,exclusive=initial,cap=META_CAP)


def columns():
    import m463_gate3_cp_eval as e
    return sorted(tuple(e.H4M3_COLUMNS)+EXTRA)


def witness(env,after,cmd,jnp,pre_sync,foot_foot,sample_fn):
    # Called inside the already-jitted legacy one_step, after the only env.step.
    # Native sampler module is imported before tracing, after NVCC bootstrap.
    from .state import sample_pack
    d=after.data
    raw=sample_fn(jnp,env.mjx_model,d,(env._left_foot_geom_id,env._right_foot_geom_id),env._floor_geom_id)
    packed,safe,valid=sample_pack(jnp,raw)
    post_cmd=after.info['command']
    out={k:packed[i] for i,k in enumerate(SAMPLE_KEYS)}
    out.update({k:d.qpos[3+i] for i,k in enumerate(QUAT_KEYS)})
    out.update({k:post_cmd[i] for i,k in enumerate(CMD_KEYS)})
    out.update(sc_valid=valid.astype(jnp.float32),sc_safe=(safe&~foot_foot).astype(jnp.float32),
        sc_speed=raw[3],sc_qvel_x=d.qvel[0],sc_qvel_y=d.qvel[1],
        sc_pre_sync=pre_sync.astype(jnp.float32),
        sc_command_sync=(pre_sync&jnp.all(post_cmd==cmd)).astype(jnp.float32))
    return out


def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


TRACK_L=f32(math.exp(f32(-.20**2/.25)))
TRACK_A=f32(f32(.75)*f32(math.exp(f32(-.30**2/.25))))
LOAD=f32(.05)


def contact(row):
    return int(row['lf_ground_contact'])+2*int(row['rf_ground_contact'])


def row_dict(cols,values):
    import m463_gate3_cp_eval as e
    req(type(values) is list and len(values)==len(cols)
        and all(type(v) in (int,float) and math.isfinite(v) for v in values),'ROW_FINITE')
    r=dict(zip(cols,values))
    for k in ('done','lf_ground_contact','rf_ground_contact','sc_valid','sc_safe','sc_pre_sync','sc_command_sync',*e.H3_EVAL_FLAGS):
        req(r[k] in (0,1),'ROW_FLAG '+k)
    req(r['h2a_state_finite']==r['h3_finite']==1
        and bool(r['done'])==any(bool(r[k]) for k in e.H3_EVAL_FLAGS),'ROW_TERMINAL')
    req(all(r[k]>=0 for k in ('h2a_ctrl_limit_excess','h2a_joint_limit_excess','h2a_force_limit_excess')),'ROW_EXCESS')
    req(bool(r['sc_safe'])==(not bool(r['cause_foot_foot']) and all(r[k]==0 for k in
        ('h2a_ctrl_limit_excess','h2a_joint_limit_excess','h2a_force_limit_excess'))),'SAFE_WITNESS')
    req(r['sc_sample_00']>=0 and r['sc_sample_01']>=0 and r['sc_speed']>=0,'ROW_LOAD')
    return r


def fingerprint(st,jax):
    import m463_gate3_cp_eval as e
    return e.h4abs_state_digest(st,jax.tree_util.tree_flatten_with_path,jax.device_get)


def run_group(s,args,env,step_fn,jax,jnp,np,session):
    import m463_gate3_cp_eval as e
    cols=columns()
    req(session['frame_columns'] in (None,cols),'FRAME_SCHEMA')
    session['frame_columns']=cols
    g=dict(scenario=asdict(s),policy=LABEL,command=list(e.PROFILES[s.motion]),
        off=[],single=[],double=[],first=None,second=None,reset_sha256=None)
    session['active']=list(s.key)
    req(session['reset_lanes_attempted']<c.RESETS,'RESET_CAP')
    session['reset_lanes_attempted']+=1
    write(args.output,session)
    st=env.reset(jax.random.PRNGKey(s.seed))
    req(st.obs['state'].shape==(103,) and st.obs['privileged_state'].shape==(216,)
        and not bool(jax.device_get(st.done)),'RESET_SCHEMA')
    g['reset_sha256']=fingerprint(st,jax)
    session['reset_lanes_recorded']+=1
    start=session['physical_transitions_attempted']

    def advance(state,age,rows,previous,first_age=None,seek=False):
        snap=None
        while age<c.HORIZON:
            if previous is not None and previous['done']:
                break
            if seek and snap is None and previous is not None:
                reason=c.ready(s,age,contact(previous),True,first_age)
                if reason!='NONE':
                    snap=(age,jax.tree_util.tree_map(lambda x:x,state),reason,previous)
            req(session['physical_transitions_attempted']<c.PHYSICAL_CAP and
                session['physical_transitions_attempted']-start<s.cap,'PHYSICAL_CAP')
            session['physical_transitions_attempted']+=1
            state,diag=step_fn(state)
            raw=jax.device_get(diag)
            req(sorted(raw)==cols,'FRAME_COLUMNS')
            values=[]
            for k in cols:
                z=np.asarray(raw[k]);req(z.ndim==0 and np.isfinite(z).all(),'FRAME_SCALAR '+k)
                values.append(float(z))
            previous=row_dict(cols,values)
            rows.append(values);session['physical_transitions_recorded']+=1
            age+=1
            if age%100==0:session['gpu']=e.h3_gpu_check(args.h3_monitor)
        return snap

    def kick(snap,ordinal):
        age,st,reason,pre=snap
        before=np.asarray(jax.device_get(st.data.qvel))
        heading=e.yaw_from_root_quat(jax.device_get(st.data.qpos[3:7]))
        requested=e.new_body_delta(s.direction,heading,s.magnitudes[ordinal-1])
        qvel=st.data.qvel.at[:2].add(jnp.asarray(requested,dtype=st.data.qvel.dtype))
        kicked=st.replace(data=st.data.replace(qvel=qvel))
        after=np.asarray(jax.device_get(qvel))
        actual=after[:2].astype(np.float64)-before[:2].astype(np.float64)
        pre_hash=fingerprint(st,jax)
        restored=kicked.replace(data=kicked.data.replace(qvel=st.data.qvel))
        restored_hash=fingerprint(restored,jax)
        req(np.array_equal(before[2:],after[2:]) and np.allclose(actual,requested,atol=2e-6,rtol=0)
            and c.actual_delta_ok(s,ordinal,float(heading),*actual.tolist())
            and pre_hash==restored_hash,'ACTUAL_KICK')
        return kicked,dict(age=age,tick=c.tick(age),reason=reason,heading=float(heading),
            qvel_before=before.tolist(),qvel_after=after.tolist(),actual_delta=actual.tolist(),
            pre_sha256=pre_hash,restored_sha256=restored_hash,contact=contact(pre))

    first=advance(st,0,g['off'],None,seek=True)
    if first is not None:
        kicked,g['first']=kick(first,1)
        second=advance(kicked,first[0],g['single'],first[3],first_age=first[0],seek=True)
        if second is not None:
            kicked,g['second']=kick(second,2)
            advance(kicked,second[0],g['double'],second[3])
    n=c.physical_rows(s,len(g['off']),len(g['single']),len(g['double']),
        None if g['first'] is None else g['first']['age'],
        None if g['second'] is None else g['second']['age'])
    req(n==session['physical_transitions_attempted']-start,'GROUP_ROWS')
    g['physical']=n
    raw=(json.dumps(g,separators=(',',':'),allow_nan=False)+'\n').encode()
    journal=args.output.parent/JOURNAL
    req(journal.is_file() and not journal.is_symlink() and journal.stat().st_size==session['journal_bytes']
        and session['journal_bytes']+len(raw)<=c.REPORT_CAP,'JOURNAL_CAP')
    import shutil
    req(shutil.disk_usage(journal.parent).free>=2*1024**3+len(raw),'JOURNAL_STORAGE')
    with journal.open('ab') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    session['journal_bytes']+=len(raw)
    session['groups'].append(list(s.key))
    session['logical_trajectories_completed']+=3
    session['active']=None
    session['gpu']=e.h3_gpu_check(args.h3_monitor)
    write(args.output,session)
    print('SCPHC_DIAG_GROUP',s.key,n,session['logical_trajectories_completed'],
          session['physical_transitions_attempted'],flush=True)
    return n


def native_groups(args,env,step_fn,jax,jnp,np,session,name,seed,profile,physical_cap):
    req(name==LABEL and physical_cap==c.PHYSICAL_CAP,'POLICY_ROUTE_CAP')
    selected=[s for s in c.scenarios() if (s.seed,s.motion)==(seed,profile)]
    req(len(selected)==14,'BLOCK_INVENTORY')
    return {'physical_transitions':sum(run_group(s,args,env,step_fn,jax,jnp,np,session) for s in selected)}


def ledger(s,*,partial):
    keys=[list(x.key) for x in c.scenarios()]
    groups=s['groups'];n=len(groups)
    ra,rr,pa,pr=(s[k] for k in ('reset_lanes_attempted','reset_lanes_recorded',
        'physical_transitions_attempted','physical_transitions_recorded'))
    req(groups==keys[:n] and n<=c.GROUPS and all(type(v) is int for v in (ra,rr,pa,pr))
        and n<=rr<=ra<=min(n+1,c.RESETS) and 0<=pr<=pa<=c.PHYSICAL_CAP
        and ra-rr+pa-pr<=1 and s['logical_trajectories_completed']==3*n,'LEDGER')
    if not partial:
        req(n==ra==rr==c.RESETS and pa==pr and s['active'] is None,'COMPLETE_LEDGER')
    return dict(physical=pr,logical=3*n,resets=rr,groups=n,
        outstanding_step=pa-pr,outstanding_reset=ra-rr)


def validate_event(s,event,trace,ordinal,first_age=None):
    import m463_gate3_cp_eval as e
    due=s.due_age if first_age is None else first_age+s.gap
    expected=None
    for age in range(due,due+c.FALLBACK+1):
        if age>len(trace):break
        row=trace[age-1]
        if row['done']:break
        reason=c.ready(s,age,contact(row),True,first_age)
        if reason!='NONE':
            expected=(age,reason,row);break
    if expected is None:
        req(event is None,'UNSCHEDULED_EVENT')
        return None
    req(type(event) is dict,'MISSING_EVENT')
    age,reason,row=expected
    req(set(event)=={'age','tick','reason','heading','qvel_before','qvel_after','actual_delta',
        'pre_sha256','restored_sha256','contact'}
        and event['age']==age and event['tick']==c.tick(age) and event['reason']==reason
        and event['contact']==contact(row),'EVENT_TIME')
    before,after=event['qvel_before'],event['qvel_after']
    req(type(before) is list and type(after) is list and len(before)==len(after)==35
        and all(type(v) in (int,float) and math.isfinite(v) for v in before+after)
        and before[2:]==after[2:] and before[:2]==[row['sc_qvel_x'],row['sc_qvel_y']],'EVENT_QVEL')
    heading=e.yaw_from_root_quat([row[k] for k in QUAT_KEYS])
    dx,dy=[y-x for x,y in zip(before[:2],after[:2])]
    req(abs(math.atan2(math.sin(heading-event['heading']),math.cos(heading-event['heading'])))<=2e-6
        and event['actual_delta']==[dx,dy] and c.actual_delta_ok(s,ordinal,heading,dx,dy)
        and re.fullmatch('[0-9a-f]{64}',event['pre_sha256']) is not None
        and event['pre_sha256']==event['restored_sha256'],'EVENT_DELTA')
    return age


def endcheck(trace):
    req(0<len(trace)<=c.HORIZON and not any(r['done'] for r in trace[:-1])
        and (len(trace)==c.HORIZON or trace[-1]['done']),'TRACE_END')


def physical_state(row,command,previous=None):
    import numpy as np
    from .stability import relative,risk
    packed=np.asarray([row[k] for k in SAMPLE_KEYS],np.float32)
    quat=np.asarray([row[k] for k in QUAT_KEYS],np.float32)
    shift,valid=relative(np,quat,np.asarray(command,np.float32))
    value,mode,xi,good=risk(np,packed,shift,np.int32(row['sc_valid']))
    return dict(contact=contact(row),loaded_mode=int(mode),left_load=float(packed[0]),
        right_load=float(packed[1]),risk=float(value) if bool(valid&good) else None,
        valid=bool(valid&good),relative_xi=xi.tolist(),phase=[row['phase_left_post_rad'],row['phase_right_post_rad']],
        speed=row['sc_speed'],vx=row['vx'],vy=row['vy'],yaw_rate=row['yaw_rate'],
        tilt=row['tilt_deg'],height=row['height'],
        load_delta=None if previous is None else [row[k]-previous[k] for k in SAMPLE_KEYS[:2]])


def outcome(off,trace,event,command):
    import m463_gate3_cp_eval as e
    exposed=event is not None
    d=dict(exposed=exposed,survived=bool(exposed and len(trace)==c.HORIZON and not trace[-1]['done']),
           trace_live_to_horizon=len(trace)==c.HORIZON and not bool(trace[-1]['done']),
           steps=len(trace),terminated=bool(trace[-1]['done']),event=event,
           terminal_flags=[k for k in e.H3_EVAL_FLAGS if trace[-1][k]])
    if not exposed:
        d.update(recovery2=None,recovery5=None,safe_resumption=None,unsafe_rows=None)
        return d
    t=event['tick']
    for sec,w in ((2,100),(5,250)):
        d['recovery'+str(sec)]=e.h3_recovery(off,trace,t,w,True)
        off_window,on_window=off[t-1:t-1+w],trace[t-1:t-1+w]
        d['tracking'+str(sec)]=(e.fixed_window_tracking(off_window,on_window,w)
            if d['recovery'+str(sec)]['comparable'] else
            dict(comparable=False,window_steps=w,reason='noncomparable_recovery_window'))
        safety_keys=('h2a_ctrl_limit_excess','h2a_joint_limit_excess','h2a_force_limit_excess')
        d['safety'+str(sec)]=(dict(comparable=True,window_steps=w,
            off_max={k:max(r[k] for r in off_window) for k in safety_keys},
            on_max={k:max(r[k] for r in on_window) for k in safety_keys})
            if d['recovery'+str(sec)]['comparable'] else dict(comparable=False,window_steps=w))
    tail=trace[t:t+100]  # 100 subsequent rows, excluding event transition
    full=len(tail)==100 and not any(r['done'] for r in tail)
    valid=full and all(r['sc_valid'] and r['sc_command_sync'] for r in tail)
    def good(r):
        return (r['sc_safe'] and max(r['sc_sample_00'],r['sc_sample_01'])>=LOAD
            and r['tilt_deg']<=15 and r['reward_tracking_lin']>=TRACK_L
            and r['reward_tracking_ang']>=TRACK_A)
    d['safe_resumption']=bool(valid and all(good(r) for r in tail[-10:]))
    d['safe_window_valid']=bool(valid);d['safe_window_complete']=bool(full)
    d['unsafe_rows']=sum(not r['sc_safe'] for r in tail)
    d['invalid_rows']=sum(not r['sc_valid'] or not r['sc_command_sync'] for r in tail)
    d['safety_max']={k:max(r[k] for r in trace[t-1:]) for k in
        ('h2a_ctrl_limit_excess','h2a_joint_limit_excess','h2a_force_limit_excess')}
    d['prestate']=physical_state(trace[t-2],command,trace[t-3] if t>=3 else None)
    return d


def read_group(s,g,cols):
    import m463_gate3_cp_eval as e
    req(set(g)=={'scenario','policy','command','off','single','double','first','second',
        'reset_sha256','physical'} and g['scenario']==asdict(s) and g['policy']==LABEL
        and g['command']==list(e.PROFILES[s.motion])
        and re.fullmatch('[0-9a-f]{64}',g['reset_sha256']) is not None,'GROUP_SCHEMA')
    off,suf,ds=([row_dict(cols,v) for v in g[k]] for k in ('off','single','double'))
    command=[f32(v) for v in g['command']]
    for trace in (off,suf,ds):
        for r in trace:
            req(bool(r['sc_command_sync'])==(bool(r['sc_pre_sync']) and
                [r[k] for k in CMD_KEYS]==command),'COMMAND_WITNESS')
    endcheck(off)
    first=validate_event(s,g['first'],off,1)
    req((first is None)==(not suf),'SINGLE_SUFFIX')
    single=off if first is None else off[:first]+suf
    endcheck(single)
    second=None
    if first is not None:second=validate_event(s,g['second'],single,2,first)
    else:req(g['second'] is None,'SECOND_WITHOUT_FIRST')
    req((second is None)==(not ds),'DOUBLE_SUFFIX')
    double=single if second is None else single[:second]+ds
    endcheck(double)
    n=c.physical_rows(s,len(off),len(suf),len(ds),first,second)
    req(n==g['physical'],'PHYSICAL_ROWS')
    o1=outcome(off,single,g['first'],g['command'])
    o2=outcome(off,double,g['second'],g['command'])
    return dict(key=list(s.key),physical=n,reset_sha256=g['reset_sha256'],
        off_survived=len(off)==c.HORIZON and not bool(off[-1]['done']),
        off_sha256=digest(g['off']),single=o1,double=o2)


def journal_read(path,cols,*,partial):
    req(path.is_file() and not path.is_symlink() and path.stat().st_size<=c.REPORT_CAP,'JOURNAL_PATH')
    results=[];plan=c.scenarios();truncated=False
    with path.open('rb') as f:
        for raw in f:
            if not raw.endswith(b'\n'):
                req(partial,'JOURNAL_TRUNCATED');truncated=True;break
            req(len(results)<len(plan) and len(raw)<=8*1024**2,'JOURNAL_LINE')
            results.append(read_group(plan[len(results)],json.loads(raw),cols))
    if not partial:req(len(results)==c.GROUPS,'JOURNAL_COUNT')
    return results,truncated


def summarize(results):
    # Retain every pair; do not pool repeated seeds as independent trials.
    cells={}
    resets={};off_hash={};first_hash={}
    for r in results:
        seed,motion,direction,level,arm=r['key']
        sk=(seed,motion)
        req(resets.setdefault(sk,r['reset_sha256'])==r['reset_sha256']
            and off_hash.setdefault(sk,r['off_sha256'])==r['off_sha256'],'RESET_OFF_PARITY')
        first=r['single']['event']
        if first is not None:
            fk=(seed,motion,direction,arm)
            req(first_hash.setdefault(fk,(first['age'],first['pre_sha256']))==(first['age'],first['pre_sha256']),
                'FIRST_PRESTATE_PARITY')
        for kind in ('single','double'):
            x=r[kind];key='/'.join(map(str,(motion,direction,level,arm,kind)))
            z=cells.setdefault(key,dict(assigned=0,exposed=0,survived=0,recovery2=0,
                recovery5=0,comparable2=0,comparable5=0,safe_resumption=0,
                complete_safe_window=0,valid_safe_window=0,valid_prestate=0,fallback=0))
            z['assigned']+=1;z['exposed']+=int(x['exposed']);z['survived']+=int(x['survived'])
            if x['exposed']:
                z['recovery2']+=int(x['recovery2']['recovered'])
                z['recovery5']+=int(x['recovery5']['recovered'])
                z['comparable2']+=int(x['recovery2']['comparable'])
                z['comparable5']+=int(x['recovery5']['comparable'])
                z['complete_safe_window']+=int(x['safe_window_complete'])
                z['safe_resumption']+=int(x['safe_resumption'])
                z['valid_safe_window']+=int(x['safe_window_valid'])
                z['valid_prestate']+=int(x['prestate']['valid'])
                z['fallback']+=int(x['event']['reason']=='DEADLINE')
    idx={tuple(r['key']):r for r in results};pairs=[]
    for r in results:
        if r['key'][-1]!='R2':continue
        b=idx.get(tuple(r['key'][:-1]+['R1']))
        req(b is not None,'R2_PAIR')
        for kind in ('single','double'):
            x,y=b[kind],r[kind]
            pairs.append(dict(key=r['key'][:-1],kind=kind,
                both_exposed=x['exposed'] and y['exposed'],
                baseline_state=x.get('prestate'),alternate_state=y.get('prestate'),
                baseline_event=x['event'],alternate_event=y['event'],
                baseline_survival=x['survived'],alternate_survival=y['survived'],
                baseline_recovery5=None if not x['exposed'] else x['recovery5']['recovered'],
                alternate_recovery5=None if not y['exposed'] else y['recovery5']['recovered'],
                baseline_safe_resumption=x['safe_resumption'],alternate_safe_resumption=y['safe_resumption']))
    return dict(decision='DIAGNOSTIC_COMPLETE',cells=cells,matched_R2_pairs=pairs,
        cases=results,promotion_authorized=False,holdout_authorized=False,further_training_authorized=False)


def read(root,auth,*,partial):
    import m463_gate3_cp_eval as e
    e.h4m3_no_runtime_imports()
    out=root/OUT;path=out/'report.json';journal=out/JOURNAL
    req(out.is_dir() and out.resolve()==out and not out.is_symlink(),'READ_PATH')
    req((out/'attempt.json').is_file() and not (out/'attempt.json').is_symlink(),'ATTEMPT_PATH')
    att=json.loads((out/'attempt.json').read_bytes())
    req(set(att)=={'authorization','parent_pid'} and att['authorization']==auth
        and type(att['parent_pid']) is int and att['parent_pid']>0,'ATTEMPT')
    if not path.exists():
        req(partial and not path.is_symlink(),'REPORT_MISSING')
        return dict(status='STOP_BEFORE_REPORT',promotion_authorized=False)
    req(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=META_CAP,'META_PATH')
    s=json.loads(path.read_bytes());inp=inputs(root,auth);initial=fresh_session(auth,inp)
    mutable={'status','physical_transitions_attempted','physical_transitions_recorded',
        'logical_trajectories_completed','reset_lanes_attempted','reset_lanes_recorded',
        'groups','active','frame_columns','journal_bytes','journal_sha256'}
    req(all(s.get(k)==v for k,v in initial.items() if k not in mutable),'REPORT_BIND')
    l=ledger(s,partial=partial)
    req(s['frame_columns'] in (None,columns()),'READER_COLUMNS')
    results,truncated=journal_read(journal,columns(),partial=partial)
    count=len(results);physical=sum(r['physical'] for r in results)
    req([r['key'] for r in results[:len(s['groups'])]]==s['groups'],'PERSISTED_ORDER')
    if partial:
        # A kill may leave one complete journal record ahead of metadata; do not
        # claim lost in-memory attempts or a successful outcome from partial rows.
        req(len(s['groups'])<=count<=len(s['groups'])+1,'PARTIAL_JOURNAL')
        return dict(status='STOP_PARTIAL',persisted_groups=count,persisted_physical=physical,
            metadata_ledger=l,truncated_tail=truncated,report_sha256=e.sha256(path),
            journal_sha256=e.sha256(journal),promotion_authorized=False)
    req((out/'dispatch.started.json').is_file() and not (out/'dispatch.started.json').is_symlink(),'DISPATCH_PATH')
    dispatch=json.loads((out/'dispatch.started.json').read_bytes())
    e.ptr_red_dev_d_receipt_pair(att,dispatch,auth)
    req(s['status']=='RAW_COMPLETE' and l==s['ledger'] and s['jax_version']=='0.4.35'
        and s['gpu']['total_mib']==12288 and 'RTX 3060' in s['gpu']['gpu_name']
        and 0<s['gpu']['peak_used_mib']<.95*12288
        and s['gpu']['samples']>0 and not s['gpu']['sampler_errors']
        and s['brax_source_verification']==inp['archive']['brax_source_verification']
        and s['mjx_sources']==inp['external']['mjx']
        and s['frame_columns']==columns()
        and s['journal_bytes']==journal.stat().st_size and s['journal_sha256']==e.sha256(journal)
        and physical==l['physical'] and count==l['groups'],'FINAL_BIND')
    result=summarize(results);e.h4m3_no_runtime_imports()
    return dict(status='READER_COMPLETE',report_sha256=e.sha256(path),ledger=l,decision=result,
        promotion_authorized=False,holdout_authorized=False,further_training_authorized=False)


def enter(args):
    root=a.ROOT;auth=authorize(root);s=args.h3_session
    req(args.output==root/OUT/'report.json' and s['authorization']==auth
        and s['status']=='RUNNING' and not s['groups']
        and json.loads(args.output.read_bytes())==s
        and json.loads((args.output.parent/'dispatch.started.json').read_bytes())==
            dict(authorization=auth,pid=os.getpid()),'WORKER_ENTRY')
    import m463_gate3_cp_eval as e
    e.h4m3_no_runtime_imports()


def policy_paths(root):
    import m463_gate3_cp_eval as e
    auth=authorize(root)
    return {LABEL:e.ptr_red_dev_pin(root,Path(h.PARENT)/h.POLICY,auth['policy_sha256'])}


def project(fn,edits,ns):
    raw=inspect.getsource(fn);src=raw
    for old,new in edits:
        req(src.count(old)==1,'PROJECTION_ANCHOR '+old[:80])
        src=src.replace(old,new,1)
    back=src
    for old,new in reversed(edits):
        req(back.count(new)==1,'PROJECTION_REVERSE_ANCHOR')
        back=back.replace(new,old,1)
    req(back==raw,'PROJECTION_REVERSE')
    tree=ast.parse(src)
    req(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
        and tree.body[0].name==fn.__name__,'PROJECTION_AST')
    exec(compile(tree,'<SCPHC '+fn.__name__+'>','exec'),ns)


RUN_EDITS=(
    ('    from mujoco_playground._src import collision\n',
     '    from mujoco_playground._src import collision\n'
     '    from m463_coverage_env import r11_sample as sc_sample_fn\n'),
    ('g=h3_group(args,env,step_fn,jax,jnp,np,session,name,seed,profile,44808 if clear_dev else 89616)',
     'g=h3_group(args,env,step_fn,jax,jnp,np,session,name,seed,profile,SCPHC_PHYSICAL_CAP)'),
    ('                next_state=env.step(state,action)\n',
     '                sc_pre_sync=(jnp.all(state.info["command"]==cmd)&jnp.all(state.obs["state"][9:12]==cmd)&jnp.all(state.obs["privileged_state"][9:12]==cmd))\n'
     '                next_state=env.step(state,action)\n'),
    ('                if placement_capture:\n                    if probe_residual is not None:\n',
     '                diag.update(scphc_witness(env,next_state,cmd,jnp,sc_pre_sync,cff,sc_sample_fn))\n'
     '                if placement_capture:\n                    if probe_residual is not None:\n'),
)
CHILD_EDITS=(
    ("import sys;import m463_gate3_cp_eval as e;e.ptr_clear_spre_dev_main(sys.argv[1:])",
     "import sys;from research.active_recovery.scphc_runtime import main;main(sys.argv[1:])"),
    ('(3600 if role==\'worker\' else 900)','(14400 if role==\'worker\' else 1200)'),
)
MAIN_EDITS=(
    ("accepted['report_sha256']==sha256(out/'report.json')",
     "accepted['report_sha256']==sha256(out/'report.json')"
     " and json.loads((out/'report.json').read_bytes())['journal_sha256']==sha256(out/'groups.jsonl')"),
    ("print('SPRE_DEV_'+role.upper()+'_COMPLETE',flush=True)",
     "print('SCPHC_DIAG_'+role.upper()+'_COMPLETE',flush=True)"),
    ("b'SPRE_DEV_READER_COMPLETE'","b'SCPHC_DIAG_READER_COMPLETE'"),
    ("accepted['decision']['decision'] in ('EXPLORATORY_DEV_PASS','NO_GO')",
     "accepted['decision']['decision']=='DIAGNOSTIC_COMPLETE'"),
    ("'worker.log','reader.log','decision.json'}","'worker.log','reader.log','decision.json','groups.jsonl'}"),
    ('2*1024**3+512*1024**2','2*1024**3+768*1024**2'),
)


def build():
    import m463_gate3_cp_eval as e
    e.h4m3_no_runtime_imports()
    ns=dict(vars(e))
    ns.update(PTR_CLEAR_SPRE_DEV_OUT=OUT,
        ptr_clear_spre_dev_authorize=authorize,ptr_clear_spre_dev_assert_live=assert_live,
        ptr_clear_spre_dev_enter=enter,ptr_clear_spre_dev_policy_paths=policy_paths,
        ptr_clear_spre_dev_ledger=ledger,ptr_clear_dev_write=write,h3_group=native_groups,
        scphc_witness=witness,SCPHC_PHYSICAL_CAP=c.PHYSICAL_CAP,
        ptr_clear_spre_dev_worker=worker,ptr_clear_spre_dev_read=read,
        PTR_RED_DEV_C_REPORT_CAP=c.REPORT_CAP)
    for name,edits in (('run',RUN_EDITS),('ptr_clear_spre_dev_child',CHILD_EDITS),
                       ('ptr_clear_spre_dev_main',MAIN_EDITS)):
        project(getattr(e,name),edits,ns)
    req(all(ns[n].__globals__ is ns for n in ('run','ptr_clear_spre_dev_child','ptr_clear_spre_dev_main'))
        and e.PTR_CLEAR_SPRE_DEV_OUT!=OUT and e.h3_group is not native_groups,'ISOLATION')
    e.h4m3_no_runtime_imports()
    return ns


def worker(root,auth):
    import m463_gate3_cp_eval as e
    from m462_ppo_warmstart_run import GPUMonitor,sample_gpu
    out=root/OUT;path=out/'report.json';inp=inputs(root,auth)
    req(json.loads((out/'attempt.json').read_bytes())==dict(authorization=auth,parent_pid=os.getppid()),'WORKER_PARENT')
    e.h4m6_write_bounded(out/'dispatch.started.json',dict(authorization=auth,pid=os.getpid()),exclusive=True)
    with (out/JOURNAL).open('xb') as f:os.fsync(f.fileno())
    s=fresh_session(auth,inp)
    g=sample_gpu();req(g['total_mib']==12288 and 'RTX 3060' in g['name']
        and 0<=g['used_mib']<.95*12288,'GPU_INITIAL')
    s['gpu_initial']=g
    write(path,s,initial=True)
    args=argparse.Namespace(ptr_clear_spre_dev=True,h2a=False,h2b=False,output=path,
        seeds=list(c.SEEDS),profiles=list(c.MOTIONS),directions=list(c.DIRECTIONS),
        push_step=None,push_magnitude=None,second_push_step=None,second_push_magnitude=None,
        max_steps=c.HORIZON,max_cases=c.LOGICAL,h3_session=s,
        h4m12_external=inp['external'],h4m12_archive=inp['archive'])
    monitor=GPUMonitor();args.h3_monitor=monitor
    ns=build()
    try:
        with monitor:ns['run'](args)
        s['gpu']=e.h3_gpu_check(monitor)
        s['ledger']=ledger(s,partial=False)
        s['journal_sha256']=e.sha256(out/JOURNAL)
        req('brax.training.agents.ppo.train' not in sys.modules,'NO_TRAIN_IMPORT')
        s['status']='RAW_COMPLETE';write(path,s)
    except BaseException as exc:
        s['status']='STOP';s['error']=repr(exc)[:2048];s['gpu']=monitor.snapshot()
        write(path,s);raise


def focused():
    """Host-only test of new paths, before supervisor reserves native output."""
    import m463_gate3_cp_eval as e
    c.selftest();ns=build()
    # Exact runtime payload and independent per-field mutation rejection.
    auth=authorize(a.ROOT)
    expected=marker_payload(a.ROOT,auth['source_head'])
    compare_payload(auth,expected)
    for field in ('source_sha256','launcher_sha256','contract_sha256','provenance_sha256'):
        bad=dict(auth);bad[field]='0'*64 if auth[field]!='0'*64 else '1'*64
        try:compare_payload(bad,expected)
        except ValueError as exc:
            req(str(exc).startswith('SCPHC_DIAG_AUTH_'+field.upper()+' '),'AUTH_MUTATION_LABEL')
        else:raise RuntimeError('SCPHC_DIAG_AUTH_MUTATION_ACCEPTED '+field)
    req(ns['h3_group'] is native_groups and ns['ptr_clear_spre_dev_worker'] is worker
        and ns['ptr_clear_spre_dev_read'] is read and ns['ptr_clear_spre_dev_policy_paths'] is policy_paths,
        'ROUTE_FIXTURE')
    s=c.scenarios()[0]
    cols=columns();values={k:0. for k in cols}
    values.update(h2a_state_finite=1.,h3_finite=1.,sc_valid=1.,sc_safe=1.,
        sc_pre_sync=1.,sc_command_sync=1.,lf_ground_contact=1.,rf_ground_contact=1.,
        sc_quat_0=1.,sc_sample_00=.5,sc_sample_01=.5)
    row=row_dict(cols,[values[k] for k in cols]);trace=[row]*(s.due_age+1)
    event=dict(age=s.due_age,tick=c.tick(s.due_age),reason='MATCH',heading=0.,
        qvel_before=[0.]*35,qvel_after=[0.,.1]+[0.]*33,actual_delta=[0.,.1],
        pre_sha256='a'*64,restored_sha256='a'*64,contact=3)
    req(validate_event(s,event,trace,1)==s.due_age,'VALID_EVENT_FIXTURE')
    for bad in (dict(event,tick=event['tick']+1),dict(event,actual_delta=[0.,.5]),
                dict(event,restored_sha256='b'*64),None):
        try:validate_event(s,bad,trace,1)
        except ValueError:continue
        raise RuntimeError('SCPHC_DIAG_NEGATIVE_FIXTURE')
    req(validate_event(s,None,[dict(row,done=1.)],1) is None,'NONEXPOSED_FIXTURE')
    try:row_dict(cols,[float('nan')]+[values[k] for k in cols[1:]])
    except ValueError:pass
    else:raise RuntimeError('SCPHC_DIAG_NONFINITE_FIXTURE')
    # End-to-end independent reader fixture: full OFF + 2 suffixes, second
    # event deadline, inclusive OFF recovery vs exclusive 100-row tail.
    values.update(height=.78,reward_tracking_lin=1.,reward_tracking_ang=.75)
    geom=[-.1,0.,1.,0.,0.,1.,.09,.03,.1,0.,1.,0.,0.,1.,.09,.03]
    values.update({k:v for k,v in zip(SAMPLE_KEYS[2:18],geom)})
    vals=[values[k] for k in cols]
    age2=s.due_age+s.gap+c.FALLBACK
    event2=dict(event,age=age2,tick=c.tick(age2),reason='DEADLINE',
        qvel_after=[0.,.07]+[0.]*33,actual_delta=[0.,.07])
    group=dict(scenario=asdict(s),policy=LABEL,command=[0.,0.,0.],
        off=[vals]*c.HORIZON,single=[vals]*(c.HORIZON-s.due_age),
        double=[vals]*(c.HORIZON-age2),first=event,second=event2,
        reset_sha256='c'*64,physical=3*c.HORIZON-s.due_age-age2)
    result=read_group(s,group,cols)
    req(result['single']['safe_resumption'] and result['double']['safe_resumption']
        and result['single']['recovery5']['recovered'] and result['double']['recovery5']['recovered'],
        'FULL_READER_FIXTURE')
    wrong_sync=dict(values,sc_pre_sync=0.)
    wrong_row=[wrong_sync[k] for k in cols]
    for bad in (dict(group,off=[wrong_row]+group['off'][1:]),
                dict(group,physical=group['physical']+1),
                dict(group,double=group['double'][:-1]),
                dict(group,second=dict(event2,reason='MATCH'))):
        try:read_group(s,bad,cols)
        except ValueError:continue
        raise RuntimeError('SCPHC_DIAG_READER_NEGATIVE_FIXTURE')
    e.h4m3_no_runtime_imports()
    print('SCPHC_DIAG_FOCUSED_HOST_PASS; ZERO NATIVE / ZERO SGD',flush=True)


def main(argv):
    from .runtime import role_conflicts
    root=a.ROOT;auth=authorize(root);role_conflicts()
    req(argv in (['supervisor'],['worker'],['reader'],['partial']),'ROLE')
    ns=build()
    if argv==['supervisor']:
        inputs(root,auth);focused()
    return ns['ptr_clear_spre_dev_main'](argv)
