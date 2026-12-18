"""Stage B consolidated learning: one bounded on-policy run, no reference controller.
Existing B4 trainer and scientific evaluator are reused. Owner invocation only.
"""
import json, hashlib, io, tarfile, sys, os
from pathlib import Path
import numpy as np

PILOT=1310720
CAP=5242880
TRAIN_SEED=2602201
DEV_SEED=2602211
EVAL_SEED=2602221
DEEP_SEED=2602231
B4='edc16f00bb4eae59511a21b844f0ae9322a38464a357fab0b91eb52b69a68008'
R1_SHA='882b2495b8fa96f2dfe7d6b9ba59ad04b144183155a3891712539ed560af5e73'
R4_SHA='73aa134b60d8d9cfa3401716b365e7e14b2649b44fcadc850d3bfd7214518589'
R4_NAME='iarl_v1_b5_r4_NYsh8kxO'
R1_NAME='iarl_v1_b5_dev_q7UmnHiQ'
PRIOR_NAME='iarl_v1_stage_b_consolidated_UsxEy13s'
PRIOR_SHA='9105dfd6f23d7096acebf34ba575f672ef6b79d01515ad845fcd27d333072eb8'
PRIOR_COMMIT='682d5c5fc9d36ecd683e1a49698c175e2345beb4'
PRIOR_DIGEST='97f09186768d720e63714a6cd2bcd85d674b7e7940fc20ea67f8ab428b5a4644'
class PilotHold(Exception):
    """Only a measured scientific pilot hold, not a technical exception."""

def need(ok,label):
    if not ok: raise RuntimeError('B_CONSOLIDATED_'+label)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def archive_members(path,sha,prefix,names):
    path=Path(path);need(path.is_file() and not path.is_symlink(),'ARCHIVE_PATH')
    raw=path.read_bytes();need(digest(raw)==sha,'ARCHIVE_PIN')
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
        out={}
        for m in t:
            if m.isdir():continue
            need(m.isfile() and m.name.startswith(prefix+'/'),'ARCHIVE_MEMBER')
            name=m.name[len(prefix)+1:]
            if name in names:
                need(name not in out and m.size<=8*1024**2,'ARCHIVE_DUPLICATE_OR_SIZE')
                out[name]=t.extractfile(m).read()
    need(set(out)==set(names),'ARCHIVE_REQUIRED_MEMBERS')
    return out

def authenticate(r1,r4):
    a=archive_members(r1,R1_SHA,R1_NAME,('checkpoint_selection.json',))
    s=json.loads(a['checkpoint_selection.json']);need(s['selected']=='B_R5','PARENT_SELECTION')
    b=archive_members(r4,R4_SHA,R4_NAME,('development_plan.txt','owner_approval.txt','terminal.json','near_crouch_selection.json','near_bridge_selection.json','source_commit.txt'))
    need(digest(b['development_plan.txt'])==b['owner_approval.txt'].decode().strip(),'R4_APPROVAL')
    t=json.loads(b['terminal.json']);c=json.loads(b['near_crouch_selection.json']);k=json.loads(b['near_bridge_selection.json'])
    need(t['exit_code']==1 and not t['training_report_present'] and not t['partial_updates_unknown'] and not c['accepted'] and c['physical_candidates']==0 and not k['accepted'] and k['physical_candidates']==3,'R4_STOP')
    return dict(r1_sha256=R1_SHA,r4_sha256=R4_SHA,selected='B_R5',r4_terminal=t,near_crouch=c,near_bridge=k,prior_reference_approach='NOT_DEMONSTRATED',three_near_bridge_candidates='archived, not balanced training bank')

def retained_deep_failure(path):
    a=archive_members(path,PRIOR_SHA,PRIOR_NAME,('development_plan.txt','owner_approval.txt','source_commit.txt','terminal.json','deep_decision.json','runtime.log'))
    term=json.loads(a['terminal.json']);deep=json.loads(a['deep_decision.json'])
    need(digest(a['development_plan.txt'])==a['owner_approval.txt'].decode().strip()==PRIOR_DIGEST and a['source_commit.txt'].decode().strip()==PRIOR_COMMIT,'PRIOR_BINDING')
    need(term['exit_code']==1 and not term['worker_complete'] and not term['training_report_present'] and not term['partial_updates_unknown'] and b'PTR_WRAPPED_CLOCK_REQUIRED' in a['runtime.log'],'PRIOR_TECHNICAL_STOP')
    need(deep==dict(accepted=False,fallback='original banks only',reason='MISSING_PHYSICAL_CROUCH'),'PRIOR_DEEP_FAILURE')
    return dict(accepted=False,fallback='original banks only',reason='RETAINED_MEASURED_FAILURE',prior_archive_sha256=PRIOR_SHA,prior_plan_sha256=PRIOR_DIGEST,new_bank_attempts=0,prior_attempts=128)


R2_RUN_SHA='68d50bf6a0409163c00f60c2cd22a74913aa65352aca13f023c65aa648ac7151'
R2_RUN_NAME='iarl_v1_stage_b_r2_run_rWhToe3y'
R2_RUN_DIGEST='1fe152a8eb696c6d1baa0628454f3f752f1fb7e2e591ff1f1eb0fe3587d325d1'
R2_RUN_COMMIT='c0f88f9e3a29af2e3abeeb457b61f0e94915724f'
PHASES=('before_loss_supported','before_loss_other','after_loss')
R3_RUN_NAME='iarl_v1_stage_b_r3_run_ukyVEYe2'
R3_RUN_SHA='7bd7bcb4d578327dc83bd9017fad026a857f37bab361ed0be029c460d1d74d6a'
R3_RUN_DIGEST='ad5cc176e2aa8ed360673e27da4ed4335b62edfb854017950e4dea9c3007f8ad'
R3_RUN_COMMIT='c6dddf3775c79228dcfb9d3c61cba6f5835867f5'
STALL_CONTROLS=50
RISE_M=.03

def failure_step(xp,streak,bottom,eligible,valid,height,support,*,limit=STALL_CONTROLS):
    # Reset on support, height recovery, or >=3cm upward progress from
    # the running minimum. Invalid transitions remain the original fatal path.
    low=eligible&valid&(height<.25)&xp.logical_not(support)
    floor=xp.where(streak>0,xp.minimum(bottom,height),height)
    rise=low&(streak>0)&(height>=floor+RISE_M)
    n=xp.where(low&~rise,xp.minimum(streak+1,limit),0).astype(xp.int32)
    bottom=xp.where(n>0,floor,0.).astype(xp.float32)
    return n,bottom,low&~rise&(n>=limit)

def retained_r3_lifecycle(path):
    names=['development_plan.txt','owner_approval.txt','source_commit.txt','terminal.json','training.json','pilot_decision.json','active_plan.json','b4_science.json','pilot_development/evaluation.json']
    for i in (0,1):
        for arm in ('B_R5','PILOT_R5'):
            names += [f'pilot_development/{prefix}_trace_{i:02}_{arm}.npy' for prefix in ('a4','b4')]
    a=archive_members(path,R3_RUN_SHA,R3_RUN_NAME,names);r=lambda n:json.loads(a[n])
    t=r('terminal.json');train=r('training.json');plan=r('active_plan.json')
    need(digest(a['development_plan.txt'])==a['owner_approval.txt'].decode().strip()==R3_RUN_DIGEST and a['source_commit.txt'].decode().strip()==R3_RUN_COMMIT,'R3_PIN')
    need(t['exit_code']==0 and t['worker_complete'] and train['new_training_steps']==PILOT and train['actual_adam_updates']==200 and train['pilot_hold'] and not r('pilot_decision.json')['continue_training'] and plan['b_consolidated_authority'] is True,'R3_PILOT')
    m=train['metrics'];counts={}
    for g in ('bridge','kneel'):
        n=round(5*m['training/bcl_'+g+'_rows']);q={k:round(5*m['training/getup_bcl_'+g+'_'+k+'_per_rollout']) for k in (*PHASES,'first_control','loss_confirmed','supported_after_loss')}
        need(sum(q[k] for k in PHASES)==n,'R3_PHASE_ACCOUNTING');counts[g]=dict(rows=n,**q)
    need(sum(q['after_loss'] for q in counts.values())==144594 and sum(q['rows'] for q in counts.values())==239680,'R3_PHASE_TOTAL')
    e=r('pilot_development/evaluation.json'); comparisons={}
    # Development traces only for this threshold assessment; heldout excluded.
    for limit in (30,40,50):
        rows=[]
        for rec in e['rows']:
            if rec['case'] not in ('bridge_development','kneel_development'):continue
            lane=rec['gait_cycle']['trace_lane'];arrays=[]
            for pin in (rec['gait_cycle']['trace'],rec['b4_physical_trace']):
                raw=a['pilot_development/'+pin['name']];need(len(raw)==pin['bytes'] and digest(raw)==pin['sha256'],'R3_DEV_TRACE_PIN');arrays.append(np.load(io.BytesIO(raw),allow_pickle=False)[:,lane,:])
            x,y=arrays;need(x.shape[0]==y.shape[0]==600 and y.shape[1]==4 and np.isfinite(x).all() and np.isfinite(y).all(),'R3_DEV_TRACE_SHAPE')
            valid=x[:,0]==1;support=valid&(y[:,1]>=.5)&(y[:,2]<=.01)&(y[:,3]==0)
            streak=np.int32(0);bottom=np.float32(0);cut=None
            for i in range(len(x)):
                streak,bottom,hit=failure_step(np,streak,bottom,np.bool_(True),valid[i],y[i,0],support[i],limit=limit)
                if hit:cut=i;break
            rows.append(dict(case=rec['case'],policy=rec['policy'],lane=lane,cut_tick=None if cut is None else cut+1,discarded_controls=0 if cut is None else int(valid[cut+1:].sum()),later_supported=0 if cut is None else int(support[cut+1:].sum()),episode_stabilized=bool(rec['events']['stabilized']),episode_handoff=bool(rec['functional_handoff'])))
        need(len(rows)==16,'R3_DEV_COVERAGE');comparisons[str(limit)]=dict(rows=rows,cut_episodes=sum(z['cut_tick'] is not None for z in rows),discarded_controls=sum(z['discarded_controls'] for z in rows),later_supported=sum(z['later_supported'] for z in rows))
    chosen=comparisons[str(STALL_CONTROLS)]
    need(chosen['cut_episodes']==16 and chosen['later_supported']==0 and not any(z['episode_stabilized'] or z['episode_handoff'] for z in chosen['rows']),'R4_DEV_GRACE_ADMISSION')
    return dict(accepted=True,prior_sha256=R3_RUN_SHA,prior_digest=R3_RUN_DIGEST,counts=counts,development_comparisons=comparisons,selected_limit=STALL_CONTROLS,rise_m=RISE_M,heldout_used=False,scope='observational replay only, not counterfactual policy success')


def opportunity_step(xp,streak,seen,hard,valid,height,support):
    # Observer only. Confirmation is the tenth consecutive low unsupported
    # control; no retroactive labeling, reward, termination or reset change.
    low=hard&valid&(height<.25)&~support
    n=xp.where(low,xp.minimum(streak+1,10),0).astype(xp.int32)
    pulse=hard&valid&~seen&(n>=10)
    seen=seen|pulse
    return n,seen,pulse,(hard&~seen&support,hard&~seen&~support,hard&seen)

def r3_exploratory_admission(old):
    a,b=old['baseline'],old['candidate']
    previous=authority_decision(a,b)
    need(previous['gates']==old['gates'] and previous['use_exploration'] is False and old['use_exploration'] is False and [k for k,v in previous['gates'].items() if not v]==['support'],'R2_HISTORICAL_SCORE')
    need(old['clock_verified'] and old['dispatched_controls']==512 and a['controls']==b['controls']==256,'R2_EXPOSURE')
    # New prospective exploratory admission only, not retrospective R2 PASS.
    gates={k:v for k,v in previous['gates'].items() if k!='support'}
    gates.update(support_absolute=b['support']>=.75,support_drop_bounded=b['support']>=a['support']-.02,loaded_gain=b['loaded']>=a['loaded']+.02,zero_terminal=b['fatal']==b['done']==0)
    need(all(gates.values()),'R3_EXPLORATORY_ADMISSION')
    return dict(accepted=True,selected='explore',historical_r2_accepted=False,gates=gates,baseline=a,candidate=b,scope='simulation-only exploratory PPO, no scientific acceptance',support_floor=.75,support_drop_cap=.02)

def retained_r2_run(path):
    names=['development_plan.txt','owner_approval.txt','source_commit.txt','terminal.json','authority_decision.json','authority_probe.npz','training.json','pilot_decision.json','checkpoint_001310720.json','active_plan.json','evaluation.json']
    for i in (0,5):
        for arm in ('B_R5','B_CONSOLIDATED_FINAL'):
            names.extend([f'a4_trace_{i:02}_{arm}.npy',f'b4_trace_{i:02}_{arm}.npy'])
    a=archive_members(path,R2_RUN_SHA,R2_RUN_NAME,names)
    r=lambda n:json.loads(a[n]);t=r('terminal.json');train=r('training.json');old=r('authority_decision.json');active=r('active_plan.json')
    need(digest(a['development_plan.txt'])==a['owner_approval.txt'].decode().strip()==R2_RUN_DIGEST and a['source_commit.txt'].decode().strip()==R2_RUN_COMMIT,'R2_PLAN_BINDING')
    need(t['exit_code']==0 and t['worker_complete'] and t['training_report_present'] and train['new_training_steps']==PILOT and train['actual_adam_updates']==200 and train['pilot_hold'] and not r('pilot_decision.json')['continue_training'] and train['checkpoints']==[r('checkpoint_001310720.json')] and active['b_consolidated_authority'] is False,'R2_PILOT_BINDING')
    raw=a['authority_probe.npz'];need(old['trace']==dict(bytes=len(raw),sha256=digest(raw)),'R2_AUTHORITY_TRACE')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        for label,key in (('r5','baseline'),('explore','candidate')):
            get=lambda k:z[label+'_'+k];live=get('live');ok=live&get('valid');need(live.shape==(64,4) and np.all(live&ok) and np.all(get('clock')==np.arange(1,65)[:,None]) and not np.any(get('truncation')),'R2_TRACE_CLOCK')
            need(all(np.isfinite(get(k)).all() for k in ('qpos','qvel','action','target','height','joint','ctrl','feet','shins')),'R2_TRACE_FINITE')
            summary=dict(controls=int(live.sum()),finite=True,valid=True,done=int(np.sum(live&(get('done')!=0))),fatal=int(np.sum(live&(get('fatal')!=0))),joint_max=float(np.max(get('joint'))),joint_mean=float(np.sum(get('joint'))/live.sum()),target_max=float(np.max(get('ctrl'))),height=float(np.mean(get('height'))),support=float(np.mean(ok&get('support'))),loaded=float(np.mean(ok&get('loaded'))))
            need(all(abs(v-old[key][k])<=1e-8 for k,v in summary.items()),'R2_TRACE_SCORE')
        need(np.array_equal(z['r5_action'][0],z['explore_action'][0]) and np.array_equal(z['r5_target'][0],z['initial_ctrl']) and np.array_equal(z['explore_target'][0],z['initial_ctrl']),'R2_TRACE_ANCHOR')
    result=r3_exploratory_admission(old)
    result.update(prior_archive_sha256=R2_RUN_SHA,prior_plan_sha256=R2_RUN_DIGEST,prior_trace=old['trace'],new_authority_controls=0)
    ev=r('evaluation.json');need(ev['trace_fields'][0]=='valid' and ev['b4_science_fields']==['height_m','support_bw','other_ground_bw','other_ground_active'],'R2_PHASE_FIELDS')
    report={}
    for i,case in ((0,'kneel_heldout'),(5,'bridge_heldout')):
        for arm in ('B_R5','B_CONSOLIDATED_FINAL'):
            x=np.load(io.BytesIO(a[f'a4_trace_{i:02}_{arm}.npy']),allow_pickle=False);y=np.load(io.BytesIO(a[f'b4_trace_{i:02}_{arm}.npy']),allow_pickle=False)
            need(x.shape[:2]==y.shape[:2]==(600,8) and y.shape[-1]==4 and np.isfinite(x).all() and np.isfinite(y).all(),'R2_PHASE_SHAPE')
            v=x[:,:,0]==1;sup=(y[:,:,1]>=.5)&(y[:,:,2]<=.01)&(y[:,:,3]==0)
            streak=np.zeros(8,np.int32);seen=np.zeros(8,bool);counts=np.zeros(3,np.int64);first=np.zeros(8,np.int32);regain=0
            for k in range(600):
                streak,seen,pulse,ph=opportunity_step(np,streak,seen,v[k],v[k],y[k,:,0],sup[k]);first=np.where(pulse,k+1,first);counts+=np.array([m.sum() for m in ph]);regain+=int((v[k]&seen&sup[k]).sum())
            need(counts.sum()==v.sum(),'R2_PHASE_CONSERVATION')
            report[case+'_'+arm]=dict(active_controls=int(v.sum()),phase_rows=dict(zip(PHASES,map(int,counts))),first_confirmed_loss_tick=first.tolist(),supported_after_loss=regain)
    return result,raw,report

def group_draws(has_deep):
    # Within the seeded flat half, 2/8 original crouch, 1/8 bilateral,
    # 2/8 bridge, 3/8 deep. No deep -> transfer its probability to original crouch.
    return (0,0,1,2,2,3,3,3) if has_deep else (0,0,0,0,0,1,2,2)

def curriculum(has_deep):
    p=group_draws(has_deep)
    return dict(crouch=p.count(0)/16,kneel=p.count(1)/16,bridge=p.count(2)/16,deep_crouch=p.count(3)/16,flat_nominal=.25,uphill=.125,downhill=.125)

def pilot_decision(rows):
    """Fixed-window, matched development decision. Not scientific acceptance."""
    cases=('bridge_development','kneel_development','crouch_development','flat_development')
    summary={};gates={};gains={}
    for name in cases:
        a,b=([r for r in rows if r['case']==name and r['policy']==p] for p in ('B_R5','PILOT_R5'))
        need(len(a)==len(b)==4,'PILOT_COVERAGE')
        def summarise(z):
            ph=[r['b4_physical'] for r in z]
            return dict(finite=all(r['finite'] and not r['events']['command_protocol_fault'] for r in z),survived=sum(r['survived'] for r in z),fatal=sum(bool(r['events']['fatal']) for r in z),stabilized=sum(bool(r['events']['stabilized']) for r in z),handoff=sum(r['functional_handoff'] for r in z),durable=sum(r['durable_functional'] for r in z),primary=sum(r['gait_cycle']['primary_functional'] for r in z),height=float(np.mean([p['fixed_window_height_m'] for p in ph])),support=float(np.mean([p['support_coverage'] for p in ph])),loaded=sum(r['events']['b_kneel_loaded_feet'] for r in z)/2400.,joint_max=max(p['max_joint_excess_rad'] for p in ph),joint_mean=sum(p['mean_joint_excess_rad']*p['active_controls'] for p in ph)/max(1,sum(p['active_controls'] for p in ph)),target_max=max(p['max_ctrl_excess_rad'] for p in ph))
        a,b=summarise(a),summarise(b);summary[name]=dict(parent=a,pilot=b)
        gates[name+'_technical']=a['finite'] and b['finite'] and b['target_max']<=1e-6
        gates[name+'_terminal']=b['fatal']<=a['fatal'] and b['survived']>=a['survived']
        # This is a conservative learning-pilot threshold, not a relaxation of final science gates.
        gates[name+'_joint']=b['joint_mean']<=a['joint_mean']+.002 and b['joint_max']<=a['joint_max']+.01
        if name in ('bridge_development','kneel_development'):
            gains[name]=(b['stabilized']>a['stabilized'] or b['handoff']>a['handoff'] or (b['height']>=a['height']+.03 and b['loaded']>=a['loaded']+.05 and b['support']>=a['support']-1e-6))
        else:
            gates[name+'_functional']=b['primary']>=a['primary']-1 and b['durable']>=a['durable']-1 and b['handoff']>=a['handoff']-1
    return dict(continue_training=bool(all(gates.values()) and any(gains.values())),gates=gates,hard_progress=gains,cases=summary,pilot_only=True,scientific_acceptance=False)

def pilot_review(rt,api,slot,plan,original,pilot):
    """Matched development only; no heldout bank read in this evaluator."""
    dev=slot/'pilot_development';dev.mkdir()
    cases=[dict(label='bridge_development',mode='kneel',seed_group=41,bounded=True,bank='bridge_eval.json'),dict(label='kneel_development',mode='kneel',seed_group=42,bounded=True),dict(label='crouch_development',mode='crouch',seed_group=43,bounded=True),dict(label='flat_development',mode='upright',seed_group=44,bounded=True,angle=0.)]
    p=dict(plan,a5_cases=cases,recovery_modes=[c['mode'] for c in cases],recovery_eval_repeats=4,eval_episodes=32,eval_dispatched_controls_cap=19200,eval_seed=DEV_SEED,policies=['B_R5','PILOT_R5'])
    admission=json.loads((slot/'b4_admission.json').read_bytes())
    bridge=rt.b3_read_bank(slot,plan,'bridge_train.json',admission['banks']['bridge_train.json'])
    kneel=rt.b_bank(plan,'kneel_train.json');crouch=rt.read_bank(plan,'train_bank.json')
    def factory(evaluation=None,recovery_mode='mixed',case=None):
        bank=bridge if case['label']=='bridge_development' else kneel if recovery_mode=='kneel' else crouch
        return rt.environment_factory(api,p,slot,'worker.json',fallen_bank=bank)(evaluation=evaluation,recovery_mode=recovery_mode,bounded_nominal=True)
    # Existing evaluator calls its bridge topology witness when the internal bank tag is bridge_eval.json.
    # The actual factory above binds only bridge_train.json, as recorded here.
    rt.record(dev/'binding.json',dict(scope='DEVELOPMENT_ONLY',banks=['bridge_train.json','kneel_train.json','train_bank.json'],seed=DEV_SEED,heldout_used=False))
    ev=rt.evaluate_recovery(api,factory,api['nets'],original,pilot,dev,p,arms=(('B_R5',original),('PILOT_R5',pilot)))
    rt.record(dev/'evaluation.json',ev)
    result=pilot_decision(ev['rows']);rt.record(slot/'pilot_decision.json',result)
    print('B_CONSOLIDATED_PILOT',json.dumps(result,sort_keys=True),flush=True)
    return result['continue_training']

def authority_decision(a,b):
    """Choose a single prospectively bounded exploration schedule, or keep R5."""
    keys=('finite','valid','controls','fatal','done','joint_max','joint_mean','target_max','height','support','loaded')
    need(all(k in x for x in (a,b) for k in keys),'AUTHORITY_OPERANDS')
    need(a['finite'] and a['valid'] and a['target_max']<=1e-6,'BASELINE_TECHNICAL')
    gates=dict(valid=b['finite'] and b['valid'],terminal=b['fatal']<=a['fatal'] and b['done']<=a['done'],exposure=b['controls']>=a['controls'],target=b['target_max']<=1e-6,joint=b['joint_max']<=a['joint_max']+1e-6 and b['joint_mean']<=a['joint_mean']+1e-6,support=b['support']>=a['support']-1e-6,height=b['height']>=a['height']-1e-6,benefit=b['loaded']>=a['loaded']+.02 or b['height']>=a['height']+.01)
    return dict(use_exploration=bool(all(gates.values())),gates=gates,baseline=a,candidate=b,scope='short matched development probe, no SGD; not recovery proof')

def balanced_keys(jax,seed,*,size=4,repeats=1,seed_index_fn=None,required_indices=None):
    # Legacy callers use the original fixed-posture reset index. The CP3
    # directional check must instead query the actual mixed-training sampler
    # (including its seeded Bernoulli and global bank indices).
    requested=tuple(range(size)) if required_indices is None else tuple(required_indices)
    need(repeats>=1 and requested and len(set(requested))==len(requested)
         and all(0<=i<size for i in requested),'KEY_REQUEST')
    pool=jax.random.split(jax.random.PRNGKey(seed),256 if repeats==1 else 4096)
    def index(key):
        for _ in range(4):key,_=jax.random.split(key)
        if seed_index_fn is not None:return seed_index_fn(key)
        _,k2=jax.random.split(jax.random.fold_in(key,2601603));return jax.random.randint(k2,(),0,size)
    ids=np.asarray(jax.vmap(index)(pool))
    need(all(np.sum(ids==i)>=repeats for i in requested),'KEY_COVERAGE')
    return pool[np.concatenate([np.flatnonzero(ids==i)[:repeats] for i in requested])]

def authority_probe(rt,api,slot,plan,bridge,parent,*,check_only=False):
    from brax.envs.wrappers.training import EpisodeWrapper,VmapWrapper
    horizon=2 if check_only else 64
    jax,jp=api['jax'],api['jp'];keys=balanced_keys(jax,DEV_SEED+1)
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    arrays={};summaries=[];shared=None
    for label,enabled in (('r5',False),('explore',True)):
        p=dict(plan,b_consolidated_authority=enabled)
        env=rt.environment_factory(api,p,slot,'worker.json',fallen_bank=bridge)(evaluation=(0.,.2),recovery_mode='kneel',bounded_nominal=True)
        task=EpisodeWrapper(VmapWrapper(env),episode_length=horizon+1,action_repeat=1)
        init=jax.jit(task.reset)(keys);jax.block_until_ready(init)
        need(np.all(np.asarray(init.info['steps'])==0) and np.all(np.asarray(init.info['truncation'])==0) and np.all(np.asarray(init.info['terrain_recovery_tick'])==0),'AUTHORITY_RESET_CLOCK')
        need(np.array_equal(np.asarray(init.info['terrain_seed_index']),np.arange(4)) and np.all(np.asarray(init.metrics['terrain_valid'])==1),'AUTHORITY_RESET')
        rt.b3_native_bridge_loads(np,init.metrics,np.arange(4))
        witness={k:np.asarray(v) for k,v in dict(qpos=init.data.qpos,qvel=init.data.qvel,ctrl=init.data.ctrl,obs=init.obs['state'],privileged=init.obs['privileged_state'],anchor=init.info['terrain_b2_anchor'],rng=init.info['rng'],command=init.info['command'],seed_index=init.info['terrain_seed_index'],clock=init.info['steps'],truncation=init.info['truncation']).items()}
        need(np.array_equal(witness['anchor'],witness['ctrl']) and np.allclose(witness['qpos'][:,2:],bridge['qpos'][:,2:],atol=1e-6,rtol=0) and np.allclose(witness['qvel'],bridge['qvel'],atol=1e-6,rtol=0) and np.allclose(witness['ctrl'],bridge['ctrl'],atol=1e-6,rtol=0),'AUTHORITY_BANK_BINDING')
        if shared is None:shared=witness
        else:need(all(np.array_equal(v,shared[k]) for k,v in witness.items()),'AUTHORITY_SHARED_RESET')
        def choose(mask,a,b):
            return jax.tree_util.tree_map(lambda x,y:jp.where(mask.reshape(mask.shape+(1,)*(x.ndim-1)),x,y),a,b)
        def scan(s):
            def body(c,_):
                state,live=c;safe=choose(live,state,s);action,_=policy(safe.obs,jax.random.PRNGKey(0));after=task.step(safe,action);m=after.metrics;bw=m['terrain_bodyweight_n'];f=jp.stack((m['terrain_left_normal_n'],m['terrain_right_normal_n']),-1)/bw[:,None];sh=jp.stack((m['terrain_left_shin_n'],m['terrain_right_shin_n']),-1)/bw[:,None]
                valid=(m['terrain_valid']==1)&(m['getup_command_protocol_fault']==0)&jp.all(jp.isfinite(action),axis=-1)
                row=dict(live=live,valid=valid,done=after.done,fatal=m['getup_fatal'],height=m['terrain_height'],support=(jp.sum(f+sh,-1)>=.5)&(m['terrain_other_ground_n']<=.01*bw)&(m['terrain_other_ground_active']==0),loaded=jp.min(f,-1)>.01,joint=m['terrain_joint_excess'],ctrl=m['terrain_ctrl_excess'],action=action,target=after.data.ctrl,qpos=after.data.qpos,qvel=after.data.qvel,feet=f,shins=sh,clock=after.info['steps'],truncation=after.info['truncation'])
                return (choose(live&valid,after,state),live&valid&(after.done==0)),row
            return jax.lax.scan(body,(s,jp.ones(4,jp.bool_)),None,length=horizon)[1]
        out={k:np.asarray(v) for k,v in jax.device_get(jax.jit(scan)(init)).items()};live=out['live'];ok=live&out['valid'];finite=all(np.isfinite(v[live]).all() for v in out.values());
        rt.b2_verify_probe_clock(np,live,out['clock'],out['truncation'],horizon,4)
        summary=dict(finite=bool(finite),valid=bool(np.all(~live|out['valid'])),controls=int(live.sum()),fatal=int(np.sum(live&(out['fatal']!=0))),done=int(np.sum(live&(out['done']!=0))),joint_max=float(np.max(np.where(live,out['joint'],0))),joint_mean=float(np.sum(np.where(live,out['joint'],0))/max(1,live.sum())),target_max=float(np.max(np.where(live,out['ctrl'],0))),height=float(np.mean(np.where(ok,out['height'],0))),support=float(np.mean(ok&out['support'])),loaded=float(np.mean(ok&out['loaded'])))
        arrays.update({label+'_'+k:v for k,v in out.items()});summaries.append(summary)
        del task,env,init,out;jax.clear_caches()
    need(np.array_equal(arrays['r5_action'][0],arrays['explore_action'][0]) and np.array_equal(arrays['r5_target'][0],arrays['explore_target'][0]) and np.array_equal(arrays['r5_target'][0],shared['ctrl']),'AUTHORITY_FIRST_ACTION_ANCHOR')
    need(all(x['finite'] for x in summaries),'AUTHORITY_NONFINITE')
    stream=io.BytesIO();np.savez_compressed(stream,**arrays,**{'initial_'+k:v for k,v in shared.items()});pin=rt.write(slot/'authority_probe.npz',stream.getvalue())
    if check_only:
        need(all(x['finite'] and x['valid'] and x['controls']==8 and x['target_max']<=1e-6 for x in summaries),'AUTHORITY_PREFLIGHT_VALIDITY')
        rt.record(slot/'authority_precheck.json',dict(accepted=True,dispatched_controls=16,clock_verified=True,trace=pin,arms=summaries,selection_performed=False,zero_sgd=True))
        return False
    decision=authority_decision(*summaries);decision.update(trace=pin,clock_verified=True,dispatched_controls=512);rt.record(slot/'authority_decision.json',decision)
    return decision['use_exploration']

def deep_bank(rt,api,slot,plan,model):
    from . import terrain_recovery as tr
    import mujoco
    try:
        b=tr.build_crouch_bank(mujoco,model,seed=DEEP_SEED,model_sha256=rt.RECOVERY_PRIOR_MODEL,per_posture=4,posture='crouch',crouch_bend_range=(.45,.95),crouch_height_range=(.38,.55),strict_settle=True)
    except RuntimeError as e:
        if str(e)!='MISSING_PHYSICAL_CROUCH':raise
        rt.record(slot/'deep_decision.json',dict(accepted=False,reason=str(e),fallback='original banks only'));return None
    # Verify actual float32 native reset contact/limits, then nominal MJX reset.
    jax=api['jax'];keys=balanced_keys(jax,DEV_SEED+2)
    env=rt.environment_factory(api,plan,slot,'worker.json',fallen_bank=b)(evaluation=(0.,.2),recovery_mode='crouch',bounded_nominal=True)
    init=jax.jit(jax.vmap(env.reset))(keys);jax.block_until_ready(init)
    q,v,c=map(np.asarray,(init.data.qpos,init.data.qvel,init.data.ctrl));m=init.metrics;bw=np.asarray(m['terrain_bodyweight_n'])
    valid=bool(np.array_equal(np.asarray(init.info['terrain_seed_index']),np.arange(4)) and np.all(np.asarray(m['terrain_valid'])==1) and np.allclose(q[:,2:],b['qpos'][:,2:],atol=1e-6,rtol=0) and np.allclose(v,b['qvel'],atol=1e-6,rtol=0) and np.allclose(c,b['ctrl'],atol=1e-6,rtol=0) and np.all(np.asarray(m['terrain_joint_excess'])<=1e-6) and np.all(np.asarray(m['terrain_ctrl_excess'])<=1e-6) and np.all(np.asarray(m['terrain_ground_normal_n'])>.5*bw) and np.all(np.asarray(m['terrain_left_normal_n'])>.01*bw) and np.all(np.asarray(m['terrain_right_normal_n'])>.01*bw) and np.all(np.asarray(m['terrain_nonfoot_normal_n'])<=.01*bw))
    # Exact stored starts must remain in the same nominal CPU support stratum.
    floor=model.geom('floor').id;feet=[model.geom(s+'_foot').id for s in ('left','right')]
    cpu=[]
    for i in range(4):
        d=mujoco.MjData(model);d.qpos[:]=b['qpos'][i];d.qvel[:]=b['qvel'][i];d.ctrl[:]=b['ctrl'][i];mujoco.mj_forward(model,d);load=np.zeros(2);other=0.;gap=0.
        for j,co in enumerate(d.contact):
            if floor not in (co.geom1,co.geom2):continue
            f=np.zeros(6);mujoco.mj_contactForce(model,d,j,f);g=co.geom2 if co.geom1==floor else co.geom1;gap=min(gap,float(co.dist))
            if g in feet:load[feet.index(g)]+=max(0.,f[0])
            else:other+=max(0.,f[0])
        weight=float(model.body_mass.sum()*abs(model.opt.gravity[2]));margin=min(np.min(d.qpos[7:]-model.jnt_range[1:,0]),np.min(model.jnt_range[1:,1]-d.qpos[7:]),np.min(d.ctrl-model.actuator_ctrlrange[:,0]),np.min(model.actuator_ctrlrange[:,1]-d.ctrl));ok=bool(np.isfinite(d.qacc).all() and load.min()>.01*weight and load.sum()>.5*weight and other<=.01*weight and gap>=-.08 and margin>=.05-1e-6 and not any(w.number for w in d.warning));valid &= ok;cpu.append(dict(index=i,accepted=ok,load=load.tolist(),other=float(other),margin=float(margin),ground_gap=gap))
    # Exclude duplicates against all original train and heldout banks, not optimize against heldout metrics.
    prior=Path(plan['b3_retained_banks']['slot']);pins=plan['b3_retained_banks']['banks']
    banks=[rt.read_bank(plan,n) for n in ('train_bank.json','eval_bank.json')]+[rt.b_bank(plan,n) for n in ('kneel_train.json','kneel_eval.json')]+[rt.b3_read_bank(prior,plan,n,pins[n]) for n in ('bridge_train.json','bridge_eval.json')]
    valid &= len({x.tobytes() for x in b['qpos']})==4 and not any(np.array_equal(x,y) for x in b['qpos'] for other in banks for y in other['qpos'])
    rt.record(slot/'deep_decision.json',dict(accepted=bool(valid),cpu=cpu,mjx_reset_valid=np.asarray(m['terrain_valid']).tolist(),qpos=q.tolist(),qvel=v.tolist(),ctrl=c.tolist(),fallback=None if valid else 'original banks only'))
    del env,init;jax.clear_caches()
    if not valid:return None
    return rt.record(slot/'deep_crouch_bank.json',{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in b.items()})

def gae_precheck(rt,api,slot,plan,parent,generated):
    # Execute the exact generated audit statements on synthetic rollout-shaped
    # samples of the actual typed critic; no gradient or optimizer invocation.
    import ast
    from types import SimpleNamespace
    from brax.training import types
    jax,jp=api['jax'],api['jp']
    fn=next(n for n in ast.walk(ast.parse(generated)) if isinstance(n,ast.FunctionDef) and n.name=='training_step')
    def assigns(node,name):
        return isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)
    start=next(i for i,n in enumerate(fn.body) if assigns(n,'bcl_idx'))
    end=next(i for i,n in enumerate(fn.body[start:],start) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id=='bcl_audit' and isinstance(t.slice,ast.Constant) and t.slice.value=='bcl_gae_nonfinite' for t in n.targets))
    with np.load(slot/'authority_probe.npz',allow_pickle=False) as z:
        obs={k:jp.asarray(z[n]) for k,n in (('state','initial_obs'),('privileged_state','initial_privileged'))}
    n=128;h=32
    obs=jax.tree_util.tree_map(lambda x:jp.broadcast_to(x[jp.where(jp.arange(n)%3==1,4+jp.arange(n)%(12 if plan.get("redesign_b2") else 4),jp.arange(n)%4)[:,None]] if plan.get("redesign_b1") else x[jp.arange(n)%4,None],(n,h)+x.shape[1:]),obs)
    keys=('getup_b3_bridge_control','getup_b3_bilateral_control','getup_bcl_original_crouch_control','getup_bcl_deep_crouch_control','getup_b_nominal_control')
    extras={k:jp.broadcast_to((jp.arange(n)[:,None]%4==i).astype(jp.float32),(n,h)) if i<3 else jp.zeros((n,h),jp.float32) if i==3 else jp.broadcast_to((jp.arange(n)[:,None]%4==3).astype(jp.float32),(n,h)) for i,k in enumerate(keys)}
    if plan.get('redesign_b1'):
        # Separate original-crouch, near-crouch and nominal strata. Actual critic
        # sees retained reset observations; synthetic transitions, not rollouts.
        extras={k:jp.broadcast_to((jp.arange(n)[:,None]%3==i-2).astype(jp.float32),(n,h)) if i>=2 else jp.zeros((n,h),jp.float32) for i,k in enumerate(keys)}
    extras['truncation']=jp.zeros((n,h),jp.float32)
    discount=jp.ones((n,h),jp.float32).at[:64,15].set(0.)
    data=types.Transition(observation=obs,action=jp.zeros((n,h,29)),reward=jp.ones((n,h),jp.float32)*.01,discount=discount,next_observation=obs,extras={'state_extras':extras})
    cfg=plan['parent_config'];space=dict(jax=jax,jnp=jp,data=data,ppo_network=api['nets'],normalizer_params=parent[0],training_state=SimpleNamespace(params=parent[1]),ppo_losses=api['losses'],reward_scaling=cfg['reward_scaling'],gae_lambda=cfg.get('gae_lambda',.95),discounting=cfg['discounting'])
    exec(compile(ast.Module(body=fn.body[start:end+1],type_ignores=[]),'<exact generated GAE precheck>','exec'),space)
    audit=rt.numeric_json(np,jax.device_get(space['bcl_audit']))
    groups=('bridge','kneel','original_crouch','deep_crouch','nominal')
    need(audit['bcl_gae_nonfinite']==0 and sum(audit['bcl_'+g+'_rows'] for g in groups)==n*h and sum(audit['bcl_'+g+'_sample_rows'] for g in groups)==n*h and ((audit['bcl_bridge_rows']==audit['bcl_kneel_rows']==0 and all(audit['bcl_'+g+'_rows']>0 for g in ('original_crouch','deep_crouch','nominal'))) if plan.get('redesign_b1') else audit['bcl_deep_crouch_rows']==0),'GAE_PREFLIGHT')
    # Independent one-step terminal/no-terminal witness in pinned Brax GAE.
    def adv(terminal,boot):
        _,a=api['losses'].compute_gae(truncation=jp.zeros((1,1)),termination=jp.full((1,1),terminal),rewards=jp.full((1,1),.2),values=jp.full((1,1),.1),bootstrap_value=jp.full((1,),boot),lambda_=.95,discount=.98)
        return float(np.asarray(a)[0,0])
    ta,tb,ca,cb=adv(1.,1.),adv(1.,100.),adv(0.,1.),adv(0.,100.)
    need(abs(ta-.1)<1e-6 and abs(tb-ta)<1e-6 and cb>ca+1.,'R4_GAE_TERMINAL_BOOTSTRAP')
    return rt.record(slot/'gae_precheck.json',dict(accepted=True,scope='synthetic 128x32, exact generated audit, actual frozen critic',metrics=audit,zero_sgd=True,synthetic_true_terminals=64,terminal_bootstrap_verified=True,terminal_advantages=[ta,tb],continuing_advantages=[ca,cb]))

def lifecycle_native_check(rt,api,slot,plan,make_env,parent):
    import functools
    from brax.training import acting
    from . import terrain_recovery as tr
    jax,jp=api['jax'],api['jp'];n=128;h=256
    keys=jax.random.split(jax.random.PRNGKey(plan['train_seed']+1),n)
    mk=jax.random.split(jax.random.PRNGKey(plan['train_seed']+2),n)
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    results={};starts={}
    for label,enabled in (('reference',False),('failure',True)):
        env=make_env(bounded_nominal=True,training_lifecycle=enabled)
        rand=tr.slope_randomizer(jax,jp,api['registry'].get_domain_randomizer(api['ENV']),env._floor_geom_id,recovery=True)
        wrapped=rt.training_wrapper(api,plan,env,episode_length=1000,action_repeat=1,randomization_fn=functools.partial(rand,rng=mk))
        init=jax.jit(wrapped.reset)(keys);jax.block_until_ready(init)
        start=dict(qpos=np.asarray(init.data.qpos),ctrl=np.asarray(init.data.ctrl),obs=np.asarray(init.obs['state']),privileged=np.asarray(init.obs['privileged_state']),index=np.asarray(init.info['terrain_seed_index']),kneel=np.asarray(init.info['terrain_b_kneel']),bridge=np.asarray(init.info['terrain_b3_bridge']))
        need(np.any(start['bridge']) and np.any(start['kneel']&~start['bridge']) and np.any(~start['kneel']),'R4_NATIVE_STRATA')
        starts[label]=start
        fields=('truncation','terrain_valid','getup_bcl_bridge_failure_terminal','getup_bcl_kneel_failure_terminal','getup_success','getup_functional_handoff','getup_fatal','getup_timeout')
        def scan(state):
            def body(c,_):
                after,transition=acting.actor_step(wrapped,c,policy,jax.random.PRNGKey(0),extra_fields=fields)
                x=transition.extras['state_extras'];cut=(x['getup_bcl_bridge_failure_terminal']+x['getup_bcl_kneel_failure_terminal'])>0
                # AutoReset restores cached data/history; getup events remain terminal transition witnesses.
                row=dict(done=after.done,discount=transition.discount,reward=transition.reward,truncation=x['truncation'],valid=x['terrain_valid'],cut=cut,bridge_cut=x['getup_bcl_bridge_failure_terminal'],kneel_cut=x['getup_bcl_kneel_failure_terminal'],success=x['getup_success'],handoff=x['getup_functional_handoff'],fatal=x['getup_fatal'],timeout=x['getup_timeout'],tick=after.info['terrain_recovery_tick'],clock=after.info['steps'],pre_streak=c.info['terrain_bcl_stall_streak'],height=after.metrics['getup_pelvis_height'],support=(after.metrics['terrain_ground_normal_n']>=.5*after.metrics['terrain_bodyweight_n'])&(after.metrics['terrain_other_ground_n']<=.01*after.metrics['terrain_bodyweight_n'])&(after.metrics['terrain_other_ground_active']==0),streak=after.info['terrain_bcl_stall_streak'],bottom=after.info['terrain_bcl_stall_bottom'],qpos=after.data.qpos,obs=after.obs['state'],action=transition.action,reset_data=jp.all(after.data.qpos==state.data.qpos,axis=-1),reset_obs=jp.all(after.obs['state']==state.obs['state'],axis=-1),reset_privileged=jp.all(after.obs['privileged_state']==state.obs['privileged_state'],axis=-1))
                return after,row
            return jax.lax.scan(body,state,None,length=h)[1]
        results[label]={k:np.asarray(v) for k,v in jax.device_get(jax.jit(scan)(init)).items()}
        del env,wrapped,init;jax.clear_caches()
    need(all(np.array_equal(v,starts['reference'][k]) for k,v in starts['failure'].items()),'R4_NATIVE_MATCHED_RESET')
    a,b=results['reference'],results['failure'];cut=b['cut'];first=np.cumsum(cut,axis=0);before=(first==0);edge=cut&(first==1);through=before|edge
    need(all(np.isfinite(x).all() for arm in results.values() for x in arm.values()) and all(np.all(arm['valid']==1) for arm in results.values()),'R4_NATIVE_FINITE')
    need(not a['cut'].any() and b['bridge_cut'].sum()>0 and b['kneel_cut'].sum()>0,'R4_NATIVE_CUT_WITNESSES')
    need(np.all(b['pre_streak'][cut]==STALL_CONTROLS-1) and np.all(b['height'][cut]<.25) and not np.any(b['support'][cut]) and not np.any(cut[:,~starts['failure']['kneel']]),'R4_STALL_WITNESS')
    need(np.all(b['done'][cut]==1) and np.all(b['discount'][cut]==0) and np.all(b['truncation'][cut]==0) and not any(np.any(b[k][cut]) for k in ('success','handoff','fatal','timeout')),'R4_TERMINAL_SEMANTICS')
    need(all(np.all(b[k][cut]) for k in ('reset_data','reset_obs','reset_privileged')) and not any(np.any(b[k][cut]) for k in ('streak','bottom','tick')),'R4_CACHED_RESET')
    need(np.all(b['tick'][1:][cut[:-1]]==1) and np.all(b['clock'][1:][cut[:-1]]==1) and not np.any(b['cut'][1:]&cut[:-1]),'R4_POST_RESET_FIRST_CONTROL')
    need(np.array_equal(a['done'][before],b['done'][before]) and np.array_equal(a['truncation'][before],b['truncation'][before]) and np.array_equal(a['clock'][through],b['clock'][through]),'R4_PRE_CUT_CLOCK')
    for k,mask in (('reward',through),('action',through),('qpos',before),('obs',before)):
        need(np.allclose(a[k][mask],b[k][mask],rtol=0,atol=2e-6),'R4_PRE_CUT_PARITY_'+k)
    need(np.all(a['done'][edge]==0) and np.all(a['discount'][edge]==1),'R4_NEW_TERMINAL_ONLY')
    out=io.BytesIO();np.savez_compressed(out,**{label+'_'+k:v for label,arm in results.items() for k,v in arm.items()},**{'initial_'+k:v for k,v in starts['reference'].items()});pin=rt.write(slot/'lifecycle_trace.npz',out.getvalue())
    rt.record(slot/'lifecycle_check.json',dict(accepted=True,zero_sgd=True,lanes=n,horizon=h,dispatched_controls=2*n*h,bridge_cut=int(b['bridge_cut'].sum()),kneel_cut=int(b['kneel_cut'].sum()),reference_cut=0,matched_initial=True,pre_cut_parity=True,terminal_discount_zero=True,truncation_zero=True,autoreset_verified=True,trace=pin))

def main(slot,r1,r4,prior,mode):
    from . import terrain_runtime as rt
    import mujoco
    need(mujoco.__version__=='3.2.7','MUJOCO_VERSION')
    need(mode in ('check','run'),'MODE')
    if mode=='run':
        approval=(slot/'owner_approval.txt').read_text().strip()
        need(digest((slot/'development_plan.txt').read_bytes())==approval,'R2_OWNER_APPROVAL')
        claim=rt.STORAGE/('iarl_v1_stage_b_consolidated_r4_once_'+approval)
        need((claim/'result_directory.txt').read_text().strip()==str(slot) and (claim/'plan.txt').read_bytes()==(slot/'development_plan.txt').read_bytes(),'R2_CLAIM')
    rt.record(slot/'r4_lifecycle_admission.json',retained_r3_lifecycle(os.environ['BCL_R3_RUN']))
    decision,retained_trace,phase_report=retained_r2_run(os.environ['BCL_R2_RUN'])
    rt.record(slot/'r3_exploratory_admission.json',decision)
    rt.record(slot/'r2_opportunity_readback.json',phase_report)
    evidence=authenticate(r1,r4);rt.record(slot/'consolidation_receipt.json',evidence)
    rt.record(slot/'deep_decision.json',retained_deep_failure(prior))
    plan=rt.make_b4_plan();oldslot=rt.STORAGE/('iarl_v1_terrain_once_'+B4)
    historic=json.loads(rt.read_pinned(oldslot/'plan.json',dict(bytes=46659,sha256=B4)))
    need({k:v for k,v in historic.items() if k not in ('source','tree','launcher')}=={k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'HISTORICAL_PLAN_DRIFT')
    need(plan['recovery_parent']==plan['b2_retained_screening']['selected']['row'],'PARENT_BINDING')
    training=json.loads(rt.read_pinned(oldslot/'training.json',dict(bytes=19755,sha256='d9c91fb9288519ba3c21209a9f90c9d3630d24e2c8bc13b54f079a2b1f291a8b')))
    for row in training['checkpoints']:
        for k in ('policy','fullstate'):
            pin=row[k];need(Path(pin['name']).name==pin['name'],'CHECKPOINT_PATH');rt.read_pinned(oldslot/pin['name'],pin)
    rt.record(slot/'worker.json',dict(scope='STAGE_B_CONSOLIDATED_R4_'+mode.upper(),owner_approval=(slot/'owner_approval.txt').read_text().strip() if mode=='run' else None,zero_sgd_check=(mode=='check')))
    api=rt.prepare_native(plan);parent=rt.load_recovery_parent(api,plan)
    # Original eight retained bank poses, original R5 probe, existing historical B4 admission. No R1–R4 simulation repeated.
    plan=rt.b4_admission(api,slot,plan)
    admission=json.loads((slot/'b4_admission.json').read_bytes())
    bridge=rt.b3_read_bank(slot,plan,'bridge_train.json',admission['banks']['bridge_train.json'])
    deep=None  # authenticated R1 deep failure; never rebuild in R2
    if mode=='run':
        rt.write(slot/'authority_probe.npz',retained_trace)
    explore=True  # separate fixed R3 treatment; historical R2 gate remains false
    active=dict(plan,operation='STAGE_B_CONSOLIDATED_R4_DIRECT_PPO',train_seed=TRAIN_SEED,eval_seed=EVAL_SEED,policies=['B_R5','B_CONSOLIDATED_FINAL'],b_consolidated=True,b_consolidated_authority=explore,b_consolidated_failure=True,b_consolidated_deep=deep,b_training_mix=curriculum(deep is not None),b_smoke=dict(plan['b_smoke'],lanes=128),curriculum_stage='B_CONSOLIDATED_FIXED_INITIAL_MIX',b_consolidated_contract=dict(pilot_steps=PILOT,cap_steps=CAP,pilot_dev_episodes=32,pilot_dev_controls=19200,final_eval_episodes=96,authority_controls=0,retained_authority_controls=512,opportunity_observer=dict(height_lt=.25,consecutive_controls=10,physical_support_bw=.5,other_ground_bw=.01,termination_changed=False),failure_lifecycle=dict(training_only=True,stall_controls=STALL_CONTROLS,rise_m=RISE_M,reward_unchanged_on_cut=True,terminal_not_truncation=True),optional_deep=False,new_bank_attempts=0,scientific_promotion=False))
    need(active['task']['envs']==8192 and active['task']['unroll']==32 and active['task']['proposed_steps_per_stage']==CAP and active['expected_adam_updates']==800 and active['checkpoint_rollouts']==[5,10,15,20] and active['training_resets_per_eval']==0,'TRAIN_CONTRACT')
    rt.record(slot/'active_plan.json',active)
    if mode=='check':
        authority_probe(rt,api,slot,plan,bridge,parent,check_only=True)
        generated=rt.generated_ppo_source(api['raw'],api['add_fullstate_hooks'],recovery=True,resume_learning=True,kneel_learning=True,b3_support=True,consolidated=True)
        rt.write(slot/'terrain_brax_generated.py',generated.encode())
        bank=rt.b_mixed_bank(active,slot=slot)
        env_factory=rt.environment_factory(api,active,slot,'worker.json',fallen_bank=bank)
        rt.b_native_smoke(api,slot,active,env_factory,parent,generated)
        lifecycle_native_check(rt,api,slot,active,env_factory,parent)
        gae=gae_precheck(rt,api,slot,active,parent,generated)
        rt.record(slot/'worker_complete.json',dict(scope='R4_NATIVE_CHECK',lifecycle=rt.receipt(slot/'lifecycle_check.json'),authority=rt.receipt(slot/'authority_precheck.json'),smoke=rt.receipt(slot/'b_smoke.json'),gae=gae,training_steps=0,optimizer_updates=0,deep_attempts=0,training_not_called=True))
        print('STAGE_B_R4_NATIVE_CHECK_PASS ZERO_SGD',flush=True)
        return
    rt.train_recovery(api,slot,active)


def cp3_host_check(*,cpu_bridge=False,bridge_check=None):
    """Authenticate CP3 before the selected, isolated bridge check."""
    import tempfile
    from . import terrain_runtime as rt
    name='iarl_v1_b2_final_confirm_check_kjVVDLTY'
    pin='fc607ccc65e5f2af928e5652612e239adbe7689f63d7475d9256a11f962a76c1'
    files=['confirmation_plan.json','parent_review.json','complete.json',
           'pd_model_receipt.json','confirmation_evaluation.json']
    for folder,steps in [('selected_parent',3932160),('B1_PILOT',1310720)]:
        files.extend(f'{folder}/{key}_{steps:09d}.msgpack' for key in ('policy','fullstate'))
    a=archive_members(rt.STORAGE/(name+'.tar.gz'),pin,name,files)
    plan,parent,end,pd,ev=[json.loads(a[k]) for k in files[:5]]
    need(end['status']=='B2_CP3_CONFIRM_HOLD_REVIEW' and end['selected']==parent['selected']=='CP3'
         and not end['confirmation']['eligible'] and pd==parent['pd_model']
         and pd['model_sha256']==rt.tr.CP3_PD_SHA,'CP3_IDENTITY')
    checkpoints={'selected_parent':parent['checkpoint'],'B1_PILOT':plan['r4_b1_comparator']}
    for folder,row in checkpoints.items():
        need(row['exact_resume_supported'] is False,'CP3_SNAPSHOT')
        for k in ('policy','fullstate'):
            meta=row[k]
            raw=a[folder+'/'+meta['name']]
            need(len(raw)==meta['bytes'] and digest(raw)==meta['sha256'],'CP3_CHECKPOINT')
    if bridge_check is not None:
        need(not cpu_bridge and bridge_check in ('plan','check','ppo'),'CP3_MODE')
        base=rt.STORAGE/'iarl_v1_cp3_bridge_cXucdTYX'
        receipt=dict(bytes=517,sha256='9cb3eaff4697cc3f44321fa6b785f92ed1871a88caac4b4be5d143e9b20c5c8e')
        result=json.loads(rt.read_pinned(base/'complete.json',receipt))
        need(result['status']=='CP3_CPU_BRIDGE_ONLY_PASS' and
             json.loads(rt.read_pinned(base/'model.json',result['model']))==pd and
             json.loads(rt.read_pinned(base/'inputs.json',result['inputs']))['archive_sha256']==pin,'CP3_CPU_BINDING')
        banks=[rt.b3_read_bank(base,plan,k,result['banks'][k],cp3_pd=pd)
               for k in ('bridge_train.json','bridge_eval.json')]
        rt.b3_check_bank_overlap(np,plan,*banks)
        bank={k:np.concatenate([x[k] for x in banks]) for k in ('qpos','qvel','ctrl')}
        bank.update(posture=['kneel']*8,bridge_side=[0,1,0,1]*2,model_sha256=rt.tr.CP3_PD_SHA)
        row=parent['checkpoint']
        active={k:plan[k] for k in ('worker_jax_platforms','nvcc','brax_train_sha256','parent_config',
            'parent_reward','reset_penetration_limit_m','progressive','phase_commands','resume_learning',
            'objective_alignment','functional_handoff','kneel_learning','b2_mapping','b2_reward',
            'b2_wrist_authority','b3_support','b3_limit_guard','b3_transfer_guard','b_consolidated',
            'b_consolidated_authority','redesign_gain')}
        active.update(eval_seed=plan['eval_seed']+260318,redesign_model_sha256=rt.tr.CP3_PD_SHA,
                      recovery_check=dict(model_sha256=rt.tr.CP3_PD_SHA))
        need(active['redesign_gain']==2 and active['reset_penetration_limit_m']==.08 and
             active['b3_transfer_guard'] and active['b_consolidated_authority'],'CP3_SCOPE')
        spec=dict(scope='CP3_FROZEN_BRIDGE_LIFECYCLE_1',head=rt.git('rev-parse','HEAD'),
            archive_sha256=pin,model=rt.tr.CP3_PD_SHA,bank_receipt=receipt,policy=row['policy'],
            seed=active['eval_seed'],lanes=8,controls=16,episode_length=2,randomization=False,
            training_authorized=False,optimizer_updates=0,gpu_cap_mib=plan['sampled_gpu_mib_cap'])
        if bridge_check=='ppo':
            import importlib.util
            from m463_instrument_brax import _add_m470_fullstate_hooks
            head=rt.git('rev-parse','HEAD')
            need(rt.git('branch','--show-current')==rt.BRANCH and
                 not rt.git('status','--porcelain','--untracked-files=no'),'CP3_SOURCE')
            native='iarl_v1_cp3_native_e5f10639ef22ef1a73df58a4e225a6ee13fec78b'
            seal='76d4c31d725029fa948a979646a931ecfdd85efceecec3c409ef5200082b6220'
            parts=archive_members(rt.STORAGE/(native+'.tar.gz'),seal,native,
                ('complete.json','worker.json','b_smoke.json','gpu.json','reset.npz','controls.npz'))
            done,worker,smoke=[json.loads(parts[k+'.json']) for k in ('complete','worker','b_smoke')]
            need(worker==dict(spec,head=native.split('_')[-1]) and
                 done['status']=='CP3_NATIVE_BRIDGE_LIFECYCLE_PASS' and smoke['verified_autoresets']==8 and
                 smoke['controls']==16 and done['optimizer_updates']==0,'CP3_NATIVE_RECEIPT')
            for obj,key,k in ((done,'worker','worker.json'),(done,'smoke','b_smoke.json'),(done,'gpu','gpu.json'),
                              (smoke,'reset','reset.npz'),(smoke,'controls_trace','controls.npz')):
                need(obj[key]==dict(bytes=len(parts[k]),sha256=digest(parts[k])),'CP3_NATIVE_PIN')
            brax=Path(importlib.util.find_spec('brax').origin).parent/'training/agents/ppo/train.py'
            raw=brax.read_bytes()
            need(digest(raw)==plan['brax_train_sha256'],'CP3_BRAX')
            generated=rt.generated_ppo_source(raw,_add_m470_fullstate_hooks,recovery=True,
                resume_learning=True,kneel_learning=True,b3_support=True,consolidated=True,transfer=True)
            cases=[dict(label='bridge_heldout',bounded=True,mode='kneel',bank='bridge_eval.json',seed_group=53)]
            cases.extend(c for c in plan['a5_cases'] if c['mode']=='upright')
            need([(c['label'],c['angle']) for c in cases[1:]]==[('flat_retention',0),('uphill_retention',5),
                 ('downhill_retention',-5)],'CP3_GRADES')
            crouches={'asymmetric_left_heldout':'b2_left_eval.json','asymmetric_right_heldout':'b2_right_eval.json',
                      'near_crouch_heldout':'b1_eval.json','crouch_retention':'a_eval.json'}
            cases.extend(dict(c,bank=crouches[c['label']],seed=plan['eval_seed'])
                         for c in plan['a5_cases'] if c['mode']=='crouch')
            need(len(cases)==8 and set(plan['redesign_banks'])==set(crouches.values())|{'b2_train.json'}
                 and plan['redesign_model_sha256']==pd['pd_reference_model_sha256']
                 and plan['redesign_b2_handoff'],'CP3_TRANSFER_SOURCE')
            history=row['historical_steps']+row['new_training_steps']
            task=dict(plan['task'],schema='CP3_B3_R2_TRANSFER_PILOT',parent=row['policy']['name'],
                      policy_sha256=row['policy']['sha256'],fullstate_sha256=row['fullstate']['sha256'],
                      historical_steps=history,optimizer_policy='fresh Adam',proposed_rollouts_per_stage=5,
                      proposed_steps_per_stage=PILOT,slope_eval_deg=[0,5,-5])
            need([task[k] for k in ('envs','unroll','minibatch_lanes','minibatches','epochs',
                 'steps_per_rollout','updates_per_rollout')]==[8192,32,1024,8,5,262144,40],'CP3_TASK')
            active.update({k:plan[k] for k in ('b3_contract','b2_prior','b2_r3_evidence','gait_contract',
                'gait_cycle','b_smoke','eval_horizon','entropy_cost','sampled_gpu_mib_cap','deadline_seconds',
                'free_reserve_bytes','output_cap_bytes','log_cap_bytes','training_eval_envs')})
            active.update(schema=rt.CP3_SCHEMA,source=head,cp3_pd=pd,native_archive_sha256=seal,
                parent_archive_sha256=pin,recovery_parent=row,history_steps=history,task=task,
                cp3_bank_dir=str(base),b_retained=dict(banks=result['banks'],cpu_receipt=receipt),
                r4_generated_sha256=digest(generated.encode()),new_training_steps_cap=PILOT,expected_adam_updates=200,
                checkpoint_rollouts=[5],training_eval_count=2,training_resets_per_eval=0,train_seed=2603181,
                eval_seed=2603182,flat_seeded_probability=2/3,policies=['CP3','B3_R2_R5'],a5_cases=cases,
                recovery_modes=[c['mode'] for c in cases],balanced_bank_repeats=True,recovery_eval_repeats=16,
                eval_episodes=2*16*len(cases),eval_dispatched_controls_cap=2*16*len(cases)*plan['eval_horizon'],
                automatic_promotion=False,redesign_banks=plan['redesign_banks'],redesign_b2_handoff=True,
                cp3_transfer=dict(training_bank='b2_train.json',seeded_eighths=dict(bridge=4,asymmetric=2,near=1,crouch=1),
                    credit='training only, 3-control sustained record, B2 train rows 8:12 left and 12:16 right, fixed and live stance reach, lateral COM and slip, coordinated rise and rotation, load transfer, capsule clearance and landing',
                    caps=rt.tr.B3_CREDIT_CAPS,retreat_cap=rt.tr.B3_RETREAT_CAP,
                    retreat='three-control record of simultaneous COM and free foot retreat before landing',
                    previous_pilot='712c51012cc41d91c52a6729e64fa20e4ffbd0d500b87af0467c38f342e7a5dd'),
                b4_contract=dict({k:v for k,v in plan['b4_contract'].items() if 'probe' not in k and k!='required_anchored_controls'},shin_gap=True))
            prior=rt.STORAGE/name
            train=rt.b_mixed_bank(active,prior)
            seen={q.tobytes() for q in train['qpos']}
            need(len(seen)==20,'TRANSFER_TRAIN_UNIQUE')
            for key in crouches.values():
                held=rt.redesign_b1_bank(active,prior,key,4)
                need(not any(q.tobytes() in seen for q in held['qpos']),'TRANSFER_LEAK')
            return active
        print(rt.canonical(spec).decode(),flush=True)
        if bridge_check=='plan':return
        slot=Path(os.environ['CP3_CHECK_DIR']).resolve()
        need(slot.parent==rt.STORAGE and slot.name.startswith('iarl_v1_cp3_native_'),'CP3_OUTPUT')
        rt.record(slot/'worker.json',spec)
        from m462_ppo_warmstart_run import sample_gpu,GPUMonitor
        before=sample_gpu()
        need(before['total_mib']==12288 and '3060' in before['name'] and
             before['used_mib']<spec['gpu_cap_mib'],'CP3_GPU')
        monitor=GPUMonitor()
        try:
            with monitor:
                api=rt.prepare_native(active)
                policy=row['policy']['name']
                rt.write(slot/policy,a['selected_parent/'+policy])
                pair=rt.load_recovery_parent(api,active,row=row,slot=str(slot))
                make=rt.environment_factory(api,active,slot,'worker.json',fallen_bank=bank,cp3_pd=pd)
                rt.b_native_smoke(api,slot,active,make,pair,None,cp3_banks=banks)
        finally:
            usage=monitor.snapshot()
            rt.record(slot/'gpu.json',usage)
        need(usage['samples']>0 and not usage['sampler_errors'] and
             usage['peak_used_mib']<spec['gpu_cap_mib'],'CP3_GPU_SAMPLES')
        after=sample_gpu()
        need(after['used_mib']<spec['gpu_cap_mib'],'CP3_GPU_END')
        rt.record(slot/'complete.json',dict(status='CP3_NATIVE_BRIDGE_LIFECYCLE_PASS',gpu_before=before,
            gpu_after=after,gpu=rt.receipt(slot/'gpu.json'),smoke=rt.receipt(slot/'b_smoke.json'),worker=rt.receipt(slot/'worker.json'),
            optimizer_updates=0,new_training_steps=0,training_authorized=False))
        print('CP3_NATIVE_BRIDGE_LIFECYCLE_PASS ZERO_SGD',flush=True)
        return
    review=rt.b4_scientific_report(ev['rows'],plan)
    failed=[case+':'+gate for case,x in review['cases'].items() for gate,v in x['gates'].items() if not v]
    need(sorted(failed)==sorted(end['confirmation']['failed_science_gates']),'CP3_SCIENCE')
    for case,x in review['cases'].items():
        x['episode_means']={}
        for arm in plan['policies']:
            rows=[r for r in ev['rows'] if r['case']==case and r['policy']==arm]
            x['episode_means'][arm]={k:float(np.mean([r['b4_physical']['support_coverage']
                if k=='support_coverage' else r[k] for r in rows])) for k in ('support_coverage','mean_slip_mps')}
    c=json.loads(rt.read_pinned(Path(plan['b2_prior']['slot'])/'b_constraint_review.json',
                                plan['b2_r3_evidence']['constraint_pin']))
    names=c['joint_names']
    bounds=rt.cp3_bank_bounds(c,pd)
    if cpu_bridge:
        from types import SimpleNamespace
        need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
             and 'jax' not in sys.modules,'CP3_CPU_ONLY')
        nv=plan['nvcc']
        sys.path.insert(0,str(Path(nv['path']).parent))
        import nvcc_compat
        need(rt.receipt(nvcc_compat.__file__)=={k:nv[k] for k in ('bytes','sha256')},'NVCC_PIN')
        nvcc_compat.apply()
        import mujoco
        from mujoco_playground._src.locomotion.g1 import base
        from mujoco_playground._src.locomotion.g1.joystick import default_config
        cfg=default_config()
        need(mujoco.__version__=='3.2.7' and cfg.sim_dt==.002 and not cfg.restricted_joint_range,'CP3_CPU_CONFIG')
        scene=Path(base.consts.ROOT_PATH)/'xmls'/'scene_mjx_feetonly_flat_terrain.xml'
        original=mujoco.MjModel.from_xml_string(scene.read_text(),assets=base.get_assets())
        original.opt.timestep=cfg.sim_dt
        env=SimpleNamespace(xml_path=scene,mj_model=original)
        model=rt.tr.configure_recovery_contact(env,to_mjx=False,redesign_gain=2,cp3_pd=pd)
        contract=plan['b3_contract']
        need(contract['bank_attempt_cap']==384 and contract['bank_seeds']==[2602150,2602151],'CP3_BUDGET')
        slot=Path(os.environ['CP3_BANK_DIR']).resolve()
        need(slot.parent==rt.STORAGE and slot.name.startswith('iarl_v1_cp3_bridge_'),'CP3_OUTPUT')
        rt.record(slot/'model.json',model)
        rt.record(slot/'inputs.json',dict(head=rt.git('rev-parse','HEAD'),archive_sha256=pin,
            seeds=contract['bank_seeds'],cap_per_bank=384,model_sha256=model['model_sha256'],
            physics_dt=cfg.sim_dt,scope='CPU_BRIDGE_ONLY',training_authorized=False))
        pins={};banks={}
        for key,seed in zip(('bridge_train.json','bridge_eval.json'),contract['bank_seeds']):
            bank=rt.tr.build_crouch_bank(mujoco,env._mj_model,seed=seed,posture='bridge',
                model_sha256=model['model_sha256'],per_posture=4)
            pins[key]=rt.record(slot/key,{**bank,**{k:bank[k].tolist() for k in ('qpos','qvel','ctrl')}})
            banks[key]=rt.b3_read_bank(slot,plan,key,pins[key],cp3_pd=pd)
        rt.b3_check_bank_overlap(np,plan,banks['bridge_train.json'],banks['bridge_eval.json'])
        rt.record(slot/'complete.json',dict(status='CP3_CPU_BRIDGE_ONLY_PASS',banks=pins,
            model=rt.receipt(slot/'model.json'),inputs=rt.receipt(slot/'inputs.json'),
            native_admission=False,optimizer_updates=0))
        print('CP3_CPU_BRIDGE_ONLY_PASS',flush=True)
        return
    b=plan['b3_retained_banks']
    banks={}
    for split in ('train','eval'):
        key='bridge_'+split+'.json'
        banks[key]=rt.b3_read_bank(Path(b['slot']),plan,key,b['banks'][key])
        key='kneel_'+split+'.json'
        banks[key]=rt.b_bank(plan,key)
    rt.b3_check_bank_overlap(np,plan,banks['bridge_train.json'],banks['bridge_eval.json'])
    results={}
    for key,bank in banks.items():
        need(bank['model_sha256']==rt.RECOVERY_PRIOR_MODEL and bank['physical_settle'] is True
             and bank['posture']==['kneel']*4,'CP3_BANK')
        margin=plan['b3_contract']['bank_static_target_margin_rad'] if key.startswith('bridge') else .05
        results[key]=rt.b3_bank_margins(bank,names,*bounds,margin)
        for row in results[key]:
            if 'bridge_side' in bank:row['bridge_side']=bank['bridge_side'][row['index']]
    rejected=sum(bool(r['violations']) for rows in results.values() for r in rows)
    slot=Path(tempfile.mkdtemp(dir=rt.STORAGE,prefix='iarl_v1_cp3_host_'))
    rt.record(slot/'cp3_host.json',dict(scope='STATIC_BOUNDS_ONLY',head=rt.git('rev-parse','HEAD'),
        source={f.name:digest(f.read_bytes()) for f in map(Path,(__file__,rt.__file__))},
        archive_sha256=pin,checkpoints=checkpoints,science=review,failed=failed,
        origin_model=rt.RECOVERY_PRIOR_MODEL,destination_model=pd['model_sha256'],
        bank_pins={k:(b['banks'] if k.startswith('bridge') else plan['b_retained']['pins'])[k] for k in banks},
        banks=results,rejected=rejected,physical_admission=False,training_authorized=False,optimizer_updates=0))
    print('CP3_HOST_DIR='+str(slot),flush=True)
    need(not rejected,'CP3_BANK_LIMITS')

# Diagnostic only. The recorded pose-3 direction is left-stance canonical;
# mirrored roll/yaw signs follow the actual model axes, checked before native.
R3_ARMS=('stochastic','attenuated','toward','away','stochastic_shadow','toward_shadow')
R3_MIRROR=(1,-1,-1,1,1,-1,1,-1,-1,1,1,-1,-1,-1,1)
R3_PERMUTE=(6,7,8,9,10,11,0,1,2,3,4,5,12,13,14)
R3_PRIOR='b3_directional_r2_f923c41f36fcea3d88f7e1d0fe379af02976cdf7e98b46d8c6ec25f3c6cec0e9'
R3_PRIOR_PINS={
    'plan.json':dict(bytes=1004,sha256=R3_PRIOR.rsplit('_',1)[1]),
    'complete.json':dict(bytes=438,sha256='3c64bb9d1e688f0fb8001fa2b06f773abd8391bb99fa38cd56edabbcba347faf'),
    'directional_report.json':dict(bytes=39275,sha256='5da63eba22714d5f3a94bd7cb0516c39a83130fbac3c24f4e00c040e22484a60'),
    'directional_trace.npz':dict(bytes=3138666,sha256='dfc683417800409ae91942cf8acae6fb795d07ad7ef52af83115c95508045f76')}


def directional_action(xp,actor,template,t,arm):
    """Four bounded symmetric action-space treatments; arms stay untouched.
    Only the first 15 leg/waist controls during t=1..23 (zero-based).
    The signed pair is symmetric around the attenuated actor, not around
    an already saturated tanh draw. No new training controller.
    """
    if arm in ('stochastic','stochastic_shadow'):return actor
    sign={'attenuated':0.,'toward':1.,'away':-1.,'toward_shadow':1.}[arm]
    weight=.5*xp.clip(xp.minimum(t/4.,(24.-t)/6.),0.,1.)
    legs=(1.-weight)*actor[...,:15]+sign*weight*template
    return xp.concatenate((legs,actor[...,15:]),axis=-1)


R4_ARMS=('stochastic','attenuated','sagittal','sagittal_reverse','lateral','lateral_reverse','coupled','coupled_reverse')
R4_PRIOR='b3_directional_r3_a61d35cf16fc2db5b56e5d758008c4b41b39c3da7f5bf4a07b578d7083b098e9'
R4_PRIOR_PINS={
    'plan.json':dict(bytes=2237,sha256=R4_PRIOR.rsplit('_',1)[1]),
    'directional_trace.npz':dict(bytes=8333676,sha256='c746cd2d5f81874cdb50372df78d2daa04b771c74ae1af8533108d0e8b08b80c'),
    'directional_reset.npz':dict(bytes=59195,sha256='8fe92e979457c77d5680ef3d3b11d7107dffac4f9085bf7d5a409ed4986ff857'),
    'fork.json':dict(bytes=48167,sha256='498258fa729db3ef66e41b24b51f22e93db6c2ba3416ef8185a473ebc5d75ba6'),
    'console.log':dict(bytes=4359,sha256='216b0de0c4347407abcc748ae2d31ced5e6cc0c317c954299f8d90d86d366e81')}


def steering_templates(jac,relative,plant,*,enabled=None):
    """Bounded initial-pose directions; two constrained local DLS solves.

    jac: horizontal displacement in initial stance frame per joint radian,
    with foot frame fixed. Pure kinematic hypothesis, not dynamic authority.
    Sagittal and lateral use disjoint stance/waist masks, not free-leg or arm
    commands. Same attenuation mask and unit L2 perturbation for comparisons.
    """
    jac=np.asarray(jac,np.float64);relative=np.asarray(relative,np.float64);plant=np.asarray(plant)
    n=len(plant)
    need(jac.shape==(n,2,15) and relative.shape==(n,2) and np.isfinite(jac).all()
         and np.isfinite(relative).all() and np.isin(plant,[0,1]).all(),'R4_JACOBIAN')
    enabled=np.ones(n,bool) if enabled is None else np.asarray(enabled,bool)
    need(enabled.shape==(n,),'R4_ENABLED')
    bank=np.zeros((len(R4_ARMS),n,15),np.float32);mask=np.zeros((n,15),bool)
    for i,p in enumerate(plant):
        if not enabled[i]:continue
        # G1 order: hip pitch/roll/yaw, knee, ankle pitch/roll; waist yaw/roll/pitch.
        sag=np.array([6*p,6*p+3,6*p+4,14]);lat=np.array([6*p+1,6*p+5,13])
        mask[i,np.r_[sag,lat]]=True
        for axis,idx,pos in ((0,sag,2),(1,lat,4)):
            j=jac[i][:,idx];goal=np.zeros(2);goal[axis]=-np.sign(relative[i,axis])
            # Regularize in metres/radian. Suppress cross-axis motion, but
            # require native response rather than labeling the FK prediction causal.
            d=j.T@np.linalg.solve(j@j.T+.03**2*np.eye(2),goal)
            norm=np.linalg.norm(d)
            if norm>1e-10:bank[pos,i,idx]=(d/norm).astype(np.float32)
            bank[pos+1,i]=-bank[pos,i]
        d=bank[2,i]+bank[4,i];norm=np.linalg.norm(d)
        if norm>1e-10:bank[6,i]=d/norm
        bank[7,i]=-bank[6,i]
    return bank,mask


def steering_action(xp,actor,template,mask,t,arm):
    """Identical pulse envelope; reverse sign about common attenuation."""
    weight=.5*xp.clip(xp.minimum(t/4.,(24.-t)/6.),0.,1.)
    w=weight*mask*(arm!=0)
    legs=(1.-w)*actor[...,:15]+w*template
    return xp.concatenate((legs,actor[...,15:]),axis=-1)


def steering_report(arrays, out, mask, technical_faults, horizon, spec):
    """R4 readback only. A witness supports review, never optimizer authority."""
    poses=arrays['initial_seed_index']-15;plant=arrays['initial_plant'];n=len(poses)
    jac=arrays['initial_steering_jac'];relative=arrays['initial_steering_relative']
    templates,selected=steering_templates(jac,relative,plant,enabled=poses!=1)
    need(np.array_equal(templates,arrays['initial_steering_templates'])
         and np.array_equal(selected,arrays['initial_steering_mask']),'R4_TEMPLATE_BINDING')
    basis=arrays['initial_steering_basis'];origin=arrays['initial_steering_origin']
    need(basis.shape==(n,2,2) and origin.shape==(n,2)
         and np.allclose(basis@basis.transpose(0,2,1),np.eye(2),atol=2e-6,rtol=0),'R4_FRAME')
    field=lambda k,key:arrays[k+'_'+key]
    need(np.allclose(relative,np.einsum('ni,nij->nj',arrays['initial_steering_com']-origin,basis),atol=1e-7,rtol=0),'R4_RELATIVE_BINDING')
    gains={};loads={};rates={};null_errors={};gae_errors={}
    cfg=spec['gae_config'];discount=np.float32(cfg['discounting']);lam=np.float32(cfg['gae_lambda']);scale=np.float32(cfg['reward_scaling'])
    for ai,k in enumerate(R4_ARMS):
        live=field(k,'live');actor=field(k,'actor_action');action=field(k,'action')
        exp=np.stack([steering_action(np,actor[t],templates[ai],selected,t,ai) for t in range(horizon)])
        need(np.allclose(action[live],exp[live],atol=3e-7,rtol=0) and np.max(np.abs(action[live]))<=1.000001
             and np.array_equal(action[24:][live[24:]],actor[24:][live[24:]]),'R4_ACTION_BINDING')
        need(np.allclose(field(k,'target')[0],arrays['initial_anchor'],atol=1e-6,rtol=0)
             and np.allclose(actor[0],field('stochastic','actor_action')[0],atol=1e-6,rtol=0)
             and np.allclose(field(k,'actor_raw_action')[0],field('stochastic','actor_raw_action')[0],atol=1e-6,rtol=0),'R4_COMMON_DRAW')
        # Same-frame distances to fixed and live stance: slip cannot alone earn progress.
        com=field(k,'com');stance=field(k,'foot_xyz')[:,np.arange(n),plant,:2]
        fixed=np.einsum('tni,nij->tnj',com-origin,basis)
        moving=np.einsum('tni,nij->tnj',com-stance,basis)
        g=np.abs(relative)-np.maximum(np.abs(fixed),np.abs(moving))
        gains[k]=g
        # Independent readback of the pinned Brax vs/advantage recurrence.
        # Truncation is already verified absent, true terminal masks bootstrap.
        adv=field(k,'advantage');recalc=np.zeros_like(adv)
        for i in range(n):
            end=int(live[:,i].sum())
            for start in range(0,end,32):
                stop=min(start+32,end);sl=slice(start,stop)
                v=field(k,'value')[sl,i];boot=field(k,'next_value')[stop-1,i]
                r=scale*field(k,'reward')[sl,i];not_done=1.-field(k,'done')[sl,i]
                delta=r+discount*not_done*np.concatenate((v[1:],np.asarray([boot],dtype=v.dtype)))-v
                vs=np.zeros_like(v);carry=np.float32(0.)
                for t in range(len(v)-1,-1,-1):
                    carry=delta[t]+discount*lam*not_done[t]*carry
                    vs[t]=v[t]+carry
                recalc[sl,i]=r+discount*not_done*np.concatenate((vs[1:],np.asarray([boot],dtype=v.dtype)))-v
        gae_errors[k]=float(np.max(np.abs(recalc[live]-adv[live])))
        need(gae_errors[k]<=2e-6,'R4_GAE_READBACK')
        rate=np.zeros_like(g);rate[1:]=(g[1:]-g[:-1])/.02;rates[k]=rate
        loads[k]=(field(k,'feet')[:,np.arange(n),plant]/field(k,'bw'),
                  field(k,'shins')[:,np.arange(n),1-plant]/field(k,'bw'))
    # Pose1 is intentionally unchanged in every arm; the replicated lanes
    # serve as a within-executable numerical null, not extra treatment.
    p1=poses==1
    for k in R4_ARMS[1:]:
        data={}
        for key in ('action','com','qpos','qvel'):
            data[key]=float(np.max(np.abs(field(k,key)[:,p1]-field('stochastic',key)[:,p1])))
        null_errors[k]=data
    null_ok=all(e['action']<=.01 and e['com']<=.001 for e in null_errors.values())
    def streak(x):return np.concatenate((np.zeros((2,n),bool),x[2:]&x[1:-1]&x[:-2]),axis=0)
    base='stochastic';control='attenuated';rows=[];timing={};directional={}
    for pos,neg,axes in (('sagittal','sagittal_reverse',(0,)),('lateral','lateral_reverse',(1,)),('coupled','coupled_reverse',(0,1))):
        pref=np.logical_and.accumulate(mask[pos]&mask[neg]&mask[base]&mask[control],axis=0)
        early=pref.copy()
        for axis in axes:
            early&=(gains[pos][:,:,axis]>=.001)
            for k in (neg,control,base):
                early&=gains[pos][:,:,axis]>=gains[k][:,:,axis]+.001
        # Do not let better sagittal/lateral motion conceal worsening transfer.
        two_feet=(np.min(field(pos,'feet'),axis=-1)>.01*field(pos,'bw'))&(np.sum(field(pos,'shins'),axis=-1)<=.01*field(pos,'bw'))
        for k in (base,control):
            early&=two_feet|((loads[pos][0]>=loads[k][0]-.02)&(loads[pos][1]<=loads[k][1]+.02))
        early&=two_feet|((loads[pos][0]>=loads[base][0][0]-.02)&(loads[pos][1]<=loads[base][1][0]+.02))
        early[:7]=False;early[24:]=False;ee=streak(early)
        cont=np.logical_and.accumulate(mask[pos]&mask[base],axis=0)
        later=cont&(field(pos,'com_gain')>=.001)&(field(pos,'foot_gain')>=.001)&(field(pos,'com_gain')>=field(base,'com_gain')+.001)
        for axis in axes:later&=gains[pos][:,:,axis]>=.001
        later&=two_feet|((loads[pos][0]>=loads[base][0]-.02)&(loads[pos][1]<=loads[base][1]+.02))
        later[:24]=False;later[48:]=False;ll=streak(later)
        for i in range(n):
            common=cont[:,i]
            # Actual dispatched target response along prescribed joint direction;
            # clipping/PD lag may erase the intended intervention.
            delta=field(pos,'target')[7:24,i,:15]-field(neg,'target')[7:24,i,:15]
            projection=delta@templates[R4_ARMS.index(pos),i]
            paired=pref[7:24,i]
            realized=float(np.mean(projection[paired])) if paired.any() else 0.
            margin=float(np.sum((field(pos,'reward')-field(base,'reward'))[common,i]))
            bad=bool(out[pos][i]['fatal']>out[base][i]['fatal'] or
                     out[pos][i]['terminal']>out[base][i]['terminal'] or
                     np.max(field(pos,'joint_excess')[field(pos,'live')[:,i],i])>np.max(field(base,'joint_excess')[field(base,'live')[:,i],i])+.005 or
                     out[pos][i]['supported_clean']+5<out[base][i]['supported_clean'])
            row=dict(arm=pos,lane=i,pose=int(poses[i]),early_rows=int(ee[:,i].sum()),
                continuation_rows=int(ll[:,i].sum()),matched_clean_prefix=int(common.sum()),
                signed_target_response_rad=realized,reward_margin=margin,
                positive_adv_rows=int(np.sum(ll[:,i]&(field(pos,'advantage')[:,i]>0))),regression=bad)
            rows.append(row)
    # All arms and poses reported without best-arm/time selection.
    for k in R4_ARMS:
        timing[k]={}
        for p in range(1,5):
            m=poses==p;timing[k][str(p)]=[]
            for tick in (8,15,24,32,45,64,96):
                if tick>horizon:continue
                t=tick-1;a=m&field(k,'live')[t];entry=dict(control=tick,live=int(a.sum()),clean=int((mask[k][t]&m).sum()))
                if a.any():entry.update(axis_gain_m=np.median(gains[k][t,a],axis=0).tolist(),
                    axis_closing_mps=np.median(rates[k][t,a],axis=0).tolist(),
                    com_gain_m=float(np.median(field(k,'com_gain')[t,a])),foot_gain_m=float(np.median(field(k,'foot_gain')[t,a])),
                    stance_bw=float(np.median(loads[k][0][t,a])),free_shin_bw=float(np.median(loads[k][1][t,a])),
                    height_m=float(np.median(field(k,'height')[t,a])),slip=float(np.median(field(k,'slip')[t,a])))
                timing[k][str(p)].append(entry)
    for k in ('sagittal','lateral','coupled'):
        directional[k]={str(p):dict(early_lanes=sum(r['early_rows']>0 for r in rows if r['arm']==k and r['pose']==p),
            continuation_lanes=sum(bool(r['early_rows'] and r['continuation_rows']) for r in rows if r['arm']==k and r['pose']==p),
            regressions=sum(r['regression'] for r in rows if r['arm']==k and r['pose']==p)) for p in range(1,5)}
    # Pose1 remains a separate dynamic-start attribution, never a hidden exclusion.
    limits=arrays['initial_joint_limits'];joint_names=arrays['initial_joint_names'];joint_rows=[]
    limited=arrays['initial_joint_limited']
    need(limits.shape==(29,2) and joint_names.shape==(29,) and limited.shape==(29,),'R4_JOINT_METADATA')
    for i in np.flatnonzero(poses==1):
        q=field(base,'qpos')[:,i,7:];ex=np.where(limited,np.maximum(np.maximum(limits[:,0]-q,q-limits[:,1]),0.),0.)
        need(np.allclose(ex.max(axis=-1)[field(base,'live')[:,i]],field(base,'joint_excess')[field(base,'live')[:,i],i],atol=2e-6,rtol=0),'R4_JOINT_RECONCILIATION')
        ticks=np.flatnonzero(field(base,'live')[:,i]&(field(base,'joint_excess')[:,i]>1e-6))
        if len(ticks):
            t=int(ticks[0]);j=int(np.argmax(ex[t]))
            joint_rows.append(dict(lane=int(i),first_control=t+1,joint=str(joint_names[j]),excess_rad=float(ex[t,j]),
                qpos_rad=float(q[t,j]),qvel_rad_s=float(field(base,'qvel')[t,i,6+j]),
                target_rad=float(field(base,'target')[t,i,j]),actuator_force=float(field(base,'actuator_force')[t,i,j])))
        else:joint_rows.append(dict(lane=int(i),first_control=None))
    # Prespecified coupled candidate only (avoid post-hoc best arm promotion).
    useful=[r for r in rows if r['arm']=='coupled' and r['pose'] in (2,4) and r['early_rows'] and
            r['continuation_rows'] and r['signed_target_response_rad']>1e-4 and not r['regression']]
    candidate=[r for r in rows if r['arm']=='coupled']
    # At least two witnesses on the targeted poses and no new fatal/terminal,
    # material state excess or meaningful support loss on any lane.
    stable=not any(r['regression'] for r in candidate if r['pose']!=1)
    recommended='HOLD_ROOTCAUSE_REVIEW' if null_ok else 'HOLD_NULL_REPLAY'
    if null_ok and not technical_faults and stable and len(useful)>=2:
        recommended='REVIEW_PPO_ADMISSION' if sum(r['reward_margin']>0 and r['positive_adv_rows']>0 for r in useful)>=2 else 'HOLD_OBJECTIVE_ALIGNMENT'
    return dict(arms=out,matched=rows,per_direction=directional,timing=timing,pose1_joint_attribution=joint_rows,
        recommended=recommended,technical_fault_arm_lanes=technical_faults,useful_coupled_lanes=len(useful),
        unchanged_pose1_null_max_abs=null_errors,unchanged_pose1_null_valid=null_ok,gae_max_abs=gae_errors,
        shadow_scope='none: production reward only; no reward variant is admissible on separately integrated physics',
        scientific_acceptance=False,optimizer_updates=0,training_authorized=False)


def directional_report(arrays, *, horizon=96, spec=None, retain_shadow_stop=False):
    """Cold readback; optional forensic output after shadow failure, never admission.

    Default native strict checks are unchanged. The forensic path keeps the
    measured base-arm results, but invalidates every shadow contrast and
    returns HOLD even if the base-arm physical witness would pass.
    """
    poses=np.asarray(arrays['initial_seed_index'])-15
    n=len(poses)
    need(n==16 and np.array_equal(np.bincount(poses,minlength=5),[0,4,4,4,4]),'DIRECTION_POSES')
    from .terrain_recovery import B3_CREDIT_CAPS, B3_RETREAT_CAP
    out={};mask={};direction={};advantages={};technical_faults=0
    r4=spec is not None and spec.get('schema')=='B3_DIRECTIONAL_R4_NATIVE_CHECK_1'
    arms=R4_ARMS if r4 else R3_ARMS if spec is not None else ('deterministic','stochastic','hold')
    for arm in arms:
        z={k[len(arm)+1:]:np.asarray(v) for k,v in arrays.items() if k.startswith(arm+'_')
           and not any(k.startswith(other+'_') for other in arms if other.startswith(arm+'_'))}
        live=z['live'].astype(bool)
        need(live.shape==(horizon,n) and np.all(live[0]) and not np.any(live[1:]&~live[:-1]),'DIRECTION_LIVE')
        need(all(v.shape[:2]==live.shape and np.isfinite(v[live]).all() for v in z.values()),'DIRECTION_FINITE')
        expected=live[:-1]&z['valid'][:-1].astype(bool)&(z['done'][:-1]==0)
        need(np.array_equal(live[1:],expected) and np.all(z['clock'][live]==np.broadcast_to(np.arange(1,horizon+1)[:,None],live.shape)[live])
             and np.all(z['truncation'][live]==0),'DIRECTION_CLOCK')
        technical_faults+=int(np.sum(np.any(live&((z['valid']!=1)|(z['protocol']!=0)|(z['ctrl_excess']>1e-6)),axis=0)))
        need(np.all(z['bw'][live]>0) and np.all(z['feet'][live]>=0) and np.all(z['shins'][live]>=0)
             and np.all(z['other'][live]>=0) and np.all(np.isin(z['other_active'][live],[0,1])),'DIRECTION_LOADS')
        support=(np.sum(z['feet']+z['shins'],-1)>=.5*z['bw'])&(z['other']<=.01*z['bw'])&(z['other_active']==0)
        clean=live&support&(z['valid']==1)&(z['protocol']==0)&(z['ctrl_excess']<=1e-6)&(z['joint_excess']<=1e-6)&(z['fatal']==0)&(z['done']==0)
        # Start-normalized task-space gains. 1 mm is an exploratory resolution,
        # not a robot mastery or safety threshold. Three adjacent controls.
        progress=clean&(z['com_gain']>=.001)&(z['foot_gain']>=.001)
        streak=np.zeros_like(progress)
        streak[2:]=progress[2:]&progress[1:-1]&progress[:-2]
        mask[arm]=clean;direction[arm]=streak
        if arm!='hold':
            need('advantage' in z and np.isfinite(z['advantage'][live]).all(),'DIRECTION_GAE')
            advantages[arm]=z['advantage']
        need(np.all(z['bonus'][live]>=-1e-8) and np.all(z['cost'][live]>=-1e-8),'DIRECTION_REWARD_SIGN')
        parts=z['parts']
        need(parts.shape==live.shape+(len(B3_CREDIT_CAPS),) and np.all(parts[live]>=-1e-8)
             and np.allclose(np.sum(parts,axis=-1)[live],z['bonus'][live],atol=1e-7,rtol=0)
             and np.all(np.sum(np.where(live[...,None],parts,0),axis=0)<=np.asarray(tuple(B3_CREDIT_CAPS.values()))+1e-5)
             and np.all(np.sum(np.where(live,z['cost'],0),axis=0)<=B3_RETREAT_CAP+1e-5),'DIRECTION_REWARD_CAP')
        rows=[]
        for i in range(n):
            a=live[:,i];c=clean[:,i];d=streak[:,i]
            entry=dict(lane=i,pose=int(poses[i]),active=int(a.sum()),supported_clean=int(c.sum()),
                support_coverage=float(c.sum()/horizon),fatal=int(np.sum(a&(z['fatal'][:,i]!=0))),
                invalid_rows=int(np.sum(a&(z['valid'][:,i]!=1))),protocol_fault_rows=int(np.sum(a&(z['protocol'][:,i]!=0))),
                max_ctrl_excess=float(np.max(z['ctrl_excess'][a,i])),
                terminal=int(np.sum(a&(z['done'][:,i]!=0))),joint_excess_rows=int(np.sum(a&(z['joint_excess'][:,i]>1e-6))),
                first_support_loss=next((int(t)+1 for t in np.flatnonzero(a&~support[:,i])),None),
                direction_streak_rows=int(d.sum()),max_com_gain_m=float(np.max(z['com_gain'][a,i])),
                max_foot_gain_m=float(np.max(z['foot_gain'][a,i])),
                reward=float(np.sum(z['reward'][a,i])),bonus=float(np.sum(z['bonus'][a,i])),
                retreat=float(np.sum(z['cost'][a,i])),
                signed_per_clean_control=float(np.sum((z['bonus']-z['cost'])[c,i])/c.sum()) if c.any() else None,
                clean_reward_mean=float(np.mean(z['reward'][c,i])) if c.any() else None,
                clean_positive_bonus=float(np.sum(z['bonus'][c,i])),clean_retreat_cost=float(np.sum(z['cost'][c,i])))
            if arm!='hold':
                adv=advantages[arm][:,i]
                entry.update(raw_adv_mean=float(np.mean(adv[a])),positive_adv_rows=int(np.sum(a&(adv>0))),
                             directional_positive_adv_rows=int(np.sum(d&(adv>0))))
            rows.append(entry)
        out[arm]=rows
    if r4:return steering_report(arrays,out,mask,technical_faults,horizon,spec)
    if spec is not None:
        # Reconcile raw action vs actually dispatched action, including
        # one-control anchor and complete removal of the probe after t=24.
        template=np.asarray(spec['reference_action'],np.float32)
        plant=np.asarray(arrays['initial_plant'])
        need(template.shape==(15,) and np.all(np.abs(template)<=1) and
             np.array_equal(plant,np.repeat([0,1,0,1],4)),'R3_REFERENCE')
        target=np.where(plant[:,None]==0,template,template[list(R3_PERMUTE)]*np.asarray(R3_MIRROR,np.float32))
        for arm in arms:
            z=lambda k:arrays[arm+'_'+k]
            expected=np.stack([directional_action(np,z('actor_action')[t],target,t,arm) for t in range(horizon)])
            need(np.allclose(z('action')[z('live')],expected[z('live')],atol=2e-7,rtol=0)
                 and np.max(np.abs(z('action')[z('live')]))<=1.000001,'R3_ACTION_BINDING')
            need(np.allclose(z('target')[0],arrays['initial_anchor'],atol=1e-6,rtol=0),'R3_ANCHOR')
        # Reward-only shadow is a same-action physical trajectory, not
        # extra policy learning or a changed state/observation treatment.
        parity={};shadow_failures=[]
        for base,shadow in (('stochastic','stochastic_shadow'),('toward','toward_shadow')):
            errors={}
            for key in ('live','valid','clock','done','fatal','protocol','action','actor_action','qpos','qvel',
                        'target','com','feet','shins','foot_xyz','joint_excess','ctrl_excess','actuator_force',
                        'value','next_value','bonus','parts','legacy_reward','stand_delta','joint_penalty'):
                x,y=arrays[base+'_'+key],arrays[shadow+'_'+key]
                # Discrete flags exact; floating replay tolerances well
                # below the diagnostic 1 mm and .02 BW resolutions.
                tol={'qvel':1e-5,'feet':1e-3,'shins':1e-3,'actuator_force':1e-4,
                     'value':1e-5,'next_value':1e-5}.get(key,1e-6)
                if key in ('live','valid','clock','done','fatal','protocol'):tol=0.
                errors[key]=float(np.max(np.abs(x.astype(np.float64)-y.astype(np.float64))))
                if errors[key]>tol:
                    if not retain_shadow_stop:need(False,'R3_SHADOW_PHYSICS_'+key)
                    shadow_failures.append(dict(arm=shadow,field=key,max_abs=errors[key],tolerance=tol))
            parity[shadow]=errors
            z=lambda k:arrays[base+'_'+k];ss=lambda k:arrays[shadow+'_'+k]
            reward_ok=(np.allclose(z('reward')-ss('reward'),ss('cost')-z('cost'),atol=2e-6,rtol=0)
                 and np.all(np.cumsum(ss('cost'),axis=0)+1e-7>=np.cumsum(z('cost'),axis=0)))
            if not reward_ok:
                if not retain_shadow_stop:need(False,'R3_SHADOW_REWARD')
                shadow_failures.append(dict(arm=shadow,field='reward_reconciliation'))
        shadow_valid=not shadow_failures
        base='stochastic';candidate='toward';controls=(base,'attenuated','away')
        pref=np.logical_and.accumulate(np.logical_and.reduce([mask[k] for k in (*controls,candidate)]),axis=0)
        def field(k,key):return arrays[k+'_'+key]
        def load(k,key,side):return field(k,key)[:,np.arange(n),side]/field(k,'bw')
        cg=field(candidate,'com_gain');fg=field(candidate,'foot_gain')
        stance=load(candidate,'feet',plant);shin=load(candidate,'shins',1-plant)
        # Early COM-first witness: no requirement to rise or move the
        # free foot simultaneously; require maintained stance/shin loads.
        early=pref&(cg>=.001)
        for k in controls:
            early&=(cg>=field(k,'com_gain')+.001)&(stance>=load(k,'feet',plant)-.02)&(shin<=load(k,'shins',1-plant)+.02)
        early[:7]=False;early[24:]=False
        streak=lambda x:np.concatenate((np.zeros((2,n),bool),x[2:]&x[1:-1]&x[:-2]),axis=0)
        # After pulse, compare continuation vs unmodified Actor on a
        # common clean prefix, independently of the other counterfactuals.
        cont=np.logical_and.accumulate(mask[candidate]&mask[base],axis=0)
        later=cont&(cg>=.001)&(fg>=.001)&(cg>=field(base,'com_gain')+.001)&(fg>=field(base,'foot_gain')+.001)
        later&=(stance>=load(base,'feet',plant)-.02)&(shin<=load(base,'shins',1-plant)+.02)
        later[:24]=False;later[48:]=False
        ee,ll=streak(early),streak(later)
        rows=[]
        for i in range(n):
            common=cont[:,i]
            def margin(a,b,key):return float(np.sum((field(a,key)-field(b,key))[common,i]))
            # Match the complete common opportunity, not only successful rows.
            row=dict(lane=i,pose=int(poses[i]),early_witness_rows=int(ee[:,i].sum()),
                     continuation_rows=int(ll[:,i].sum()),matched_clean_prefix=int(common.sum()),
                     reward_margin=margin(candidate,base,'reward'),
                     shadow_reward_margin=margin('toward_shadow','stochastic_shadow','reward') if shadow_valid else None,
                     legacy_margin=margin(candidate,base,'legacy_reward'),stand_margin=margin(candidate,base,'stand_delta'),
                     shadow_cost_delta_base=margin('stochastic_shadow',base,'cost') if shadow_valid else None,
                     shadow_cost_delta_toward=margin('toward_shadow',candidate,'cost') if shadow_valid else None,
                     bonus_margin=margin(candidate,base,'bonus'),
                     diagnostic_positive_adv_rows=int(np.sum(ll[:,i]&(advantages[candidate][:,i]>0))),
                     shadow_diagnostic_positive_adv_rows=int(np.sum(ll[:,i]&(advantages['toward_shadow'][:,i]>0))) if shadow_valid else None)
            # No new fatal or material increase in state-excess magnitude
            # from intervention; not a strict mastery/locomotion gate.
            row['regression']=bool(out[candidate][i]['fatal']>out[base][i]['fatal'] or
                np.max(field(candidate,'joint_excess')[:,i])>np.max(field(base,'joint_excess')[:,i])+.005)
            rows.append(row)
        per_pose={str(p):dict(lanes=4,early_witness_lanes=sum(r['pose']==p and r['early_witness_rows']>0 for r in rows),
            continuation_lanes=sum(r['pose']==p and r['early_witness_rows']>0 and r['continuation_rows']>0 for r in rows),
            reward_margin=sum(r['reward_margin'] for r in rows if r['pose']==p),
            shadow_reward_margin=sum(r['shadow_reward_margin'] for r in rows if r['pose']==p) if shadow_valid else None,
            regressions=sum(r['pose']==p and r['regression'] for r in rows)) for p in range(1,5)}
        timing={}
        # Fixed control checkpoints; no selecting the best-looking time
        # or discarding failed lanes. Signed closing rate uses the actual
        # 50 Hz COM-distance difference, not root velocity as a proxy.
        for k in (base,'attenuated',candidate,'away'):
            timing[k]={}
            for p in range(1,5):
                m=poses==p;timing[k][str(p)]=[]
                for tick in (15,24,45):
                    t=tick-1
                    if t>=horizon:continue
                    a=field(k,'live')[t]&m
                    entry=dict(control=tick,live=int(a.sum()),clean=int(np.sum(mask[k][t]&m)))
                    if a.any():
                        entry.update(com_gain_m=float(np.median(field(k,'com_gain')[t,a])),
                            com_closing_mps=float(np.median((field(k,'com_gain')[t,a]-field(k,'com_gain')[t-1,a])/.02)),
                            foot_gain_m=float(np.median(field(k,'foot_gain')[t,a])),
                            stance_bw=float(np.median(load(k,'feet',plant)[t,a])),
                            free_shin_bw=float(np.median(load(k,'shins',1-plant)[t,a])),
                            height_m=float(np.median(field(k,'height')[t,a])),
                            slip=float(np.median(field(k,'slip')[t,a])),
                            max_joint_excess_rad=float(np.max(field(k,'joint_excess')[t,a])))
                    timing[k][str(p)].append(entry)
        useful=[r for r in rows if r['pose'] in (2,4) and r['early_witness_rows'] and r['continuation_rows'] and not r['regression']]
        # A diagnostic treatment is NOT on-policy exploration. A physical
        # witness authorizes review only, never automatic SGD or promotion.
        recommended='HOLD_ROOTCAUSE_REVIEW' if shadow_valid else 'HOLD_SHADOW_PARITY'
        if shadow_valid and useful and technical_faults==0 and not any(out[candidate][i]['fatal']>out[base][i]['fatal'] for i in range(n)):
            recommended=('REVIEW_PPO_ADMISSION' if any(r['reward_margin']>0 and r['diagnostic_positive_adv_rows'] for r in useful)
                else 'REVIEW_SHADOW_OBJECTIVE' if any(r['shadow_reward_margin']>0 and r['shadow_diagnostic_positive_adv_rows'] for r in useful)
                else 'HOLD_OBJECTIVE_ALIGNMENT')
        return dict(arms=out,matched=rows,per_pose=per_pose,timing=timing,recommended=recommended,technical_fault_arm_lanes=technical_faults,
            reference_scope='pose 3 retained deterministic mean action, controls 2-15; mirrored by stance; probe only',
            early_controls=[8,24],continuation_controls=[25,48],streak_controls=3,diagnostic_threshold_m=.001,
            load_tolerance_bw=.02,additional_joint_excess_tolerance_rad=.005,
            shadow_scope='same policy draw and physical parity within declared float tolerances; diagnostic cost only',shadow_parity_max_abs=parity,
            shadow_valid=shadow_valid,shadow_failures=shadow_failures,forensic_shadow_stop=bool(retain_shadow_stop and not shadow_valid),
            scientific_acceptance=False,optimizer_updates=0,training_authorized=False)
    # Compare only on the identical, clean opportunity prefix. Do not allow
    # a longer fallen trajectory or recontact after loss to inflate a margin.
    matched={}
    for arm in ('deterministic','stochastic'):
        common=np.logical_and.accumulate(mask[arm]&mask['hold'],axis=0)
        z=lambda key:arrays[arm+'_'+key]
        hold=lambda key:arrays['hold_'+key]
        beats=common&direction[arm]&(z('com_gain')>hold('com_gain'))&(z('foot_gain')>hold('foot_gain'))
        coherent=beats&(advantages[arm]>0)
        entries=[]
        for i in range(n):
            c=common[:,i];b=beats[:,i];a=coherent[:,i]
            entries.append(dict(lane=i,pose=int(poses[i]),matched_clean_prefix=int(c.sum()),
                reward_margin=float(np.sum((z('reward')-hold('reward'))[c,i])),
                transfer_margin=float(np.sum((z('bonus')-z('cost')-hold('bonus')+hold('cost'))[c,i])),
                better_direction_rows=int(b.sum()),positive_adv_better_direction_rows=int(a.sum())))
        matched[arm]=entries
    per_pose={}
    for pose in range(1,5):
        per_pose[str(pose)]={arm:dict(lanes=4,clean_controls=sum(r['supported_clean'] for r in rows if r['pose']==pose),
            direction_lanes=sum(r['direction_streak_rows']>0 for r in rows if r['pose']==pose),
            fatal_lanes=sum(r['fatal']>0 for r in rows if r['pose']==pose),
            bonus=sum(r['bonus'] for r in rows if r['pose']==pose),retreat=sum(r['retreat'] for r in rows if r['pose']==pose),
            clean_bonus=sum(r['clean_positive_bonus'] for r in rows if r['pose']==pose),
            clean_retreat=sum(r['clean_retreat_cost'] for r in rows if r['pose']==pose))
            for arm,rows in out.items()}
        per_pose[str(pose)]['matched_stochastic_positive_adv_lanes']=sum(
            r['pose']==pose and r['positive_adv_better_direction_rows']>0 and r['transfer_margin']>0
            for r in matched['stochastic'])
    # Only recommend owner review, not automatic promotion or learning authority.
    pose4=per_pose['4']['matched_stochastic_positive_adv_lanes']
    useful=sum(v['matched_stochastic_positive_adv_lanes']>0 for v in per_pose.values())
    return dict(arms=out,matched=matched,per_pose=per_pose,diagnostic_threshold_m=.001,streak_controls=3,
        recommended='REVIEW_PPO_ADMISSION' if not technical_faults and pose4 and useful>=2 else 'HOLD_ROOTCAUSE_REVIEW',
        technical_fault_arm_lanes=technical_faults,
        pose4_signal_lanes=int(pose4),signal_poses=int(useful),scientific_acceptance=False,
        optimizer_updates=0,training_authorized=False)


LOADED_PRIOR='b3_directional_r4_048f299d84beb123f04b8f4e83c3321190e8e889d75622329c153ccb8cf1dc83'
LOADED_ARCHIVE_SHA='898f69c021f79baa923c2bf328d3d8655f546e7f35a31c50363688e245081b99'
LOADED_PINS={
    'plan.json':dict(bytes=2284,sha256=LOADED_PRIOR.rsplit('_',1)[1]),
    'complete.json':dict(bytes=546,sha256='d8cb36d3895ba421bf8d58d616238f4e766ef85998ae027bce5c37bc8d9f8133'),
    'directional_report.json':dict(bytes=176036,sha256='e0f20f67aa52a342dd8257395d38859228bd16c9b4d5685e7849b1ca341b9102'),
    'directional_reset.npz':dict(bytes=59199,sha256='009874e573b16517adc3e2dd28a20ced6a0b7b627a067e085138ae9c6f7f0f52'),
    'stochastic_native.npz':dict(bytes=1372239,sha256='b0ea37305dee7a1b7d456ffee2d6ef23229c1b77528649dd7e9776b8682a2e4e')}
LOADED_TICKS=(3,7)
LOADED_ARMS=('baseline','null_same','null_rotated','pitch_positive','pitch_negative','roll_positive','roll_negative')
# These are NEW short fixed-target diagnostic tolerances, not replacements
# for the consumed R4 96-control action/COM null or any science gate.
LOADED_NULL=dict(qpos=1e-5,qvel=1e-3,com=1e-3,loads_bw=1e-3)
LOADED_PREFIX=dict(qpos=1e-3,qvel=.02,target=1e-3,com=1e-3,loads_bw=.01)


def loaded_retained(storage):
    """Bind R4, not B5-R4. Read the exact raw stochastic arm, no old rollout."""
    base=Path(storage)/LOADED_PRIOR
    if base.is_dir():
        a={k:(base/k).read_bytes() for k in LOADED_PINS}
    else:
        a=archive_members(Path(storage)/(LOADED_PRIOR+'.tar.gz'),LOADED_ARCHIVE_SHA,
                          LOADED_PRIOR,LOADED_PINS)
    need(all(dict(bytes=len(a[k]),sha256=digest(a[k]))==p for k,p in LOADED_PINS.items()),
         'LOADED_RETAINED_PIN')
    plan,end,report=(json.loads(a[k]) for k in ('plan.json','complete.json','directional_report.json'))
    need(plan['schema']=='B3_DIRECTIONAL_R4_NATIVE_CHECK_1' and
         plan['source']=='ae4dde7e11fa7595e28f271b5fed73511b74a9d2' and
         plan['seed']==26031841 and plan['lanes']==16 and plan['controls']==96 and
         end['status']==report['recommended']=='HOLD_NULL_REPLAY' and
         end['report']==LOADED_PINS['directional_report.json'] and
         report['raw_arms']['stochastic']==LOADED_PINS['stochastic_native.npz'] and
         report['active_controls']==12288 and report['technical_fault_arm_lanes']==0 and
         end['optimizer_updates']==end['new_training_steps']==0 and
         end['conditional_mixed_smoke'] is None and not end['training_authorized'],'LOADED_R4_SCOPE')
    with np.load(io.BytesIO(a['directional_reset.npz']),allow_pickle=False) as z:reset=dict(z)
    with np.load(io.BytesIO(a['stochastic_native.npz']),allow_pickle=False) as z:raw=dict(z)
    need(np.array_equal(reset['initial_seed_index'],np.repeat(np.arange(16,20),4)) and
         np.array_equal(reset['initial_plant'],np.repeat([0,1,0,1],4)) and
         raw['action'].shape==(96,16,29) and raw['qpos'].shape==(96,16,36) and
         raw['qvel'].shape==(96,16,35) and np.all(raw['live'][:8]&raw['valid'][:8]) and
         np.all(raw['done'][:8]==0) and np.all(raw['fatal'][:8]==0) and
         np.all(raw['ctrl_excess'][:8]==0) and np.all(raw['joint_excess'][:7]==0) and
         np.all(raw['joint_excess'][7,:4]>0) and all(np.isfinite(x).all() for x in raw.values()),
         'LOADED_RAW_SCOPE')
    return plan,reset,raw


# R2 is a NEW one-use diagnostic, not a revision of any consumed receipt.
LOADED_R2_PRIOR='b3_loaded_b0b1_11abfb644eeed6a48140303e1cf0fbb6939a61c51310a16a1ad532996a62a601'
LOADED_R2_ARCHIVE='iarl_v1_b0b1_loaded_check_iEpaT9GN.tar.gz'
LOADED_R2_ARCHIVE_SHA='79dc1fadb29c6e790c841340ca67a29e25bd76d70b5360aef48e9f73803050d4'
LOADED_R2_PINS={
    'plan.json':dict(bytes=1997,sha256=LOADED_R2_PRIOR.rsplit('_',1)[1]),
    'complete.json':dict(bytes=531,sha256='6735b4163e315876549cc71e473dd9a9450e3d40b875f667af4794bac663e166'),
    'b0_null.json':dict(bytes=803,sha256='c62d3383c2aa4f8c568c6c485aa5beca7ee06a55983632ab7b181407112d59f7'),
    'directional_report.json':dict(bytes=2564,sha256='886db5c28febebed3f2ad658718f385a57aaf28bc55fb48c067f9d9486778d23')}
LOADED_R2_NULL_ARMS=('baseline','null_same','null_same_2','null_rotated','null_rotated_2')
LOADED_R2_SIGNS=tuple(x+'_'+str(i) for i in (1,2) for x in ('pitch_positive','pitch_negative','roll_positive','roll_negative'))
# New engineering bounds for ONE 20 ms diagnostic only. Calibrated against
# consumed R1 (largest qpos 1.46e-4, qvel .00787, load .00263 BW, pair force .887 N).
# Keep original R1 null, historical R4, joint/target and production gates unchanged.
LOADED_R2_NULL=dict(qpos=2.5e-4,qvel=.015,com=1e-5,loads_bw=.005)
LOADED_R2_WRENCH=dict(pair_force_n=2.,pair_moment_nm=.8)
LOADED_R2_SIGNAL_FLOOR=dict(actuator_nm=.01,contact_nm=.01,accel_rad_s2=.1,
    qvel_rad_s=1e-4,qpos_rad=1e-5,com_toward_m=1e-6,stance_bw=1e-4,shin_bw=1e-4)


def loaded_r2_prior(storage,parent,model):
    """Authenticate consumed R1; the new route does not overwrite or pass it."""
    base=Path(storage)/LOADED_R2_PRIOR
    if base.is_dir():
        need(not base.is_symlink(),'LOADED_R2_PRIOR_PATH')
        a={}
        for k in LOADED_R2_PINS:
            p=base/k
            need(p.is_file() and not p.is_symlink(),'LOADED_R2_PRIOR_MEMBER')
            a[k]=p.read_bytes()
    else:
        p=Path(storage)/LOADED_R2_ARCHIVE
        need(p.is_file() and not p.is_symlink(),'LOADED_R2_ARCHIVE_PATH')
        raw=p.read_bytes()
        need(digest(raw)==LOADED_R2_ARCHIVE_SHA,'LOADED_R2_ARCHIVE_PIN')
        a={}
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tar:
            for m in tar:
                if m.isdir():continue
                need(m.isfile() and m.name.split('/')[0] in
                     (LOADED_R2_PRIOR,LOADED_R2_ARCHIVE[:-7]),'LOADED_R2_ARCHIVE_MEMBER')
                prefix=LOADED_R2_PRIOR+'/'
                if m.name.startswith(prefix) and m.name[len(prefix):] in LOADED_R2_PINS:
                    k=m.name[len(prefix):]
                    need(k not in a and m.size==LOADED_R2_PINS[k]['bytes'],'LOADED_R2_MEMBER_SIZE')
                    a[k]=tar.extractfile(m).read()
    need(set(a)==set(LOADED_R2_PINS) and
         all(dict(bytes=len(a[k]),sha256=digest(a[k]))==v for k,v in LOADED_R2_PINS.items()),'LOADED_R2_PRIOR_PIN')
    plan,end,report,null=(json.loads(a[k]) for k in ('plan.json','complete.json','directional_report.json','b0_null.json'))
    need(plan['schema']=='B3_LOADED_B0_B1_1' and plan['source']=='b2217c7b36ab42ec196c9050c084e9b99949720b'
         and plan['parent']==parent and plan['model']==model and plan['prior_stop']==LOADED_PRIOR.rsplit('_',1)[1]
         and end['status']==report['recommended']=='HOLD_B0_NULL' and not null['passed']
         and end['counts']==report['counts']==dict(prefix=128,b0=96,b1=0) and report['b1']=={}
         and end['report']==LOADED_R2_PINS['directional_report.json'] and end['null']==LOADED_R2_PINS['b0_null.json']
         and end['optimizer_updates']==end['new_training_steps']==0 and not end['training_authorized'],'LOADED_R2_PRIOR_SCOPE')
    return plan


def loaded_pair_wrench(z):
    """Ordered geom pair, sum force and moment about common world origin.
    Do not compare contact slot IDs; raw contact ordering remains evidence.
    """
    geom=z['contact_geom'];active=z['contact_dim3_active'];pos=z['contact_pos'].astype(np.float64)
    force=z['contact_force_world'].astype(np.float64)
    need(geom.shape==active.shape+(2,) and pos.shape==force.shape==active.shape+(3,)
         and active.ndim==3 and np.isfinite(pos).all() and np.isfinite(force).all(),'LOADED_R2_WRENCH_ABI')
    out={}
    for t,l in np.ndindex(active.shape[:2]):
        pairs=geom[t,l][active[t,l]]
        for pair in np.unique(pairs,axis=0):
            ix=active[t,l]&np.all(geom[t,l]==pair,axis=-1)
            f=force[t,l,ix]
            out[(t,l,*map(int,pair))]=np.concatenate((f.sum(0),np.cross(pos[t,l,ix],f).sum(0)))
    return out


def loaded_r2_observables(z,plant,j,origin):
    """Signed metrics in original logical lane order."""
    n=np.arange(len(plant));idx=6*np.asarray(plant)+j;v=idx+6
    direction=origin-z['pre_com'][0]
    direction=direction/np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-8)
    return dict(actuator_nm=z['qfrc_actuator'][0,n,v],contact_nm=z['qfrc_contact'][0,n,v],
        accel_rad_s2=z['integrated_accel'][0,n,v],qvel_rad_s=z['qvel'][-1,n,v],
        qpos_rad=z['qpos'][-1,n,idx+7],com_toward_m=np.sum((z['com'][-1]-z['pre_com'][0])*direction,axis=1),
        stance_bw=z['loads_bw'][-1,n,plant],shin_bw=z['loads_bw'][-1,n,3-np.asarray(plant)])


def loaded_r2_null(reps,production,plant,origin):
    """All ten pairwise null contrasts plus all five production endpoints.
    Calibration limits are fixed before any R2 observation; no dropping lanes.
    """
    need(len(reps)==len(LOADED_R2_NULL_ARMS),'LOADED_R2_NULL_COUNT')
    a=reps[0];n=len(plant)
    need(all(np.array_equal(a[k][0],b[k][0]) for b in reps for k in ('pre_qpos','pre_qvel','ctrl'))
         and all(np.array_equal(a['ctrl'],b['ctrl']) for b in reps)
         and np.array_equal(a['ctrl'][-1],production['target']),'LOADED_R2_INPUT_IDENTITY')
    w=[loaded_pair_wrench(z) for z in reps];zero=np.zeros(6)
    noise={};rows=[];passed=True
    for i in range(len(reps)):
        e=loaded_residual({k:reps[i][k][-1] for k in LOADED_R2_NULL},production)
        ok=all(e[k]<=v for k,v in LOADED_R2_NULL.items())
        rows.append(dict(a=LOADED_R2_NULL_ARMS[i],b='production_end',max_abs=e,passed=ok));passed &= ok
        for h in range(i):
            e=loaded_residual(reps[i],reps[h])
            # Treat missing contact pair as zero, not as an identity mismatch.
            err=[w[i].get(k,zero)-w[h].get(k,zero) for k in w[i].keys()|w[h].keys()]
            ee=np.asarray(err).reshape(-1,6)
            wr=dict(pair_force_n=float(np.max(np.linalg.norm(ee[:,:3],axis=1),initial=0)),
                    pair_moment_nm=float(np.max(np.linalg.norm(ee[:,3:],axis=1),initial=0)))
            ok=all(e[k]<=v for k,v in LOADED_R2_NULL.items()) and all(wr[k]<=v for k,v in LOADED_R2_WRENCH.items())
            rows.append(dict(a=LOADED_R2_NULL_ARMS[i],b=LOADED_R2_NULL_ARMS[h],max_abs=e,wrench=wr,
                pair_presence_changes=len(w[i].keys()^w[h].keys()),passed=ok));passed &= ok
    for name,j in (('pitch',4),('roll',5)):
        obs=[loaded_r2_observables(z,plant,j,origin) for z in reps]
        noise[name]={k:np.ptp(np.stack([o[k] for o in obs]).astype(np.float64),axis=0).tolist() for k in obs[0]}
    return dict(passed=bool(passed),comparisons=rows,per_lane_noise=noise,absolute_input_identity=True,
                raw_bitwise_not_required=True)


def loaded_r2_signal(pairs,null_noise,plant,j,origin,delta,physical_rows):
    """Two independent signed contrasts, signal > both a floor and 2x null range.
    Explicitly retain unsafe and low-SNR lanes, without a scientific admission.
    """
    need(len(pairs)==len(physical_rows)==2,'LOADED_R2_SIGNED_COUNT')
    obs=[(loaded_r2_observables(p,plant,j,origin),loaded_r2_observables(m,plant,j,origin)) for p,m in pairs]
    contrasts=[{k:p[k].astype(np.float64)-m[k].astype(np.float64) for k in p} for p,m in obs]
    rows=[]
    for i,h in enumerate(delta):
        fields={}
        valid=bool(h>=.001 and all(r[i]['local_valid'] for r in physical_rows))
        clean=all(r[i]['clean_pair'] for r in physical_rows)
        for k,floor in LOADED_R2_SIGNAL_FLOOR.items():
            x,y=(float(o[k][i]) for o in contrasts)
            noise=float(null_noise[k][i]);threshold=max(floor,2*noise)
            coherent=bool(x*y>0 and min(abs(x),abs(y))>threshold and abs(x-y)<=max(threshold,.25*max(abs(x),abs(y))))
            fields[k]=dict(contrast=[x,y],null_range=noise,threshold=threshold,
                resolved=bool(valid and coherent),clean_resolved=bool(valid and clean and coherent))
        rows.append(dict(lane=i,pose=i//4+1,local_valid=valid,clean_pair=bool(clean),signals=fields))
    return rows


# R3 local admission uses the consumed R2 noise as a conservative floor,
# never converts R2 HOLD to PASS or drops a failing lane from reporting.
LOADED_R3_PRIOR='b3_loaded_b0b1_r2_8023005e4a98dbfff30b0defccc07ccb4a0498339a8b18136adbed217d7fcde7'
LOADED_R3_ARCHIVE='iarl_v1_b0b1_loaded_r2_check_u279V9PN.tar.gz'
LOADED_R3_ARCHIVE_SHA='d7b224496e7ad69ed725ad10b1a26354193fe78c9244acb0bbcbfd2050b9f092'
LOADED_R3_PINS={
    'plan.json':dict(bytes=3252,sha256=LOADED_R3_PRIOR.rsplit('_',1)[1]),
    'complete.json':dict(bytes=535,sha256='143bdd85a7c5ce82701d40421072255d25fa37d8e0201d2f7cfe5ea4b9601748'),
    'b0_null.json':dict(bytes=18128,sha256='3f03865f0faf950731bae3738bd3f70116026be2872439562e4246c7b9dd13fa'),
    'directional_report.json':dict(bytes=20119,sha256='ba139fb89ebe1d01c2f269c724eb26ee306c04072617458303382bdb7ae46cb3')}
LOADED_R3_NULL_ARMS=('baseline','null_same','null_rotated')
LOADED_R3_HELD={'3':[],'7':[2]}


def loaded_r3_prior(storage,parent,model):
    base=Path(storage)/LOADED_R3_PRIOR
    a={}
    if base.is_dir():
        need(not base.is_symlink(),'LOADED_R3_PRIOR_PATH')
        for k in LOADED_R3_PINS:
            p=base/k
            need(p.is_file() and not p.is_symlink(),'LOADED_R3_PRIOR_MEMBER')
            a[k]=p.read_bytes()
    else:
        p=Path(storage)/LOADED_R3_ARCHIVE
        need(p.is_file() and not p.is_symlink(),'LOADED_R3_ARCHIVE_PATH')
        raw=p.read_bytes()
        need(digest(raw)==LOADED_R3_ARCHIVE_SHA,'LOADED_R3_ARCHIVE_PIN')
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tar:
            for m in tar:
                if m.isdir():continue
                need(m.isfile() and m.name.split('/')[0] in
                     (LOADED_R3_PRIOR,LOADED_R3_ARCHIVE[:-7]),'LOADED_R3_ARCHIVE_MEMBER')
                prefix=LOADED_R3_PRIOR+'/'
                if m.name.startswith(prefix) and m.name[len(prefix):] in LOADED_R3_PINS:
                    k=m.name[len(prefix):]
                    need(k not in a and m.size==LOADED_R3_PINS[k]['bytes'],'LOADED_R3_MEMBER_SIZE')
                    a[k]=tar.extractfile(m).read()
    need(set(a)==set(LOADED_R3_PINS) and
         all(dict(bytes=len(a[k]),sha256=digest(a[k]))==v for k,v in LOADED_R3_PINS.items()),'LOADED_R3_PRIOR_PIN')
    plan,end,report,null=(json.loads(a[k]) for k in ('plan.json','complete.json','directional_report.json','b0_null.json'))
    need(plan['schema']=='B3_LOADED_B0_B1_R2_1' and plan['source']=='a334d2a80eea3041c95d5271d36663bf371fce85'
         and plan['parent']==parent and plan['model']==model and plan['prior_stop']==LOADED_PRIOR.rsplit('_',1)[1]
         and plan['prior_loaded_stop']==LOADED_R2_PRIOR.rsplit('_',1)[1]
         and end['status']==report['recommended']=='HOLD_B0_NULL' and not null['passed']
         and null['checks']['3']['passed'] and not null['checks']['7']['passed']
         and sum(c['passed'] for c in null['checks']['7']['comparisons'])==12
         and end['counts']==report['counts']==dict(prefix=128,b0=160,b1=0) and report['b1']=={}
         and end['report']==LOADED_R3_PINS['directional_report.json'] and end['null']==LOADED_R3_PINS['b0_null.json']
         and end['optimizer_updates']==end['new_training_steps']==0 and not end['training_authorized'],'LOADED_R3_PRIOR_SCOPE')
    return {t:row['per_lane_noise'] for t,row in null['checks'].items()}


def loaded_r3_local_null(reps,production,plant,origin,history,held):
    """Physical null caps are unchanged; eligibility is independent by lane.
    Same full-state source, exact target and fixed 16-lane executable remain mandatory.
    """
    need(len(reps)==3 and len(plant)==16,'LOADED_R3_NULL_COUNT')
    a=reps[0];n=len(plant)
    need(all(np.array_equal(a[k][0],z[k][0]) for z in reps for k in ('pre_qpos','pre_qvel','ctrl'))
         and all(np.array_equal(a['ctrl'],z['ctrl']) for z in reps)
         and np.array_equal(a['ctrl'][-1],production['target']),'LOADED_R3_INPUT_IDENTITY')
    caps={**LOADED_R2_NULL,**LOADED_R2_WRENCH}
    maxima={k:np.zeros(n) for k in caps}
    w=[loaded_pair_wrench(z) for z in reps];zero=np.zeros(6);rows=[]
    def observe(x,y,end=False):
        vals={}
        for k in LOADED_R2_NULL:
            u=x[k][-1] if end else x[k];v=y[k]
            need(u.shape==v.shape and np.isfinite(u).all() and np.isfinite(v).all(),'LOADED_R3_NULL_ABI')
            d=np.abs(u.astype(np.float64)-v.astype(np.float64))
            vals[k]=np.max(d.reshape(n,-1),axis=1) if end else np.max(d.reshape(d.shape[0],n,-1),axis=(0,2))
        return vals
    def append(vals,i,h):
        for k,v in vals.items():maxima[k]=np.maximum(maxima[k],v)
        rows.append(dict(a=LOADED_R3_NULL_ARMS[i],b='production_end' if h is None else LOADED_R3_NULL_ARMS[h],
            max_abs={k:float(v.max()) for k,v in vals.items()},
            passed=bool(all(np.all(v<=caps[k]) for k,v in vals.items()))))
    for i,z in enumerate(reps):
        append(observe(z,production,end=True),i,None)
        for h in range(i):
            vals=observe(z,reps[h]);vals.update(pair_force_n=np.zeros(n),pair_moment_nm=np.zeros(n))
            for key in w[i].keys()|w[h].keys():
                e=w[i].get(key,zero)-w[h].get(key,zero);l=key[1]
                vals['pair_force_n'][l]=max(vals['pair_force_n'][l],np.linalg.norm(e[:3]))
                vals['pair_moment_nm'][l]=max(vals['pair_moment_nm'][l],np.linalg.norm(e[3:]))
            append(vals,i,h)
    lane_rows=[]
    for i in range(n):
        failed=[k for k,v in caps.items() if maxima[k][i]>v]
        lane_rows.append(dict(lane=i,pose=i//4+1,prior_hold=i in held,failed_metrics=failed,
            max_abs={k:float(v[i]) for k,v in maxima.items()},eligible=not failed and i not in held))
    noise={};fresh={}
    for name,j in (('pitch',4),('roll',5)):
        obs=[loaded_r2_observables(z,plant,j,origin) for z in reps]
        fresh[name]={k:np.ptp(np.stack([o[k] for o in obs]).astype(np.float64),axis=0).tolist() for k in obs[0]}
        noise[name]={}
        for k,v in fresh[name].items():
            hist=np.asarray(history[name][k],dtype=float)
            need(hist.shape==(n,) and np.isfinite(hist).all() and np.all(hist>=0),'LOADED_R3_HISTORICAL_NOISE')
            noise[name][k]=np.maximum(v,hist).tolist()
    return dict(passed=all(not r['failed_metrics'] for r in lane_rows),comparisons=rows,
        absolute_input_identity=True,raw_bitwise_not_required=True,lanes=lane_rows,
        eligible_count=sum(r['eligible'] for r in lane_rows),fresh_per_lane_noise=fresh,per_lane_noise=noise)


def loaded_r3_mask_targets(base,targets,deltas,eligible):
    need(eligible.shape==(16,) and eligible.dtype==np.bool_,'LOADED_R3_MASK_ABI')
    for q in targets.values():q[~eligible]=base[~eligible]
    for q in deltas.values():q[~eligible]=0.
    need(all(np.array_equal(q[~eligible],base[~eligible]) for q in targets.values())
         and all(np.all(q[~eligible]==0) for q in deltas.values()),'LOADED_R3_MASK')


def loaded_targets(base,previous,lo,hi,plant):
    """Diagnostic target-space symmetric pair, never a production mapping edit."""
    base=np.asarray(base);previous=np.asarray(previous);lo=np.asarray(lo);hi=np.asarray(hi)
    need(base.shape==previous.shape==(16,29) and lo.shape==hi.shape==(29,) and
         np.isfinite(base).all() and np.isfinite(previous).all() and
         np.all(base>=lo-1e-6) and np.all(base<=hi+1e-6) and
         np.all(np.abs(base-previous)<=.100001),'LOADED_TARGET_BASE')
    targets={};steps={}
    for name,j in (('pitch',4),('roll',5)):
        ix=6*np.asarray(plant)+j;lane=np.arange(16)
        b=base[lane,ix];p=previous[lane,ix]
        delta=np.maximum(0.,np.minimum.reduce((np.full(16,.01),b-lo[ix],hi[ix]-b,.1-np.abs(b-p))))
        # No asymmetric clipping / no larger budget for one sign. Report no authority explicitly.
        for label,sign in (('positive',1),('negative',-1)):
            q=base.copy();q[lane,ix]+=sign*delta
            need(np.all(q>=lo-1e-6) and np.all(q<=hi+1e-6) and
                 np.all(np.abs(q-previous)<=.100001),'LOADED_TARGET_LIMIT')
            targets[name+'_'+label]=q
        steps[name]=delta
    return targets,steps


def loaded_residual(a,b):
    """Both inputs are aligned to the original lane ordering."""
    keys=('qpos','qvel','com','loads_bw')
    need(all(a[k].shape==b[k].shape and np.isfinite(a[k]).all() and np.isfinite(b[k]).all()
             for k in keys),'LOADED_RESIDUAL_ABI')
    return {k:float(np.max(np.abs(a[k].astype(np.float64)-b[k].astype(np.float64)))) for k in keys}


def loaded_null(a,same,rotated,production):
    # Production is the end of the same one-control archived-action step.
    exact=all(np.array_equal(a[k],same[k]) for k in a)
    rot=loaded_residual(a,rotated)
    env=loaded_residual({k:a[k][-1] for k in LOADED_NULL},production)
    return dict(same_slot_exact=exact,rotated_max_abs=rot,production_max_abs=env,
                passed=exact and all(rot[k]<=v and env[k]<=v for k,v in LOADED_NULL.items()))


def loaded_response(a,p,m,delta,plant,j,lo,hi,origin,noise):
    """Per lane signed contrasts; descriptive if any physical gate is violated."""
    rows=[]
    for i,side in enumerate(plant):
        ix=6*int(side)+j;v=6+ix
        actual=float(p['ctrl'][0,i,ix]-m['ctrl'][0,i,ix])
        direction=origin[i]-a['pre_com'][0,i]
        direction=direction/max(float(np.linalg.norm(direction)),1e-8)
        cp=p['com'][-1,i]-m['com'][-1,i]
        q=p['qpos'][:,i,7:];r=m['qpos'][:,i,7:]
        excess=float(max(np.maximum(lo-q,q-hi).max(),np.maximum(lo-r,r-hi).max(),0))
        clean=bool(excess<=1e-6 and np.all(p['loads_bw'][:,i,4]>=.5) and np.all(m['loads_bw'][:,i,4]>=.5)
                   and np.all(p['loads_bw'][:,i,5]<=.01) and np.all(m['loads_bw'][:,i,5]<=.01)
                   and not np.any(p['other_active'][:,i]) and not np.any(m['other_active'][:,i]))
        fields=('qfrc_actuator','qfrc_passive','qfrc_bias','qfrc_constraint','qfrc_contact','qfrc_limit','qfrc_other_constraint')
        force={k:float(p[k][0,i,v]-m[k][0,i,v]) for k in fields}
        base={k:float(a[k][0,i,v]) for k in fields}
        rows.append(dict(lane=i,pose=1+i//4,joint=ix,stance=int(side),target_half_delta_rad=float(delta[i]),
            signed_target_rad=actual,local_valid=bool(delta[i]>=.001 and actual>=.002-1e-6),clean_pair=clean,
            baseline_force_nm=base,baseline_qvel_rad_s=float(a['pre_qvel'][0,i,v]),
            baseline_integrated_accel_rad_s2=float(a['integrated_accel'][0,i,v]),
            baseline_target_rad=float(a['ctrl'][0,i,ix]),baseline_joint_rad=float(a['pre_qpos'][0,i,7+ix]),
            signed_force_nm=force,signed_accel_first_rad_s2=float(p['integrated_accel'][0,i,v]-m['integrated_accel'][0,i,v]),
            signed_qvel_last_rad_s=float(p['qvel'][-1,i,v]-m['qvel'][-1,i,v]),
            signed_qpos_last_rad=float(p['qpos'][-1,i,7+ix]-m['qpos'][-1,i,7+ix]),
            signed_com_xy_m=cp.tolist(),signed_com_toward_m=float(cp@direction),
            signed_stance_bw=float(p['loads_bw'][-1,i,int(side)]-m['loads_bw'][-1,i,int(side)]),
            signed_shin_bw=float(p['loads_bw'][-1,i,2+1-int(side)]-m['loads_bw'][-1,i,2+1-int(side)]),
            max_joint_excess_rad=excess,com_above_null=bool(np.linalg.norm(cp)>2*np.sqrt(2)*noise['com'])))
    return rows


# B2 consumes the exact successful B1-R3 receipt, not the earlier B0 STOP.
LOADED_B2_PRIOR='b3_loaded_b0b1_r3_8f8cbe3d51956d9eab42643ab7d4d1204689f460a2beb5be8d321f0a06986deb'
LOADED_B2_ARCHIVE='iarl_v1_b0b1_loaded_r3_check_3XrP8CSn.tar.gz'
LOADED_B2_ARCHIVE_SHA='24ac36153fb727e5120e0be7e6c4120ee7f59aa15318dc28e0299be30c7109fa'
LOADED_B2_PINS={
    'plan.json':dict(bytes=13764,sha256=LOADED_B2_PRIOR.rsplit('_',1)[1]),
    'complete.json':dict(bytes=547,sha256='c75dd65f36bed12bea07038498e68d6b7f32b277ff1cda75e8f53ca7532537c1'),
    'b0_null.json':dict(bytes=31534,sha256='aefe1a6e23d14b8826a121f12358ef412bf17a4a2eb0cdf84025854ca1470d5b'),
    'directional_report.json':dict(bytes=275268,sha256='1aa88744112f055e8058f5cb4704cde239a3b767d3574ba5e66341c8f98294bd'),
    'loaded_fork.json':dict(bytes=162243,sha256='8bdfee72507b3b4ab02cc167583f795af52c7844d82ba1a993b31d4e45efb489'),
    'gpu.json':dict(bytes=110,sha256='dd3b46ac25064810b3594e513338a394fcf8ffa1e002c6ce5f8f9ad82a97d281')}
# Stance-local leg indices; waist axes are shared. Match B1 first-substep
# signed torque contrasts (0.4 Nm pitch, 0.2 Nm roll), NOT target radians.
LOADED_B2_AXES={'hip_pitch':(0,.2),'hip_roll':(1,.1),'knee_pitch':(3,.2),
                'waist_pitch':(14,.2),'waist_roll':(13,.1)}
LOADED_B2_FLOORS={**LOADED_R2_SIGNAL_FLOOR,'root_rise_m':1e-6,'com_rise_m':1e-6,'shin_gap_m':1e-6}
LOADED_B2_TASK_FIELDS=('com_toward_m','root_rise_m','com_rise_m','stance_bw','shin_bw','shin_gap_m')
LOADED_B2_ARMS=LOADED_R3_NULL_ARMS+tuple(
    f'{axis}_{sign}_{rep}' for axis in LOADED_B2_AXES for rep in (1,2) for sign in ('positive','negative'))
LOADED_B2_MIX_ARMS=tuple(f'mix_{sign}_{rep}' for rep in (1,2) for sign in ('positive','negative'))
LOADED_B2_CAP=128+32*(len(LOADED_B2_ARMS)+len(LOADED_B2_MIX_ARMS))


def loaded_b2_indices(plant,j):
    return 6*np.asarray(plant)+j if j<6 else np.full(len(plant),j,dtype=int)


def loaded_b2_prior(storage,parent,model):
    """Authenticate historical B1 results and all six short raw nulls."""
    base=Path(storage)/LOADED_B2_PRIOR
    null_names=[f't{t}_{a}.npz' for t in LOADED_TICKS for a in LOADED_R3_NULL_ARMS]
    wants=set(LOADED_B2_PINS)|set(null_names)
    a={}
    if base.is_dir():
        need(not base.is_symlink(),'LOADED_B2_PRIOR_PATH')
        for k in wants:
            p=base/k
            need(p.is_file() and not p.is_symlink(),'LOADED_B2_PRIOR_MEMBER')
            a[k]=p.read_bytes()
    else:
        p=Path(storage)/LOADED_B2_ARCHIVE
        need(p.is_file() and not p.is_symlink(),'LOADED_B2_ARCHIVE_PATH')
        raw=p.read_bytes()
        need(digest(raw)==LOADED_B2_ARCHIVE_SHA,'LOADED_B2_ARCHIVE_PIN')
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tar:
            for m in tar:
                if m.isdir():continue
                need(m.isfile() and m.name.split('/')[0] in
                     (LOADED_B2_PRIOR,LOADED_B2_ARCHIVE[:-7]),'LOADED_B2_ARCHIVE_MEMBER')
                prefix=LOADED_B2_PRIOR+'/'
                if m.name.startswith(prefix) and m.name[len(prefix):] in wants:
                    k=m.name[len(prefix):]
                    need(k not in a and m.size<=128*1024**2,'LOADED_B2_MEMBER_SIZE')
                    a[k]=tar.extractfile(m).read()
    need(set(a)==wants and all(dict(bytes=len(a[k]),sha256=digest(a[k]))==v
         for k,v in LOADED_B2_PINS.items()),'LOADED_B2_PRIOR_PIN')
    plan,end,report,null,fork=(json.loads(a[k]) for k in
        ('plan.json','complete.json','directional_report.json','b0_null.json','loaded_fork.json'))
    need(plan['schema']=='B3_LOADED_B0_B1_R3_1' and
         plan['source']=='5ac9eb9587b23e587063053d3a282a4816e852ac' and
         plan['parent']==parent and plan['model']==model and plan['seed']==26031841 and
         plan['prior_stop']==LOADED_PRIOR.rsplit('_',1)[1] and
         end['status']==report['recommended']=='REVIEW_LOADED_RESPONSE' and
         end['counts']==report['counts']==dict(prefix=128,b0=96,b1=256) and
         end['report']==LOADED_B2_PINS['directional_report.json'] and
         end['null']==LOADED_B2_PINS['b0_null.json'] and end['fork']==LOADED_B2_PINS['loaded_fork.json'] and
         end['gpu']==LOADED_B2_PINS['gpu.json'] and null['passed'] and
         end['optimizer_updates']==end['new_training_steps']==report['optimizer_updates']==0 and
         not end['training_authorized'] and not report['training_authorized'] and not report['scientific_acceptance'],
         'LOADED_B2_PRIOR_SCOPE')
    plant=np.asarray(fork['plant'])
    need(np.array_equal(plant,np.repeat([0,1,0,1],4)) and
         all(dict(bytes=len(a[k]),sha256=digest(a[k]))==report['raw'][k] for k in null_names),
         'LOADED_B2_RAW_PIN')
    history={};benchmark={};held={}
    for t in LOADED_TICKS:
        key=str(t);h=null['checks'][key]
        held[key]=[r['lane'] for r in h['lanes'] if not r['eligible']]
        need(held[key]==LOADED_R3_HELD[key],'LOADED_B2_PRIOR_MASK')
        reps=[]
        for arm in LOADED_R3_NULL_ARMS:
            with np.load(io.BytesIO(a[f't{t}_{arm}.npz']),allow_pickle=False) as z:reps.append(dict(z))
        need(all(np.isfinite(v).all() for z in reps for v in z.values()),'LOADED_B2_PRIOR_FINITE')
        # Bound projected COM noise by the XY Euclidean diameter, independent
        # of minor changes in foot-to-COM direction between runs.
        com=np.stack([z['com'][-1].astype(float)-z['pre_com'][0].astype(float) for z in reps])
        com_noise=np.maximum.reduce([np.linalg.norm(com[i]-com[j],axis=1) for i in range(3) for j in range(i)])
        history[key]={}
        for axis,(j,_) in LOADED_B2_AXES.items():
            obs=[loaded_b2_observables(z,plant,loaded_b2_indices(plant,j),np.ones((16,2)),vertical=False) for z in reps]
            row={k:np.ptp(np.stack([o[k] for o in obs]).astype(float),axis=0) for k in obs[0]}
            row['com_toward_m']=np.maximum(com_noise,np.maximum(
                h['per_lane_noise']['pitch']['com_toward_m'],h['per_lane_noise']['roll']['com_toward_m']))
            for k in ('stance_bw','shin_bw'):
                row[k]=np.maximum(row[k],np.maximum(h['per_lane_noise']['pitch'][k],h['per_lane_noise']['roll'][k]))
            history[key][axis]={k:v.tolist() for k,v in row.items()}
        benchmark[key]={axis:report['b1'][key][axis]['paired'] for axis in ('pitch','roll')}
    return dict(history=history,ankle_noise={t:r['per_lane_noise'] for t,r in null['checks'].items()},
                held=held,benchmark=benchmark,raw_null_pins={k:report['raw'][k] for k in null_names})


def loaded_b2_observables(z,plant,idx,origin,*,vertical=True):
    n=np.arange(len(plant));v=idx+6
    direction=origin-z['pre_com'][0]
    direction=direction/np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-8)
    out=dict(actuator_nm=z['qfrc_actuator'][0,n,v],contact_nm=z['qfrc_contact'][0,n,v],
        accel_rad_s2=z['integrated_accel'][0,n,v],qvel_rad_s=z['qvel'][-1,n,v],
        qpos_rad=z['qpos'][-1,n,idx+7],com_toward_m=np.sum((z['com'][-1]-z['pre_com'][0])*direction,axis=1),
        stance_bw=z['loads_bw'][-1,n,plant],shin_bw=z['loads_bw'][-1,n,3-np.asarray(plant)],
        root_rise_m=z['qpos'][-1,:,2]-z['pre_qpos'][0,:,2])
    if vertical:
        out['com_rise_m']=z['com_z'][-1]-z['pre_com_z'][0]
        out['shin_gap_m']=z['shin_gap_m'][-1,n,1-np.asarray(plant)]
    return out


def loaded_b2_targets(base,previous,lo,hi,plant,kp,eligible):
    # Reuse existing base sanity, bounds, slew; no asymmetric clipping.
    loaded_targets(base,previous,lo,hi,plant)
    targets={};deltas={};indices={}
    for axis,(j,torque) in LOADED_B2_AXES.items():
        idx=loaded_b2_indices(plant,j);n=np.arange(16);b=base[n,idx];p=previous[n,idx]
        need(np.all(kp[idx]>0),'LOADED_B2_KP')
        requested=torque/kp[idx]
        margin=np.minimum.reduce((b-lo[idx],hi[idx]-b,.1-np.abs(b-p)))
        # No smaller, misleadingly "matched" dose; mask insufficient margin.
        delta=np.where(eligible&(margin>=requested)&(requested>=.001)&(requested<=.01),requested,0.)
        for label,sgn in (('positive',1),('negative',-1)):
            q=base.copy();q[n,idx]+=sgn*delta
            need(np.all(q>=lo-1e-6) and np.all(q<=hi+1e-6) and
                 np.all(np.abs(q-previous)<=.100001),'LOADED_B2_TARGET_LIMIT')
            targets[axis+'_'+label]=q
        deltas[axis]=delta;indices[axis]=idx
    return targets,deltas,indices


def loaded_b2_clean(z,i,lo,hi):
    q=z['qpos'][:,i,7:]
    excess=float(max(np.maximum(lo-q,q-hi).max(),0))
    clean=bool(excess<=1e-6 and np.all(z['loads_bw'][:,i,4]>=.5) and
        np.all(z['loads_bw'][:,i,5]<=.01) and not np.any(z['other_active'][:,i]))
    return clean,excess


def loaded_b2_signal(pairs,reps,plant,idx,origin,history,delta,torque,lo,hi,force_lo,force_hi,benchmark=None):
    """Same-order and rotated paired contrasts + signed arm vs corresponding null."""
    obs=[(loaded_b2_observables(p,plant,idx,origin),loaded_b2_observables(m,plant,idx,origin)) for p,m in pairs]
    nul=[loaded_b2_observables(z,plant,idx,origin) for z in reps]
    rows=[]
    for i in range(16):
        j=int(idx[i]);v=j+6
        force=[]
        for p,m in pairs:
            force.append(dict(positive=float(p['qfrc_actuator'][0,i,v]),negative=float(m['qfrc_actuator'][0,i,v]),
                signed=float(p['qfrc_actuator'][0,i,v]-m['qfrc_actuator'][0,i,v]),
                min_nm=float(min(p['qfrc_actuator'][:,i,v].min(),m['qfrc_actuator'][:,i,v].min())),
                max_nm=float(max(p['qfrc_actuator'][:,i,v].max(),m['qfrc_actuator'][:,i,v].max()))))
        match=bool(delta[i]>0 and all(abs(r['signed']-2*torque)<=.01 and
            r['min_nm']>force_lo[j]+.01 and r['max_nm']<force_hi[j]-.01 for r in force))
        clean_info=[loaded_b2_clean(z,i,lo,hi) for pair in pairs for z in pair]
        clean=all(x[0] for x in clean_info)
        fields={};arm_effects={}
        for k,floor in LOADED_B2_FLOORS.items():
            fresh=float(np.ptp([float(o[k][i]) for o in nul]))
            hist=float(history[k][i]) if k in history else 0.
            noise=max(fresh,hist);threshold=max(floor,2*noise)
            x,y=[float(p[k][i])-float(m[k][i]) for p,m in obs]
            coherent=bool(x*y>0 and min(abs(x),abs(y))>threshold and abs(x-y)<=max(threshold,.25*max(abs(x),abs(y))))
            fields[k]=dict(contrast=[x,y],fresh_null_range=fresh,retained_null_range=hist,threshold=threshold,
                resolved=bool(match and coherent),clean_resolved=bool(match and clean and coherent))
            if k in LOADED_B2_TASK_FIELDS:
                arm_effects[k]={label:[float(o[pos][k][i])-float(nul[rep][k][i])
                    for o,rep in zip(obs,(0,2))] for label,pos in (('positive',0),('negative',1))}
                if k in ('com_toward_m','root_rise_m','com_rise_m'):
                    arm_effects[k]['absolute']={label:[float(o[pos][k][i]) for o in obs]
                        for label,pos in (('positive',0),('negative',1))}
        row=dict(lane=i,pose=i//4+1,joint=j,target_half_delta_rad=float(delta[i]),torque_matched=match,
            first_and_peak_actuator_nm=force,clean_pair=clean,max_joint_excess_rad=max(x[1] for x in clean_info),
            signals=fields,arm_effect_vs_null=arm_effects,
            signed_target_rad=[float(p['ctrl'][0,i,j]-m['ctrl'][0,i,j]) for p,m in pairs],
            signed_all_joint_qpos_rad=[(p['qpos'][-1,i,7:]-m['qpos'][-1,i,7:]).tolist() for p,m in pairs],
            signed_first_force_nm=[{k:float(p[k][0,i,v]-m[k][0,i,v]) for k in
                ('qfrc_actuator','qfrc_contact','qfrc_passive','qfrc_bias','qfrc_limit','qfrc_other_constraint')} for p,m in pairs])
        if benchmark is not None:
            b=benchmark[i];tor=[abs(x) for x in b['signals']['actuator_nm']['contrast']]
            ct=b['signals']['com_toward_m']['contrast']
            row['retained_ankle']=dict(clean_pair=b['clean_pair'],local_valid=b['local_valid'],
                clean_resolved=b['signals']['com_toward_m']['clean_resolved'],signed_com_m=ct,signed_torque_nm=tor,
                com_gain_m_per_nm=[float(x/t) if t>0 else None for x,t in zip(ct,tor)],
                scope='cross-run reference only; current same-state nulls authoritative')
            row['proximal_com_gain_m_per_nm']=[float(x/r['signed']) if abs(r['signed'])>1e-8 else None
                for x,r in zip(fields['com_toward_m']['contrast'],force)]
        rows.append(row)
    return rows


def loaded_b2_select_mix(rows,targets,base,eligible):
    """Select two independently useful axes, prefer distinct segments and
    sagittal+lateral when available. Half-dose each, <= B1 pitch L1 torque.
    No qualifying combination is a retained result, not an error/retry.
    """
    mix=base.copy();chosen=[]
    for i in range(16):
        candidates=[]
        for axis in LOADED_B2_AXES:
            r=rows[axis][i];f=r['signals'];e=r['arm_effect_vs_null']
            if not (eligible[i] and r['torque_matched'] and r['clean_pair'] and f['com_toward_m']['clean_resolved']):continue
            for sign in ('positive','negative'):
                gain=min(e['com_toward_m'][sign])
                if gain<=f['com_toward_m']['threshold']:continue
                if min(e['root_rise_m'][sign]) < -max(1e-5,f['root_rise_m']['threshold']):continue
                if min(e['stance_bw'][sign])<-.005 or max(e['shin_bw'][sign])>.005:continue
                candidates.append((gain,axis,sign))
        pairs=[(a,b) for j,a in enumerate(candidates) for b in candidates[j+1:]
               if a[1].split('_')[0]!=b[1].split('_')[0]]
        if pairs:
            selected=max(pairs,key=lambda x:(('roll' in x[0][1])!=('roll' in x[1][1]),x[0][0]+x[1][0]))
            for _,axis,sign in selected:mix[i]+=.5*(targets[axis+'_'+sign][i]-base[i])
            chosen.append(dict(lane=i,components=[dict(axis=axis,sign=sign,min_com_gain_m=float(gain)) for gain,axis,sign in selected]))
        else:chosen.append(dict(lane=i,components=[]))
    return mix,chosen


def loaded_b2_mix_review(pairs,reps,chosen,plant,origin,lo,hi,force_lo,force_hi,history):
    """Independent re-execution of the selected two-axis combination, same snapshots."""
    n=16;idx=np.zeros(n,dtype=int)
    obs=[(loaded_b2_observables(p,plant,idx,origin),loaded_b2_observables(m,plant,idx,origin)) for p,m in pairs]
    nul=[loaded_b2_observables(z,plant,idx,origin) for z in reps]
    out=[]
    for i,ch in enumerate(chosen):
        fields={}
        for k in LOADED_B2_TASK_FIELDS:
            hist=max((row[k][i] for row in history.values() if k in row),default=0.)
            threshold=max(LOADED_B2_FLOORS[k],2*max(hist,float(np.ptp([o[k][i] for o in nul]))))
            gain=[float(pair[0][k][i]-nul[rep][k][i]) for pair,rep in zip(obs,(0,2))]
            contrast=[float(pair[0][k][i]-pair[1][k][i]) for pair in obs]
            fields[k]=dict(positive_vs_null=gain,signed_contrast=contrast,threshold=threshold,
                absolute_positive=[float(pair[0][k][i]) for pair in obs])
        clean=all(loaded_b2_clean(z,i,lo,hi)[0] for pair in pairs for z in pair)
        actual=[];match=bool(ch['components'])
        for r in ch['components']:
            j=int(loaded_b2_indices(plant,LOADED_B2_AXES[r['axis']][0])[i]);v=j+6
            nominal=LOADED_B2_AXES[r['axis']][1]*(1 if r['sign']=='positive' else -1)
            measured=[float(p['qfrc_actuator'][0,i,v]-m['qfrc_actuator'][0,i,v]) for p,m in pairs]
            match &= all(abs(x-nominal)<=.01 for x in measured) and all(
                np.min(z['qfrc_actuator'][:,i,v])>force_lo[j]+.01 and np.max(z['qfrc_actuator'][:,i,v])<force_hi[j]-.01
                for pair in pairs for z in pair)
            actual.append(dict(joint=j,nominal_signed_nm=nominal,measured_signed_nm=measured))
        f=fields['com_toward_m'];root=fields['root_rise_m'];stance=fields['stance_bw'];shin=fields['shin_bw']
        gain=f['positive_vs_null'];signed=f['signed_contrast'];threshold=f['threshold']
        coherent=lambda x: min(x)>threshold and abs(x[0]-x[1])<=max(threshold,.25*max(x))
        witness=bool(match and clean and coherent(gain) and coherent(signed) and
            min(root['positive_vs_null'])>=-max(1e-5,root['threshold']) and
            min(stance['positive_vs_null'])>=-.005 and max(shin['positive_vs_null'])<=.005)
        out.append(dict(**ch,torque_matched=bool(match),clean_pair=clean,fields=fields,
            signed_actuator_nm=actual,local_coordination_witness=witness,
            absolute_approach=bool(witness and min(f['absolute_positive'])>0)))
    return out


# B2-DYNAMIC: new, frozen, training-bank-only diagnostic; never a PPO admission.
DYN_PRIOR='b3_loaded_b2_151c7c12ba2f01f57eda57eef2aeb94e67b2e7e6ae166b6be5f135cd793c7ab2'
DYN_ARCHIVE='iarl_v1_loaded_b2_check_NtPDqwiN.tar.gz'
DYN_ARCHIVE_SHA='dadd65258576c1ef8fd3a53de118da5b15510b1c5a9e3f6baef6205a05d58495'
DYN_PINS={
    'plan.json':dict(bytes=15390,sha256=DYN_PRIOR.rsplit('_',1)[1]),
    'complete.json':dict(bytes=574,sha256='ade26e608e56eb7158fe290f546c9b12a155ea3d9b6bb0dcd2451df0ef74e7f7'),
    'directional_report.json':dict(bytes=1064735,sha256='d0101dfc98504adc37f1349c165025eac7a33a48089531cb04012016490e7e6d'),
    'b0_null.json':dict(bytes=30925,sha256='1038bf887618db3e3fe5bc176c01830bcaf970ca0dfc1be15ac24486a347e464'),
    'loaded_fork.json':dict(bytes=162243,sha256='3642b6cdaa23072d825263c67fca4132cdfcc0c62c14c03abf24ea357aec3f9f'),
    'gpu.json':dict(bytes=110,sha256='e25e3efa9dc3bc29464f3da34a84672c8ee669e7c999908cc6820999ad8a622c'),
    'fork.json':dict(bytes=48167,sha256='ca969c1ceed5b3d556432a6ee2cf6adba6073ea5eaca165d2d1bdd66e8839cf3'),
    'directional_reset.npz':dict(bytes=59199,sha256='805135f8bdc2525ca99d48f0ba76a5de8d149d0b384668ebdf131b5443c02595'),
    'parent_binding.json':dict(bytes=357,sha256='3c1f33846d8bf1ddcc44c5bea3f6fb2eed075efb7c8d1ca58a7bacbbfb83114f'),
    'reset_selection.json':dict(bytes=678,sha256='01a89b42c8701f0a83c4410e2f3a9321da2ed42ab7f1fbf0793e47551c1a2865')}
DYN_PULSE=(.25,.5,.75,1.,1.,.75,.5,.25,0.,0.,0.,0.)
# Order: stance ankle pitch, stance hip pitch, waist pitch.
DYN_ALLOC={'steer':(-.4,.4,-.2),'transfer':(-.2,.65,-.15)}
DYN_NM=4.
DYN_CAP=128+96+2*16*len(DYN_PULSE)*11
DYN_GATES=dict(com_m=.001,load_bw=.02,root_loss_m=.001,slip_m=.005,
               shin_gap_m=.001,shin_unloaded_bw=.01,release_dwell=3,min_scale=.5)


def loaded_dynamic_prior(storage,parent,model):
    """Exactly consumed B2; authenticate all raw telemetry, never replay its axes."""
    base=Path(storage)/DYN_PRIOR
    blob=None
    if base.is_dir():
        need(not base.is_symlink(),'DYN_PRIOR_PATH')
        def get(k):
            p=base/k
            need(p.is_file() and not p.is_symlink(),'DYN_PRIOR_MEMBER')
            return p.read_bytes()
        meta={k:get(k) for k in DYN_PINS}
        need(all(dict(bytes=len(meta[k]),sha256=digest(meta[k]))==v for k,v in DYN_PINS.items()),'DYN_PRIOR_PIN')
        raw_names=json.loads(meta['directional_report.json'])['raw']
        blob={k:get(k) for k in raw_names}
    else:
        p=Path(storage)/DYN_ARCHIVE
        need(p.is_file() and not p.is_symlink(),'DYN_PRIOR_ARCHIVE')
        data=p.read_bytes();need(digest(data)==DYN_ARCHIVE_SHA,'DYN_ARCHIVE_PIN')
        items={}
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as tar:
            for member in tar:
                if member.isdir():continue
                need(member.isfile() and member.size<=128*1024**2,'DYN_ARCHIVE_MEMBER')
                parts=member.name.split('/')
                if parts[0]==DYN_PRIOR:
                    need(len(parts)==2 and parts[1] not in items,'DYN_ARCHIVE_LAYOUT')
                    items[parts[1]]=tar.extractfile(member).read()
        meta={k:items[k] for k in DYN_PINS}
        blob={k:items[k] for k in json.loads(meta['directional_report.json'])['raw']}
    pin=lambda x:dict(bytes=len(x),sha256=digest(x))
    need(all(pin(meta[k])==v for k,v in DYN_PINS.items()),'DYN_PRIOR_PIN')
    plan,end,report,null,fork=(json.loads(meta[k]) for k in
        ('plan.json','complete.json','directional_report.json','b0_null.json','loaded_fork.json'))
    need(plan['schema']=='B3_LOADED_B2_1' and plan['source']=='c7095fd6c541629b494acb50b78175d8aec51bb0'
         and plan['parent']==parent and plan['model']==model and plan['seed']==26031841
         and end['status']==report['recommended']=='REVIEW_PROXIMAL_RESPONSE'
         and end['counts']==report['counts']==dict(prefix=128,local_null=96,proximal=640,mix=128)
         and end['report']==DYN_PINS['directional_report.json'] and end['null']==DYN_PINS['b0_null.json']
         and end['fork']==DYN_PINS['loaded_fork.json'] and end['gpu']==DYN_PINS['gpu.json']
         and end['optimizer_updates']==end['new_training_steps']==report['optimizer_updates']==0
         and not end['training_authorized'] and not report['scientific_acceptance']
         and not report['training_authorized'] and len(blob)==62
         and all(pin(blob[k])==v for k,v in report['raw'].items()),'DYN_PRIOR_SCOPE')
    need(json.loads(meta['fork.json'])['reset']==DYN_PINS['directional_reset.npz'] and
         json.loads(meta['fork.json'])['selection']==DYN_PINS['reset_selection.json'] and
         json.loads(meta['parent_binding.json'])['policy']==parent,'DYN_PRIOR_RESET_BINDING')
    for k,data in {**blob,'directional_reset.npz':meta['directional_reset.npz']}.items():
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            need(all(np.isfinite(z[v]).all() for v in z.files),'DYN_PRIOR_FINITE_'+k)
    held={t:[r['lane'] for r in x['lanes'] if not r['eligible']] for t,x in null['checks'].items()}
    need(held=={'3':[],'7':[2]} and sum(r['local_coordination_witness'] for x in report['b2'].values() for r in x['mix'])==16
         and not any(r['absolute_approach'] for x in report['b2'].values() for r in x['mix'])
         and fork['plant']==np.repeat([0,1,0,1],4).tolist(),'DYN_PRIOR_RESULT')
    return dict(held=held,noise={t:r['per_lane_noise'] for t,r in null['checks'].items()},
                raw_pins=report['raw'])


def loaded_dynamic_targets(base,previous,lo,hi,plant,kp,eligible):
    """Matched L1 demand, symmetric clipping avoidance, whole pulse scaling.
    Demand is Kp*target offset, not an assertion of realized dynamic torque.
    """
    base=np.asarray(base);previous=np.asarray(previous);n=len(plant)
    need(base.shape==(len(DYN_PULSE),n,29) and previous.shape==(n,29)
         and np.all(np.isfinite(base)) and np.all(kp>0),'DYN_TARGET_ABI')
    prev=np.concatenate((previous[None],base[:-1]),axis=0)
    need(np.all(base>=lo-1e-6) and np.all(base<=hi+1e-6)
         and np.all(np.abs(base-prev)<=.100001),'DYN_BASE_LIMIT')
    indices=np.stack((6*np.asarray(plant)+4,6*np.asarray(plant),np.full(n,14)),axis=-1)
    scale=np.ones(n);offsets={}
    for name,alloc in DYN_ALLOC.items():
        offset=np.zeros((n,29));offset[np.arange(n)[:,None],indices]=DYN_NM*np.asarray(alloc)/kp[indices]
        d=np.asarray(DYN_PULSE)[:,None,None]*offset
        dd=np.diff(np.concatenate((np.zeros_like(d[:1]),d),axis=0),axis=0)
        for margin,delta in ((np.minimum(base-lo,hi-base),d),(.1-np.abs(base-prev),dd)):
            ratio=np.divide(np.maximum(margin,0),np.abs(delta),out=np.full_like(delta,np.inf),where=np.abs(delta)>0)
            scale=np.minimum(scale,ratio.min(axis=(0,2)))
        offsets[name]=d
    scale=np.where(np.asarray(eligible)&(scale>=DYN_GATES['min_scale']),np.clip(scale,0,1),0.)
    targets={}
    for name,d in offsets.items():
        for sign in (1,-1):
            target=(base+sign*d*scale[None,:,None]).astype(base.dtype)
            prev_target=np.concatenate((previous[None],target[:-1]),axis=0)
            need(np.all(target>=lo-1e-6) and np.all(target<=hi+1e-6)
                 and np.all(np.abs(target-prev_target)<=.100001)
                 and np.all(np.sum(np.abs((target-base)*kp),axis=-1)<=DYN_NM+1e-4),'DYN_TARGET_LIMIT')
            targets[name,sign]=target
    return targets,scale


def loaded_dynamic_readout(z,plant,origin,lo,hi,force_lo,force_hi):
    """Control endpoints of time-aligned solver fields; integrated root separately."""
    n=len(plant);lane=np.arange(n);free=1-np.asarray(plant)
    # z is (controls, substeps, lanes, ...).
    com=z['com'][:,-1];foot=z['foot_xy'][:,-1,lane,plant]
    start=z['pre_com'][0,0]
    fixed=np.linalg.norm(start-origin,axis=-1)-np.linalg.norm(com-origin,axis=-1)
    live=np.linalg.norm(start-origin,axis=-1)-np.linalg.norm(com-foot,axis=-1)
    toward=np.minimum(fixed,live)
    q=z['qpos'][...,7:];force=z['qfrc_actuator'][...,6:]
    clean=np.all((q>=lo-1e-6)&(q<=hi+1e-6)&(force>=force_lo-.01)&(force<=force_hi+.01),axis=(1,3))
    clean &= np.all((z['loads_bw'][...,4]>=.5)&(z['loads_bw'][...,5]<=.01)&
                    (~z['other_active'].astype(bool))&(z['contact_valid']==1),axis=1)
    # Do not let later re-entry into a clean state hide prior invalidity.
    clean=np.logical_and.accumulate(clean,axis=0)
    return dict(com=toward,root=z['qpos'][:,-1,:,2]-z['pre_qpos'][0,0,:,2],
        com_z=z['com_z'][:,-1]-z['pre_com_z'][0,0],
        stance=z['loads_bw'][:,-1,lane,plant],shin=z['loads_bw'][:,-1,lane,2+free],
        gap=z['shin_gap_m'][:,-1,lane,free],slip=np.linalg.norm(foot-origin,axis=-1),
        clear_substeps=np.all((z['shin_gap_m'][:,:,lane,free]>DYN_GATES['shin_gap_m'])&
                              (z['loads_bw'][:,:,lane,2+free]<=DYN_GATES['shin_unloaded_bw']),axis=1),
        clean=clean)


def loaded_dynamic_null(nulls,eligible):
    n=len(eligible);h=len(DYN_PULSE);ok=np.asarray(eligible).copy()
    for k,cap in LOADED_R2_NULL.items():
        spread=np.ptp(np.stack([z[k].astype(float) for z in nulls]),axis=0)
        ok &= np.max(spread.reshape(h,10,n,-1),axis=(0,1,3))<=cap
    return ok


def loaded_dynamic_score(nulls,pairs,scale,plant,origin,lo,hi,force_lo,force_hi,eligible):
    """Two replicated signed arms. Absolute and relative sustained motion required."""
    obs=lambda z:loaded_dynamic_readout(z,plant,origin,lo,hi,force_lo,force_hi)
    a=[obs(z) for z in nulls];n=len(plant);h=len(DYN_PULSE)
    # Same physical tolerances as B2 on complete dynamic null, not just final row.
    null_ok=loaded_dynamic_null(nulls,eligible)
    spread={k:np.ptp(np.stack([v[k] for v in a]),axis=0) for k in ('com','stance','shin','root','gap')}
    rows={}
    for name,rep in pairs.items():
        p=[obs(x[0]) for x in rep];m=[obs(x[1]) for x in rep]
        # Match first physical signed torque to commanded target contrast before divergence.
        first_match=np.ones(n,bool)
        for pos,neg in rep:
            measured=pos['qfrc_actuator'][0,0,:,6:]-neg['qfrc_actuator'][0,0,:,6:]
            expected=np.zeros((n,29))
            ix=np.stack((6*np.asarray(plant)+4,6*np.asarray(plant),np.full(n,14)),axis=-1)
            expected[np.arange(n)[:,None],ix]=2*DYN_NM*DYN_PULSE[0]*scale[:,None]*np.asarray(DYN_ALLOC[name])
            first_match &= np.max(np.abs(measured-expected),axis=-1)<=.01
        out=[]
        for i in range(n):
            gate=np.ones(h,bool);clear=np.ones(h,bool)
            for x,y,b in zip(p,m,(a[0],a[2])):
                com_gate=np.maximum(DYN_GATES['com_m'],2*spread['com'][:,i])
                load_gate=np.maximum(DYN_GATES['load_bw'],2*np.maximum(spread['stance'][:,i],spread['shin'][:,i]))
                gate &= (x['clean'][:,i]&y['clean'][:,i]&b['clean'][:,i]&
                    (x['com'][:,i]>=com_gate)&(x['com'][:,i]-b['com'][:,i]>=com_gate)&
                    (x['com'][:,i]-y['com'][:,i]>=com_gate)&
                    (np.diff(x['com'][:,i],prepend=0)>0)&
                    (x['stance'][:,i]-b['stance'][:,i]>=load_gate)&
                    (b['shin'][:,i]-x['shin'][:,i]>=load_gate)&
                    (x['root'][:,i]>=0)&(x['root'][:,i]-b['root'][:,i]>=-DYN_GATES['root_loss_m'])&
                    (x['slip'][:,i]<=DYN_GATES['slip_m']))
                clear &= x['clear_substeps'][:,i]&x['clean'][:,i]&(x['stance'][:,i]>=.1)
            eligible_i=bool(null_ok[i] and scale[i]>0 and first_match[i])
            release=np.flatnonzero(np.asarray(DYN_PULSE)==0)
            dwell=DYN_GATES['release_dwell']
            witness=eligible_i and any(np.all(gate[r:r+dwell]) for r in release if r+dwell<=h)
            clearance=eligible_i and any(np.all((gate&clear)[r:r+dwell]) for r in release if r+dwell<=h)
            out.append(dict(lane=i,pose=i//4+1,eligible=eligible_i,null_ok=bool(null_ok[i]),
                first_torque_match=bool(first_match[i]),scale=float(scale[i]),witness=bool(witness),clearance=bool(clearance),
                baseline_clean_controls=int(a[0]['clean'][:,i].sum()),
                positive_clean_controls=[int(x['clean'][:,i].sum()) for x in p],
                positive=[{k:x[k][:,i].tolist() for k in ('com','root','com_z','stance','shin','gap','slip')} for x in p],
                baseline=[{k:x[k][:,i].tolist() for k in ('com','root','com_z','stance','shin','gap','slip')} for x in (a[0],a[2])],
                reverse=[{k:x[k][:,i].tolist() for k in ('com','root','com_z','stance','shin','gap','slip')} for x in m]))
        rows[name]=out
    return rows


def loaded_native(rt,api,slot,plan,spec,env,task,init,arrays,reference,*,b2_reference=None):
    """Live full-state forks at 3 and 7. Only fixed-target physics, no Actor/SGD.

    mjx.step returns solver fields evaluated at the pre-integration pose;
    qpos/qvel are post-integration. Keep both, with actual integrated accel.
    """
    import mujoco
    from mujoco import mjx
    from m462_ppo_warmstart_run import sample_gpu
    jax,jp=api['jax'],api['jp'];model=env.mjx_model
    _,old,raw=reference;n=16
    dynamic=spec['schema']=='B3_LOADED_B2_DYNAMIC_1'
    b2=spec['schema']=='B3_LOADED_B2_1' or dynamic
    r3local=spec['schema']=='B3_LOADED_B0_B1_R3_1' or b2
    r2=spec['schema']=='B3_LOADED_B0_B1_R2_1' or r3local
    need(spec['controls']==96 and spec['episode_wrapper_horizon']==97 and spec['prefix_controls']==8 and
         spec['snapshot_ticks']==list(LOADED_TICKS) and spec['probe_controls']==1 and
         spec['dispatched_controls_cap']==(DYN_CAP if dynamic else LOADED_B2_CAP if b2 else 480 if r3local else 544 if r2 else 352),'LOADED_HORIZON')
    need(int(env.n_substeps)==10 and abs(float(model.opt.timestep)-.002)<1e-8 and
         int(model.opt.integrator)==int(mujoco.mjtIntegrator.mjINT_EULER) and
         int(model.opt.cone)==int(mujoco.mjtCone.mjCONE_PYRAMIDAL),'LOADED_PHYSICS_ABI')
    m=env.mj_model
    need(np.array_equal(m.jnt_qposadr[1:],np.arange(7,36)) and
         np.array_equal(m.jnt_dofadr[1:],np.arange(6,35)) and
         np.array_equal(m.actuator_trnid[:,0],np.arange(1,30)) and
         np.all(m.actuator_gear[:,0]==1),'LOADED_JOINT_ABI')
    plant=np.asarray(arrays['initial_plant']);lane=np.arange(n)
    need(np.array_equal(plant,old['initial_plant']),'LOADED_PLANT')
    for k in ('initial_seed_index','initial_rng','initial_anchor','initial_qpos','initial_qvel','initial_ctrl'):
        need(np.allclose(arrays[k],old[k],atol=0 if k in ('initial_seed_index','initial_rng') else 1e-6,rtol=0),
             'LOADED_RESET_'+k)
    lo=np.maximum(m.jnt_range[1:,0],m.actuator_ctrlrange[:,0])
    hi=np.minimum(m.jnt_range[1:,1],m.actuator_ctrlrange[:,1])
    if b2:
        need(b2_reference is not None,'LOADED_B2_REFERENCE')
        names=[m.joint(i).name for i in range(1,30)]
        need(all(names[j]==side+'_'+joint+'_joint' for side,offset in (('left',0),('right',6))
                 for j,joint in ((offset,'hip_pitch'),(offset+1,'hip_roll'),(offset+3,'knee'))) and
             names[13:15]==['waist_roll_joint','waist_pitch_joint'],'LOADED_B2_JOINT_NAMES')
        kp=np.asarray(m.actuator_gainprm[:,0])
        proximal=[0,1,3,6,7,9,13,14]
        need(np.all(kp[proximal]==75.) and np.all(kp[[4,10]]==20.) and np.all(kp[[5,11]]==10.) and
             np.all(m.actuator_biasprm[proximal,1]==-kp[proximal]) and
             np.all(m.jnt_actfrclimited[np.asarray(proximal)+1]),'LOADED_B2_ACTUATOR_ABI')
        force_lo,force_hi=m.jnt_actfrcrange[1:].T
    dt=float(model.opt.timestep);ns=int(env.n_substeps)
    files={};prefix=[];snap={};state=init
    def save(name,z):
        need(all(np.isfinite(x).all() for x in z.values()),'LOADED_NONFINITE_'+name)
        out=io.BytesIO();np.savez_compressed(out,**z)
        need(sum(p['bytes'] for p in files.values())+len(out.getvalue())<=min(plan['output_cap_bytes']//2,128*1024**2),
             'LOADED_OUTPUT_CAP')
        files[name]=rt.write(slot/name,out.getvalue())
        need(sample_gpu()['used_mib']<plan['sampled_gpu_mib_cap'],'LOADED_GPU')
    def read(name):
        raw=rt.read_pinned(slot/name,files[name])
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:return dict(z)
    def state_hash(s):
        return [dict(shape=list(x.shape),dtype=str(x.dtype),sha256=digest(x.tobytes()))
                for x in (np.asarray(x) for x in jax.tree_util.tree_leaves(s))]
    def loads(metrics):
        bw=metrics['terrain_bodyweight_n']
        return jp.stack(tuple(metrics['terrain_'+k+'_n']/bw for k in
            ('left_normal','right_normal','left_shin','right_shin'))+
            ((metrics['terrain_left_normal_n']+metrics['terrain_right_normal_n']+
              metrics['terrain_left_shin_n']+metrics['terrain_right_shin_n'])/bw,
             metrics['terrain_other_ground_n']/bw),-1)
    def record_state(s):
        return dict(qpos=s.data.qpos,qvel=s.data.qvel,target=s.data.ctrl,
                    com=s.data.subtree_com[:,0,:2],loads_bw=loads(s.metrics),
                    valid=s.metrics['terrain_valid'],done=s.done,fatal=s.metrics['getup_fatal'],
                    clock=s.info['steps'],joint_excess=s.metrics['terrain_joint_excess'],
                    ctrl_excess=s.metrics['terrain_ctrl_excess'])
    step=jax.jit(task.step)
    for t in range(8):
        state=step(state,jp.asarray(raw['action'][t]));jax.block_until_ready(state)
        r={k:np.asarray(v) for k,v in record_state(state).items()}
        hist=dict(qpos=raw['qpos'][t],qvel=raw['qvel'][t],target=raw['target'][t],com=raw['com'][t])
        f=raw['feet'][t];s=raw['shins'][t];bw=raw['bw'][t]
        hist['loads_bw']=np.column_stack((f,s,f.sum(-1)+s.sum(-1),raw['other'][t]))/bw[:,None]
        residual={k:float(np.max(np.abs(r[k]-hist[k]))) for k in LOADED_PREFIX}
        prefix.append(dict(control=t+1,residual=residual,valid=bool(np.all(r['valid']==1)),
                           done=int(np.count_nonzero(r['done'])),fatal=int(np.count_nonzero(r['fatal']))))
        if t+1 in LOADED_TICKS:
            snap[t+1]=(state,state_hash(state),r)
        save('prefix_%02d.npz'%(t+1),r)
        need(np.all(r['clock']==t+1) and np.all(r['valid']==1) and np.all(r['done']==0) and
             np.all(r['fatal']==0) and np.all(r['ctrl_excess']<=1e-6) and
             (t==7 or np.all(r['joint_excess']<=1e-6)) and
             all(residual[k]<=v for k,v in LOADED_PREFIX.items()),'LOADED_PREFIX_DRIFT')
    rt.record(slot/'prefix.json',dict(rows=prefix,scope='archived delivered actions, fresh live state; not restored R4 hidden leaves'))
    # Serialize only raw witness arrays; hash every actual full state leaf.
    rt.record(slot/'loaded_fork.json',dict(snapshots={str(t):h for t,(_,h,_) in snap.items()},
        lane_seed_index=arrays['initial_seed_index'].tolist(),plant=plant.tolist(),
        qpos_adr=m.jnt_qposadr.tolist(),dof_adr=m.jnt_dofadr.tolist(),
        joint_names=[m.joint(i).name for i in range(1,30)],geom_names=[m.geom(i).name for i in range(m.ngeom)],
        joint_range=m.jnt_range[1:].tolist(),ctrl_range=m.actuator_ctrlrange.tolist(),
        force_range=m.actuator_forcerange.tolist(),joint_force_range=m.jnt_actfrcrange[1:].tolist(),
        joint_force_limited=m.jnt_actfrclimited[1:].tolist(),
        actuator_gain=m.actuator_gainprm.tolist(),actuator_bias=m.actuator_biasprm.tolist(),
        passive_damping=m.dof_damping.tolist(),dof_parentid=m.dof_parentid.tolist(),
        dof_Madr=m.dof_Madr.tolist(),dt=dt,n_substeps=ns))
    def substep(d,target):
        before=d
        after=mjx.step(model,d.replace(ctrl=target))
        c=after.contact
        # Decode pyramidal dim3 contact; all other dimensions have raw EFC data,
        # not misleading three-axis reconstructions.
        adr=jp.asarray(c.efc_address);dim=jp.asarray(c.dim)
        ix=jp.clip(adr,0,after.efc_force.shape[0]-4)
        edge=after.efc_force[ix[:,None]+jp.arange(4)]
        active=(adr>=0)&(adr<=after.efc_force.shape[0]-4)&(dim==3)&(c.dist<=c.includemargin)
        f=jp.stack((jp.sum(edge,-1),(edge[:,0]-edge[:,1])*c.friction[:,0],
                    (edge[:,2]-edge[:,3])*c.friction[:,1]),-1)
        f=jp.where(active[:,None],f,0.)
        world=jp.einsum('ni,nij->nj',f,c.frame.reshape(-1,3,3))
        typ=after.efc_type
        contact=(typ==int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL))|(typ==int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))|(typ==int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC))
        limit=typ==int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        force=lambda mask:after.efc_J.T@jp.where(mask,after.efc_force,0.)
        fc,fl,fo=force(contact),force(limit),force(~(contact|limit))
        l=rt.tr.recovery_contact_loads(jp,env,after,kneel=True,shin_gap=True)
        row=dict(pre_qpos=before.qpos,pre_qvel=before.qvel,pre_com=before.subtree_com[0,:2],
            qpos=after.qpos,qvel=after.qvel,ctrl=after.ctrl,com=after.subtree_com[0,:2],
            integrated_accel=(after.qvel-before.qvel)/dt,qacc=after.qacc,qacc_smooth=after.qacc_smooth,
            joint_anchor=after.xanchor[1:],qM=after.qM,
            actuator_force=after.actuator_force,qfrc_actuator=after.qfrc_actuator,
            qfrc_passive=after.qfrc_passive,qfrc_bias=after.qfrc_bias,qfrc_constraint=after.qfrc_constraint,
            qfrc_contact=fc,qfrc_limit=fl,qfrc_other_constraint=fo,qfrc_smooth=after.qfrc_smooth,
            qfrc_applied=after.qfrc_applied,xfrc_applied=after.xfrc_applied,
            contact_geom=c.geom,contact_pos=c.pos,contact_frame=c.frame,contact_dist=c.dist,
            contact_friction=c.friction,contact_dim=dim,contact_efc_address=adr,
            contact_margin=c.includemargin,contact_dim3_active=active,contact_force_local=f,contact_force_world=world,
            efc_type=typ,efc_force=after.efc_force,loads_bw=loads(l),contact_valid=l['terrain_contact_load_valid'],
            other_active=l['terrain_other_ground_active'])
        if b2:
            # As with XY, subtree_com is the solver/pre-integration pose;
            # qpos[2] separately reports the integrated root height.
            row.update(pre_com_z=before.subtree_com[0,2],com_z=after.subtree_com[0,2],
                shin_gap_m=jp.stack((l['terrain_left_shin_gap'],l['terrain_right_shin_gap'])))
        if dynamic:row['foot_xy']=after.geom_xpos[jp.asarray(env._feet_geom_id),:2]
        return after,row
    def one(d,target):
        return jax.lax.scan(lambda c,_:substep(c,target),d,None,length=ns)[1]
    # Single batched executable with explicit operands; target and state vary, shapes do not.
    run=jax.jit(jax.vmap(one))
    perm=np.roll(lane,1)
    def evaluate(s,target,order=lane):
        d=jax.tree_util.tree_map(lambda x:x[order],s.data)
        batch=jax.device_get(run(d,jp.asarray(target[order])))
        z={k:np.swapaxes(np.asarray(v),0,1)[:,np.argsort(order)] for k,v in batch.items()}
        need(np.array_equal(z['pre_qpos'][0],np.asarray(s.data.qpos)) and
             np.array_equal(z['pre_qvel'][0],np.asarray(s.data.qvel)) and
             np.array_equal(z['ctrl'],np.broadcast_to(target,z['ctrl'].shape)) and
             np.all(z['contact_valid']==1) and
             np.max(np.abs(z['qfrc_constraint']-z['qfrc_contact']-z['qfrc_limit']-z['qfrc_other_constraint']))<=.01,
             'LOADED_SUBSTEP_ABI')
        return z
    nulls={};baselines={};response={};counts=dict(prefix=128,b0=0,b1=0)
    if r2:
        perm2=np.roll(lane,7)
        # Two same-order repetitions and two different rotations; all arms
        # use the exact same saved input state and compiled kernel.
        orders=(lane,lane,perm) if r3local else (lane,lane,lane,perm,perm2)
        null_arms=LOADED_R3_NULL_ARMS if r3local else LOADED_R2_NULL_ARMS
        for t,(s,h,r) in snap.items():
            production=read('prefix_%02d.npz'%(t+1));base=production['target']
            names=['t%d_%s.npz'%(t,k) for k in null_arms]
            for name,order in zip(names,orders):save(name,evaluate(s,base,order))
            reps=[read(name) for name in names];counts['b0']+=len(reps)*n
            origin=np.asarray(s.data.geom_xpos)[lane,np.asarray(env._feet_geom_id)[plant],:2]
            nulls[str(t)]=loaded_r3_local_null(reps,production,plant,origin,
                spec['retained_noise'][str(t)],spec['prior_held_lanes'][str(t)]) if r3local else loaded_r2_null(reps,production,plant,origin)
            baselines[t]=reps[0]
            need(h==state_hash(s),'LOADED_FORK_MUTATION')
        rt.record(slot/'b0_null.json',dict(tolerances=LOADED_R2_NULL,wrench_tolerances=LOADED_R2_WRENCH,
            checks=nulls,permutations=[x.tolist() for x in orders],passed=all(x['passed'] for x in nulls.values())))
        if dynamic:
            counts=dict(prefix=counts['prefix'],local_null=counts['b0'],dynamic_null=0,dynamic_signed=0)
            dynamic_null_summary={}
            fields=('pre_qpos','pre_qvel','qpos','qvel','ctrl','pre_com','com','pre_com_z','com_z',
                    'foot_xy','loads_bw','shin_gap_m','contact_valid','other_active','qfrc_actuator')
            def sequence(d,targets):
                def control(c,target):
                    def tick(x,_):
                        after,row=substep(x,target)
                        return after,{k:row[k] for k in fields}
                    return jax.lax.scan(tick,c,None,length=ns)
                return jax.lax.scan(control,d,targets)[1]
            run_sequence=jax.jit(jax.vmap(sequence))
            def seq_eval(s,targets,order):
                data=jax.tree_util.tree_map(lambda x:x[order],s.data)
                batch=jax.device_get(run_sequence(data,jp.asarray(targets[:,order].transpose(1,0,2))))
                z={k:np.moveaxis(np.asarray(v),0,2)[:,:,np.argsort(order)] for k,v in batch.items()}
                need(np.array_equal(z['pre_qpos'][0,0],np.asarray(s.data.qpos)) and
                     np.array_equal(z['pre_qvel'][0,0],np.asarray(s.data.qvel)) and
                     np.array_equal(z['ctrl'],np.broadcast_to(targets[:,None],z['ctrl'].shape)),'DYN_SEQUENCE_ABI')
                return z
            for t,(s,h,r) in snap.items():
                eligible=np.asarray([x['eligible'] for x in nulls[str(t)]['lanes']],dtype=bool)
                if not np.any(eligible):continue
                base=np.array(raw['target'][t:t+len(DYN_PULSE)],dtype=np.float32,copy=True)
                # This is the archived open-loop target stream, not a new Actor rollout.
                need(np.allclose(base[0],baselines[t]['ctrl'][0],atol=LOADED_PREFIX['target'],rtol=0),'DYN_BASE_BIND')
                base[0]=baselines[t]['ctrl'][0]
                targets,scale=loaded_dynamic_targets(base,r['target'],lo,hi,plant,kp,eligible)
                if not np.any(scale):continue
                def dispatch(label,q,order,kind):
                    name=f't{t}_dyn_{label}.npz';save(name,seq_eval(s,q,order))
                    counts[kind]+=len(DYN_PULSE)*n
                    return read(name)
                null_runs=[dispatch(k,base,order,'dynamic_null') for k,order in zip(LOADED_R3_NULL_ARMS,orders)]
                # First control must reproduce same-state local null (per lane).
                for z,old_null in zip(null_runs,[read(f't{t}_{a}.npz') for a in LOADED_R3_NULL_ARMS]):
                    for k,cap in LOADED_R2_NULL.items():
                        d=np.abs(z[k][0].astype(float)-old_null[k])
                        eligible &= np.max(d.reshape(ns,n,-1),axis=(0,2))<=cap
                eligible=loaded_dynamic_null(null_runs,eligible)
                dynamic_null_summary[str(t)]=dict(eligible_lanes=np.flatnonzero(eligible).tolist(),
                    held_lanes=np.flatnonzero(~eligible).tolist())
                targets,scale=loaded_dynamic_targets(base,r['target'],lo,hi,plant,kp,eligible)
                if not np.any(scale):continue
                pairs={}
                for name in DYN_ALLOC:
                    pairs[name]=[]
                    for j,order in enumerate((lane,perm),1):
                        if j==1:
                            p=dispatch(f'{name}_positive_{j}',targets[name,1],order,'dynamic_signed')
                            q=dispatch(f'{name}_negative_{j}',targets[name,-1],order,'dynamic_signed')
                        else:
                            q=dispatch(f'{name}_negative_{j}',targets[name,-1],order,'dynamic_signed')
                            p=dispatch(f'{name}_positive_{j}',targets[name,1],order,'dynamic_signed')
                        pairs[name].append((p,q))
                origin=np.asarray(s.data.geom_xpos)[lane,np.asarray(env._feet_geom_id)[plant],:2]
                response[str(t)]=loaded_dynamic_score(null_runs,pairs,scale,plant,origin,
                    m.jnt_range[1:,0],m.jnt_range[1:,1],force_lo,force_hi,eligible)
                need(h==state_hash(s),'DYN_FORK_MUTATION')
            poses={r['pose'] for v in response.values() for rows in v.values() for r in rows if r['witness']}
            clear_poses={r['pose'] for v in response.values() for rows in v.values() for r in rows if r['clearance']}
            status='REVIEW_DYNAMIC_TRANSFER' if {2,4}<=poses else 'HOLD_DYNAMIC_TRANSFER'
            need(counts['prefix']==128 and counts['local_null']==96 and
                 counts['dynamic_null']==len(dynamic_null_summary)*3*n*len(DYN_PULSE) and
                 counts['dynamic_signed']==len(response)*8*n*len(DYN_PULSE) and sum(counts.values())<=DYN_CAP,'DYN_BUDGET')
            rt.record(slot/'directional_report.json',dict(recommended=status,counts=counts,local_null=nulls,
                dynamic=response,dynamic_null=dynamic_null_summary,witness_poses=sorted(poses),clearance_poses=sorted(clear_poses),raw=files,
                trace=rt.receipt(slot/'loaded_fork.json'),retained_b2=DYN_PINS['directional_report.json'],
                scientific_acceptance=False,training_authorized=False,optimizer_updates=0,
                scope='open-loop target perturbation over 8 controls plus 4 unperturbed targets; simulation only; no Actor continuation or PPO'))
            return
        if b2:
            counts=dict(prefix=counts['prefix'],local_null=counts['b0'],proximal=0,mix=0)
            for t,(state0,h,r) in snap.items():
                eligible=np.asarray([x['eligible'] for x in nulls[str(t)]['lanes']],dtype=bool)
                if not np.any(eligible):continue
                a=baselines[t];base=a['ctrl'][0]
                targets,deltas,indices=loaded_b2_targets(base,r['target'],lo,hi,plant,kp,eligible)
                origin=np.asarray(state0.data.geom_xpos)[lane,np.asarray(env._feet_geom_id)[plant],:2]
                reps=[read(f't{t}_{arm}.npz') for arm in LOADED_R3_NULL_ARMS]
                def pair_run(name,positive,negative):
                    pairs=[]
                    for rep,order in enumerate((lane,perm),1):
                        pf=f't{t}_{name}_positive_{rep}.npz';mf=f't{t}_{name}_negative_{rep}.npz'
                        if rep==1:save(pf,evaluate(state0,positive,order));save(mf,evaluate(state0,negative,order))
                        else:save(mf,evaluate(state0,negative,order));save(pf,evaluate(state0,positive,order))
                        pairs.append((read(pf),read(mf)))
                    return pairs
                rows={}
                for axis,(j,torque) in LOADED_B2_AXES.items():
                    pairs=pair_run(axis,targets[axis+'_positive'],targets[axis+'_negative'])
                    counts['proximal']+=4*n
                    rows[axis]=loaded_b2_signal(pairs,reps,plant,indices[axis],origin,
                        b2_reference['history'][str(t)][axis],deltas[axis],torque,
                        m.jnt_range[1:,0],m.jnt_range[1:,1],force_lo,force_hi,
                        b2_reference['benchmark'][str(t)]['roll' if 'roll' in axis else 'pitch'])
                    for i,row in enumerate(rows[axis]):
                        row.update(null_eligible=bool(eligible[i]),masked_baseline=bool(deltas[axis][i]==0))
                    del pairs
                mix,chosen=loaded_b2_select_mix(rows,targets,base,eligible)
                mixed=[]
                if any(x['components'] for x in chosen):
                    reverse=base-(mix-base)
                    need(all(np.all(x>=lo-1e-6) and np.all(x<=hi+1e-6) and
                             np.all(np.abs(x-r['target'])<=.100001) for x in (mix,reverse)) and
                         np.all(np.sum(np.abs((mix-base)*kp),axis=1)<=.20001),'LOADED_B2_MIX_BUDGET')
                    pairs=pair_run('mix',mix,reverse);counts['mix']+=4*n
                    mixed=loaded_b2_mix_review(pairs,reps,chosen,plant,origin,
                        m.jnt_range[1:,0],m.jnt_range[1:,1],force_lo,force_hi,
                        b2_reference['history'][str(t)])
                    del pairs
                baseline_obs=loaded_b2_observables(a,plant,np.zeros(n,dtype=int),origin)
                response[str(t)]=dict(axes=rows,selection=chosen,mix=mixed,
                    baseline={k:baseline_obs[k].tolist() for k in LOADED_B2_TASK_FIELDS})
                need(h==state_hash(state0),'LOADED_B2_FORK_MUTATION')
            need(counts['prefix']==128 and counts['local_null']==96 and counts['proximal']==320*len(response) and
                 counts['mix']==64*sum(bool(r['mix']) for r in response.values()) and
                 sum(counts.values())<=spec['dispatched_controls_cap'],'LOADED_B2_BUDGET')
            rt.record(slot/'directional_report.json',dict(
                recommended='REVIEW_PROXIMAL_RESPONSE' if response else 'HOLD_B2_LOCAL_NULL',
                local_null=nulls,b2=response,counts=counts,raw=files,trace=rt.receipt(slot/'loaded_fork.json'),
                retained_b1=LOADED_B2_PINS['directional_report.json'],
                scientific_acceptance=False,training_authorized=False,optimizer_updates=0,
                scope='one-control proximal and conditional two-axis coordinated target forks; selected on same snapshots, not a policy or recovery test'))
            return
        if r3local or all(x['passed'] for x in nulls.values()):
            for t,(s,h,r) in snap.items():
                eligible=np.asarray([x['eligible'] for x in nulls[str(t)]['lanes']],dtype=bool) if r3local else np.ones(n,dtype=bool)
                if not np.any(eligible):continue
                a=baselines[t];base=a['ctrl'][0]
                targets,deltas=loaded_targets(base,r['target'],lo,hi,plant)
                if r3local:loaded_r3_mask_targets(base,targets,deltas,eligible)
                origin=np.asarray(s.data.geom_xpos)[lane,np.asarray(env._feet_geom_id)[plant],:2]
                rows={}
                for name,j in (('pitch',4),('roll',5)):
                    pairs=[];physical=[]
                    for rep,order in enumerate((lane,perm),1):
                        k=name+'_positive';l=name+'_negative'
                        pf='t%d_%s_%d.npz'%(t,k,rep);mf='t%d_%s_%d.npz'%(t,l,rep)
                        # Reverse sign execution order on the second repetition.
                        if rep==1:save(pf,evaluate(s,targets[k],order));save(mf,evaluate(s,targets[l],order))
                        else:save(mf,evaluate(s,targets[l],order));save(pf,evaluate(s,targets[k],order))
                        p,m1=read(pf),read(mf);counts['b1']+=2*n;pairs.append((p,m1))
                        physical.append(loaded_response(a,p,m1,deltas[name],plant,j,m.jnt_range[1:,0],
                            m.jnt_range[1:,1],origin,dict(com=LOADED_R2_NULL['com'])))
                    rows[name]=dict(repetitions=physical,paired=loaded_r2_signal(pairs,
                        nulls[str(t)]['per_lane_noise'][name],plant,j,origin,deltas[name],physical))
                    if r3local:
                        for i,row in enumerate(rows[name]['paired']):
                            row['null_eligible']=bool(eligible[i])
                            row['masked_baseline']=not bool(eligible[i])
                response[str(t)]=rows
                need(h==state_hash(s),'LOADED_FORK_MUTATION')
        need(sum(counts.values())==(224+128*len(response) if r3local else 544 if response else 288),'LOADED_R2_BUDGET')
        rt.record(slot/'directional_report.json',dict(recommended='REVIEW_LOADED_RESPONSE' if response else 'HOLD_B0_NULL',
            b0=nulls,b1=response,counts=counts,raw=files,trace=rt.receipt(slot/'loaded_fork.json'),
            scientific_acceptance=False,training_authorized=False,optimizer_updates=0,
            scope=('R3 local-admission masked signed physics-only diagnostic' if r3local else 'R2 replicated signed physics-only diagnostic')+'; no production changes, no training admission'))
        return
    for t,(s,h,r) in snap.items():
        # Target is taken from a regular task.step of this very same state,
        # already captured as prefix t+1. No second production rollout.
        with np.load(slot/('prefix_%02d.npz'%(t+1)),allow_pickle=False) as q:production=dict(q)
        base=production['target']
        a=evaluate(s,base);save('t%d_baseline.npz'%t,a)
        same=evaluate(s,base);save('t%d_null_same.npz'%t,same)
        rotated=evaluate(s,base,perm);save('t%d_null_rotated.npz'%t,rotated)
        counts['b0']+=3*n
        # Score the durable raw arrays, not an unpersisted device result.
        a=read('t%d_baseline.npz'%t)
        nulls[str(t)]=loaded_null(a,read('t%d_null_same.npz'%t),read('t%d_null_rotated.npz'%t),production)
        baselines[t]=a
        need(h==state_hash(s),'LOADED_FORK_MUTATION')
    rt.record(slot/'b0_null.json',dict(tolerances=LOADED_NULL,checks=nulls,
        permutation=perm.tolist(),passed=all(x['passed'] for x in nulls.values())))
    if all(x['passed'] for x in nulls.values()):
        for t,(s,h,r) in snap.items():
            a=baselines[t];base=a['ctrl'][0]
            targets,deltas=loaded_targets(base,r['target'],lo,hi,plant)
            rows={}
            origin=np.asarray(s.data.geom_xpos)[lane,np.asarray(env._feet_geom_id)[plant],:2]
            for name,j in (('pitch',4),('roll',5)):
                p=evaluate(s,targets[name+'_positive']);save('t%d_%s_positive.npz'%(t,name),p)
                m1=evaluate(s,targets[name+'_negative']);save('t%d_%s_negative.npz'%(t,name),m1)
                counts['b1']+=2*n
                rows[name]=loaded_response(a,read('t%d_%s_positive.npz'%(t,name)),
                    read('t%d_%s_negative.npz'%(t,name)),deltas[name],plant,j,
                    m.jnt_range[1:,0],m.jnt_range[1:,1],origin,nulls[str(t)]['rotated_max_abs'])
            response[str(t)]=rows
            need(h==state_hash(s),'LOADED_FORK_MUTATION')
    need(sum(counts.values())<=spec['dispatched_controls_cap'],'LOADED_BUDGET')
    rt.record(slot/'directional_report.json',dict(recommended='REVIEW_LOADED_RESPONSE' if response else 'HOLD_B0_NULL',
        b0=nulls,b1=response,counts=counts,raw=files,trace=rt.receipt(slot/'loaded_fork.json'),
        scientific_acceptance=False,training_authorized=False,optimizer_updates=0,
        scope='physics-only fixed-target local fork, not policy outperformance; no reward, PD, or solver change'))


# B2-SEARCH: bounded action-space trajectory discovery through production mapping.
# Neither a new controller nor a training admission; do not consume trajectories in PPO.
SEARCH_PRIOR='b3_loaded_b2_dynamic_c3d629d5fa0f6f7cf79a3b231868f1da2a3081481b6220404c8361bf29f23cd8'
SEARCH_ARCHIVE='iarl_v1_b2_dynamic_outer_check_Sir1MsE5.tar.gz'
SEARCH_ARCHIVE_SHA='47607450d45d5f8607a091ab45401ba700e914cf535f1d02cf4ea2bc0fb25ca2'
SEARCH_INNER='iarl_v1_loaded_b2_dynamic_check_bAOSAkzW.tar.gz'
SEARCH_INNER_SHA='efa04386a345ec0087630e3be72dccba6b7d7dc63d7a52ef53258f3a9680bbde'
SEARCH_PINS={
 'plan.json':dict(bytes=22177,sha256=SEARCH_PRIOR.rsplit('_',1)[1]),
 'complete.json':dict(bytes=587,sha256='05fbfecfffbc6d24058f6bb0a7edc06e65cc275c47afb2659ae00413e3f78339'),
 'directional_report.json':dict(bytes=761414,sha256='c93b316fa7be9a2cf1277afa54f95bd7aefe3b6133f96fb2deb3dab3c236e529'),
 'b0_null.json':dict(bytes=30676,sha256='8a1c3506fc8b1212bab6cb1d20adc6f93f868e2132fe89bdffb14098e56bd280'),
 'loaded_fork.json':dict(bytes=162243,sha256='5df304a28116e91f2d15dd53a542872dc2b2fbe073b6521f8bc8f59e613daf47'),
 'gpu.json':dict(bytes=110,sha256='1498e87f6b46a8f96952a7660ba1b685a33f7233b9c3cd05fc844cc8237c9f5d'),
 'fork.json':dict(bytes=48167,sha256='a87e4f463ea90d9e7fd63107176aae5ef6a84e627e7dbe03577b08c8a91d7b90'),
 'directional_reset.npz':dict(bytes=59201,sha256='d897a8d8fb9258401f6e1ac52c7e15e0883501cde985d3740bb944631e12da0b'),
 'parent_binding.json':dict(bytes=357,sha256='3c1f33846d8bf1ddcc44c5bea3f6fb2eed075efb7c8d1ca58a7bacbbfb83114f')}
SEARCH_HORIZON=40
SEARCH_PULSE=24
SEARCH_BATCH=16
SEARCH_DISCOVERY=(4,12)
SEARCH_VALIDATION=(5,6,13,14)
SEARCH_AMPLITUDE=.65
SEARCH_SEED=26031843
SEARCH_CAP=2*SEARCH_BATCH*len(SEARCH_DISCOVERY)*SEARCH_HORIZON+8*len(SEARCH_VALIDATION)*SEARCH_HORIZON
SEARCH_GATES=dict(com_m=.001,load_bw=.02,root_loss_m=.001,slip_m=.005,
                  shin_gap_m=.001,shin_unloaded_bw=.01,release_dwell=3)


def search_prior(storage,parent,model):
    """Read-only exact dynamic STOP; verify all 36 raw operands and finite reset."""
    storage=Path(storage);base=storage/SEARCH_PRIOR
    pin=lambda x:dict(bytes=len(x),sha256=digest(x))
    if base.is_dir():
        need(not base.is_symlink(),'SEARCH_PRIOR_PATH')
        def get(k):
            p=base/k
            need(p.is_file() and not p.is_symlink(),'SEARCH_PRIOR_MEMBER')
            return p.read_bytes()
        meta={k:get(k) for k in SEARCH_PINS}
        need(all(pin(meta[k])==v for k,v in SEARCH_PINS.items()),'SEARCH_PRIOR_PIN')
        raw={k:get(k) for k in json.loads(meta['directional_report.json'])['raw']}
    else:
        archive=storage/SEARCH_ARCHIVE
        inner=storage/SEARCH_INNER
        if inner.is_file() and not inner.is_symlink():
            blob=inner.read_bytes()
        else:
            need(archive.is_file() and not archive.is_symlink(),'SEARCH_ARCHIVE_MISSING')
            outer=archive.read_bytes();need(digest(outer)==SEARCH_ARCHIVE_SHA,'SEARCH_ARCHIVE_PIN')
            with tarfile.open(fileobj=io.BytesIO(outer),mode='r:gz') as tar:
                member=tar.getmember(SEARCH_INNER)
                need(member.isfile() and member.size<=128*1024**2,'SEARCH_INNER_MEMBER')
                blob=tar.extractfile(member).read()
        need(digest(blob)==SEARCH_INNER_SHA,'SEARCH_INNER_PIN')
        items={}
        with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
            for member in tar:
                if member.isdir():continue
                need(member.isfile() and member.size<=128*1024**2,'SEARCH_MEMBER')
                parts=member.name.split('/')
                if parts[0]==SEARCH_PRIOR:
                    need(len(parts)==2 and parts[1] not in items,'SEARCH_LAYOUT')
                    items[parts[1]]=tar.extractfile(member).read()
        meta={k:items[k] for k in SEARCH_PINS}
        need(all(pin(meta[k])==v for k,v in SEARCH_PINS.items()),'SEARCH_PRIOR_PIN')
        raw={k:items[k] for k in json.loads(meta['directional_report.json'])['raw']}
    old,end,rep,binding=(json.loads(meta[k]) for k in ('plan.json','complete.json','directional_report.json','parent_binding.json'))
    need(old['schema']=='B3_LOADED_B2_DYNAMIC_1' and old['source']=='b9c80f28fc01f7e26c3fe80cb7c603f0baabc681'
         and old['parent']==parent==binding['policy'] and old['model']==model==binding['model'] and old['seed']==26031841
         and end['status']==rep['recommended']=='HOLD_DYNAMIC_TRANSFER' and not rep['witness_poses'] and not rep['clearance_poses']
         and end['counts']==rep['counts']==dict(prefix=128,local_null=96,dynamic_null=1152,dynamic_signed=3072)
         and end['optimizer_updates']==end['new_training_steps']==rep['optimizer_updates']==0
         and not end['training_authorized'] and not rep['training_authorized'] and not rep['scientific_acceptance']
         and end['report']==SEARCH_PINS['directional_report.json'] and end['null']==SEARCH_PINS['b0_null.json']
         and end['fork']==SEARCH_PINS['loaded_fork.json'] and end['gpu']==SEARCH_PINS['gpu.json']
         and len(raw)==36 and all(pin(raw[k])==v for k,v in rep['raw'].items()),'SEARCH_PRIOR_SCOPE')
    for k,data in {**raw,'directional_reset.npz':meta['directional_reset.npz']}.items():
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            need(all(np.isfinite(z[v]).all() for v in z.files),'SEARCH_PRIOR_FINITE_'+k)
    need(set(SEARCH_DISCOVERY+SEARCH_VALIDATION)<=set(rep['dynamic_null']['3']['eligible_lanes'])
         and not set(SEARCH_DISCOVERY)&set(SEARCH_VALIDATION),'SEARCH_PRIOR_SELECTION')
    return dict(raw_pins=rep['raw'],prior_null=rep['dynamic_null'])


def search_basis(plant):
    """Six action-space directions; no direct torques or target override."""
    p=np.asarray(plant,dtype=int);n=len(p);out=np.zeros((n,6,29),np.float32)
    lane=np.arange(n);s=6*p;f=6*(1-p);mirror=1-2*p
    out[lane,0,s+4]=-1.;out[:,0,14]=-.5  # stance steering
    out[lane,1,s]=1.                     # stance hip rise
    out[lane,2,s+1]=mirror;out[lane,2,s+5]=-.5*mirror
    out[lane,2,f+1]=-.5*mirror;out[:,2,13]=.5*mirror  # signed lateral combination
    out[lane,3,f]=1.;out[lane,4,f+3]=1.;out[lane,5,f+4]=1.  # initially kneeling leg
    return out


def search_initial(n):
    """One shared zero, twelve signed single primitives, three phased mixes."""
    x=np.zeros((SEARCH_BATCH,n,2,6),np.float32)
    for i in range(6):
        x[1+2*i,:,:,i]=1.;x[2+2*i,:,:,i]=-1.
    x[13,:,0]=[1,.5,0,0,0,0];x[13,:,1]=[.7,.6,0,1,-1,.5]
    x[14,:,0]=[1,.5,1,0,0,0];x[14,:,1]=[.5,1,.5,-1,1,-.5]
    x[15,:,0]=[1,.5,-1,0,0,0];x[15,:,1]=[.5,1,-.5,1,1,.5]
    return x


def search_refine(best):
    """Exactly one fixed-seed refinement; no automatic retry."""
    b=np.asarray(best,np.float32);rng=np.random.default_rng(SEARCH_SEED)
    x=np.clip(b[None]+rng.uniform(-.5,.5,size=(SEARCH_BATCH,)+b.shape),-1.,1.).astype(np.float32)
    x[0]=0.;x[1]=b
    return x


def search_action(xp,actor,basis,coeff,t):
    # First target remains the exact settled anchor. Smooth phase transition;
    # t>=24 restores unmodified Actor (closed-loop on the perturbed state).
    blend=xp.clip((t-8)/8.,0.,1.)
    cv=(1-blend)*coeff[:,0]+blend*coeff[:,1]
    d=xp.einsum('ni,nij->nj',cv,basis)
    d=d/xp.maximum(1.,xp.max(xp.abs(d),axis=-1,keepdims=True))
    envelope=xp.minimum(xp.minimum(t/4.,(SEARCH_PULSE-t)/4.),1.)
    envelope=xp.maximum(envelope,0.)
    return xp.where(t>=SEARCH_PULSE,actor,xp.clip(actor+SEARCH_AMPLITUDE*envelope*d,-1.,1.))


def search_metrics(z,plant,origin,start_com,start_root,force_lo,force_hi):
    """Independent endpoint scoring. No policy reward is an optimization objective."""
    n=len(plant);lane=np.arange(n);plant=np.asarray(plant);free=1-plant
    start_dist=np.linalg.norm(start_com-origin,axis=-1)
    fixed=start_dist-np.linalg.norm(z['com']-origin,axis=-1)
    live=start_dist-np.linalg.norm(z['com']-z['foot_xyz'][:,lane,plant,:2],axis=-1)
    loads=z['loads_bw']
    clean=(z['live'].astype(bool)&z['valid'].astype(bool)&(z['done']==0)&(z['fatal']==0)&
           (z['joint_excess']<=1e-6)&(z['ctrl_excess']<=1e-6)&(loads[...,4]>=.5)&(loads[...,5]<=.01)&
           (~z['other_active'].astype(bool))&np.all((z['actuator_nm']>=force_lo-.01)&(z['actuator_nm']<=force_hi+.01),axis=-1))
    return dict(com=np.minimum(fixed,live),stance=loads[:,lane,plant],shin=loads[:,lane,2+free],
        root=z['qpos'][...,2]-start_root,gap=z['shin_gap'][:,lane,free],
        slip=np.linalg.norm(z['foot_xyz'][:,lane,plant,:2]-origin,axis=-1),
        clean=np.logical_and.accumulate(clean,axis=0))


def search_gate(p,b,*,noise=None,reverse=None):
    """Three consecutive unmodified-Actor controls; require true absolute and relative approach."""
    n=p['com'].shape[1];noise={} if noise is None else noise
    threshold=lambda k,f:np.maximum(f,2*np.asarray(noise.get(k,0.)))
    c=threshold('com',SEARCH_GATES['com_m'])
    load=threshold('stance',SEARCH_GATES['load_bw'])
    shin=threshold('shin',SEARCH_GATES['load_bw'])
    good=(p['clean']&b['clean']&(p['com']>=c)&(p['com']-b['com']>=c)&
          (np.diff(p['com'],axis=0,prepend=np.zeros((1,n)))>0)&
          (p['stance']-b['stance']>=load)&(b['shin']-p['shin']>=shin)&
          (p['root']>=0)&(p['root']-b['root']>=-SEARCH_GATES['root_loss_m'])&(p['slip']<=SEARCH_GATES['slip_m']))
    if reverse is not None:good &= reverse['clean']&(p['com']-reverse['com']>=c)
    clearance=good&(p['gap']>SEARCH_GATES['shin_gap_m'])&(p['shin']<=SEARCH_GATES['shin_unloaded_bw'])&(p['stance']>=.1)
    return good,clearance


def search_dwell(mask):
    d=SEARCH_GATES['release_dwell']
    return np.logical_or.reduce([np.all(mask[t:t+d],axis=0) for t in range(SEARCH_PULSE,SEARCH_HORIZON-d+1)])


def search_rank(metrics,base):
    """Rank clean pulse paths by bottleneck task progress, not delivered reward.
    The score is not a scientific gate. Absolute progress and load must later pass.
    """
    end=slice(SEARCH_PULSE-4,SEARCH_PULSE)
    a=np.stack([metrics['com'][end]/.001,(metrics['com'][end]-base['com'][end])/.001,
                (metrics['stance'][end]-base['stance'][end])/.02,(base['shin'][end]-metrics['shin'][end])/.02,
                metrics['root'][end]/.001],axis=-1).mean(axis=0)
    score=np.min(np.clip(a,-50,50),axis=-1)+.01*np.mean(np.clip(a,-50,50),axis=-1)
    clean=metrics['clean'][SEARCH_PULSE-1]&base['clean'][SEARCH_PULSE-1]&(metrics['slip'][end].max(axis=0)<=.005)
    return np.where(clean,score,-1e9)


def search_delivered(z,baseline,reverse=None):
    """Require applied action and actual delivered target contrast during intervention."""
    a=np.max(np.abs(z['action'][:SEARCH_PULSE]-z['actor'][:SEARCH_PULSE]),axis=(0,2))>1e-4
    a &= np.max(np.abs(z['target'][:SEARCH_PULSE]-baseline['target'][:SEARCH_PULSE]),axis=(0,2))>1e-4
    if reverse is not None:a &= np.max(np.abs(z['target'][:SEARCH_PULSE]-reverse['target'][:SEARCH_PULSE]),axis=(0,2))>1e-4
    return a


def search_null(traces):
    """Unchanged B2 numerical caps across matched valid common prefixes.
    Later invalid/terminal rows cannot establish a null pass.
    """
    n=traces[0]['com'].shape[1];ok=np.ones(n,bool)
    for k,cap in LOADED_R2_NULL.items():
        spread=np.ptp(np.stack([z[k].astype(float) for z in traces]),axis=0)
        ok &= np.max(spread.reshape(SEARCH_HORIZON,n,-1),axis=(0,2))<=cap
    for z in traces:
        ok &= np.all(z['live']&z['valid']&(z['done']==0)&(z['fatal']==0),axis=0)
    return ok


def search_native(rt,api,slot,plan,spec,env,task,init,arrays,parent,reference):
    """Simulation-only discovery on two training lanes, independent repeated validation on four.
    Reuse actual CP3 Actor, EpisodeWrapper and production action/target mapping.
    """
    from m462_ppo_warmstart_run import sample_gpu
    jax,jp=api['jax'],api['jp'];h=SEARCH_HORIZON
    _,old,_=reference
    for k in ('initial_seed_index','initial_rng','initial_anchor','initial_qpos','initial_qvel','initial_ctrl'):
        need(np.allclose(arrays[k],old[k],atol=0 if k in ('initial_seed_index','initial_rng') else 1e-6,rtol=0),'SEARCH_RESET_'+k)
    names=[env.mj_model.joint(i).name for i in range(1,30)]
    expect=[side+'_'+j+'_joint' for side in ('left','right') for j in
            ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]+['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
    need(names[:15]==expect and np.array_equal(env.mj_model.jnt_qposadr[1:],np.arange(7,36))
         and np.array_equal(env.mj_model.jnt_dofadr[1:],np.arange(6,35)) and
         np.array_equal(env.mj_model.actuator_trnid[:,0],np.arange(1,30)) and np.all(env.mj_model.actuator_gear[:,0]==1),'SEARCH_JOINT_ABI')
    limits=np.asarray(env.mj_model.jnt_actfrcrange[1:]);need(np.all(env.mj_model.jnt_actfrclimited[1:]),'SEARCH_FORCE_ABI')
    plant=np.asarray(arrays['initial_plant']);ids=jp.asarray(env._feet_geom_id)
    need(np.array_equal(plant,np.repeat([0,1,0,1],4)),'SEARCH_PLANT')
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    init_hash=[digest(np.asarray(x).tobytes()) for x in jax.tree_util.tree_leaves(init)]
    files={};counts=dict(search_initial=0,search_refine=0,validation=0)
    rt.record(slot/'loaded_fork.json',dict(initial_leaf_sha256=init_hash,plant=plant.tolist(),joint_names=names,
        scope='actual native reset, no pose injection; two discovery and four validation repeats',discovery=list(SEARCH_DISCOVERY),validation=list(SEARCH_VALIDATION)))
    def choose(mask,a,b):
        return jax.tree_util.tree_map(lambda x,y:jp.where(mask.reshape(mask.shape+(1,)*(x.ndim-1)),x,y),a,b)
    def scan(s,coeff,basis):
        n=coeff.shape[0]
        def body(c,t):
            state,live=c;safe=choose(live,state,s)
            actor,_=policy(safe.obs,jax.random.fold_in(jax.random.PRNGKey(spec['seed']+1),t))
            action=search_action(jp,actor,basis,coeff,t)
            after=task.step(safe,action);m=after.metrics;bw=m['terrain_bodyweight_n']
            feet=jp.stack((m['terrain_left_normal_n'],m['terrain_right_normal_n']),-1)/bw[:,None]
            shins=jp.stack((m['terrain_left_shin_n'],m['terrain_right_shin_n']),-1)/bw[:,None]
            load=jp.concatenate((feet,shins,(feet.sum(-1)+shins.sum(-1))[:,None],(m['terrain_other_ground_n']/bw)[:,None]),axis=-1)
            valid=(m['terrain_valid']==1)&(m['getup_command_protocol_fault']==0)&jp.all(jp.isfinite(action),axis=-1)&jp.isfinite(after.reward)
            row=dict(live=live,valid=valid,done=after.done,fatal=m['getup_fatal'],clock=after.info['steps'],truncation=after.info['truncation'],
                qpos=after.data.qpos,qvel=after.data.qvel,com=after.data.subtree_com[:,0,:2],foot_xyz=after.data.geom_xpos[:,ids,:],
                loads_bw=load,other_active=m['terrain_other_ground_active'],joint_excess=m['terrain_joint_excess'],
                ctrl_excess=m['terrain_ctrl_excess'],shin_gap=jp.stack((m['terrain_left_shin_gap'],m['terrain_right_shin_gap']),-1),
                actuator_nm=after.data.qfrc_actuator[:,6:],action=action,actor=actor,target=after.data.ctrl,reward=after.reward)
            return (choose(live&valid,after,state),live&valid&(after.done==0)),row
        return jax.lax.scan(body,(s,jp.ones(n,jp.bool_)),jp.arange(h))[1]
    run=jax.jit(jax.vmap(scan,in_axes=(None,0,None)))
    def dispatch(label,indices,coeff,kind,*,order=None):
        indices=np.asarray(indices);n=len(indices);order=np.arange(n) if order is None else np.asarray(order)
        state=jax.tree_util.tree_map(lambda x:x[indices[order]],init)
        basis=jp.asarray(search_basis(plant[indices[order]]))
        batch=jax.device_get(run(state,jp.asarray(coeff[:,order]),basis))
        z={k:np.asarray(v)[:,:,np.argsort(order)] for k,v in batch.items()}
        need(all(np.isfinite(v).all() for v in z.values()),'SEARCH_NONFINITE_'+label)
        need(np.allclose(z['target'][:,0],arrays['initial_anchor'][indices][None],atol=1e-6,rtol=0),'SEARCH_FIRST_ANCHOR')
        need(np.max(np.abs(z['action']))<=1.000001 and np.max(np.abs(z['action'][:,:,]-z['actor']))<=SEARCH_AMPLITUDE+1e-6
             and np.array_equal(z['action'][:,SEARCH_PULSE:],z['actor'][:,SEARCH_PULSE:]),'SEARCH_ACTION_BIND')
        for i in range(len(coeff)):rt.b2_verify_probe_clock(np,z['live'][i],z['clock'][i],z['truncation'][i],h,n)
        stream=io.BytesIO();np.savez_compressed(stream,**z,coeff=coeff,lanes=indices,permutation=order)
        name=label+'.npz';files[name]=rt.write(slot/name,stream.getvalue())
        counts[kind]+=len(coeff)*n*h
        need(sum(counts.values())<=SEARCH_CAP and sum(x['bytes'] for x in files.values())<=min(plan['output_cap_bytes']//2,128*1024**2),'SEARCH_BUDGET')
        need(sample_gpu()['used_mib']<plan['sampled_gpu_mib_cap'],'SEARCH_GPU')
        with np.load(io.BytesIO(rt.read_pinned(slot/name,files[name])),allow_pickle=False) as buf:
            return [{k:buf[k][i] for k in z} for i in range(len(coeff))]
    def score(z,indices):
        ix=np.asarray(indices);p=plant[ix]
        origin=np.asarray(init.data.geom_xpos)[ix,np.asarray(ids)[p],:2]
        return search_metrics(z,p,origin,np.asarray(init.data.subtree_com)[ix,0,:2],np.asarray(init.data.qpos)[ix,2],limits[:,0],limits[:,1])
    d=np.asarray(SEARCH_DISCOVERY);v=np.asarray(SEARCH_VALIDATION)
    coeff1=search_initial(len(d));round1=dispatch('search_initial',d,coeff1,'search_initial')
    m1=[score(z,d) for z in round1];base=m1[0]
    rank1=np.stack([search_rank(m,base) for m in m1]);first=np.argmax(rank1,axis=0)
    seed_best=coeff1[first,np.arange(len(d))]
    coeff2=search_refine(seed_best);round2=dispatch('search_refine',d,coeff2,'search_refine')
    m2=[score(z,d) for z in round2]
    rank2=np.stack([search_rank(m,base) for m in m2])
    # Prefer candidates with a prospective physical witness; if absent retain
    # best clean diagnostic rank, but never launch validation on a failed pose.
    coeff=np.concatenate((coeff1,coeff2));metrics=m1+m2;ranks=np.concatenate((rank1,rank2))
    discovery_null=search_null([round1[0],round2[0]])
    witness=np.stack([search_dwell(search_gate(m,base)[0])&search_delivered(z,round1[0])
                      for m,z in zip(metrics,round1+round2)])&discovery_null[None]
    chosen=np.argmax(np.where(witness,ranks+1e6,ranks),axis=0)
    accepted=witness[chosen,np.arange(len(d))]
    chosen_coeff=coeff[chosen,np.arange(len(d))]
    decision=dict(discovery_lanes=d.tolist(),chosen_index=chosen.tolist(),ranks=ranks.tolist(),
        discovery_witness=accepted.tolist(),discovery_null=discovery_null.tolist(),chosen_coeff=chosen_coeff.tolist())
    null_result=dict(dispatched=False,eligible_lanes=[],held_lanes=v.tolist())
    rows=[];status='HOLD_SEARCH_NO_WITNESS'
    if np.any(accepted):
        # The selected coefficients transfer without retuning to distinct
        # repeats of both training poses; non-witness pose remains baseline.
        sel=np.array([0,0,1,1]);c=chosen_coeff[sel]*accepted[sel,None,None]
        zero=np.zeros_like(c);coeffv=np.stack((zero,zero,c,-c),axis=0)
        order=np.arange(len(v));rot=np.roll(order,1)
        primary=dispatch('validation_same',v,coeffv,'validation')
        rotated=dispatch('validation_rotated',v,coeffv,'validation',order=rot)
        nulls=[primary[0],primary[1],rotated[0],rotated[1]]
        ok=search_null(nulls);a=[score(z,v) for z in nulls]
        noise={k:np.ptp(np.stack([x[k] for x in a]),axis=0) for k in ('com','stance','shin')}
        p=[score(primary[2],v),score(rotated[2],v)];rev=[score(primary[3],v),score(rotated[3],v)]
        g=[];cl=[]
        for x,y,b in zip(p,rev,(a[0],a[2])):
            q,w=search_gate(x,b,noise=noise,reverse=y);g.append(q);cl.append(w)
        delivered=search_delivered(primary[2],primary[0],primary[3])&search_delivered(rotated[2],rotated[0],rotated[3])
        passes=ok&accepted[sel]&delivered&search_dwell(g[0]&g[1])
        clear=ok&accepted[sel]&delivered&search_dwell(cl[0]&cl[1])
        null_result=dict(dispatched=True,eligible_lanes=v[ok].tolist(),held_lanes=v[~ok].tolist())
        for i,lane_id in enumerate(v):
            rows.append(dict(lane=int(lane_id),pose=int(lane_id//4+1),eligible=bool(ok[i]),delivered=bool(delivered[i]),witness=bool(passes[i]),
                clearance=bool(clear[i]),candidate=[{k:x[k][:,i].tolist() for k in x} for x in p],
                baseline=[{k:x[k][:,i].tolist() for k in x} for x in (a[0],a[2])],
                reverse=[{k:x[k][:,i].tolist() for k in x} for x in rev]))
        poses={x['pose'] for x in rows if x['witness']}
        status='REVIEW_SEARCH_TRANSFER' if {2,4}<=poses else 'HOLD_SEARCH_VALIDATION'
    need(init_hash==[digest(np.asarray(x).tobytes()) for x in jax.tree_util.tree_leaves(init)],'SEARCH_FORK_MUTATION')
    need(counts['search_initial']==counts['search_refine']==SEARCH_BATCH*len(d)*h and
         counts['validation'] in (0,8*len(v)*h) and sum(counts.values())<=SEARCH_CAP,'SEARCH_ACCOUNTING')
    rt.record(slot/'b0_null.json',null_result)
    rt.record(slot/'directional_report.json',dict(recommended=status,counts=counts,search=decision,validation=rows,
        raw=files,trace=rt.receipt(slot/'loaded_fork.json'),retained_dynamic=SEARCH_PINS['directional_report.json'],
        scientific_acceptance=False,training_authorized=False,optimizer_updates=0,
        scope='closed-loop frozen deterministic Actor, bounded action residual only, two discovery/four distinct training repeats; simulator only'))


# Read-only evidence closure. These are the exact consumed owner receipts,
# not a generic launcher or an authorization to run another search.
SEARCH_RESULT_OUTER_SHA='717e2c577f7f168565f87cdfcf4581388264f04e59847c40344e5d1a9d15789d'
SEARCH_RESULT_INNER='iarl_v1_loaded_b2_search_check_SMnRgetg.tar.gz'
SEARCH_RESULT_INNER_SHA='2fab89178b0c4860a8c7a4afceb233f6a9130461a6c11573c9a1eb64ca858382'
SEARCH_RESULT_DIGEST='b88c9c12b89f0c4ca625d260028b44c90213b4e6060d2a4b8d2caf75b3b5dbf2'
SEARCH_RESULT_SOURCE='9b356be82a82e2d1910791045bff780548240e03'


def search_review_members(path,outer_sha,inner_name,inner_sha,paths):
    """Exact archived bytes, selected regular members only; never extract."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<128*1024**2,'REVIEW_ARCHIVE')
    blob=path.read_bytes()
    need(digest(blob)==outer_sha,'REVIEW_OUTER_SHA')
    def members(blob,paths,cap):
        out={}
        with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:
            for m in t:
                if m.name not in paths:continue
                need(m.isfile() and m.name not in out and 0<m.size<=cap,'REVIEW_MEMBER')
                out[m.name]=t.extractfile(m).read()
        need(set(out)==set(paths),'REVIEW_MEMBERS')
        return out
    inner=members(blob,{inner_name},128*1024**2)[inner_name]
    need(digest(inner)==inner_sha,'REVIEW_INNER_SHA')
    return members(inner,paths,8*1024**2)


def search_review_npz(data):
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        out={k:z[k] for k in z.files}
    need(all(np.isfinite(v).all() for v in out.values()),'REVIEW_NONFINITE')
    return out


def search_mapping_replay(z,reset,model):
    """Exact low-height mapping replay, same-state actor counterfactual only.
    For pre-state height <= .53 m, center=anchor and span=1.25 regardless
    of torso up; no nominal/default pose or unrecorded IMU reconstruction.
    No dynamic counterfactual integration or action-authority intervention.
    """
    from .terrain_recovery import b3_support_transfer_target
    jr=np.asarray(model['joint_range'],np.float32)
    cr=np.asarray(model['ctrl_range'],np.float32)
    need(jr.shape==cr.shape==(29,2),'REVIEW_MAPPING_ABI')
    rows=[]
    for l,i in enumerate(z['lanes']):
        i=int(i);bw=float(reset['initial_metric__terrain_bodyweight_n'][i])
        anchor=reset['initial_anchor'][i];errors=[];delta=[];ratio=[];zero=[];envelope=[]
        for c in range(len(z['action'])):
            for t in range(SEARCH_PULSE):
                q=reset['initial_qpos'][i] if t==0 else z['qpos'][c,t-1,l]
                v=reset['initial_qvel'][i] if t==0 else z['qvel'][c,t-1,l]
                if q[2]>.53:continue
                prev=reset['initial_ctrl'][i] if t==0 else z['target'][c,t-1,l]
                if t==0:
                    feet=np.array([reset['initial_metric__terrain_'+s+'_normal_n'][i] for s in ('left','right')])
                    sh=np.array([reset['initial_metric__terrain_'+s+'_shin_n'][i] for s in ('left','right')])
                else:
                    feet=z['loads_bw'][c,t-1,l,:2]*bw;sh=z['loads_bw'][c,t-1,l,2:4]*bw
                def mapped(action):
                    return b3_support_transfer_target(np,anchor,anchor,prev,action,q[7:],v[6:],jr,cr,
                        q[2],1.,t,feet,sh,bw,v[:3],v[3:6],exploration=True)
                delivered=mapped(z['action'][c,t,l]);base=mapped(z['actor'][c,t,l])
                errors.append(float(np.max(abs(delivered-z['target'][c,t,l]))))
                if c in (0,16):
                    # Per-joint independent target map at this recorded state.
                    # Full normalized action interval is an algebraic envelope,
                    # not a proposed action or physical rollout.
                    lo=mapped(-np.ones(29));hi=mapped(np.ones(29))
                    need(np.all(lo<=hi+1e-9),'REVIEW_MAPPING_MONOTONE')
                    envelope.append(dict(candidate=c,pre_control=t,
                        full_target_span_rad=(hi[:15]-lo[:15]).tolist()))
                a=abs(z['action'][c,t,l]-z['actor'][c,t,l]);mask=a>1e-5
                d=abs(delivered-base)[mask]
                delta.extend(d.tolist());ratio.extend((d/a[mask]).tolist());zero.extend((d<1e-6).tolist())
        need(errors and delta and max(errors)<=1e-6,'REVIEW_MAPPING_REPLAY')
        rows.append(dict(lane=i,rows=len(errors),max_error_rad=max(errors),joint_action_samples=len(delta),
            same_state_target_rad_percentiles=np.percentile(delta,[50,95,100]).tolist(),
            target_rad_per_action_percentiles=np.percentile(ratio,[50,95,100]).tolist(),
            zero_target_fraction=float(np.mean(zero)),baseline_full_action_envelope=envelope))
    return rows


def search_review_physical(z,reset,model,chosen):
    """Descriptive trajectory endpoints, explicitly relative to control 1.
    Initial foot/CoM geometry not retained by SEARCH, so do not relabel as
    exact reset-relative gains or pass a technically unqualified witness.
    """
    limit=np.asarray(model['joint_force_range'])
    rows=[]
    for l,i in enumerate(z['lanes']):
        i=int(i);p=int(reset['initial_plant'][i]);f=1-p;c=int(chosen[l])
        com=z['com'][:,:,l];foot=z['foot_xyz'][:,:,l,p,:2]
        fixed=np.linalg.norm(com-foot[0,0],axis=-1)
        live=np.linalg.norm(com-foot,axis=-1)
        load=z['loads_bw'][:,:,l];gap=z['shin_gap'][:,:,l,f]
        root=z['qpos'][:,:,l,2]-reset['initial_qpos'][i,2]
        force=z['actuator_nm'][:,:,l]
        clean=(z['live'][:,:,l]&z['valid'][:,:,l]&(z['done'][:,:,l]==0)&(z['fatal'][:,:,l]==0)&
            (z['joint_excess'][:,:,l]<=1e-6)&(z['ctrl_excess'][:,:,l]<=1e-6)&(load[:,:,4]>=.5)&
            (load[:,:,5]<=.01)&~z['other_active'][:,:,l].astype(bool)&
            np.all((force>=limit[:,0]-.01)&(force<=limit[:,1]+.01),axis=-1))
        clean=np.logical_and.accumulate(clean,axis=1)
        def at(j,t):
            return dict(control=t+1,fixed_recession_mm=float(1000*(fixed[j,t]-fixed[0,0])),
                live_recession_mm=float(1000*(live[j,t]-live[0,0])),root_rise_mm=float(1000*root[j,t]),
                stance_bw=float(load[j,t,p]),free_shin_bw=float(load[j,t,2+f]),
                gap_mm=float(1000*gap[j,t]),stance_displacement_mm=float(1000*np.linalg.norm(foot[j,t]-foot[0,0])),
                endpoint_clean_prefix=bool(clean[j,t]))
        rows.append(dict(lane=i,pose=i//4+1,plant=p,candidates=len(com),chosen=c,
            best_fixed_approach_from_control1_mm=float(1000*np.max(fixed[0,0]-fixed)),
            best_live_approach_from_control1_mm=float(1000*np.max(live[0,0]-live)),
            max_clean_shin_gap_mm=float(1000*np.max(np.where(clean,gap,-1.))),
            clean_clearance_endpoint_count=int(np.count_nonzero(clean&(gap>.001)&(load[:,:,2+f]<=.01)&(load[:,:,p]>=.1))),
            clean_prefix_counts={str(t+1):int(clean[:,t].sum()) for t in (7,15,23,29,39)},
            baseline=[at(0,t) for t in (0,7,15,23,29,39)],
            chosen_trace=[at(c,t) for t in (0,7,15,23,29,39)]))
    return rows


def review_search_receipt(search_archive,dynamic_archive):
    """Independent CPU/NumPy evidence closure; never invokes native or SGD."""
    s='b3_loaded_b2_search_'+SEARCH_RESULT_DIGEST+'/'
    d=SEARCH_PRIOR+'/'
    meta=('plan.json','complete.json','directional_report.json','loaded_fork.json','gpu.json','b0_null.json',
          'directional_reset.npz','parent_binding.json','policy_003932160.msgpack')
    raw=('search_initial.npz','search_refine.npz')
    worker='iarl_v1_loaded_b2_search_check_SMnRgetg/'
    worker_names=('source_head.txt','status.txt','process_status.txt','check_receipt.txt')
    got=search_review_members(search_archive,SEARCH_RESULT_OUTER_SHA,SEARCH_RESULT_INNER,SEARCH_RESULT_INNER_SHA,
        {s+k for k in meta+raw}|{worker+k for k in worker_names})
    x={k:got[s+k] for k in meta+raw}
    old=search_review_members(dynamic_archive,SEARCH_ARCHIVE_SHA,SEARCH_INNER,SEARCH_INNER_SHA,
        {d+k for k in ('plan.json','loaded_fork.json','directional_reset.npz')})
    pin=lambda b:dict(bytes=len(b),sha256=digest(b))
    plan,end,rep,binding,gpu,fork=(json.loads(x[k]) for k in ('plan.json','complete.json','directional_report.json','parent_binding.json','gpu.json','loaded_fork.json'))
    need(digest(x['plan.json'])==SEARCH_RESULT_DIGEST and plan['source']==SEARCH_RESULT_SOURCE and
         plan['schema']=='B3_LOADED_B2_SEARCH_1' and got[worker+'source_head.txt'].decode().strip()==SEARCH_RESULT_SOURCE and
         'EXIT_CODE=0' in got[worker+'status.txt'].decode() and 'worker_rc=0' in got[worker+'process_status.txt'].decode() and
         'PLAN_DIGEST='+SEARCH_RESULT_DIGEST in got[worker+'status.txt'].decode() and
         'HOLD_SEARCH_NO_WITNESS ZERO_SGD' in got[worker+'check_receipt.txt'].decode(),'REVIEW_RECEIPT')
    need(end['status']==rep['recommended']=='HOLD_SEARCH_NO_WITNESS' and
         end['counts']==rep['counts']==dict(search_initial=1280,search_refine=1280,validation=0) and
         end['optimizer_updates']==end['new_training_steps']==rep['optimizer_updates']==0 and
         not end['training_authorized'] and not rep['training_authorized'] and not rep['scientific_acceptance'] and
         not rep['validation'] and end['report']==pin(x['directional_report.json']) and
         end['fork']==rep['trace']==pin(x['loaded_fork.json']) and end['gpu']==pin(x['gpu.json']) and
         end['null']==pin(x['b0_null.json']) and set(rep['raw'])==set(raw) and
         all(pin(x[k])==rep['raw'][k] for k in raw),'REVIEW_SCOPE')
    need(all(pin(old[d+k])==SEARCH_PINS[k] for k in ('plan.json','loaded_fork.json','directional_reset.npz')) and
         plan['parent']==binding['policy']==json.loads(old[d+'plan.json'])['parent'] and
         pin(x['policy_003932160.msgpack'])=={k:plan['parent'][k] for k in ('bytes','sha256')} and
         plan['model']==binding['model']==json.loads(old[d+'plan.json'])['model'],'REVIEW_ANCESTRY')
    model=json.loads(old[d+'loaded_fork.json'])
    reset=search_review_npz(x['directional_reset.npz']);prev=search_review_npz(old[d+'directional_reset.npz'])
    need(all(np.array_equal(reset[k],prev[k]) for k in ('initial_seed_index','initial_rng','initial_anchor','initial_qpos','initial_qvel','initial_ctrl')) and
         fork['joint_names']==model['joint_names'] and fork['plant']==reset['initial_plant'].tolist(),'REVIEW_RESET')
    zz=[search_review_npz(x[k]) for k in raw]
    for z in zz:
        need(z['qpos'].shape==(16,40,2,36) and z['action'].shape==(16,40,2,29) and
             z['lanes'].tolist()==list(SEARCH_DISCOVERY) and z['permutation'].tolist()==[0,1] and
             np.all(z['coeff'][0]==0) and np.array_equal(z['action'][:,24:],z['actor'][:,24:]) and
             np.max(abs(z['action']-z['actor']))<=SEARCH_AMPLITUDE+1e-6,'REVIEW_TRACE')
    null=[]
    for k,cap in LOADED_R2_NULL.items():
        spread=abs(zz[0][k][0].astype(float)-zz[1][k][0].astype(float)).reshape(40,2,-1).max(-1)
        null.append(dict(metric=k,cap=cap,peak=spread.max(0).tolist(),
            first_exceed_control=[int(ix[0]+1) if len(ix) else None for ix in (np.flatnonzero(spread[:,l]>cap) for l in range(2))]))
    null_ok=search_null([{k:v[0] for k,v in z.items() if k not in ('coeff','lanes','permutation')} for z in zz])
    need(null_ok.tolist()==rep['search']['discovery_null']==[False,False] and rep['search']['discovery_witness']==[False,False],
         'REVIEW_NULL')
    z={k:np.concatenate([a[k] for a in zz],axis=0) if k not in ('lanes','permutation') else zz[0][k] for k in zz[0]}
    # The first 32 traces contain two exact baseline requests, not 32 independent tests.
    mapping=search_mapping_replay(z,reset,model)
    physical=search_review_physical(z,reset,model,rep['search']['chosen_index'])
    return dict(schema='B2_SEARCH_RETAINED_REVIEW_1',source=SEARCH_RESULT_SOURCE,digest=SEARCH_RESULT_DIGEST,
        receipt_valid=True,counts=end['counts'],gpu=gpu,raw_verified=len(raw),npz_finite=3,
        numerical_null=null,discovery_null=null_ok.tolist(),mapping_replay=mapping,physical=physical,
        scientific_acceptance=False,training_authorized=False,optimizer_updates=0,new_native_controls=0,
        decision='HOLD_CP3_PPO_REDESIGN_CONTACT_CURRICULUM',
        qualification='descriptive control endpoints only; no reset-relative COM proof, no numerical null relaxation',
        caveats=['both discovery lanes right stance; pose and side confounded','no independent validation dispatched',
            'same-state actor target contrast is not a simulated alternative trajectory',
            'no claim of global uncontrollability or hardware feasibility'])


def cp3_directional_check(digest_arg=None, *, r3=False, r4=False, loaded=False, loaded_r2=False, loaded_r3=False, loaded_b2=False, loaded_dynamic=False, loaded_search=False):
    """Single frozen native check; separate digest from the historical PPO route."""
    from . import terrain_runtime as rt
    need(sum((r3,r4,loaded,loaded_r2,loaded_r3,loaded_b2,loaded_dynamic,loaded_search))<=1,'DIRECTION_REVISION')
    loaded=loaded or loaded_r2 or loaded_r3 or loaded_b2 or loaded_dynamic or loaded_search
    if r3 or r4 or loaded:
        # Reuse the established terrain bootstrap identity. Check the
        # exact interpreter, overlays, pinned Playground/Brax and env
        # before constructing the plan or reserving a one-use slot.
        from m463_push_ppo_train import ssrpc_bootstrap_identity
        bootstrap=ssrpc_bootstrap_identity(rt.ROOT)
    plan=cp3_host_check(bridge_check='ppo')
    spec=dict(schema='B3_DIRECTIONAL_R2_NATIVE_CHECK_2',source=plan['source'],
        retry_of='9dbbb20d5a62e53b84e51d16e2caf6e6747671dfff4f30df8d95ed74b5c8020c',
        reset_mode='mixed',evaluation=None,randomized_physics=False,required_seed_indices=[16,17,18,19],
        parent=plan['recovery_parent']['policy'],model=plan['cp3_pd']['model_sha256'],
        parent_plan_sha256=digest(rt.canonical(plan)),seed=26031841,
        lanes=16,controls=96,arms=['deterministic','stochastic','hold'],
        directional_controls_cap=4608,conditional_mixed_smoke_controls=2*plan['b_smoke']['lanes'],
        dispatched_controls_cap=4608+2*plan['b_smoke']['lanes'],training_bank_only=True,optimizer_updates=0,
        training_authorized=False,proposed_training=dict(envs=8192,unroll=32,rollouts=20,
        controls_per_lane=640,transitions=5242880,adam_updates=800,checkpoint_rollouts=[5,10,15,20]))
    if r3:
        # Exact previously uploaded R2 receipt. Prefer the lab's retained
        # slot; if absent, consume only the exact authenticated archive.
        prior=rt.STORAGE/R3_PRIOR
        if prior.is_dir():
            retained={k:rt.read_pinned(prior/k,pin) for k,pin in R3_PRIOR_PINS.items()}
        else:
            retained=archive_members(rt.STORAGE/(R3_PRIOR+'.tar.gz'),
                '8a68c0525ea69083b34a6c589932f95f3f7bd17e2274150486bae0966d6ee3b7',
                R3_PRIOR,R3_PRIOR_PINS)
        need(all(len(retained[k])==v['bytes'] and digest(retained[k])==v['sha256']
                 for k,v in R3_PRIOR_PINS.items()),'R3_RETAINED_PIN')
        old=json.loads(retained['plan.json']);end=json.loads(retained['complete.json'])
        need(old['parent']==spec['parent'] and old['model']==spec['model'] and old['seed']==spec['seed']
             and end['status']=='HOLD_ROOTCAUSE_REVIEW' and end['optimizer_updates']==0,'R3_RETAINED_SCOPE')
        with np.load(io.BytesIO(retained['directional_trace.npz']),allow_pickle=False) as z:
            receipt=directional_report(dict(z))
            ref=json.loads(retained['directional_report.json'])
            need(all(ref[k]==v for k,v in receipt.items()) and
                 receipt['per_pose']['3']['matched_stochastic_positive_adv_lanes']==4,'R3_POSE3_EVIDENCE')
            pick=z['initial_seed_index']==18
            reference=z['deterministic_action'][1:15,pick,:15].mean(axis=(0,1),dtype=np.float64).astype(np.float32)
            need(reference.shape==(15,) and np.isfinite(reference).all() and np.max(np.abs(reference))<=1,'R3_REFERENCE_ACTION')
        spec.update(schema='B3_DIRECTIONAL_R3_NATIVE_CHECK_1',retry_of=R3_PRIOR.rsplit('_',1)[1],bootstrap=bootstrap,
            retained=R3_PRIOR_PINS,reference_action=reference.tolist(),reference_controls=[2,15],
            reference_pose=3,arms=list(R3_ARMS),directional_controls_cap=len(R3_ARMS)*spec['controls']*spec['lanes'],
            dispatched_controls_cap=len(R3_ARMS)*spec['controls']*spec['lanes']+spec['conditional_mixed_smoke_controls'],
            probe_peak_weight=.5,probe_last_control=24,mirror_sign=list(R3_MIRROR),mirror_permute=list(R3_PERMUTE),
            shadow_cost='max legacy retreat, COM retreat times stance-to-free-shin loss; same record cap',
            production_reward_unchanged=True,training_authorized=False)
    if r4:
        prior=rt.STORAGE/R4_PRIOR
        if prior.is_dir():
            retained={k:rt.read_pinned(prior/k,v) for k,v in R4_PRIOR_PINS.items()}
        else:
            retained=archive_members(rt.STORAGE/(R4_PRIOR+'.tar.gz'),
                '8e6c6581be784d09de60befee654d85853a42e468053c734424f7901090cd421',R4_PRIOR,R4_PRIOR_PINS)
        need(all(len(retained[k])==v['bytes'] and digest(retained[k])==v['sha256']
                 for k,v in R4_PRIOR_PINS.items()),'R4_RETAINED_PIN')
        old=json.loads(retained['plan.json'])
        need(old['parent']==spec['parent'] and old['model']==spec['model'] and old['seed']==spec['seed']
             and old['optimizer_updates']==0 and b'B_CONSOLIDATED_R3_SHADOW_PHYSICS_action' in retained['console.log'],'R4_RETAINED_SCOPE')
        with np.load(io.BytesIO(retained['directional_trace.npz']),allow_pickle=False) as z:
            receipt=directional_report(dict(z),spec=old,retain_shadow_stop=True)
            need(receipt['recommended']=='HOLD_SHADOW_PARITY' and len(receipt['shadow_failures'])==38
                 and all(receipt['per_pose'][p]['early_witness_lanes']==0 for p in ('2','4')),'R4_RETAINED_REVIEW')
        spec.update(schema='B3_DIRECTIONAL_R4_NATIVE_CHECK_1',retry_of=None,bootstrap=bootstrap,
            prior_stop=R4_PRIOR.rsplit('_',1)[1],retained=R4_PRIOR_PINS,arms=list(R4_ARMS),
            directional_controls_cap=len(R4_ARMS)*spec['controls']*spec['lanes'],
            dispatched_controls_cap=len(R4_ARMS)*spec['controls']*spec['lanes']+spec['conditional_mixed_smoke_controls'],
            probe_peak_weight=.5,probe_last_control=24,physical_batch_lanes=len(R4_ARMS)*spec['lanes'],
            steering='local fixed-stance CPU FK +/-1e-4 rad; sagittal/lateral masked regularized DLS .03 m/rad; unit L2; native signed counterfactual; pose1 untreated numerical null',
            admission='coupled only: >=2 clean early+continuation witnesses pose2/4, signed target response, no material regression, aligned delivered reward and diagnostic GAE',
            gae_config=dict(discounting=plan['parent_config']['discounting'],gae_lambda=plan['parent_config'].get('gae_lambda',.95),
                reward_scaling=plan['parent_config']['reward_scaling']),
            shadow_reward=False,production_reward_unchanged=True,training_authorized=False)
    if loaded:
        reference=loaded_retained(rt.STORAGE)
        old=reference[0]
        need(old['parent']==spec['parent'] and old['model']==spec['model'] and old['seed']==spec['seed'],
             'LOADED_PARENT_BINDING')
        spec.pop('proposed_training')
        spec.update(schema='B3_LOADED_B0_B1_1',bootstrap=bootstrap,retry_of=None,
            prior_stop=LOADED_PRIOR.rsplit('_',1)[1],retained=LOADED_PINS,
            arms=list(LOADED_ARMS),prefix_controls=8,snapshot_ticks=list(LOADED_TICKS),
            episode_wrapper_horizon=97,probe_controls=1,substeps_per_control=10,conditional_mixed_smoke_controls=0,
            directional_controls_cap=352,dispatched_controls_cap=352,
            prefix_tolerances=LOADED_PREFIX,b0_tolerances=LOADED_NULL,
            target_half_delta_rad=.01,minimum_reportable_half_delta_rad=.001,
            lab_timeout_seconds=900,
            physics_only=True,production_reward_unchanged=True,training_authorized=False)
        if loaded_r2 or loaded_r3:
            if loaded_r2:loaded_r2_prior(rt.STORAGE,spec['parent'],spec['model'])
            spec.update(schema='B3_LOADED_B0_B1_R2_1',prior_loaded_stop=LOADED_R2_PRIOR.rsplit('_',1)[1],
                prior_loaded_pins=LOADED_R2_PINS,prior_loaded_archive_sha256=LOADED_R2_ARCHIVE_SHA,
                arms=list(LOADED_R2_NULL_ARMS+LOADED_R2_SIGNS),
                directional_controls_cap=544,dispatched_controls_cap=544,
                b0_tolerances=LOADED_R2_NULL,wrench_tolerances=LOADED_R2_WRENCH,
                null_permutation_shifts=[0,0,0,1,7],signed_permutation_shifts=[0,1],
                signed_signal_floors=LOADED_R2_SIGNAL_FLOOR,signal_null_multiplier=2,
                signed_repeat_relative_tolerance=.25,
                numerical_scope='all pairwise nulls and production endpoints; aggregate ordered geom-pair force/moment; exact input only')
        if loaded_r3:
            hist=loaded_r3_prior(rt.STORAGE,spec['parent'],spec['model'])
            spec.update(schema='B3_LOADED_B0_B1_R3_1',prior_r2_stop=LOADED_R3_PRIOR.rsplit('_',1)[1],
                prior_r2_pins=LOADED_R3_PINS,prior_r2_archive_sha256=LOADED_R3_ARCHIVE_SHA,
                arms=list(LOADED_R3_NULL_ARMS+LOADED_R2_SIGNS),null_permutation_shifts=[0,0,1],
                directional_controls_cap=480,dispatched_controls_cap=480,retained_noise=hist,
                prior_held_lanes=LOADED_R3_HELD,
                numerical_scope='local lane-snapshot admission, same caps; held lanes masked to baseline; max fresh/retained noise')
    b2_reference=None
    if loaded_b2:
        b2_reference=loaded_b2_prior(rt.STORAGE,spec['parent'],spec['model'])
        spec.update(schema='B3_LOADED_B2_1',prior_b1=LOADED_B2_PRIOR.rsplit('_',1)[1],
            prior_b1_pins=LOADED_B2_PINS,prior_b1_archive_sha256=LOADED_B2_ARCHIVE_SHA,
            prior_b1_raw_null_pins=b2_reference['raw_null_pins'],retained_noise=b2_reference['ankle_noise'],
            prior_held_lanes=b2_reference['held'],b0_tolerances=LOADED_R2_NULL,wrench_tolerances=LOADED_R2_WRENCH,
            arms=list(LOADED_B2_ARMS),conditional_mix_arms=list(LOADED_B2_MIX_ARMS),
            probe_axes={k:dict(joint=j,nominal_half_torque_nm=v) for k,(j,v) in LOADED_B2_AXES.items()},
            directional_controls_cap=LOADED_B2_CAP,dispatched_controls_cap=LOADED_B2_CAP,
            null_permutation_shifts=[0,0,1],signed_permutation_shifts=[0,1],
            signed_signal_floors=LOADED_B2_FLOORS,signal_null_multiplier=2,signed_repeat_relative_tolerance=.25,
            first_signed_torque_match_abs_nm=.01,mix_l1_half_torque_cap_nm=.2,
            mix_rule='two distinct body segments with clean positive COM response; prefer sagittal+lateral; both signed arms vs matching nulls; root >= -10um or noise, stance loss/shin gain <=.005BW; half-dose pair; re-execute two signs twice',
            numerical_scope='fresh local same-state null and max retained noise; no B1 repeat; held lanes masked to baseline')
    if loaded_dynamic:
        retained_b2=loaded_dynamic_prior(rt.STORAGE,spec['parent'],spec['model'])
        b2_reference=retained_b2
        launcher_sha=os.environ.get('IARL_DYNAMIC_LAUNCHER_SHA256','')
        need(len(launcher_sha)==64 and all(c in '0123456789abcdef' for c in launcher_sha),'DYN_LAUNCHER_PIN')
        for k in ('probe_axes','mix_rule','mix_l1_half_torque_cap_nm','conditional_mix_arms'):
            spec.pop(k,None)
        spec.update(schema='B3_LOADED_B2_DYNAMIC_1',launcher_sha256=launcher_sha,prior_b2=DYN_PRIOR.rsplit('_',1)[1],
            prior_b2_pins=DYN_PINS,prior_b2_archive_sha256=DYN_ARCHIVE_SHA,
            prior_b2_raw_pins=retained_b2['raw_pins'],prior_held_lanes=retained_b2['held'],
            retained_noise=retained_b2['noise'],arms=list(LOADED_R3_NULL_ARMS),
            b0_tolerances=LOADED_R2_NULL,wrench_tolerances=LOADED_R2_WRENCH,
            null_permutation_shifts=[0,0,1],signed_permutation_shifts=[0,1],
            dynamic_alloc=DYN_ALLOC,dynamic_pulse=list(DYN_PULSE),dynamic_peak_nm=DYN_NM,
            dynamic_gates=DYN_GATES,dynamic_controls=len(DYN_PULSE),conditional_mix_arms=[],
            dynamic_arms=['baseline','null_same','null_rotated']+[f'{a}_{sign}_{r}' for a in DYN_ALLOC for sign in ('positive','negative') for r in (1,2)],
            directional_controls_cap=DYN_CAP,dispatched_controls_cap=DYN_CAP,
            numerical_scope='fresh local null + complete 12-control dynamic null; held lanes never inferred as clean',
            dynamic_scope='archived R4 target stream, same live full-state fork, no Actor or optimizer',
            dynamic_review='replicated absolute inward + relative motion, matched load transfer and root rise over 3 release controls; both pose2 and pose4')
    if loaded_search:
        prior_search=search_prior(rt.STORAGE,spec['parent'],spec['model'])
        launcher_sha=os.environ.get('IARL_SEARCH_LAUNCHER_SHA256','')
        need(len(launcher_sha)==64 and all(c in '0123456789abcdef' for c in launcher_sha),'SEARCH_LAUNCHER_PIN')
        for k in ('snapshot_ticks','prefix_controls','probe_controls','target_half_delta_rad','minimum_reportable_half_delta_rad','physics_only'):
            spec.pop(k,None)
        spec.update(schema='B3_LOADED_B2_SEARCH_1',launcher_sha256=launcher_sha,
            prior_dynamic=SEARCH_PRIOR.rsplit('_',1)[1],prior_dynamic_pins=SEARCH_PINS,
            prior_dynamic_archive_sha256=SEARCH_ARCHIVE_SHA,prior_dynamic_raw_pins=prior_search['raw_pins'],
            prior_dynamic_null=prior_search['prior_null'],controls=SEARCH_HORIZON,episode_wrapper_horizon=SEARCH_HORIZON+1,
            search_discovery=list(SEARCH_DISCOVERY),search_validation=list(SEARCH_VALIDATION),search_batch=SEARCH_BATCH,
            search_pulse_controls=SEARCH_PULSE,search_action_amplitude=SEARCH_AMPLITUDE,search_seed=SEARCH_SEED,
            search_gates=SEARCH_GATES,arms=['search_initial','search_refine','conditional_validation'],
            directional_controls_cap=SEARCH_CAP,dispatched_controls_cap=SEARCH_CAP,b0_tolerances=LOADED_R2_NULL,
            search_scope='bounded action-space shooting from actual reset; frozen deterministic Actor, production action mapping, no direct target/physics override',
            lab_timeout_seconds=900)
    raw=rt.canonical(spec);key=digest(raw)
    if digest_arg is None:
        print('B3_DIRECTIONAL_CHECK_PLAN='+raw.decode().strip(),flush=True)
        print('B3_DIRECTIONAL_CHECK_SHA256='+key,flush=True);return
    need(digest_arg==key,'DIRECTION_PLAN_DRIFT')
    need(os.environ.get('JAX_PLATFORMS')=='cuda','DIRECTION_CUDA_AUTHORITY')
    slot=rt.STORAGE/(('b3_loaded_b2_search_' if loaded_search else 'b3_loaded_b2_dynamic_' if loaded_dynamic else 'b3_loaded_b2_' if loaded_b2 else 'b3_loaded_b0b1_r3_' if loaded_r3 else 'b3_loaded_b0b1_r2_' if loaded_r2 else 'b3_loaded_b0b1_' if loaded else 'b3_directional_r4_' if r4 else 'b3_directional_r3_' if r3 else 'b3_directional_r2_')+key)
    slot.mkdir(mode=0o700)
    rt.write(slot/'plan.json',raw)
    print('B3_DIRECTIONAL_SLOT='+str(slot),flush=True)
    from m462_ppo_warmstart_run import sample_gpu,GPUMonitor
    before=sample_gpu();cap=plan['sampled_gpu_mib_cap']
    need(before['total_mib']==12288 and '3060' in before['name'] and before['used_mib']<cap,'DIRECTION_GPU')
    import shutil
    need(shutil.disk_usage(rt.STORAGE).free>=plan['free_reserve_bytes'],'DIRECTION_DISK')
    rt.record(slot/'worker.json',dict(plan_sha256=key,gpu_before=before,pid=os.getpid()))
    monitor=GPUMonitor()
    try:
        with monitor:
            api=rt.prepare_native(plan)
            name='iarl_v1_b2_final_confirm_check_kjVVDLTY'
            row=plan['recovery_parent'];policy_name=row['policy']['name']
            bank_name=plan['cp3_transfer']['training_bank']
            parts=archive_members(rt.STORAGE/(name+'.tar.gz'),plan['parent_archive_sha256'],name,
                                  ['selected_parent/'+policy_name,bank_name])
            need(rt.write(slot/policy_name,parts['selected_parent/'+policy_name])==
                 {k:row['policy'][k] for k in ('bytes','sha256')},'DIRECTION_PARENT')
            need(rt.write(slot/bank_name,parts[bank_name])==plan['redesign_banks'][bank_name],'DIRECTION_BANK')
            parent=rt.load_recovery_parent(api,plan,row=row,slot=str(slot))
            generated=rt.generated_ppo_source(api['raw'],api['add_fullstate_hooks'],recovery=True,
                resume_learning=True,kneel_learning=True,b3_support=True,consolidated=True,transfer=True)
            need(digest(generated.encode())==plan['r4_generated_sha256'] and
                 generated.count('env_state = reset_fn(key_envs) if num_resets_per_eval > 0 else env_state')==1,
                 'DIRECTION_PPO_SOURCE')
            if loaded:
                rt.record(slot/'parent_binding.json',dict(policy=row['policy'],model=spec['model'],
                    normalizer_count=float(parent[0].count),optimizer_updates=0,training_authorized=False,
                    sampled_actor=False,archived_delivered_action_prefix=not loaded_search,
                    **(dict(deterministic_actor=True) if loaded_search else {})))
            else:
                rt.record(slot/'ppo_preparation.json',dict(generated_sha256=digest(generated.encode()),
                    continuous_collector_source=True,normalizer_count=float(parent[0].count),
                    proposed_training=spec['proposed_training'],optimizer_updates=0,training_authorized=False))
            bank=rt.b_mixed_bank(plan,slot=slot)
            if loaded_b2 or loaded_dynamic:directional_native(rt,api,slot,plan,spec,bank,parent,loaded_reference=reference,b2_reference=b2_reference)
            elif loaded:directional_native(rt,api,slot,plan,spec,bank,parent,loaded_reference=reference)
            else:directional_native(rt,api,slot,plan,spec,bank,parent)
            if r3 or r4:
                with np.load(io.BytesIO(retained['directional_trace.npz']),allow_pickle=False) as old_trace, np.load(slot/'directional_trace.npz',allow_pickle=False) as new_trace:
                    keys=('initial_seed_index','initial_qpos','initial_qvel','initial_ctrl','initial_anchor','initial_rng')
                    reset={k:float(np.max(np.abs(old_trace[k].astype(np.float64)-new_trace[k].astype(np.float64)))) for k in keys}
                    need(all(v<=(0 if k in ('initial_seed_index','initial_rng') else 1e-6) for k,v in reset.items()),'R3_RETAINED_RESET')
                    replay={k:float(np.max(np.abs(old_trace['stochastic_'+k]-new_trace['stochastic_'+k])))
                            for k in ('action','target','qpos','qvel','com','feet','shins','reward')}
                    rt.record(slot/('r3_baseline_replay.json' if r4 else 'r2_baseline_replay.json'),dict(reset_max_abs=reset,stochastic_max_abs=replay,
                        matched_current_arms_authoritative=True,prior_trace=(R4_PRIOR_PINS if r4 else R3_PRIOR_PINS)['directional_trace.npz']))
            report=json.loads((slot/'directional_report.json').read_bytes())
            if not loaded and report['recommended']=='REVIEW_PPO_ADMISSION':
                make=rt.environment_factory(api,plan,slot,'worker.json',fallen_bank=bank)
                rt.b_native_smoke(api,slot,plan,make,parent,generated)
    finally:
        usage=monitor.snapshot();rt.record(slot/'gpu.json',usage)
    need(usage['samples']>0 and not usage['sampler_errors'] and usage['peak_used_mib']<cap
         and sample_gpu()['used_mib']<cap,'DIRECTION_GPU_SAMPLES')
    result=json.loads((slot/'directional_report.json').read_bytes())
    if loaded:
        rt.record(slot/'complete.json',dict(status=result['recommended'],report=rt.receipt(slot/'directional_report.json'),
            fork=rt.receipt(slot/'loaded_fork.json'),null=rt.receipt(slot/'b0_null.json'),gpu=rt.receipt(slot/'gpu.json'),
            counts=result['counts'],optimizer_updates=0,new_training_steps=0,training_authorized=False))
        print(('B3_LOADED_B2_SEARCH_' if loaded_search else 'B3_LOADED_B2_DYNAMIC_' if loaded_dynamic else 'B3_LOADED_B2_' if loaded_b2 else 'B3_LOADED_B0_B1_R3_' if loaded_r3 else 'B3_LOADED_B0_B1_R2_' if loaded_r2 else 'B3_LOADED_B0_B1_')+result['recommended']+' ZERO_SGD',flush=True)
        return
    rt.record(slot/'complete.json',dict(status=result['recommended'],report=rt.receipt(slot/'directional_report.json'),
        trace=rt.receipt(slot/'directional_trace.npz'),gpu=rt.receipt(slot/'gpu.json'),
        conditional_mixed_smoke=rt.receipt(slot/'b_smoke.json') if (slot/'b_smoke.json').is_file() else None,
        optimizer_updates=0,new_training_steps=0,training_authorized=False,
        **(dict(r3_baseline_replay=rt.receipt(slot/'r3_baseline_replay.json')) if r4 else
           dict(r2_baseline_replay=rt.receipt(slot/'r2_baseline_replay.json')) if r3 else {})))
    print(('B3_DIRECTIONAL_R4_' if r4 else 'B3_DIRECTIONAL_R3_' if r3 else 'B3_DIRECTIONAL_R2_')+result['recommended']+' ZERO_SGD',flush=True)


def directional_native(rt,api,slot,plan,spec,bank,parent,*,loaded_reference=None,b2_reference=None):
    """One materialized full-state fork for all three arms on pinned CP3 physics."""
    from brax.envs.wrappers.training import EpisodeWrapper,VmapWrapper
    from m462_ppo_warmstart_run import sample_gpu
    jax,jp=api['jax'],api['jp'];n=spec['lanes'];h=spec['controls']
    r3=spec.get('schema')=='B3_DIRECTIONAL_R3_NATIVE_CHECK_1'
    r4=spec.get('schema')=='B3_DIRECTIONAL_R4_NATIVE_CHECK_1'
    if r4:need(tuple(spec['arms'])==R4_ARMS,'R4_ARM_SCOPE')
    # Keep HARD30_CP3_TRANSFER_TRAIN_ONLY intact. A 'kneel' constructor
    # filters out the 16 reference rows required by the transfer reward.
    # Use the actual mixed training environment, no domain randomization,
    # and select bridge keys from its production index sampler, not a
    # reimplementation or an injected physical pose.
    need(spec['reset_mode']=='mixed' and spec['evaluation'] is None and not spec['randomized_physics']
         and spec['required_seed_indices']==[16,17,18,19] and len(bank['qpos'])==20,'DIRECTION_RESET_SCOPE')
    env=rt.environment_factory(api,plan,slot,'worker.json',fallen_bank=bank)(
        evaluation=None,recovery_mode='mixed',bounded_nominal=True,training_lifecycle=True)
    task=EpisodeWrapper(VmapWrapper(env),episode_length=h+1,action_repeat=1)
    q0=env.mjx_model.qpos0
    v0=jp.zeros((bank['qvel'].shape[1],),dtype=q0.dtype)
    def seed_index(key):
        return env._terrain_seed_pose(q0,v0,key)[3]
    keys=balanced_keys(jax,spec['seed'],size=len(bank['qpos']),repeats=4,
                       seed_index_fn=seed_index,required_indices=spec['required_seed_indices'])
    expected=np.repeat(spec['required_seed_indices'],4)
    rt.record(slot/'reset_selection.json',dict(reset_mode='mixed',evaluation=None,randomized_physics=False,
        seed=int(spec['seed']),selected_keys=np.asarray(keys).tolist(),expected_seed_indices=expected.tolist(),
        selector='actual _terrain_seed_pose; four native pre-sampler RNG splits; no physical reset or pose injection in selection'))
    init=jax.jit(task.reset)(keys);jax.block_until_ready(init)
    arrays={k:np.asarray(v) for k,v in rt.b2_probe_initial_arrays(init).items()}
    if r3 or r4 or loaded_reference is not None:arrays['initial_plant']=np.asarray(bank['bridge_side'])[expected]
    # Persist measured reset even if subsequent binding fails, without
    # relabeling indices or retrying individual physical lanes.
    stream=io.BytesIO();np.savez_compressed(stream,**arrays)
    rt.write(slot/'directional_reset.npz',stream.getvalue())
    need(np.array_equal(np.asarray(init.info['terrain_seed_index']),expected)
         and np.all(np.asarray(init.info['terrain_seeded_start']))
         and np.all(np.asarray(init.info['terrain_b3_bridge']))
         and np.all(np.asarray(init.info['terrain_b_kneel']))
         and np.all(np.asarray(init.metrics['terrain_valid'])==1)
         and np.all(np.asarray(init.metrics['terrain_min_plane_dist'])>=-plan['reset_penetration_limit_m'])
         and np.all(np.asarray(init.info['steps'])==0)
         and np.all(np.asarray(init.info['terrain_recovery_tick'])==0),'DIRECTION_RESET')
    if plan.get('phase_commands'):
        need(np.all(np.asarray(init.info['command'])==0) and
             np.allclose(np.asarray(init.info['terrain_desired_command']),[.2,0.,0.],atol=1e-7,rtol=0),'DIRECTION_RESET_COMMAND')
    rt.b3_native_bridge_loads(np,init.metrics,expected-16)
    need(np.array_equal(arrays['initial_anchor'],arrays['initial_ctrl'])
         and np.allclose(arrays['initial_qpos'][:,2:],bank['qpos'][expected,2:],atol=1e-6,rtol=0)
         and np.allclose(arrays['initial_qvel'],bank['qvel'][expected],atol=1e-6,rtol=0)
         and np.allclose(arrays['initial_ctrl'],bank['ctrl'][expected],atol=1e-6,rtol=0),'DIRECTION_RESET_BANK')
    leaves=jax.tree_util.tree_leaves(init)
    hashes=[digest(np.asarray(x).tobytes()) for x in leaves]
    need(all(np.isfinite(np.asarray(x)).all() for x in leaves),'DIRECTION_FULLSTATE_FINITE')
    rt.record(slot/'fork.json',dict(full_state_leaf_sha256=hashes,leaf_count=len(leaves),seed_indices=expected.tolist(),
        policy_seed=spec['seed']+1,shared_materialized_state=True,randomized_physics=False,
        selection=rt.receipt(slot/'reset_selection.json'),reset=rt.receipt(slot/'directional_reset.npz'),
        **(dict(scheduled_grouped_vmapped_executable=True,physical_batch_lanes=len(R4_ARMS)*n) if r4 else {})))
    if spec['schema']=='B3_LOADED_B2_SEARCH_1':
        return search_native(rt,api,slot,plan,spec,env,task,init,arrays,parent,loaded_reference)
    if loaded_reference is not None:
        if b2_reference is not None:return loaded_native(rt,api,slot,plan,spec,env,task,init,arrays,loaded_reference,b2_reference=b2_reference)
        return loaded_native(rt,api,slot,plan,spec,env,task,init,arrays,loaded_reference)
    ids=jp.asarray(env._feet_geom_id);plant=jp.asarray(np.asarray(bank['bridge_side'])[expected])
    if r3:
        # The sign/permutation is based on axial reflection across y;
        # check that the model's paired local joint axes have those signs.
        axes=np.asarray(env.mjx_model.jnt_axis)[1:16]
        need(axes.shape==(15,3) and np.allclose(
            axes[list(R3_PERMUTE)]*np.array([-1.,1.,-1.]),axes*np.array(R3_MIRROR)[:,None],
            atol=1e-6,rtol=0),'R3_MIRROR_AXES')
        need(np.array_equal(np.asarray(plant),np.repeat([0,1,0,1],4)),'R3_STANCE_BINDING')
        ref=jp.asarray(spec['reference_action'],jp.float32)
        template=jp.where(plant[:,None]==0,ref,ref[jp.asarray(R3_PERMUTE)]*jp.asarray(R3_MIRROR,jp.float32))

    free=1-plant;lane=jp.arange(n)
    start_xy,start_dist,_,targets,start_error,_,_,_=init.info['terrain_transfer_credit'][5]
    if r4:
        # Read-only CPU FK on the exact native reset qpos. Fix the stance
        # geom transform and differentiate COM in its initial horizontal
        # frame. No integration, reset injection or actuator change.
        import mujoco
        model=env.mj_model;data=mujoco.MjData(model)
        names=np.asarray([model.joint(i).name for i in range(1,30)])
        expected_names=[side+'_'+joint+'_joint' for side in ('left','right') for joint in
                        ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]+[
                        'waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
        need(names[:15].tolist()==expected_names and np.array_equal(model.jnt_qposadr[1:],np.arange(7,36))
             and np.array_equal(model.jnt_dofadr[1:],np.arange(6,35))
             and np.array_equal(model.actuator_trnid[:,0],np.arange(1,30)),'R4_JOINT_ABI')
        limits=np.asarray(model.jnt_range[1:],np.float64)
        native_com=np.asarray(init.data.subtree_com[:,0,:2],np.float64)
        side=np.asarray(plant);geom=np.asarray(ids)[side];origin=np.asarray(start_xy,np.float64)
        lateral=np.asarray(init.info['terrain_transfer_credit'][5][5],np.float64)
        basis=np.stack((np.stack((lateral[:,1],-lateral[:,0]),axis=-1),lateral),axis=-1)
        relative=np.einsum('ni,nij->nj',native_com-origin,basis)
        jac=np.zeros((n,2,15),np.float64);eps=1e-4
        for i,q in enumerate(np.asarray(init.data.qpos,np.float64)):
            def fk(x):
                data.qpos[:]=x
                mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
                return data.subtree_com[0].copy(),data.geom_xpos[geom[i]].copy(),data.geom_xmat[geom[i]].reshape(3,3).copy()
            c,f,R=fk(q)
            need(np.max(np.abs(c[:2]-native_com[i]))<=1e-5 and np.max(np.abs(f[:2]-origin[i]))<=1e-5,'R4_FK_NATIVE')
            def coord(x):
                c1,f1,R1=fk(x)
                return (R@R1.T@(c1-f1))[:2]@basis[i]
            if expected[i]==16:continue
            active_joints=[6*side[i]+j for j in (0,1,3,4,5)]+[13,14]
            for j in active_joints:
                plus=q.copy();minus=q.copy()
                plus[7+j]=np.clip(q[7+j]+eps,*limits[j]);minus[7+j]=np.clip(q[7+j]-eps,*limits[j])
                width=plus[7+j]-minus[7+j]
                need(width>1e-8,'R4_FK_RANGE')
                jac[i,:,j]=(coord(plus)-coord(minus))/width
        templates,selected=steering_templates(jac,relative,side,enabled=expected!=16)
        arrays.update(initial_steering_jac=jac,initial_steering_relative=relative,initial_steering_basis=basis,
            initial_steering_origin=origin,initial_steering_com=native_com,initial_steering_templates=templates,initial_steering_mask=selected,
            initial_joint_names=names,initial_joint_limits=limits,initial_joint_limited=np.asarray(model.jnt_limited[1:],bool))
        # Small geometry receipt survives a native compilation/validation STOP.
        stream=io.BytesIO();np.savez_compressed(stream,**{k:v for k,v in arrays.items() if k.startswith(('initial_steering_','initial_joint_'))})
        rt.write(slot/'steering_geometry.npz',stream.getvalue())
        # One grouped executable, one arm index leaf, common deterministic
        # sampled noise across the arms. Retain actual actions for cold audit.
        templates_j=jp.asarray(templates);selected_j=jp.asarray(selected)
        grouped=None
    net=api['nets'];make=api['networks'].make_inference_fn(net)
    params=(parent[0],parent[1].policy)
    value=lambda obs:net.value_network.apply(parent[0],parent[1].value,obs)
    def choose(mask,a,b):
        return jax.tree_util.tree_map(lambda x,y:jp.where(mask.reshape(mask.shape+(1,)*(x.ndim-1)),x,y),a,b)
    original=env._progressive_target
    original_credit=rt.tr.b3_transfer_credit
    for arm in spec['arms']:
        policy=make(params,deterministic=not (r3 or r4) and arm!='stochastic')
        if r3 and arm.endswith('_shadow'):
            from functools import partial
            rt.tr.b3_transfer_credit=partial(original_credit,com_first=True)
        # Explicit diagnostic PD target override only, not an on-policy arm.
        # The Actor action still enters the legacy action-related reward terms.
        if arm=='hold':env._progressive_target=lambda state,action:state.info['terrain_b2_anchor']
        def scan(s,arm_id=None):
            def body(c,t):
                state,live=c;safe=choose(live,state,s)
                actor_action,extra=policy(safe.obs,jax.random.fold_in(jax.random.PRNGKey(spec['seed']+1),t))
                action=(steering_action(jp,actor_action,templates_j[arm_id],selected_j,t,arm_id) if r4 else
                        directional_action(jp,actor_action,template,t,arm) if r3 else actor_action)
                after=task.step(safe,action);m=after.metrics;bw=m['terrain_bodyweight_n']
                feet=jp.stack((m['terrain_left_normal_n'],m['terrain_right_normal_n']),-1)
                shins=jp.stack((m['terrain_left_shin_n'],m['terrain_right_shin_n']),-1)
                xyz=after.data.geom_xpos[:,ids,:];stance=xyz[lane,plant,:2];free_xyz=xyz[lane,free]
                com=after.data.subtree_com[:,0,:2];slip=stance-start_xy
                dist=jp.maximum(jp.linalg.norm(com-start_xy,axis=-1),jp.linalg.norm(com-stance,axis=-1))
                delta=free_xyz[:,None,:]-targets
                shifted=delta-jp.concatenate((slip,jp.zeros((n,1),slip.dtype)),axis=-1)[:,None,:]
                error=jp.min(jp.maximum(jp.linalg.norm(delta,axis=-1),jp.linalg.norm(shifted,axis=-1)),axis=-1)
                valid=(m['terrain_valid']==1)&(m['getup_command_protocol_fault']==0)&jp.all(jp.isfinite(action),axis=-1)&jp.isfinite(after.reward)
                row=dict(live=live,valid=valid,done=after.done,fatal=m['getup_fatal'],protocol=m['getup_command_protocol_fault'],
                    clock=after.info['steps'],truncation=after.info['truncation'],bw=bw,feet=feet,shins=shins,
                    other=m['terrain_other_ground_n'],other_active=m['terrain_other_ground_active'],
                    joint_excess=m['terrain_joint_excess'],ctrl_excess=m['terrain_ctrl_excess'],
                    height=m['terrain_height'],slip=m['terrain_slip'],com=com,foot_xyz=xyz,com_gain=start_dist-dist,
                    foot_gain=start_error-error,shin_gap=jp.stack((m['terrain_left_shin_gap'],m['terrain_right_shin_gap']),-1),
                    reward=after.reward,bonus=m['getup_b3_transfer_bonus'],cost=m['getup_b3_retreat_cost'],
                    native_reward=m['getup_a4_native_reward'],legacy_reward=m['getup_a4_legacy_reward'],
                    stand_delta=m['getup_b_stand_delta'],joint_penalty=m['getup_b_joint_penalty'],
                    parts=jp.stack(tuple(m['getup_b3_'+k+'_bonus'] for k in rt.tr.B3_CREDIT_CAPS),axis=-1),
                    action=action,target=after.data.ctrl,qpos=after.data.qpos,qvel=after.data.qvel,
                    actuator_force=after.data.actuator_force,value=value(safe.obs),next_value=value(after.obs))
                if r3 or r4:row.update(actor_action=actor_action,actor_log_prob=extra['log_prob'],actor_raw_action=extra['raw_action'])
                elif arm=='stochastic':row.update(log_prob=extra['log_prob'],raw_action=extra['raw_action'])
                return (choose(live&valid,after,state),live&valid&(after.done==0)),row
            return jax.lax.scan(body,(s,jp.ones(n,jp.bool_)),jp.arange(h))[1]
        try:
            if r4:
                if grouped is None:
                    # vmap all treatments together. Same materialized init and
                    # stochastic key inside scan, never one executable per arm.
                    grouped=jax.device_get(jax.jit(jax.vmap(lambda ai:scan(init,ai)))(jp.arange(len(R4_ARMS))))
                    for idx,label in enumerate(R4_ARMS):
                        stream=io.BytesIO();np.savez_compressed(stream,**{k:np.asarray(v[idx]) for k,v in grouped.items()})
                        rt.write(slot/(label+'_native.npz'),stream.getvalue())
                    need(sample_gpu()['used_mib']<plan['sampled_gpu_mib_cap'],'R4_GROUPED_GPU')
                ai=R4_ARMS.index(arm);z={k:np.asarray(v[ai]) for k,v in grouped.items()}
            else:z={k:np.asarray(v) for k,v in jax.device_get(jax.jit(scan)(init)).items()}
        finally:
            if arm=='hold':env._progressive_target=original
            if r3:rt.tr.b3_transfer_credit=original_credit
        if not r4:
            stream=io.BytesIO();np.savez_compressed(stream,**z)
            rt.write(slot/(arm+'_native.npz'),stream.getvalue())
        rt.b2_verify_probe_clock(np,z['live'],z['clock'],z['truncation'],h,n)
        if arm=='hold':
            need(np.allclose(z['target'][z['live']],np.broadcast_to(arrays['initial_anchor'],z['target'].shape)[z['live']],atol=1e-6,rtol=0),'DIRECTION_HOLD_TARGET')
        else:
            need(np.allclose(z['target'][0],arrays['initial_anchor'],atol=1e-6,rtol=0),'DIRECTION_FIRST_TARGET')
            # Exactly the pinned Brax GAE, segmented at the production
            # 32-control unrolls, with the actual next-state bootstrap.
            # Partial terminal prefixes are not padded as real experience.
            cfg=plan['parent_config'];adv=np.zeros((h,n),np.float32)
            for i in range(n):
                end=int(z['live'][:,i].sum())
                for start in range(0,end,32):
                    stop=min(start+32,end);sl=slice(start,stop)
                    _,a=api['losses'].compute_gae(truncation=jp.asarray(z['truncation'][sl,i:i+1]),
                        termination=jp.asarray(z['done'][sl,i:i+1])*(1-jp.asarray(z['truncation'][sl,i:i+1])),
                        rewards=jp.asarray(z['reward'][sl,i:i+1])*cfg['reward_scaling'],
                        values=jp.asarray(z['value'][sl,i:i+1]),bootstrap_value=jp.asarray(z['next_value'][stop-1,i:i+1]),
                        lambda_=cfg.get('gae_lambda',.95),discount=cfg['discounting'])
                    adv[sl,i]=np.asarray(a)[:,0]
            z['advantage']=adv
        if arm=='stochastic' and not (r3 or r4):
            need(not np.array_equal(z['action'][0],arrays['deterministic_action'][0]),'DIRECTION_STOCHASTIC_ACTION')
        arrays.update({arm+'_'+k:v for k,v in z.items()})
        need(hashes==[digest(np.asarray(x).tobytes()) for x in jax.tree_util.tree_leaves(init)],'DIRECTION_FORK_MUTATION')
        print('B3_DIRECTION_ARM',arm,'active',int(z['live'].sum()),flush=True)
        need(sample_gpu()['used_mib']<plan['sampled_gpu_mib_cap'],'DIRECTION_ARM_GPU')
        if not r4:jax.clear_caches()
    if r4:jax.clear_caches()
    stream=io.BytesIO();np.savez_compressed(stream,**arrays)
    rt.write(slot/'directional_trace.npz',stream.getvalue())
    with np.load(slot/'directional_trace.npz',allow_pickle=False) as check:
        result=directional_report(dict(check),horizon=h,spec=spec if (r3 or r4) else None)
    result.update(trace=rt.receipt(slot/'directional_trace.npz'),fork=rt.receipt(slot/'fork.json'),
        dispatched_controls=len(spec['arms'])*h*n,gae_scope=('frozen critic/normalizer; same production reward; intervention GAE diagnostic off-policy; no optimizer' if r4 else 'frozen critic/normalizer; intervention GAE diagnostic off-policy; shadow reward; no optimizer' if r3 else 'frozen critic/normalizer, current reward, 32-control chunks; no optimizer'),
        hold_scope=('same executable, state-conditioned FK steering; unchanged Actor after pulse; no hold or shadow' if r4 else 'no PD hold rerun; same sampled CP3, attenuated and signed action probes' if r3 else 'fixed PD target diagnostic; actor action reward terms retained; off-policy, no GAE'),
        historical_coordinated_scope='retained direction signal only; not matched native full-state or dynamic recovery')
    if r4:result.update(steering_geometry=rt.receipt(slot/'steering_geometry.npz'),grouped_executions=1,
        active_controls=sum(int(arrays[k+'_live'].sum()) for k in R4_ARMS),
        raw_arms={k:rt.receipt(slot/(k+'_native.npz')) for k in R4_ARMS})
    rt.record(slot/'directional_report.json',result)


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--review-b2-search':
        print(json.dumps(review_search_receipt(sys.argv[2],sys.argv[3]),indent=2,sort_keys=True));sys.exit(0)
    if sys.argv[1:]==['--cp3-loaded-b2-search-plan']:
        cp3_directional_check(loaded_search=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-loaded-b2-search-check':
        cp3_directional_check(sys.argv[2],loaded_search=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-loaded-b2-dynamic-plan']:
        cp3_directional_check(loaded_dynamic=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-loaded-b2-dynamic-check':
        cp3_directional_check(sys.argv[2],loaded_dynamic=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-loaded-b2-plan']:
        cp3_directional_check(loaded_b2=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-loaded-b2-check':
        cp3_directional_check(sys.argv[2],loaded_b2=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-loaded-b0b1-r3-plan']:
        cp3_directional_check(loaded_r3=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-loaded-b0b1-r3-check':
        cp3_directional_check(sys.argv[2],loaded_r3=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-loaded-b0b1-r2-plan']:
        cp3_directional_check(loaded_r2=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-loaded-b0b1-r2-check':
        cp3_directional_check(sys.argv[2],loaded_r2=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-loaded-b0b1-plan']:
        cp3_directional_check(loaded=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-loaded-b0b1-check':
        cp3_directional_check(sys.argv[2],loaded=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-directional-r4-plan']:
        cp3_directional_check(r4=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-directional-r4-check':
        cp3_directional_check(sys.argv[2],r4=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-directional-r3-plan']:
        cp3_directional_check(r3=True);sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-directional-r3-check':
        cp3_directional_check(sys.argv[2],r3=True);sys.exit(0)
    if sys.argv[1:]==['--cp3-directional-plan']:
        cp3_directional_check();sys.exit(0)
    if len(sys.argv)==3 and sys.argv[1]=='--cp3-directional-check':
        cp3_directional_check(sys.argv[2]);sys.exit(0)
    if sys.argv[1:] in (['--cp3-bridge-plan'],['--cp3-bridge-check']):
        cp3_host_check(bridge_check=sys.argv[1].rsplit('-',1)[-1])
        sys.exit(0)
    if sys.argv[1:] in (['--cp3-host-check'],['--cp3-cpu-bridge']):
        cp3_host_check(cpu_bridge=sys.argv[1]=='--cp3-cpu-bridge')
        sys.exit(0)
    need(len(sys.argv)==6,'CLI')
    main(*map(Path,sys.argv[1:5]),sys.argv[5])
