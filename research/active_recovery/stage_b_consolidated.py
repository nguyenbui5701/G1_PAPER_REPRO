"""Stage B consolidated learning: one bounded on-policy run, no reference controller.
Existing B4 trainer and scientific evaluator are reused. Owner invocation only.
"""
import json, hashlib, io, tarfile, sys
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

def balanced_keys(jax,seed):
    pool=jax.random.split(jax.random.PRNGKey(seed),256)
    def index(key):
        for _ in range(4):key,_=jax.random.split(key)
        _,k2=jax.random.split(jax.random.fold_in(key,2601603));return jax.random.randint(k2,(),0,4)
    ids=np.asarray(jax.vmap(index)(pool));need(all(np.any(ids==i) for i in range(4)),'KEY_COVERAGE')
    return pool[np.asarray([np.flatnonzero(ids==i)[0] for i in range(4)])]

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
    obs=jax.tree_util.tree_map(lambda x:jp.broadcast_to(x[jp.arange(n)%4,None],(n,h)+x.shape[1:]),obs)
    keys=('getup_b3_bridge_control','getup_b3_bilateral_control','getup_bcl_original_crouch_control','getup_bcl_deep_crouch_control','getup_b_nominal_control')
    extras={k:jp.broadcast_to((jp.arange(n)[:,None]%4==i).astype(jp.float32),(n,h)) if i<3 else jp.zeros((n,h),jp.float32) if i==3 else jp.broadcast_to((jp.arange(n)[:,None]%4==3).astype(jp.float32),(n,h)) for i,k in enumerate(keys)}
    extras['truncation']=jp.zeros((n,h),jp.float32)
    data=types.Transition(observation=obs,action=jp.zeros((n,h,29)),reward=jp.ones((n,h),jp.float32)*.01,discount=jp.ones((n,h),jp.float32),next_observation=obs,extras={'state_extras':extras})
    cfg=plan['parent_config'];space=dict(jax=jax,jnp=jp,data=data,ppo_network=api['nets'],normalizer_params=parent[0],training_state=SimpleNamespace(params=parent[1]),ppo_losses=api['losses'],reward_scaling=cfg['reward_scaling'],gae_lambda=cfg.get('gae_lambda',.95),discounting=cfg['discounting'])
    exec(compile(ast.Module(body=fn.body[start:end+1],type_ignores=[]),'<exact generated GAE precheck>','exec'),space)
    audit=rt.numeric_json(np,jax.device_get(space['bcl_audit']))
    groups=('bridge','kneel','original_crouch','deep_crouch','nominal')
    need(audit['bcl_gae_nonfinite']==0 and sum(audit['bcl_'+g+'_rows'] for g in groups)==n*h and sum(audit['bcl_'+g+'_sample_rows'] for g in groups)==n*h and audit['bcl_deep_crouch_rows']==0,'GAE_PREFLIGHT')
    return rt.record(slot/'gae_precheck.json',dict(accepted=True,scope='synthetic 128x32, exact generated audit, actual frozen critic',metrics=audit,zero_sgd=True))

def main(slot,r1,r4,prior,mode):
    from . import terrain_runtime as rt
    import mujoco
    need(mujoco.__version__=='3.2.7','MUJOCO_VERSION')
    need(mode in ('check','run'),'MODE')
    if mode=='run':
        approval=(slot/'owner_approval.txt').read_text().strip()
        need(digest((slot/'development_plan.txt').read_bytes())==approval,'R2_OWNER_APPROVAL')
        claim=rt.STORAGE/('iarl_v1_stage_b_consolidated_r2_once_'+approval)
        need((claim/'result_directory.txt').read_text().strip()==str(slot) and (claim/'plan.txt').read_bytes()==(slot/'development_plan.txt').read_bytes(),'R2_CLAIM')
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
    rt.record(slot/'worker.json',dict(scope='STAGE_B_CONSOLIDATED_R2_'+mode.upper(),owner_approval=(slot/'owner_approval.txt').read_text().strip() if mode=='run' else None,zero_sgd_check=(mode=='check')))
    api=rt.prepare_native(plan);parent=rt.load_recovery_parent(api,plan)
    # Original eight retained bank poses, original R5 probe, existing historical B4 admission. No R1–R4 simulation repeated.
    plan=rt.b4_admission(api,slot,plan)
    admission=json.loads((slot/'b4_admission.json').read_bytes())
    bridge=rt.b3_read_bank(slot,plan,'bridge_train.json',admission['banks']['bridge_train.json'])
    deep=None  # authenticated R1 deep failure; never rebuild in R2
    explore=authority_probe(rt,api,slot,plan,bridge,parent,check_only=(mode=='check'))
    active=dict(plan,operation='STAGE_B_CONSOLIDATED_DIRECT_PPO',train_seed=TRAIN_SEED,eval_seed=EVAL_SEED,policies=['B_R5','B_CONSOLIDATED_FINAL'],b_consolidated=True,b_consolidated_authority=explore,b_consolidated_deep=deep,b_training_mix=curriculum(deep is not None),b_smoke=dict(plan['b_smoke'],lanes=128),curriculum_stage='B_CONSOLIDATED_FIXED_INITIAL_MIX',b_consolidated_contract=dict(pilot_steps=PILOT,cap_steps=CAP,pilot_dev_episodes=32,pilot_dev_controls=19200,final_eval_episodes=96,authority_controls=512,optional_deep=False,new_bank_attempts=0,scientific_promotion=False))
    need(active['task']['envs']==8192 and active['task']['unroll']==32 and active['task']['proposed_steps_per_stage']==CAP and active['expected_adam_updates']==800 and active['checkpoint_rollouts']==[5,10,15,20] and active['training_resets_per_eval']==0,'TRAIN_CONTRACT')
    rt.record(slot/'active_plan.json',active)
    if mode=='check':
        generated=rt.generated_ppo_source(api['raw'],api['add_fullstate_hooks'],recovery=True,resume_learning=True,kneel_learning=True,b3_support=True,consolidated=True)
        rt.write(slot/'terrain_brax_generated.py',generated.encode())
        bank=rt.b_mixed_bank(active,slot=slot)
        env_factory=rt.environment_factory(api,active,slot,'worker.json',fallen_bank=bank)
        rt.b_native_smoke(api,slot,active,env_factory,parent,generated)
        gae=gae_precheck(rt,api,slot,active,parent,generated)
        rt.record(slot/'worker_complete.json',dict(scope='R2_NATIVE_CHECK',authority=rt.receipt(slot/'authority_precheck.json'),smoke=rt.receipt(slot/'b_smoke.json'),gae=gae,training_steps=0,optimizer_updates=0,deep_attempts=0,training_not_called=True))
        print('STAGE_B_R2_NATIVE_CHECK_PASS ZERO_SGD',flush=True)
        return
    rt.train_recovery(api,slot,active)
if __name__=='__main__':
    need(len(sys.argv)==6,'CLI')
    main(*map(Path,sys.argv[1:5]),sys.argv[5])
