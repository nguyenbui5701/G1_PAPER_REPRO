"""One-use V1 terrain training/evaluation on the original Brax PPO.

Only new task binding/operational orchestration lives here. Reuse historical
M37 loader, pinned Playground, stock PPO and existing M470 fullstate hooks.
No LF1 import, legacy marker mutation or automatic retry.
"""
import argparse
import functools
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from . import hard30 as h, terrain_recovery as tr

ROOT=Path(__file__).resolve().parents[2]
STORAGE=Path('/data/nguyenbui/iarl')
BRANCH='experiment/iarl-v1-recovery'
LAUNCHER=Path.home()/'Downloads/iarl_v1_terrain.sh'
TRAIN_SEED=2601601
EVAL_SEED=2601621
ANGLES=(0,5,-5,10,-10,15,-15)
HORIZON=500
REPEATS=8
DEADLINE=10800
OUTPUT_CAP=512*1024**2
LOG_CAP=16*1024**2
FREE_RESERVE=2*1024**3
WORKER_PLATFORMS='cuda,cpu'
TRAINED_PARENT_PLAN='70cebd8b7a63472f7a4a5dcacd330e2f8272adb8b1a40e498740cf88d126e9d8'
TRAINED_PARENT_SOURCE='73d0d092635b7ca98cbeace22a24e60cf282d9d0'
EVAL_ONLY_SCHEMA='IARL_V1_SLOPE_RETAINED_EVAL_ONCE_1'
RECOVERY_SCHEMA='IARL_V1_GETUP_PROGRESSIVE_A_ONCE_3'
A2_SCHEMA='IARL_V1_STAGE_A2_FROZEN_EVAL_ONCE_1'
A3_SCHEMA='IARL_V1_STAGE_A3_RESUME_PPO_ONCE_1'
A4_SCHEMA='IARL_V1_STAGE_A4_GAIT_VALIDATION_ONCE_1'
A5_SCHEMA='IARL_V1_A5_B_FUNCTIONAL_KNEEL_ADMISSION_ONCE_1'
B_SCHEMA='IARL_V1_STAGE_B_KNEEL_PPO_ONCE_1'
B2_SCHEMA='IARL_V1_STAGE_B2_REACHABILITY_CONDITIONAL_PPO_1'
B3_SCHEMA='IARL_V1_STAGE_B3_SUPPORT_TRANSFER_CONDITIONAL_PPO_1'
CP3_SCHEMA='IARL_V1_CP3_BRIDGE_PILOT_1'
HUMANUP_SCHEMA='IARL_V1_HUMANUP_GETUP_TEACHER_1'
B4_SCHEMA='IARL_V1_STAGE_B4_BOUNDED_SUPPORT_TRANSFER_PPO_1'
B4_REQUIRED_GATES=('valid_both','initial_continuity','no_worse_terminal','no_worse_excess','loaded_streak','support_retention')
B4_SCIENCE_FIELDS=('height_m','support_bw','other_ground_bw','other_ground_active')
SHIN_GAP_FIELDS=('left_shin_gap_m','right_shin_gap_m')
B2_CONTACT_FIELDS=('left_foot_x','left_foot_y','left_foot_z','right_foot_x','right_foot_y','right_foot_z','left_foot_up','right_foot_up','left_shin_bw','right_shin_bw')
B2_PRIOR='44bb2c457b5c2826d7e2a4f9c344c076176b7b6c6a384d5475a9c64c8b102fe8'
B2_SCREENING_PLAN='b0bcd879cb6d23772844f3f465350c2f2a8a14e584f388df4b9c64d42c9349b1'
B_A5_PLAN='dd4eedf2538779dd3786a5557789b1f5edc1fc8f7be5f9d8857b103ca84d7acc'
A5_A4_PLAN='efb30f44e73e14addb597d42bb1e90f0bb848e50647151010f46facd2bb5cee2'
A4_PRIOR_PLAN='163ed5efdac7f8ee7693b9bfd38adac59fa9f6f638894e709d9a4b07e3c688f1'
A3_A2_PLAN='73a95a3fb61c6f62a02df1b700b26cbd4f050f459348d8469aef2484a523e9f2'
A2_PRIOR_PLAN='52c89a83ec2510696b7620dbfaedc592588c3db18cb576ddbd83dc76ecea459b'
A2_DIAGNOSTICS=('stand_controls','resume_controls','stand_low_height','stand_low_up',
    'stand_no_double_support','stand_nonfoot','stand_angular_speed','resume_low_height',
    'resume_low_up','resume_nonfoot','resume_no_support','resume_low_command',
    'resume_tracking_error','resume_low_speed','stable_streak_break','tracking_streak_break','relapse','command_protocol_fault')
RECOVERY_PRIOR_PLAN='a42d7526d06d9ae711f742ac6590e97a1a744cf8f1bb856dc0ab31e6741f48b7'
RECOVERY_PRIOR_MODEL='353c4029c74c3d6f63578fca0cbe132697c691b675fdb34abb733de9c78a8032'
RECOVERY_EVENTS=('fall_event','stabilized','success','physical_fall_success','seeded_getup_success',
                 'timeout','fatal','perturbation','curriculum_success','fatal_native','fatal_witness',
                 'fatal_invalid','fatal_forbidden')
RECOVERY_EVAL_PLAN='e79d602271a88e0e29903cc2082f27bd0b402b49130329ff3c3d95154625ac37'
RECOVERY_BANK_SEEDS=(2601830,2601930)
RECOVERY_TRAIN_SEED=2601801
RECOVERY_EVAL_SEED=2601821
RECOVERY_HORIZON=1000
RECOVERY_MODES=('crouch','prone','supine','left','right','fall_exposure','upright')
TRAINED_RECEIPTS={
    'plan.json':(4508,TRAINED_PARENT_PLAN),
    'initial.json':(72,'7d21ad62b004ea74926bb0f10b2741022956e1bb2ccc58e996b95200872f63af'),
    'training.json':(5288,'5d2c2fad21428f8e3a032977cc5a06c1cdf25a9c78bd6fb8eedfaa9a8e5d5891'),
    'terminal.json':(257,'e1ece8007006ab2fd429b82790fdfe27de5b099c9ceb230cb0637710dbc6b003'),
    'worker.log':(17533,'d3474ee1550e1e1b16c012de4b9d68a7088dd7d57d308ede29fb85ebb8c91074'),
    'checkpoint_004980736.json':(470,'cda135a435f189566b32aa950fd214b90566aca40c46fe0ef407d18048cdbda2'),
    'checkpoint_009961472.json':(471,'8e00177ae01244348b1fead470e6f2a1c336a02509484154e4136720365d2869'),
}


def need(value,label):
    if not value:raise RuntimeError('V1_TERRAIN_'+label)


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def receipt(path):
    raw=Path(path).read_bytes()
    return dict(bytes=len(raw),sha256=sha(raw))


def write(path,raw):
    path=Path(path)
    with path.open('xb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    need(path.read_bytes()==raw,'DURABLE_READBACK')
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(bytes=len(raw),sha256=sha(raw))


def record(path,obj):
    return write(path,canonical(obj))


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,timeout=30).decode().strip()


def make_plan():
    from m463_push_ppo_train import ssrpc_bootstrap_identity
    from paper_config import BASE
    from m462_typed_orbax_stage import PPO_TRAIN_SHA
    need(Path.cwd()==ROOT and git('symbolic-ref','--short','HEAD')==BRANCH
         and not git('status','--porcelain','--untracked-files=no'),'SOURCE')
    need(STORAGE.resolve()==STORAGE and STORAGE.is_dir() and os.access(STORAGE,os.W_OK),'STORAGE')
    need(LAUNCHER.resolve()==LAUNCHER and LAUNCHER.is_file() and not LAUNCHER.is_symlink(),'LAUNCHER')
    boot=ssrpc_bootstrap_identity(ROOT)
    parent=h.parent_evidence(ROOT)
    nvcc=BASE/'G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1/nvcc_compat.py'
    need(nvcc.is_file() and not nvcc.is_symlink(),'NVCC')
    for path,blob in h.SOURCE_BLOBS.items():
        from .hard30_admission import source
        source(ROOT,path,blob)
    task=tr.development_contract()
    rollouts=task['proposed_rollouts_per_stage']
    checkpoint_rollouts=[19,38]
    need(checkpoint_rollouts[-1]==rollouts,'CHECKPOINT_SCHEDULE')
    return dict(schema='IARL_V1_SLOPE_TRAIN_EVAL_ONCE_1',branch=BRANCH,
                source=git('rev-parse','HEAD'),tree=git('rev-parse','HEAD^{tree}'),
                bootstrap=boot,worker_jax_platforms=WORKER_PLATFORMS,
                launcher=receipt(LAUNCHER),nvcc=dict(path=str(nvcc),**receipt(nvcc)),
                brax_train_sha256=PPO_TRAIN_SHA,parent_pins=parent['pins'],
                parent_config=parent['config'],parent_reward=parent['reward'],
                task=task,train_seed=TRAIN_SEED,eval_seed=EVAL_SEED,
                expected_adam_updates=rollouts*task['updates_per_rollout'],
                checkpoint_rollouts=checkpoint_rollouts,
                output_slot_template=str(STORAGE/'iarl_v1_terrain_once_{plan_sha256}'),
                eval_angles=list(ANGLES),eval_headings_rad=[0.,math.pi],eval_speeds=[.2,.6],
                eval_repeats=REPEATS,eval_horizon=HORIZON,
                training_eval_envs=20,training_eval_count=3,
                training_resets_per_eval=1,reset_penetration_limit_m=.08,
                deadline_seconds=DEADLINE,output_cap_bytes=OUTPUT_CAP,
                log_cap_bytes=LOG_CAP,free_reserve_bytes=FREE_RESERVE,
                sampled_gpu_mib_cap=int(.95*12288),
                optimizer_initialization='fresh Adam, exact M37 policy/normalizer import',
                scientific_acceptance=False,runtime_authorized=False)


def read_pinned(path,pin):
    path=Path(path)
    need(path.resolve()==path and path.is_file() and not path.is_symlink()
         and path.stat().st_size==pin['bytes'],'RETAINED_PATH_'+path.name)
    raw=path.read_bytes()
    need(len(raw)==pin['bytes'] and sha(raw)==pin['sha256'],'RETAINED_HASH_'+path.name)
    return raw


def retained_training():
    """Authenticate the completed training prefix without reopening its claim."""
    slot=STORAGE/('iarl_v1_terrain_once_'+TRAINED_PARENT_PLAN)
    pins={name:dict(bytes=size,sha256=digest)
          for name,(size,digest) in TRAINED_RECEIPTS.items()}
    data={name:read_pinned(slot/name,pin) for name,pin in pins.items()}
    old=json.loads(data['plan.json'])
    training=json.loads(data['training.json'])
    terminal=json.loads(data['terminal.json'])
    initial=json.loads(data['initial.json'])
    need(old['source']==TRAINED_PARENT_SOURCE and
         initial==dict(adam=0,normalizer_count=436731904.,policy_exact=True,steps=0)
         and terminal['status']=='STOP' and terminal['plan_sha256']==TRAINED_PARENT_PLAN
         and b'V1_TERRAIN_MATCHED_INITIAL_initial_obs' in data['worker.log']
         and training['new_training_steps']==9961472 and training['actual_adam_updates']==1520
         and training['historical_steps']==35651584 and len(training['checkpoints'])==2,
         'RETAINED_TRAINING_PREFIX')
    checkpoints=[]
    for step,adam in ((4980736,760),(9961472,1520)):
        row=json.loads(data['checkpoint_%09d.json'%step])
        need(row==training['checkpoints'][len(checkpoints)] and row['steps']==step
             and row['adam']==adam and row['normalizer_count']==436731904+step,
             'RETAINED_CHECKPOINT_COUNTER')
        for kind in ('policy','fullstate'):
            pin=row[kind]
            need(pin['name']==kind+'_%09d.msgpack'%step,'RETAINED_CHECKPOINT_NAME')
            read_pinned(slot/pin['name'],pin)
        checkpoints.append(row)
    return dict(slot=str(slot),receipts=pins,checkpoints=checkpoints,
                source=TRAINED_PARENT_SOURCE,plan_sha256=TRAINED_PARENT_PLAN)


def make_evaluation_plan():
    plan=make_plan()
    retained=retained_training()
    name='research/active_recovery/terrain_recovery.py'
    need(git('rev-parse',TRAINED_PARENT_SOURCE+':'+name)==git('rev-parse','HEAD:'+name),
         'RETAINED_ENVIRONMENT_DRIFT')
    plan.update(schema=EVAL_ONLY_SCHEMA,operation='FROZEN_EVALUATION_ONLY',
                retained_training=retained,policies=['M37','V1_TERRAIN_R19','V1_TERRAIN'],
                eval_episodes=672,eval_dispatched_controls_cap=336000,
                reset_group_lanes=56,reset_groups=4,
                new_training_steps_cap=0,expected_adam_updates=0,
                optimizer_initialization='none: evaluation only',deadline_seconds=1800)
    return plan


def retained_recovery():
    slot=STORAGE/('iarl_v1_terrain_once_'+RECOVERY_PRIOR_PLAN)
    pins={
        'plan.json':(9491,RECOVERY_PRIOR_PLAN),
        'training.json':(7286,'75c3d6663a4c2d0575a6049ef826f493ef0dbea18599b959ed970c751d245991'),
        'evaluation.json':(100679,'1f7d851689ee7af2dba910c48c96ed284c899012531c88c8ccc297f057e6e479'),
        'terminal.json':(224,'9409fff2644ff94275e3003a867e09f764729714bcf026bf5b317953da6a8f10'),
        'checkpoint_009961472.json':(471,'62f84592dd6deef49caaea6e0801dfb3917d078d83a80fc6666656b0bda3f42d')}
    raw={k:json.loads(read_pinned(slot/k,dict(bytes=n,sha256=d))) for k,(n,d) in pins.items()}
    old=raw['plan.json'];row=raw['checkpoint_009961472.json']
    need(old['source']=='6211ce577a7ece70b58f5dda1ed59a2348e74b75' and
         raw['terminal.json']['status']=='COMPLETE' and row==raw['training.json']['checkpoints'][-1] and
         row['steps']==9961472 and row['adam']==1520 and row['normalizer_count']==456654848.,
         'PROGRESSIVE_PARENT')
    for k in ('policy','fullstate'):read_pinned(slot/row[k]['name'],row[k])
    check=old['recovery_check'];cp=Path(check['path'])
    need(check['model_sha256']==RECOVERY_PRIOR_MODEL and cp.parent==STORAGE,'RETAINED_CONTACT_MODEL')
    read_pinned(cp/'check.json',check['receipt'])
    read_pinned(cp/'recovery_contact_model.json',check['contact_model'])
    for name,pin in check['banks'].items():read_pinned(cp/name,pin)
    return dict(slot=str(slot),parent=row,check=check,plan_sha256=RECOVERY_PRIOR_PLAN)


def recovery_base_plan():
    plan=make_plan()
    retained=retained_training()
    es=STORAGE/('iarl_v1_terrain_once_'+RECOVERY_EVAL_PLAN)
    pins={'plan.json':dict(bytes=6695,sha256=RECOVERY_EVAL_PLAN),
          'evaluation.json':dict(bytes=291833,sha256='1c05ea321286da3d9d1282dc293de7c3f88a72b1c6c31e1a203d2e84bcc041d8'),
          'terminal.json':dict(bytes=224,sha256='3ded8834faa919d23675febc285a765a5793700eb2b8148b3bbec03f62c6cea3')}
    for name,pin in pins.items():read_pinned(es/name,pin)
    parent=retained['checkpoints'][-1]
    need(parent['steps']==9961472 and parent['adam']==1520 and
         parent['policy']['sha256']=='360cba6a3db68c785f453091aa6d0d0a901a8d8cd27b1b71639874dbc3bde2f4',
         'RECOVERY_PARENT')
    previous=retained_recovery()
    parent=previous['parent']
    plan.update(schema=RECOVERY_SCHEMA,operation='PROGRESSIVE_CROUCH_TO_STAND_RESUME_PPO',
        retained_recovery=previous,progressive=True,checkpoint_rollouts=[5,10],expected_adam_updates=400,
        retained_training=retained,terrain_evaluation_pins=pins,terrain_evaluation_plan=RECOVERY_EVAL_PLAN,
        recovery_parent=parent,history_steps=55574528,train_seed=RECOVERY_TRAIN_SEED,
        recovery_contact=tr.recovery_contact_contract(),
        eval_seed=RECOVERY_EVAL_SEED,bank_seeds=list(RECOVERY_BANK_SEEDS),
        bank_per_posture=4,recovery_modes=list(RECOVERY_MODES),
        recovery_eval_repeats=8,eval_horizon=RECOVERY_HORIZON,eval_episodes=144,
        eval_dispatched_controls_cap=144*RECOVERY_HORIZON,
        training_slope_mix={'flat':.75,'plus5':.125,'minus5':.125},
        flat_seeded_probability=.5,eval_velocity_perturbation_mps=1.,
        eval_perturbation_tick=50,
        optimizer_initialization='fresh Adam, exact Recovery R38 policy and normalizer',
        recovery_mapping=dict(legacy_scale=.5,recovery_max_scale=1.25,clamp='joint and ctrl intersection'),
        curriculum_stage='A_CROUCH_ONLY',entropy_cost=.001,
        seeded_command=[.2,0.,0.],
        recovery_reward=dict(potential_scale=1.,potential_discount=.98,resume_progress_scale=.10,step_cost=.002,stabilization_once=.60,
                             resume_once=1.,natural_fall_penalty=1.,terminal_penalty=.20))
    plan['task']=dict(plan['task'],schema='IARL_V1_GETUP_RESUME_DEV_1',
        parent=str(Path(previous['slot'])/parent['policy']['name']),
        proposed_rollouts_per_stage=10,proposed_steps_per_stage=2621440,
        historical_steps=55574528,policy_sha256=parent['policy']['sha256'],
        fullstate_sha256=parent['fullstate']['sha256'],
        slope_train_deg=[0,5,-5],slope_eval_deg=[0,5,-5],
        optimizer_policy='fresh Adam for recovery MDP')
    plan.update(eval_angles=[0,5,-5],eval_headings_rad=[0.],eval_speeds=[.2],
                eval_repeats=8,bank_check_lanes=32,mixed_check_lanes=128)
    return plan


def make_recovery_plan(check_dir):
    plan=recovery_base_plan()
    path=Path(check_dir)
    need(path.parent==STORAGE and path.resolve()==path and path.is_dir()
         and path.name.startswith('iarl_v1_recovery_check_'),'RECOVERY_CHECK_PATH')
    check=json.loads((path/'check.json').read_bytes())
    need(check['schema']=='IARL_V1_RECOVERY_SHORT_CHECK_1' and
         check['base_plan_sha256']==sha(canonical(plan)) and check['source']==plan['source']
         and check['new_training_steps']==check['optimizer_updates']==0
         and check['autoreset_verified'] is True and check['all_bank_indices_verified'] is True
         and check['same_episode_verified'] is True and check['mixed_verified'] is True
         and check['evaluation_scan_verified'] is True and check['whole_body_contact_verified'] is True
         and check['mixed_lanes']==plan['mixed_check_lanes'],
         'RECOVERY_CHECK_RECEIPT')
    model=json.loads(read_pinned(path/'recovery_contact_model.json',check['contact_model']))
    need(model['contract']==plan['recovery_contact'] and model['mass_and_abi_exact'] is True
         and len(model['ground_pairs'])>2 and model['model_sha256']==check['model_sha256']==RECOVERY_PRIOR_MODEL,
         'RECOVERY_MODEL_RECEIPT')
    need(set(check['banks'])=={'train_bank.json','eval_bank.json'},'RECOVERY_BANK_INVENTORY')
    for name,pin in check['banks'].items():
        bank=json.loads(read_pinned(path/name,pin))
        need(bank['model_sha256']==model['model_sha256'] and bank['physical_settle'] is True
             and len(bank['contact_witnesses'])==len(bank['posture'])==(4 if name=='train_bank.json' else 20)
             and len(bank['ctrl'])==len(bank['posture']) and all(len(x)==29 for x in bank['ctrl'])
             and all(w['accepted'] for w in bank['contact_witnesses']),
             'RECOVERY_BANK_CONTACT_RECEIPT')
    plan.update(recovery_check=dict(path=str(path),receipt=receipt(path/'check.json'),
                                    banks=check['banks'],contact_model=check['contact_model'],
                                    model_sha256=model['model_sha256'],reachability=check['reachability']))
    reach=json.loads(read_pinned(path/'reachability.json',check['reachability']))
    need(reach['model_sha256']==model['model_sha256'] and reach['zero_sgd'] is True and
         {(a['mode'],a['expanded']) for a in reach['arms']}=={('crouch',False),('crouch',True),('prone',False),('prone',True)},
         'REACHABILITY_RECEIPT')
    return plan


def make_a2_plan():
    """Reuse completed Stage A evidence and exact held-out bank, ZERO SGD."""
    plan=recovery_base_plan()
    slot=STORAGE/('iarl_v1_terrain_once_'+A2_PRIOR_PLAN)
    pins={'plan.json':(11117,A2_PRIOR_PLAN),
          'training.json':(8433,'9e864c055fca3a87cfd35468247dde61f5ce8a0973f50f6a220da5c7fb936cd5'),
          'evaluation.json':(156760,'6ba8225f567334fa2ceeb6cfb663e24d998b546079df63db3e52730f55a8ef95'),
          'terminal.json':(225,'903b95a6348168439c302eba97aaa7c28240f32d5707530f1089d1106f095fe3'),
          'worker_complete.json':(237,'cb7472e163d0b7be60de5f0b03a415166b918fdbde8f096adc92de651ba769c6'),
          'checkpoint_001310720.json':(470,'891b4b96645000ed6aedfcbda54c4f71eae4c2a9d9124be3c01fa8ba1f399539'),
          'checkpoint_002621440.json':(470,'a16d2440efe557414551c75759d7f31d8d705f398d46caccf181328616c401bf')}
    data={k:json.loads(read_pinned(slot/k,dict(bytes=n,sha256=d))) for k,(n,d) in pins.items()}
    old=data['plan.json'];training=data['training.json'];check=old['recovery_check']
    need(old['source']=='68d4c5e0927216d89763ffad67c1490a9ce8d6b9' and
         data['terminal.json']['status']=='COMPLETE' and
         data['worker_complete.json']['training']==receipt(slot/'training.json') and
         data['worker_complete.json']['evaluation']==receipt(slot/'evaluation.json') and
         check['model_sha256']==RECOVERY_PRIOR_MODEL,'A2_RETAINED_RUN')
    rows=[data['checkpoint_001310720.json'],data['checkpoint_002621440.json']]
    need(rows==training['checkpoints'] and
         [(r['steps'],r['adam'],r['normalizer_count']) for r in rows]==
         [(1310720,200,457965568.),(2621440,400,459276288.)],'A2_CHECKPOINT_COUNTERS')
    for row in rows:
        for k in ('policy','fullstate'):read_pinned(slot/row[k]['name'],row[k])
    cp=Path(check['path'])
    need(cp.parent==STORAGE,'A2_BANK_PATH')
    read_pinned(cp/'check.json',check['receipt'])
    read_pinned(cp/'recovery_contact_model.json',check['contact_model'])
    read_pinned(cp/'reachability.json',check['reachability'])
    bank=json.loads(read_pinned(cp/'eval_bank.json',check['banks']['eval_bank.json']))
    need(bank['model_sha256']==RECOVERY_PRIOR_MODEL and bank['physical_settle'] is True and
         len(bank['posture'])==20 and all(bank['posture'].count(m)==4 for m in
              ('crouch','prone','supine','left','right')),'A2_BANK_INVENTORY')
    # Catch malformed retained bank before claiming the one-use GPU slot.
    import numpy as np
    for name,width in (('qpos',36),('qvel',35),('ctrl',29)):
        a=np.asarray(bank[name],np.float32)
        need(a.shape==(20,width) and np.isfinite(a).all(),'A2_BANK_'+name)
    need(len(bank['contact_witnesses'])==20 and
         all(w['accepted'] is True for w in bank['contact_witnesses']),'A2_BANK_WITNESSES')
    plan.update(schema=A2_SCHEMA,operation='FROZEN_STAGE_A2_CHECKPOINT_SELECTION',
        phase_commands=True,phase_command_protocol='zero until 25 stable controls; restore retained intent; zero on relapse',
        recovery_check=check,a2_retained=dict(slot=str(slot),plan_sha256=A2_PRIOR_PLAN,checkpoints=rows),
        policies=['RECOVERY_R38','PROGRESSIVE_R5','PROGRESSIVE_R10'],
        eval_episodes=216,eval_dispatched_controls_cap=216000,
        balanced_bank_repeats=True,new_training_steps_cap=0,expected_adam_updates=0,
        phase_metrics=['stand','resume','other'],
        phase_metric_contract='eligible pre-action lifecycle phase; other includes entry, timeout and nominal controls',
        durable_success_contract='one success, finite and survives full horizon without subsequent terminal',
        checkpoint_rollouts=[],training_eval_count=0,optimizer_initialization='none: frozen evaluation only',
        deadline_seconds=1800)
    plan['task']=dict(plan['task'],proposed_rollouts_per_stage=0,proposed_steps_per_stage=0,
                      optimizer_policy='none: frozen evaluation only')
    return plan


def make_a3_plan():
    """Reuse the already admitted model/banks and completed frozen A2.
    Fresh Adam only: the learning objective and command protocol changed.
    """
    plan=make_a2_plan()
    slot=STORAGE/('iarl_v1_terrain_once_'+A3_A2_PLAN)
    pins={'plan.json':(12748,A3_A2_PLAN),
          'evaluation.json':(490900,'2a101a8cfbd72229ec59a7b3b6df3799afb350bdf36bdc13c33a6bbe33c54132'),
          'terminal.json':(221,'521f0b95250678ff8fc4dfbd18808a5180667c26903ca4d6ea6dca7ec6256b2f'),
          'worker_complete.json':(1319,'5b4139cbdb99a3f4d9a835d9c42153cebec5f63ba1a874d2071fc7582673537d')}
    retained={k:json.loads(read_pinned(slot/k,dict(bytes=n,sha256=d))) for k,(n,d) in pins.items()}
    old=retained['plan.json'];done=retained['worker_complete.json'];ev=retained['evaluation.json']
    need(old['schema']==A2_SCHEMA and old['source']=='2e735aa6889fae404c4d5ddd98e1592da3bb7660' and
         retained['terminal.json']['status']=='COMPLETE' and
         retained['terminal.json']['worker_rc']==0 and
         done['evaluation']==receipt(slot/'evaluation.json') and
         done['new_training_steps']==done['optimizer_updates']==0 and
         done['retained']==old['a2_retained']==plan['a2_retained'] and
         old['recovery_check']==plan['recovery_check'],'A3_RETAINED_A2')
    need(len(ev['rows'])==216 and ev['shared_reset'] is True and ev['autoreset'] is False and
         all(x['finite'] and not x['events']['command_protocol_fault'] for x in ev['rows']),
         'A3_A2_EVIDENCE')
    crouch=[x for x in ev['rows'] if x['mode']=='crouch']
    need(len(crouch)==24 and all(x['events']['stabilized']>0 and
         x['events']['success']==0 for x in crouch),'A3_RESUME_BOTTLENECK')
    # Exact retained train bank, no new bank or contact qualification.
    import numpy as np
    train=read_bank(plan,'train_bank.json')
    held=read_bank(plan,'eval_bank.json')
    need(train['model_sha256']==RECOVERY_PRIOR_MODEL and train['physical_settle'] is True and
         train['posture']==['crouch']*4 and len(train['contact_witnesses'])==4 and
         all(w['accepted'] is True for w in train['contact_witnesses']),'A3_TRAIN_BANK')
    for name,width in (('qpos',36),('qvel',35),('ctrl',29)):
        need(train[name].shape==(4,width) and np.isfinite(train[name]).all(),'A3_BANK_'+name)
    need(not any(np.array_equal(a,b) for a in train['qpos'] for b in held['qpos']),
         'A3_BANK_OVERLAP')
    comparator=plan['recovery_parent']
    comparator_slot=plan['retained_recovery']['slot']
    parent=plan['a2_retained']['checkpoints'][-1]
    parent_slot=plan['a2_retained']['slot']
    need(parent['policy']['sha256']=='35fe843b6a2f4438ec000f883f20ce8b0726f4ab88f26429645f75ae7661a76d',
         'A3_R10_PARENT')
    plan.update(schema=A3_SCHEMA,operation='RESUME_TRACKING_ALTERNATING_SUPPORT_PPO',
        a3_retained=dict(slot=str(slot),plan_sha256=A3_A2_PLAN,
                         pins={k:dict(bytes=n,sha256=d) for k,(n,d) in pins.items()}),
        recovery_parent=parent,recovery_parent_slot=parent_slot,
        frozen_comparator=dict(slot=comparator_slot,checkpoint=comparator),
        resume_learning=True,resume_reward=tr.a3_resume_contract(),history_steps=58195968,
        train_seed=2601961,eval_seed=old['eval_seed'],
        curriculum_stage='A3_CROUCH_RESUME_ONLY',
        policies=['RECOVERY_R38','PROGRESSIVE_R10','V1_A3_R20'],
        checkpoint_rollouts=[5,10,15,20],expected_adam_updates=800,
        training_eval_count=5,training_resets_per_eval=0,
        collector_contract='continuous across evaluation epochs; physical terminal autoreset only',
        checkpoint_contract='policy and optimizer/RNG snapshot; no collector state or exact continuation claim',
        new_training_steps_cap=5242880,optimizer_initialization='fresh Adam, exact Progressive R10',
        deadline_seconds=5400)
    plan['task']=dict(plan['task'],parent=str(Path(parent_slot)/parent['policy']['name']),
        proposed_rollouts_per_stage=20,proposed_steps_per_stage=5242880,
        historical_steps=58195968,policy_sha256=parent['policy']['sha256'],
        fullstate_sha256=parent['fullstate']['sha256'],optimizer_policy='fresh Adam for A3 reward')
    return plan


def bind_a3_check(plan,check_dir):
    path=Path(check_dir)
    need(path.parent==STORAGE and path.resolve()==path and path.is_dir() and
         path.name.startswith('iarl_v1_a3_check_'),'A3_CHECK_PATH')
    check=json.loads((path/'check.json').read_bytes())
    need(check['schema']=='IARL_V1_A3_NATIVE_SMOKE_1' and
         check['base_plan_sha256']==sha(canonical(plan)) and check['source']==plan['source'] and
         check['model_sha256']==RECOVERY_PRIOR_MODEL and
         check['new_training_steps']==check['optimizer_updates']==0 and
         check['focused_tests']>=19 and check['mixed_autoreset_verified'] is True and
         check['resume_controls']>0 and check['evaluation_finite'] is True,'A3_CHECK_RECEIPT')
    group=json.loads(read_pinned(path/'evaluation_group_00.json',check['evaluation_group']))
    rows=group['rows']
    need(group['mode']=='crouch' and group['zero_sgd'] is True and len(rows)==8 and
         all(x['policy']=='PROGRESSIVE_R10' and x['finite'] and x['dispatched_controls']==256 and
             not x['events']['command_protocol_fault'] for x in rows) and
         sum(x['events']['resume_controls'] for x in rows)==check['resume_controls'] and
         sum(x['events']['gait_controls'] for x in rows)==check['gait_controls']>0 and
         check['mixed_lanes']==32 and check['mixed_dispatched_controls']==64 and
         check['evaluation_episodes']==8 and check['evaluation_dispatched_controls']==2048,
         'A3_CHECK_SCOPE')
    projected=check['projected_ppo_sha256']
    need(isinstance(projected,str) and len(projected)==64 and
         all(x in '0123456789abcdef' for x in projected),'A3_PROJECTED_PPO_PIN')
    return dict(plan,a3_check=dict(path=str(path),receipt=receipt(path/'check.json'),
                                 evaluation_group=check['evaluation_group'],projected_ppo_sha256=projected))


def make_a4_plan():
    """Frozen six-arm comparison, no optimizer or new physical bank."""
    plan=make_a3_plan()
    slot=STORAGE/('iarl_v1_terrain_once_'+A4_PRIOR_PLAN)
    pins={'plan.json':(15381,A4_PRIOR_PLAN),
        'training.json':(14573,'11cda430d07fcb6cb1b3da10873743267c5adf6b07b605fa5552ccc8bd71215d'),
        'evaluation.json':(605260,'5a85f25e815d072e00b42035940c7ae6dee0cf766443575ef0aa720d4dab82bf'),
        'terminal.json':(225,'0bccd3c9f95c98a87d305ccaf8306add6be7ec8962bb5d5b55af648623619b09'),
        'worker_complete.json':(238,'df2cdc41dd10a22cbfee2767c005f90483977392723393e0b274e7ac95d52cba'),
        'checkpoint_001310720.json':(519,'5668973bb5f26ed1c19bd7b8f7ad3f6bec05345c718af72549ef42bdd0c58fb7'),
        'checkpoint_002621440.json':(519,'956bba5eeecc6aea7e08a9fe6fc13fedff8df793de826ad2f091447c42c619f6'),
        'checkpoint_003932160.json':(519,'cb3dd9b039f51ec9416b804a14c283288f925751b71edc74c195cc2e78c4fdca'),
        'checkpoint_005242880.json':(519,'88a1e55321486af5f63a4643f5c8d55b274fdb6862dcc5acf06fafede418bbd3')}
    data={k:json.loads(read_pinned(slot/k,dict(bytes=n,sha256=d))) for k,(n,d) in pins.items()}
    old=data['plan.json'];train=data['training.json'];done=data['worker_complete.json']
    need(old['source']=='2db0501f8f799413bcd4e8f1c514125b4d0ff2fc' and old['schema']==A3_SCHEMA and
         data['terminal.json']['status']=='COMPLETE' and data['terminal.json']['worker_rc']==0 and
         done['training']==receipt(slot/'training.json') and done['evaluation']==receipt(slot/'evaluation.json') and
         train['new_training_steps']==5242880 and train['actual_adam_updates']==800 and
         train['collector_continuous'] is True and train['forced_epoch_resets']==0 and
         old['recovery_check']==plan['recovery_check'] and old['recovery_parent']==plan['recovery_parent'],
         'A4_RETAINED_A3')
    rows=[data['checkpoint_%09d.json'%n] for n in (1310720,2621440,3932160,5242880)]
    need(rows==train['checkpoints'] and
         [(x['steps'],x['adam'],x['normalizer_count']) for x in rows]==
         [(1310720,200,460587008.),(2621440,400,461897728.),(3932160,600,463208448.),(5242880,800,464519168.)],
         'A4_CHECKPOINT_COUNTERS')
    for row in rows:
        for k in ('policy','fullstate'):read_pinned(slot/row[k]['name'],row[k])
    arms=[dict(label='RECOVERY_R38',**plan['frozen_comparator']),
          dict(label='PROGRESSIVE_R10',slot=plan['recovery_parent_slot'],checkpoint=plan['recovery_parent'])]
    arms.extend(dict(label='A3_R%d'%r,slot=str(slot),checkpoint=row) for r,row in zip((5,10,15,20),rows))
    plan.update(schema=A4_SCHEMA,operation='FROZEN_RESUME_OBJECTIVE_GAIT_VALIDATION',
        a4_retained=dict(slot=str(slot),plan_sha256=A4_PRIOR_PLAN,
            pins={k:dict(bytes=n,sha256=d) for k,(n,d) in pins.items()}),
        a4_arms=arms,policies=[x['label'] for x in arms],
        objective_alignment=True,gait_cycle=True,gait_contract=tr.a4_contract(),
        a4_reward_contract=dict(native_resume=True,strict_tick_potential=.10,
            strict_switch_potential=.05,potential_discount=.98,success_bonus=.4,
            terminal_penalty=.20,relapse_penalty=.10,additional_living_bonus=0.,
            outside_resume='exact A3',evaluation_only=True),
        recovery_modes=['crouch','upright'],eval_angles=[0.],eval_headings_rad=[0.],eval_speeds=[.2],
        resume_reward=dict(legacy_a3=tr.a3_resume_contract(),active_objective='a4_reward_contract'),
        eval_horizon=600,eval_episodes=96,eval_dispatched_controls_cap=57600,
        checkpoint_rollouts=[],expected_adam_updates=0,new_training_steps_cap=0,
        training_eval_count=0,optimizer_initialization='none: frozen evaluation only',
        deadline_seconds=1800)
    plan['task']=dict(plan['task'],proposed_rollouts_per_stage=0,proposed_steps_per_stage=0,
                      optimizer_policy='none: frozen evaluation only')
    return plan


def make_a5_plan():
    """One frozen paired mapping/handoff and two independent kneel banks."""
    plan=make_a4_plan()
    slot=STORAGE/('iarl_v1_terrain_once_'+A5_A4_PLAN)
    pins={'plan.json':(20969,A5_A4_PLAN),
          'evaluation.json':(567787,'9bd928a72ad8018429f55d2f5fd473d5c066d30b2883d5a7c52bd47d1180739c'),
          'terminal.json':(224,'b6cd605e7b94b47aa584efe0ba4046186347bc5b691d6445338789b6ac90ed20'),
          'worker_complete.json':(1386,'d575eb4ba581c85d37afab3f5717739390ebe3e7bbc422624099d46c58d0750c')}
    old={k:json.loads(read_pinned(slot/k,dict(bytes=n,sha256=d))) for k,(n,d) in pins.items()}
    ev=old['evaluation.json']
    need(old['plan.json']['schema']==A4_SCHEMA and old['plan.json']['source']=='6a9d6e0a25a49e675b0539ba0b04de07ce3a47b4'
         and old['terminal.json']['status']=='COMPLETE' and old['terminal.json']['worker_rc']==0
         and old['worker_complete.json']['evaluation']==receipt(slot/'evaluation.json')
         and old['worker_complete.json']['new_training_steps']==old['worker_complete.json']['optimizer_updates']==0
         and old['plan.json']['recovery_check']==plan['recovery_check']
         and old['plan.json']['gait_contract']==tr.a4_contract(),'A5_RETAINED_A4')
    need(len(ev['rows'])==96 and all(x['finite'] for x in ev['rows']),'A5_A4_COVERAGE')
    crouch=[x for x in ev['rows'] if x['policy']=='PROGRESSIVE_R10' and x['mode']=='crouch']
    need(len(crouch)==8 and sum(x['gait_cycle']['primary_functional_and_zero_excess'] for x in crouch)==7
         and all(x['events']['success']==0 for x in crouch),'A5_CROUCH_EVIDENCE')
    for pin in ev['groups']:read_pinned(slot/pin['name'],pin)
    traces={x['gait_cycle']['trace']['name']:x['gait_cycle']['trace'] for x in ev['rows']}
    need(len(traces)==12,'A5_A4_TRACES')
    for name,pin in traces.items():read_pinned(slot/name,pin)
    cases=[dict(label='nominal_legacy',mode='upright',seed_group=1,bounded=False),
           dict(label='nominal_bounded',mode='upright',seed_group=1,bounded=True),
           dict(label='crouch_handoff',mode='crouch',seed_group=0,bounded=True),
           dict(label='kneel_train',mode='kneel',seed_group=20,bounded=True,bank='kneel_train.json'),
           dict(label='kneel_eval',mode='kneel',seed_group=21,bounded=True,bank='kneel_eval.json')]
    plan.update(schema=A5_SCHEMA,operation='FUNCTIONAL_HANDOFF_KNEEL_ADMISSION',
        a5_retained=dict(slot=str(slot),plan_sha256=A5_A4_PLAN,pins={k:dict(bytes=n,sha256=d) for k,(n,d) in pins.items()}),
        a5_cases=cases,functional_handoff=True,policies=['PROGRESSIVE_R10'],
        recovery_modes=[x['mode'] for x in cases],eval_episodes=40,eval_dispatched_controls_cap=24000,
        kneel_contract=dict(seeds=[2602050,2602051],poses_per_bank=4,attempt_cap_per_bank=384,
            pelvis_height_m=[.20,.55],minimum_up=.70,minimum_shin_load_bw=.01,
            minimum_total_load_bw=.5,maximum_other_load_bw=.01,other_active_allowed=False,
            min_target_position_margin_rad=.05,settle_seconds=.8,root_speed_cap=.5,joint_speed_cap=2.),
        functional_contract=dict(source='A4 first two fixed windows plus zero excess',
            durable='survive horizon; all post-handoff controls upright/nonfoot-free and zero excess; >=1 subsequent full window and all complete subsequent windows pass',
            strict_paid_unchanged=True,legacy_attempt_frozen_after_functional=True,
            no_reset_on_handoff=True,nominal_mapping='bounded .5 after handoff',
            qualification_scope='seeded fixed forward .2 m/s only'),deadline_seconds=1800)
    return plan


def make_b_plan():
    plan=make_a5_plan()
    slot=STORAGE/('iarl_v1_terrain_once_'+B_A5_PLAN)
    pins={'plan.json':(22853,B_A5_PLAN),
          'evaluation.json':(332650,'5959f9d0e9bbfb8052f6d4fb0f8db1cb9e89f45d48c751a40be7a921aa6cdf18'),
          'terminal.json':(224,'7f0c983bde0629f77591fc47880a955b19468093021a149a4a5c96adefd96383'),
          'worker_complete.json':(1042,'bfa07fa4bc3952cd1382da8a461d39f37a243cc05c0432afcc303d73fb023d2b'),
          'kneel_train.json':(9589,'b55e1099b45ef18d269537cad8f48fc17fa794e101ad695a5409962d491d43e5'),
          'kneel_eval.json':(9531,'43988a5e5b8309163108133e8d13e686450e726237ec43e2517d3cbbc8a3a2b5'),
          'recovery_contact_model.json':(16730,'f0662f79e73dd2e9121294c808c92fd8b85975c4ae6b071fbb002148e2d05e43')}
    data={k:json.loads(read_pinned(slot/k,dict(bytes=n,sha256=d))) for k,(n,d) in pins.items()}
    old=data['plan.json'];ev=data['evaluation.json'];done=data['worker_complete.json']
    need(old['schema']==A5_SCHEMA and old['source']=='c1cc286296f5431422d4fcab9bf8f15ce6966033'
         and old['recovery_parent']==plan['recovery_parent'] and old['recovery_check']==plan['recovery_check']
         and data['terminal.json']['status']=='COMPLETE' and data['terminal.json']['worker_rc']==0
         and done['evaluation']==receipt(slot/'evaluation.json') and done['new_training_steps']==done['optimizer_updates']==0
         and done['kneel_banks']==ev['kneel_banks'] and len(ev['rows'])==40
         and all(x['finite'] and not x['events']['command_protocol_fault'] for x in ev['rows'])
         and data['recovery_contact_model.json']['model_sha256']==RECOVERY_PRIOR_MODEL,'B_RETAINED_A5')
    for name in ('kneel_train.json','kneel_eval.json'):
        need(done['kneel_banks'][name]==receipt(slot/name),'B_KNEEL_RECEIPT')
    import numpy as np
    for name,seed in zip(('kneel_train.json','kneel_eval.json'),(2602050,2602051)):
        bank=data[name]
        need(bank['seed']==seed and bank['model_sha256']==RECOVERY_PRIOR_MODEL and
             bank['physical_settle'] is True and bank['posture']==['kneel']*4 and
             len(bank['contact_witnesses'])==4 and all(w['accepted'] is True for w in bank['contact_witnesses']),
             'B_BANK_ADMISSION')
        for k,n in (('qpos',36),('qvel',35),('ctrl',29)):
            x=np.asarray(bank[k],np.float32)
            need(x.shape==(4,n) and np.isfinite(x).all(),'B_BANK_ARRAY')
    need(not any(np.array_equal(a,b) for a in data['kneel_train.json']['qpos'] for b in data['kneel_eval.json']['qpos']),
         'B_HELDOUT_OVERLAP')
    for pin in ev['groups']:read_pinned(slot/pin['name'],pin)
    for group,pin in enumerate(ev['groups']):
        g=json.loads(read_pinned(slot/pin['name'],pin))
        read_pinned(slot/('reset_group_%02d.json'%group),g['reset_receipt'])
        q=g['rows'][0]['gait_cycle']['trace'];read_pinned(slot/q['name'],q)
    cases=[dict(label='kneel_heldout',mode='kneel',seed_group=21,bounded=True,bank='kneel_eval.json'),
           dict(label='crouch_retention',mode='crouch',seed_group=0,bounded=True),
           dict(label='flat_retention',mode='upright',seed_group=1,bounded=True,angle=0.),
           dict(label='uphill_retention',mode='upright',seed_group=22,bounded=True,angle=5.),
           dict(label='downhill_retention',mode='upright',seed_group=23,bounded=True,angle=-5.)]
    plan.update(schema=B_SCHEMA,operation='KNEEL_TO_STAND_JOINT_RETENTION_PPO',
        b_retained=dict(slot=str(slot),plan_sha256=B_A5_PLAN,pins={k:dict(bytes=n,sha256=d) for k,(n,d) in pins.items()}),
        kneel_learning=True,b_reward=tr.b_contract(),history_steps=58195968,
        curriculum_stage='B_KNEEL_CROUCH_NOMINAL_SLOPE',
        train_seed=2602061,checkpoint_rollouts=[5,10,15,20],expected_adam_updates=800,
        training_eval_count=5,training_resets_per_eval=0,new_training_steps_cap=5242880,
        optimizer_initialization='fresh Adam, exact Progressive R10',
        a5_cases=cases,recovery_modes=[x['mode'] for x in cases],
        policies=['PROGRESSIVE_R10','B_R20'],eval_episodes=80,eval_dispatched_controls_cap=48000,
        b_training_mix=dict(kneel=.375,crouch=.125,flat_nominal=.25,uphill=.125,downhill=.125,
                            realized_counts='reported; seeded assignment probabilistic, cached reset by lane'),
        b_smoke=dict(lanes=64,controls=2,optimizer_updates=0,evalwrapper_scan=True),deadline_seconds=5400)
    plan['task']=dict(plan['task'],proposed_rollouts_per_stage=20,proposed_steps_per_stage=5242880,
                       optimizer_policy='fresh Adam for Stage B objective')
    return plan


def make_b2_plan():
    plan=make_b_plan()
    slot=STORAGE/('iarl_v1_terrain_once_'+B2_PRIOR)
    pins={'plan.json':(24696,B2_PRIOR),
          'training.json':(18935,'658e122b105e1aa5f3f3ecb23bc25fa048cce6acdb1e40467e160d258457260c'),
          'evaluation.json':(748905,'e72114218511518f8e531ce923cec9717c3d7db2c525c1c37cbebb4f820b7299'),
          'worker_complete.json':(238,'df40d823e48525ed8d78a5e10808ab0b0f50a5cf7b26e8a044b4f3f7bf659343'),
          'terminal.json':(225,'b55c3986e424763668cac035657d65b01c1ef6dccd7dac9fce4263fdc3c55bd0'),
          'checkpoint_001310720.json':(519,'347fa297f62f31592fa7466f25a9e81da5d4b53e557091101e8e402c8d9c4e24'),
          'checkpoint_002621440.json':(519,'f13354f50681433d82e634674f21283af1643b1b6a7a7dcecafacec0a570862b'),
          'checkpoint_003932160.json':(519,'25e3803543317d06638c024c12c3401dbe364f133131572c121505de76f9a45f'),
          'checkpoint_005242880.json':(519,'28bf1568cb6e2ef97b36e50d10de862ed77404177cb3c9c10e57bd9a966559b1')}
    data={k:json.loads(read_pinned(slot/k,dict(bytes=n,sha256=d))) for k,(n,d) in pins.items()}
    old=data['plan.json'];train=data['training.json'];done=data['worker_complete.json']
    need(old['schema']==B_SCHEMA and old['source']=='e22cf9f3530f3bef03d9b6beca899f1167f29d9a'
        and old['b_retained']==plan['b_retained'] and old['recovery_parent']==plan['recovery_parent']
        and data['terminal.json']['status']=='COMPLETE' and data['terminal.json']['worker_rc']==0
        and done['training']==receipt(slot/'training.json') and done['evaluation']==receipt(slot/'evaluation.json')
        and train['new_training_steps']==5242880 and train['actual_adam_updates']==800
        and len(train['checkpoints'])==4,'B2_RETAINED_B')
    parents=[dict(label='PROGRESSIVE_R10',row=plan['recovery_parent'],
                  slot=plan.get('recovery_parent_slot',plan['retained_recovery']['slot']))]
    for roll,row in zip((5,10,15,20),train['checkpoints']):
        need(row['steps']==roll*262144 and row['adam']==roll*40 and
             row==data['checkpoint_%09d.json'%row['steps']],'B2_CHECKPOINT')
        for k in ('policy','fullstate'):read_pinned(slot/row[k]['name'],row[k])
        parents.append(dict(label='B_R%d'%roll,row=row,slot=str(slot)))
    plan.update(schema=B2_SCHEMA,operation='B2_REACHABILITY_THEN_CONDITIONAL_PPO',
        b2_prior=dict(slot=str(slot),pins={k:dict(bytes=n,sha256=d) for k,(n,d) in pins.items()}),
        b2_parents=parents,b2_contract=tr.b2_contract(),
        b2_selection=dict(seed=2602081,repeats=4,horizon=600,episodes=100,controls=60000,
            banks='train only; development screening, not final holdout',
            retention='valid reference; nominal survival and control/position excess; nominal primary functional and functional+zero excess within one episode; crouch stabilization/handoff/durable within one episode; nominal component RMSE <=1.2 baseline + .02',
            rank=['kneel stabilization','kneel handoff','negative fatal','bilateral loaded control fraction','mean maximum height','negative mean joint excess']),
        b2_probe=dict(seed=2602091,lanes=8,controls=64,arms=2,
            first_jump_rad=.10,first_target_tolerance=1e-6,slew_rad=.10,slew_tolerance=1e-6,
            height_gain_m=.02,foot_coverage_gain=.05,foot_load_bw=.10,
            required_consecutive_loaded_controls=5,
            gate='measured legacy jump, exact held first target, valid both, no worse fatal or mean/max joint excess, zero target excess, actual loaded foot streak, and height or load coverage gain'),
        b2_mapping=True,b2_reward=True,train_seed=2602101,eval_seed=2602111,
        policies=['B2_PARENT','B2_R20'],deadline_seconds=7200)
    plan['task']=dict(plan['task'],optimizer_policy='fresh Adam after B2 mapping/reward change')
    plan['b2_retained_screening']=retained_b2_screening(plan)
    plan['b2_r3_evidence']=retained_b2_r3_probe(plan)
    plan['b2_wrist_authority']=True
    return plan


def retained_b2_screening(plan,destination=None):
    """Authenticate the completed zero-SGD screening prefix; never reopen its claim."""
    import numpy as np
    import io
    prior=STORAGE/('iarl_v1_terrain_once_'+B2_SCREENING_PLAN)
    pins={'plan.json':dict(bytes=30531,sha256=B2_SCREENING_PLAN),
          'terminal.json':dict(bytes=258,sha256='9dcf1f880ee2160a6c4aff6f548e5088fd16aacf4a0bd7ed089fc4688741cc0c'),
          'worker.log':dict(bytes=5962,sha256='a97dfde620c88e6a442df5a46c3d16431f65a5609e770d03bc51ef74d68ef089'),
          'b2_selection.json':dict(bytes=1456,sha256='97a4722fe75120ff736ced3ebb5adeeeca4797944698636933ae960005ad50a5'),
          'selection/evaluation.json':dict(bytes=934898,sha256='a196a3715d19805230c5f4b80449e902fee433e5a28a13955379755ae50c98a2')}
    old=json.loads(read_pinned(prior/'plan.json',pins['plan.json']))
    # Only source/tree and this retained-prefix binding may change.
    need(old['source']=='efe599b0555b3711d7ab960d1436fbd888287f76' and
         {k:v for k,v in old.items() if k not in ('source','tree')}==
         {k:v for k,v in plan.items() if k not in ('source','tree','b2_retained_screening','b2_r3_evidence','b2_wrist_authority')},
         'B2_SCREENING_PLAN_DRIFT')
    terminal=json.loads(read_pinned(prior/'terminal.json',pins['terminal.json']))
    log=read_pinned(prior/'worker.log',pins['worker.log'])
    need(terminal['status']=='STOP' and terminal['worker_rc']==1 and terminal['plan_sha256']==B2_SCREENING_PLAN
         and b'RuntimeError: PTR_WRAPPED_CLOCK_REQUIRED' in log,'B2_SCREENING_STOP_CAUSE')
    sr=json.loads(read_pinned(prior/'b2_selection.json',pins['b2_selection.json']))
    ev=json.loads(read_pinned(prior/'selection/evaluation.json',pins['selection/evaluation.json']))
    need(sr['development_only'] is True and sr['zero_sgd'] is True and sr['evaluation']==pins['selection/evaluation.json']
         and ev['zero_sgd'] is True and ev['autoreset'] is False and ev['shared_reset'] is True
         and ev['new_training_steps']==ev['optimizer_updates']==0 and len(ev['rows'])==100
         and len(ev['groups'])==5 and all(r['finite'] and not r['events']['command_protocol_fault'] for r in ev['rows'])
         and sum(r['dispatched_controls'] for r in ev['rows'])==60000,'B2_SCREENING_SCOPE')
    chosen,reports=b2_select_parent(np,ev['rows'],plan['b2_parents'])
    need(chosen==sr['selected'] and chosen['label']=='B_R5' and reports==sr['reports'],'B2_SCREENING_SELECTION')
    rows=[];copied={'selection/evaluation.json','b2_selection.json'}
    for i,group in enumerate(ev['groups']):
        name='selection/evaluation_group_%02d.json'%i
        need(group['name']==Path(name).name,'B2_SCREENING_GROUP_NAME')
        pins[name]={k:group[k] for k in ('bytes','sha256')}
        g=json.loads(read_pinned(prior/name,pins[name]));rows+=g['rows'];copied.add(name)
        case='kneel_development' if i==0 else plan['a5_cases'][i]['label']
        need(g['case']==case and len(g['rows'])==20 and g['zero_sgd'] is True,'B2_SCREENING_GROUP')
        name='selection/reset_group_%02d.json'%i
        pins[name]=g['reset_receipt'];read_pinned(prior/name,pins[name]);copied.add(name)
        for parent in plan['b2_parents']:
            v=[r for r in g['rows'] if r['policy']==parent['label']]
            need(len(v)==4 and sorted(r['gait_cycle']['trace_lane'] for r in v)==list(range(4)),
                 'B2_SCREENING_TRACE_LANES')
            pin=v[0]['gait_cycle']['trace'];name='selection/'+pin['name']
            need(name=='selection/a4_trace_%02d_%s.npy'%(i,parent['label']),'B2_SCREENING_TRACE_NAME')
            pins[name]={k:pin[k] for k in ('bytes','sha256')}
            trace=np.load(io.BytesIO(read_pinned(prior/name,pins[name])),allow_pickle=False)
            need(trace.shape==(600,4,len(tr.A4_TRACE_FIELDS)) and trace.dtype==np.float32 and np.isfinite(trace).all(),
                 'B2_SCREENING_TRACE_LAYOUT')
            for row in v:
                rep=row['gait_cycle'];lane=rep['trace_lane']
                need(rep['trace']==pin and np.array_equal(trace[:,lane,0]>0,np.arange(600)<row['active_controls'])
                     and tr.a4_trace_report(np,trace[:,lane,:],row['mode'])==
                         {k:v for k,v in rep.items() if k not in ('trace','trace_lane')},'B2_SCREENING_TRACE_READBACK')
            copied.add(name)
    need(rows==ev['rows'],'B2_SCREENING_ROW_IDENTITY')
    binding=dict(slot=str(prior),pins=pins,selected=chosen,screening_episodes=100,
                 screening_dispatched_controls=60000,new_screening_controls=0)
    if destination is not None:
        need(plan['b2_retained_screening']==binding,'B2_SCREENING_BINDING')
        (destination/'selection').mkdir()
        for name in sorted(copied):
            need(write(destination/name,read_pinned(prior/name,pins[name]))==pins[name],'B2_SCREENING_COPY')
    return binding


def b2_joint_attribution(np,arrays,ranges):
    """Independent per-joint position excess at measured control boundaries."""
    r=np.asarray(ranges,np.float32)
    need(r.shape==(29,2) and np.isfinite(r).all() and np.all(r[:,0]<=r[:,1]),'B2_JOINT_RANGES')
    out={}
    for label in ('legacy','anchored'):
        q=np.asarray(arrays[label+'_qpos'])[...,7:]
        live=np.asarray(arrays[label+'_live'],bool)
        e=np.maximum(np.maximum(r[:,0]-q,q-r[:,1]),0.)
        need(q.shape==live.shape+(29,) and np.isfinite(e[live]).all()
             and np.array_equal(e.max(-1)[live],arrays[label+'_joint_excess'][live]),'B2_JOINT_EXCESS_READBACK')
        e=np.where(live[...,None],e,0.)
        tick,lane,joint=map(int,np.unravel_index(np.argmax(e),e.shape))
        out[label]=dict(max_by_joint_rad=e.max((0,1)).tolist(),
            exceed_count_by_joint=(e>1e-6).sum((0,1)).tolist(),peak_tick=tick,peak_lane=lane,
            peak_joint_index=joint,peak_rad=float(e[tick,lane,joint]))
    return out


def b2_admitted_joint_ranges(np,plan,reported):
    """Bind a probe's range operand to the retained compiled-model receipt."""
    pin=plan['b2_r3_evidence']['constraint_pin']
    path=Path(plan['b2_prior']['slot'])/'b_constraint_review.json'
    constraint=json.loads(read_pinned(path,pin))
    expected=np.asarray(constraint['mjx']['jnt_range'][1:],np.float32)
    actual=np.asarray(reported)
    need(constraint['model_sha256']==plan['recovery_check']['model_sha256'] and
         expected.shape==actual.shape==(29,2) and actual.dtype==expected.dtype and
         actual.tobytes()==expected.tobytes(),'B2_JOINT_RANGE_BINDING')
    return expected


def retained_b2_r3_probe(plan):
    """Bind the observed physical STOP; no relaxation or replay of the old claim."""
    import numpy as np
    import io
    digest='43dd15da7acb58ab39b29f0ce68296dbd56044239fbd6b3ecf0d433c491b1332'
    slot=STORAGE/('iarl_v1_terrain_once_'+digest)
    pins={'plan.json':dict(bytes=36472,sha256=digest),
          'terminal.json':dict(bytes=258,sha256='f1f0872322445de3651b76d42339174d13f323a5c89633bb5e67d0beadc5ea81'),
          'b2_probe.json':dict(bytes=1867,sha256='3964f4f20b8c82aa621c57871b8107c50eae12ef99303201c3f4b90936dba681'),
          'b2_probe.npz':dict(bytes=732810,sha256='c49bec9e4d193038df2ef309271ad7fdde80b49a48ff8b322b9e84ca578cf38f'),
          'b2_admission.json':dict(bytes=1157,sha256='87181cac1a22f7e557d4e0ad5dee3c1d39c296bb23ecea82528e963ba2cc0608')}
    old=json.loads(read_pinned(slot/'plan.json',pins['plan.json']))
    need(old['source']=='0585cf13abbc739cc513cb897c7b401d4190cc1e' and
         {k:v for k,v in old.items() if k not in ('source','tree')}==
         {k:v for k,v in plan.items() if k not in ('source','tree','b2_r3_evidence','b2_wrist_authority')},
         'B2_R3_PLAN_DRIFT')
    term=json.loads(read_pinned(slot/'terminal.json',pins['terminal.json']))
    probe=json.loads(read_pinned(slot/'b2_probe.json',pins['b2_probe.json']))
    adm=json.loads(read_pinned(slot/'b2_admission.json',pins['b2_admission.json']))
    need(term['status']=='STOP' and term['worker_rc']==1 and adm['accepted'] is False and
         adm['zero_sgd'] is True and adm['probe']==pins['b2_probe.json'] and
         adm['selected']==plan['b2_retained_screening']['selected'] and probe['trace']==pins['b2_probe.npz'],
         'B2_R3_STOP_RECEIPT')
    constraint_pin=dict(bytes=21253,sha256='e08efed2344acc4a319f77628a58dad71f50bcdade8b02e6603726b09c3c5936')
    constraint=json.loads(read_pinned(Path(plan['b2_prior']['slot'])/'b_constraint_review.json',constraint_pin))
    need(constraint['model_sha256']==plan['recovery_check']['model_sha256'] and
         constraint['joint_names'][20]=='left_wrist_pitch_joint' and
         constraint['joint_names'][27]=='right_wrist_pitch_joint','B2_R3_CONSTRAINT_BINDING')
    ranges=constraint['mjx']['jnt_range'][1:]
    with np.load(io.BytesIO(read_pinned(slot/'b2_probe.npz',pins['b2_probe.npz'])),allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    for label in ('legacy','anchored'):
        b2_verify_probe_clock(np,arrays[label+'_live'],arrays[label+'_clock'],arrays[label+'_truncation'],
            plan['b2_probe']['controls'],plan['b2_probe']['lanes'])
    shared=b2_verify_shared_probe(np,arrays,plan['b2_probe'])
    score=b2_probe_report(np,arrays,plan['b2_probe'])
    need(all(probe[k]==v for k,v in shared.items()) and all(probe[k]==v for k,v in score.items())
         and score['accepted'] is False and len(score['gates'])==7 and
         [k for k,v in score['gates'].items() if not v]==['no_worse_excess'],'B2_R3_SCORE')
    attr=b2_joint_attribution(np,arrays,ranges)
    need(attr['anchored']['peak_joint_index']==27 and attr['anchored']['peak_lane']==4 and
         attr['anchored']['peak_tick']==39 and attr['legacy']['peak_joint_index']==20,
         'B2_R3_WRIST_ATTRIBUTION')
    return dict(slot=str(slot),pins=pins,constraint_pin=constraint_pin,attribution=attr,
        wrist_pitch_authority_rad=.5,indices=[20,27],scope='seeded kneel before first stabilization',
        rationale='restore nominal wrist pitch authority about settled ctrl; preserve other targets and physical limits')


def retained_b2_r4_probe(plan):
    """Authenticate the consumed R4 STOP; never reclassify it as PASS."""
    import io
    import numpy as np
    digest='40e55761f6cc8e8e39cb33761e1041ae747c65ba2b665dd10a9670537f5802c6'
    slot=STORAGE/('iarl_v1_terrain_once_'+digest)
    pins={'plan.json':dict(bytes=38475,sha256=digest),
          'terminal.json':dict(bytes=257,sha256='762ae83b67a3613a0cffcccb5b385953a511b0b1754a7faca93f6d70e0875aaa'),
          'worker.log':dict(bytes=2597,sha256='c161ba2548249fc8bb05d6ffa7a8002a9f7331763ed618a3ae77900d1d94715f'),
          'b2_probe.json':dict(bytes=2826,sha256='0670ceea27ee75c740ca3b10f26dad86b826717a19ec78c423cdd105d6e8ab32'),
          'b2_probe.npz':dict(bytes=732297,sha256='fda8e0c323dac6f789022e62a89cced528246c880bf7d4b49325a101ebd1ee6a'),
          'b2_admission.json':dict(bytes=1157,sha256='7b70808272fba3e530f3d407c3e5b382382b5e8320f758aa34dde02448380383')}
    old=json.loads(read_pinned(slot/'plan.json',pins['plan.json']))
    need(old['source']=='a4a9946d505d5355d93c2d581634c3a46739c36a' and
         {k:v for k,v in old.items() if k not in ('source','tree','launcher')}==
         {k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'B3_R4_PLAN')
    term=json.loads(read_pinned(slot/'terminal.json',pins['terminal.json']))
    probe=json.loads(read_pinned(slot/'b2_probe.json',pins['b2_probe.json']))
    adm=json.loads(read_pinned(slot/'b2_admission.json',pins['b2_admission.json']))
    log=read_pinned(slot/'worker.log',pins['worker.log'])
    need(term['status']=='STOP' and term['worker_rc']==1 and term['plan_sha256']==digest and
         adm['accepted'] is False and adm['zero_sgd'] is True and adm['new_screening_controls']==0 and
         adm['selected']==plan['b2_retained_screening']['selected'] and
         adm['probe']==pins['b2_probe.json'] and probe['trace']==pins['b2_probe.npz'] and
         b'B2_REACHABILITY_NOT_DEMONSTRATED' in log and not (slot/'training.json').exists(),'B3_R4_STOP')
    with np.load(io.BytesIO(read_pinned(slot/'b2_probe.npz',pins['b2_probe.npz'])),allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    for label in ('legacy','anchored'):
        b2_verify_probe_clock(np,arrays[label+'_live'],arrays[label+'_clock'],arrays[label+'_truncation'],
            plan['b2_probe']['controls'],plan['b2_probe']['lanes'])
    shared=b2_verify_shared_probe(np,arrays,plan['b2_probe'])
    score=b2_probe_report(np,arrays,plan['b2_probe'])
    ranges=b2_admitted_joint_ranges(np,plan,arrays['model_joint_range'])
    attr=b2_joint_attribution(np,arrays,ranges)
    need(all(probe[k]==v for k,v in {**shared,**score}.items()) and
         probe['joint_attribution']==attr and score['accepted'] is False and
         [k for k,v in score['gates'].items() if not v]==['no_worse_excess'] and
         attr['anchored']['peak_joint_index']==21 and attr['anchored']['peak_tick']==38 and
         attr['anchored']['peak_lane']==4,'B3_R4_READBACK')
    return dict(slot=str(slot),pins=pins,attribution=attr,accepted=False,zero_sgd=True)


def retained_b3_r3_banks(plan):
    """Bind R3 bank PASS and probe STOP independently; no bank rebuild."""
    import ast
    import io
    import numpy as np
    digest='27e451f7bb49287ff3962ccfe952b528777282f537d7cc252969268a805c4e41'
    slot=STORAGE/('iarl_v1_terrain_once_'+digest)
    pins={'plan.json':dict(bytes=42153,sha256=digest),
          'terminal.json':dict(bytes=257,sha256='62c2e2922731aa992ca3475e1e7d57b93729c87823fcd7dd036db1cc43df4ce0'),
          'worker.log':dict(bytes=86902,sha256='ce483faaac30d77562881b2da9a5222c54c0425db6967f8d1a2fef58fdade271'),
          'b2_probe.json':dict(bytes=3202,sha256='9af6c735aaeafb8c28b69a152095e85f7960d92da4efc2747173815b22bb3990'),
          'b2_probe.npz':dict(bytes=736610,sha256='56ce222ceaa48baf4225a942e5e013a5049397f9b045d5c79785fba1cfd8a9c0'),
          'bridge_train.json':dict(bytes=28681,sha256='80b9dd845f9c2cf859c153203a4c1a70491b1bf6afef2cf42cd824a7f54efde0'),
          'bridge_eval.json':dict(bytes=28598,sha256='93929e5b2c7010e6122097500d9767a719073b05603fa9302a7f22a644f590dc'),
          'b3_admission.json':dict(bytes=2832,sha256='1220d7fdd8660f2a3e6399b6a5351211005e41f257bdd07ad1244e1e24f18b9b')}
    old=json.loads(read_pinned(slot/'plan.json',pins['plan.json']))
    need(old['source']=='8b7545aab00d196c63b6528b2c8416305bc1461d' and
         {k:v for k,v in old.items() if k not in ('source','tree','launcher')}==
         {k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'B3_R3_PLAN')
    term=json.loads(read_pinned(slot/'terminal.json',pins['terminal.json']))
    probe=json.loads(read_pinned(slot/'b2_probe.json',pins['b2_probe.json']))
    log=read_pinned(slot/'worker.log',pins['worker.log']).decode()
    admission=json.loads(read_pinned(slot/'b3_admission.json',pins['b3_admission.json']))
    need(term['status']=='STOP' and term['worker_rc']==1 and term['plan_sha256']==digest and
         not term['scientific_acceptance'] and admission['accepted'] is False and
         admission['zero_sgd'] is True and admission['new_screening_controls']==0 and
         admission['selected']==plan['b2_retained_screening']['selected'] and
         admission['retained_r4']==plan['b3_r4_evidence'] and
         admission['probe']==pins['b2_probe.json'] and probe['trace']==pins['b2_probe.npz'] and
         admission['banks']=={name:pins[name] for name in ('bridge_train.json','bridge_eval.json')} and
         'B3_SUPPORT_TRANSFER_NOT_DEMONSTRATED' in log and not (slot/'training.json').exists(),'B3_R3_STOP')
    banks={}
    for name,seed in zip(('bridge_train.json','bridge_eval.json'),plan['b3_contract']['bank_seeds']):
        lines=[ast.literal_eval(line.split(' ',2)[2]) for line in log.splitlines()
               if line.startswith('RECOVERY_INTERMEDIATE_ATTEMPT '+str(seed)+' ')]
        rows=[r for r in lines if r['accepted'] is True]
        need(len(lines)==8 and len(rows)==4,'B3_R3_BANK_ATTEMPTS')
        order=tr.b3_bridge_order([r['requested_side'] for r in rows]);rows=[rows[i] for i in order]
        bank=b3_read_bank(slot,plan,name,pins[name])
        need(bank['contact_witnesses']==rows,'B3_R3_BANK_LOG_BINDING')
        q=np.asarray([r['settled_qpos'] for r in rows],np.float32);q[:,:2]=0.
        need(np.array_equal(bank['qpos'],q) and
             np.array_equal(bank['qvel'],np.asarray([r['settled_qvel'] for r in rows],np.float32)) and
             np.array_equal(bank['ctrl'],np.asarray([r['settled_ctrl'] for r in rows],np.float32)),
             'B3_R3_BANK_OPERANDS')
        banks[name]=bank
    b3_check_bank_overlap(np,plan,banks['bridge_train.json'],banks['bridge_eval.json'])
    with np.load(io.BytesIO(read_pinned(slot/'b2_probe.npz',pins['b2_probe.npz'])),allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    for label in ('legacy','anchored'):
        b2_verify_probe_clock(np,arrays[label+'_live'],arrays[label+'_clock'],arrays[label+'_truncation'],
                             plan['b2_probe']['controls'],plan['b2_probe']['lanes'])
    shared=b2_verify_shared_probe(np,arrays,plan['b2_probe'])
    b3_verify_probe_bank(np,arrays,banks['bridge_train.json'])
    score=b3_probe_report(np,arrays,plan['b2_probe'],plan['b3_contract'])
    ranges=b2_admitted_joint_ranges(np,plan,arrays['model_joint_range'])
    attr=b2_joint_attribution(np,arrays,ranges)
    need(all(probe[k]==v for k,v in {**shared,**score}.items()) and probe['joint_attribution']==attr and
         score['accepted'] is False and [k for k,v in score['gates'].items() if not v]==['no_worse_excess'] and
         attr['anchored']['peak_joint_index']==27 and attr['anchored']['peak_lane']==1 and
         attr['anchored']['peak_tick']==47,'B3_R3_PROBE_READBACK')
    return dict(slot=str(slot),pins=pins,banks=admission['banks'],bank_accepted=8,
                prior_probe_accepted=False,zero_sgd=True)


def retained_b3_r4_probe(plan):
    """Authenticate consumed R4 STOP and retained bank identity without dispatch."""
    import io
    import numpy as np
    digest='36de55964ecbc93057c7ac14b61cf1fdff52b9ec1ff421df87abcd1c9749427e'
    slot=STORAGE/('iarl_v1_terrain_once_'+digest)
    pins={'plan.json':dict(bytes=43794,sha256=digest),
          'terminal.json':dict(bytes=257,sha256='9f594d0d5a70c8af28c05be66ed5dda123414c322e9bc957ee34d543f0c587f7'),
          'worker.log':dict(bytes=2636,sha256='697f5b8eac00d42c9cadd4fd5e8a3fcf25711606097c9b1d5820a76a35ebbf98'),
          'b2_probe.json':dict(bytes=3155,sha256='cdc80f20ecef05d3f27b11de05f8b6122b71a98b0b121f02118273b8e1d2453b'),
          'b2_probe.npz':dict(bytes=734405,sha256='d71a611141e740028ec99d478c579d88b8b4767ef6d3cbf095e3171ffc128e1a')}
    old=json.loads(read_pinned(slot/'plan.json',pins['plan.json']))
    need(old['source']=='5da14577895c3fd7b4166d502a33a66c5ef1f251' and
         {k:v for k,v in old.items() if k not in ('source','tree','launcher')}==
         {k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'B3_R4_PRIOR_PLAN')
    term=json.loads(read_pinned(slot/'terminal.json',pins['terminal.json']))
    probe=json.loads(read_pinned(slot/'b2_probe.json',pins['b2_probe.json']))
    log=read_pinned(slot/'worker.log',pins['worker.log'])
    need(term['status']=='STOP' and term['worker_rc']==1 and term['plan_sha256']==digest and
         term['scientific_acceptance'] is False and probe['zero_sgd'] is True and
         probe['trace']==pins['b2_probe.npz'] and
         b'B3_RETAINED_PHYSICAL_BANKS 8/8; new CPU bank attempts 0' in log and
         b'B3_SUPPORT_TRANSFER_NOT_DEMONSTRATED' in log and
         not (slot/'training.json').exists(),'B3_R4_PRIOR_STOP')
    retained=plan['b3_retained_banks']
    for name,pin in retained['banks'].items():
        read_pinned(slot/name,pin)
    bank=b3_read_bank(slot,plan,'bridge_train.json',retained['banks']['bridge_train.json'])
    with np.load(io.BytesIO(read_pinned(slot/'b2_probe.npz',pins['b2_probe.npz'])),allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    for label in ('legacy','anchored'):
        b2_verify_probe_clock(np,arrays[label+'_live'],arrays[label+'_clock'],arrays[label+'_truncation'],
                             plan['b2_probe']['controls'],plan['b2_probe']['lanes'])
    shared=b2_verify_shared_probe(np,arrays,plan['b2_probe'])
    b3_verify_probe_bank(np,arrays,bank)
    score=b3_probe_report(np,arrays,plan['b2_probe'],plan['b3_contract'])
    attr=b2_joint_attribution(np,arrays,b2_admitted_joint_ranges(np,plan,arrays['model_joint_range']))
    need(all(probe[k]==v for k,v in {**shared,**score}.items()) and
         probe['joint_attribution']==attr and score['accepted'] is False and
         [k for k,v in score['gates'].items() if not v]==['no_worse_excess'] and
         attr['anchored']['peak_joint_index']==27 and attr['anchored']['peak_lane']==1 and
         attr['anchored']['peak_tick']==48,'B3_R4_PRIOR_READBACK')
    return dict(slot=str(slot),pins=pins,accepted=False,zero_sgd=True,
                bank_accepted=8,new_bank_attempts=0)


def make_b3_plan():
    # Construct and authenticate the historical B2 contract before changing any
    # fields. This is not a new B2 claim or a repeated screening execution.
    plan=make_b2_plan()
    plan['b3_r4_evidence']=retained_b2_r4_probe(plan)
    selected=plan['b2_retained_screening']['selected']
    row=selected['row'];history=row['historical_steps']+row['steps']
    cases=plan['a5_cases']+[dict(label='bridge_heldout',mode='kneel',seed_group=24,
                                bounded=True,bank='bridge_eval.json')]
    plan.update(schema=B3_SCHEMA,operation='SUPPORT_TRANSFER_THEN_CONDITIONAL_PPO',
        b3_support=True,curriculum_stage='B3_SUPPORT_STRATIFIED_CACHED_RESET',
        b3_contract=dict(schema='IARL_V1_B3_SUPPORT_1',bank_seeds=[2602150,2602151],
            bank_poses=4,bank_attempt_cap=384,bank_settle_seconds=.8,
            bank_side_attempt_cap=192,bank_seed_method='bounded COM/sole/opposite-shin FK fit',
            bank_fk_max_nfev=32,bank_seed_margin_cap_rad=.12,
            bank_static_method='native inverse statics; bounded affine PD preload; native forward readback',
            bank_static_max_nfev=24,bank_static_target_margin_rad=.06,
            bank_r2_stop=dict(archive_sha256='745608b9acb8cacd96c2c32033caf0dcb44a3795117fcdbc44bbf1f19d2cc4e1',
                source='85466cd3bbbe9ff9409792ccb5ff0a7ae0065501',
                qualification_sha256='6de8d27f1205182f778eab1dbceffb0f111306e450ad7ed7618f988e99e5ff7d',
                abi_sha256='1771eb045490e0ded30b71af201b32354d0b5ae3cab4bea816a43bd2c5414118',
                attribution_sha256='b83a42d4c39338d01fe868c64b4fbe097c6a1f59ab31140db0154214cd7f03b1',
                attempted=384,admitted=0,matching_side=9,zero_sgd=True),
            prior_bank_stop=dict(archive_sha256='e47b8c502d3a8e91c49ae6aa30298de08bb3c87f7b1e811ff877035d18463eb6',
                source='46ed97941db78b7df38317b41fc340724573d6e7',
                integration_head='67d87a657f730ee5e67d20304017aefdec22da83',
                bank_log_sha256='fb3e5f9e68aa6020299434448758a47e528f18069b70fe349ec5b1ead2af6a01',
                attribution_sha256='c5af258a546d10218f2cf2a0b13e6b8505f0914733cbeb66e1d79b697487e578',
                attempted=384,admitted=0,matching_side=18,zero_sgd=True),
            minimum_support_bw=.50,minimum_foot_bw=.10,minimum_shin_bw=.01,
            minimum_support_coverage=.50,comparison_tolerance=1e-6,
            reward='B2 height and upright potential gated by measured foot+shin load; other terms unchanged',
            probe_scope='train bridge only; distinct admission, not B2 PASS or mastery'),
        b_training_mix=dict(crouch=.125,bridge=.25,kneel=.125,flat_nominal=.25,uphill=.125,downhill=.125,
            realized_counts='cached reset strata; actual bridge/bilateral controls reported separately'),
        recovery_parent=row,recovery_parent_slot=selected['slot'],history_steps=history,
        optimizer_initialization='fresh Adam, exact B-R5 policy/value/normalizer',
        train_seed=2602161,eval_seed=2602171,policies=['B3_PARENT','B3_R20'],
        a5_cases=cases,recovery_modes=[x['mode'] for x in cases],
        eval_episodes=96,eval_dispatched_controls_cap=57600)
    plan['task']=dict(plan['task'],parent=str(Path(selected['slot'])/row['policy']['name']),
        policy_sha256=row['policy']['sha256'],fullstate_sha256=row['fullstate']['sha256'],
        historical_steps=history,optimizer_policy='fresh Adam after B3 curriculum/reward change')
    plan['b3_retained_banks']=retained_b3_r3_banks(plan)
    plan['b3_limit_guard']=True
    plan['b3_contract']['limit_guard']=dict(scope='bridge only before first stabilization; anchored probe only',
        position_margin_cap_rad=.06,prediction_seconds=.04,brake_seconds=.04,activation_band_cap_rad=.10,
        original_slew_rad=.10,wrist_authority_rad=.5,first_action='exact settled anchor',
        state_limit_guarantee=False)
    plan['b3_r4_probe_evidence']=retained_b3_r4_probe(plan)
    plan['b3_transfer_guard']=True
    plan['b3_contract']['transfer_guard']=dict(scope='bridge only before first stabilization; anchored probe only',
        load_normalizer_bw=.75,planted_foot_bw=.15,bilateral_foot_bw=.10,
        root_linear_scale_mps=.40,root_angular_scale_radps=1.,
        initial_authority=.12,low_height_final_authority=.35,authority_floor=.04,
        ramp_controls=50,height_progress_m=[.55,.65],initial_slew_rad=.02,
        maximum_slew_rad=.10,first_action='exact settled anchor',
        state_limit_guarantee=False)
    return plan


def b4_exploratory_report(probe,contract):
    """New learning-only decision; never rewrite the historical B3 score."""
    gates=probe['gates']
    need(set(gates)==set(B4_REQUIRED_GATES)|{'height_retention'} and
         all(type(v) is bool for v in gates.values()) and
         probe['accepted'] is all(gates.values()),'B4_HISTORICAL_GATE_IDENTITY')
    need(tuple(contract['required_probe_gates'])==B4_REQUIRED_GATES and
         contract['height_gate']=='deferred_to_independent_evaluation','B4_GATE_CONTRACT')
    anchored=probe['arms']['anchored']
    required={k:gates[k] for k in B4_REQUIRED_GATES}
    required.update(zero_fatal=anchored['fatal']==0,
        zero_terminal=anchored['terminal']==0,
        full_exposure=anchored['active_controls']==contract['required_anchored_controls'])
    return dict(schema='IARL_V1_B4_EXPLORATORY_ADMISSION_1',
        accepted=all(required.values()),gates=required,
        historical_b3_accepted=probe['accepted'],historical_b3_gates=dict(gates),
        height_retention=bool(gates['height_retention']),
        anchored_joint_excess=dict(mean_rad=anchored['mean_joint_excess'],max_rad=anchored['max_joint_excess']),
        scientific_acceptance=False,mastery_certified=False)


def retained_b3_r5_probe(plan):
    """Authenticate the consumed R5 STOP and its exact physical bank/trace."""
    import io
    import numpy as np
    digest='748babd3c24022abed2d5f83d57fd69446db9c69d262a9995f724d4b344bc36d'
    slot=STORAGE/('iarl_v1_terrain_once_'+digest)
    pins={'plan.json':dict(bytes=45040,sha256=digest),
          'terminal.json':dict(bytes=257,sha256='cdf34f30480c012c99ee526e1550e1a730b03861ad0d9d03f4bbbff70cefce46'),
          'worker.log':dict(bytes=2636,sha256='090b7d3e0f92e9f253fd5cb68b3f52b0cc0c707902d697413a8905e8138c876f'),
          'b2_probe.json':dict(bytes=2989,sha256='dea5cada17ca636d0e4b5567188cd8764072e271e52b840341f46217c1ebf3fa'),
          'b2_probe.npz':dict(bytes=739911,sha256='fdd1fa2f07b8f2c6793bb6007cd3bbd90d9a9824a0842decf7f16dfd8b68acc6'),
          'b3_admission.json':dict(bytes=4158,sha256='ffc21e7211c2f66ad33a154ef078ae31af36d4d49f10b60048fcf356dd87256b')}
    old=json.loads(read_pinned(slot/'plan.json',pins['plan.json']))
    need(old['source']=='efed6512e86b11690145db2640cefc173dbefabf' and
         {k:v for k,v in old.items() if k not in ('source','tree','launcher')}==
         {k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'B4_R5_PRIOR_PLAN')
    term=json.loads(read_pinned(slot/'terminal.json',pins['terminal.json']))
    probe=json.loads(read_pinned(slot/'b2_probe.json',pins['b2_probe.json']))
    log=read_pinned(slot/'worker.log',pins['worker.log'])
    adm=json.loads(read_pinned(slot/'b3_admission.json',pins['b3_admission.json']))
    retained=plan['b3_retained_banks']
    need(term['status']=='STOP' and term['worker_rc']==1 and term['plan_sha256']==digest and
         term['scientific_acceptance'] is False and probe['zero_sgd'] is True and
         probe['trace']==pins['b2_probe.npz'] and
         b'B3_RETAINED_PHYSICAL_BANKS 8/8; new CPU bank attempts 0' in log and
         b'B3_SUPPORT_TRANSFER_NOT_DEMONSTRATED' in log and not (slot/'training.json').exists() and
         adm==dict(accepted=False,selected=plan['b2_retained_screening']['selected'],banks=retained['banks'],
             retained_banks=retained,new_bank_attempts=0,probe=pins['b2_probe.json'],
             retained_r4=plan['b3_r4_evidence'],new_screening_controls=0,zero_sgd=True),'B4_R5_STOP')
    bank=b3_read_bank(slot,plan,'bridge_train.json',retained['banks']['bridge_train.json'])
    held=b3_read_bank(slot,plan,'bridge_eval.json',retained['banks']['bridge_eval.json'])
    b3_check_bank_overlap(np,plan,bank,held)
    b4_verify_probe_readback(np,slot,plan,probe,bank)
    need(probe['accepted'] is False and [k for k,v in probe['gates'].items() if not v]==['height_retention'] and
         probe['arms']['anchored']['fatal']==0 and probe['arms']['anchored']['terminal']==0,
         'B4_R5_HISTORICAL_STOP')
    return dict(slot=str(slot),pins=pins,accepted=False,zero_sgd=True,bank_accepted=8,
        new_bank_attempts=0,failed_gate='height_retention')


def make_b4_plan():
    plan=make_b3_plan() # exactly reconstruct R5, then authenticate before changing anything
    plan['b4_r5_probe_evidence']=retained_b3_r5_probe(plan)
    plan.update(schema=B4_SCHEMA,operation='BOUNDED_EXPLORATORY_PPO_THEN_SCIENTIFIC_EVALUATION',
        policies=['B4_PARENT','B4_R20'])
    plan['b4_contract']=dict(schema='IARL_V1_B4_EXPLORATORY_AND_SCIENCE_1',
        required_probe_gates=list(B4_REQUIRED_GATES),height_gate='deferred_to_independent_evaluation',
        required_anchored_controls=512,probe_reuse='exact retained R5 trace; no new probe controls',
        scientific_height_window_controls=plan['eval_horizon'],
        scientific_height_tolerance_m=1e-6,physical_excess_tolerance_rad=1e-6,
        support_minimum_bw=.50,other_ground_cap_bw=.01,minimum_bridge_support_coverage=.50,
        science_comparison_tolerance=1e-6,
        minimum_strict_durable_episodes_per_recovery_case=1,
        acceptance='review only; no automatic promotion or Stage C activation')
    return plan


def b_admission_name(plan):
    return 'b4_admission' if plan['schema'] in (B4_SCHEMA,CP3_SCHEMA) else 'b3_admission' if plan['schema']==B3_SCHEMA else 'b2_admission'


def b4_episode_physical(np,trace,physical,contract,*,transfer=False):
    """Read full fixed-window height/support and absolute excess from actual traces."""
    a=np.asarray(trace);p=np.asarray(physical)
    h=contract['scientific_height_window_controls']
    gaps=contract.get('shin_gap',False)
    width=len(B4_SCIENCE_FIELDS)+(len(B2_CONTACT_FIELDS) if transfer else 0)+(len(SHIN_GAP_FIELDS) if gaps else 0)
    need(a.shape==(h,len(tr.A4_TRACE_FIELDS)) and p.shape==(h,width) and
         np.isfinite(a).all() and np.isfinite(p).all(),'B4_PHYSICAL_SHAPE')
    col={k:i for i,k in enumerate(tr.A4_TRACE_FIELDS)}
    valid=a[:,col['valid']]==1
    need(np.array_equal(valid,np.arange(h)<int(valid.sum())) and
         np.all(p[~valid]==0) and np.all(p[valid,1:3]>=0) and
         np.all(np.isin(p[valid,3],[0,1])),'B4_PHYSICAL_MASK')
    support=valid&(p[:,1]>=contract['support_minimum_bw'])&(
        p[:,2]<=contract['other_ground_cap_bw'])&(p[:,3]==0)
    joint=np.where(valid,a[:,col['joint_excess']],0.)
    ctrl=np.where(valid,a[:,col['ctrl_excess']],0.)
    need(np.all(joint>=0) and np.all(ctrl>=0),'B4_PHYSICAL_EXCESS')
    tol=contract['physical_excess_tolerance_rad']
    extra={}
    if transfer:
        feet=a[:,[col['left_load_bw'],col['right_load_bw']]]
        shins=p[:,12:14]
        need(np.all(feet[valid]>=0) and np.all(shins[valid]>=0) and
             np.allclose(feet[valid].sum(1)+shins[valid].sum(1),p[valid,1],rtol=1e-6,atol=1e-6),
             'CP3_LOAD_ACCOUNTING')
        # Same bilateral and shin thresholds as the existing BCL signals.
        loaded=support & (feet.min(1)>.01)
        terminal=(a[:,col['done']]>0)&(a[:,col['truncation']]==0)
        transferred=loaded & (shins.sum(1)<=.01) & (joint<=tol) & (ctrl<=tol) & ~terminal & (a[:,col['fatal']]==0)
        # Descriptive orientation split only. A positive world-Z component
        # does not establish sole contact, pressure distribution or stability.
        fields=B4_SCIENCE_FIELDS+B2_CONTACT_FIELDS
        both_up=(p[:,fields.index('left_foot_up')]>0)&(p[:,fields.index('right_foot_up')]>0)
        edges=np.diff(np.r_[0,transferred,0].astype(int))
        lengths=np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
        oriented=transferred&both_up
        edges_up=np.diff(np.r_[0,oriented,0].astype(int))
        lengths_up=np.flatnonzero(edges_up==-1)-np.flatnonzero(edges_up==1)
        loss=np.flatnonzero(valid&~support)
        prefix=int(loss[0]) if loss.size else int(valid.sum())
        extra=dict(bilateral_controls=int(loaded.sum()),transfer_controls=int(transferred.sum()),
                   longest_oriented_transfer=int(lengths_up.max(initial=0)),
                   first_support_loss=prefix if loss.size else None,
                   peak_height_before_loss=float(p[:prefix,0].max()) if prefix else None,
                   bilateral_both_up_controls=int((loaded&both_up).sum()),
                   transfer_both_up_controls=int((transferred&both_up).sum()),
                   longest_transfer=int(lengths.max(initial=0)),
                   first_transfer=int(np.argmax(transferred)) if transferred.any() else None)
        if gaps:
            # Report each side independently. The reset fixes which side knelt.
            for side,key in enumerate(SHIN_GAP_FIELDS):
                unloaded=(np.arange(h)<prefix)&(shins[:,side]<=.01)
                clear=unloaded&(p[:,14+side]>0)
                edges=np.diff(np.r_[0,clear,0].astype(int))
                runs=np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
                extra[key]=dict(unloaded_samples=int(unloaded.sum()),clear_samples=int(clear.sum()),
                                longest_clear=int(runs.max(initial=0)))
    return dict(active_controls=int(valid.sum()),**extra,
        fixed_window_height_m=float(np.where(valid,p[:,0],0.).astype(np.float64).mean()),
        support_coverage=float(support.mean()),
        peak_height_m=float(p[valid,0].max()) if np.any(valid) else None,
        max_joint_excess_rad=float(joint.max()),max_ctrl_excess_rad=float(ctrl.max()),
        mean_joint_excess_rad=float(joint.astype(np.float64).sum()/max(1,int(valid.sum()))),
        joint_exceed_controls=int(np.sum(valid&(joint>tol))),
        ctrl_exceed_controls=int(np.sum(valid&(ctrl>tol))),
        zero_excess_full_horizon=bool(np.all(valid) and np.max(joint)<=tol and np.max(ctrl)<=tol))


def b4_scientific_report(rows,plan):
    """Separate post-PPO scientific review; a failed science gate is not a rerun trigger."""
    c=plan['b4_contract'];n=plan['recovery_eval_repeats'];h=plan['eval_horizon']
    need(len(rows)==plan['eval_episodes'] and len(plan['policies'])==2,'B4_SCIENCE_COVERAGE')
    def summarize(z):
        need(len(z)==n and sorted(r['gait_cycle']['trace_lane'] for r in z)==list(range(n)),
             'B4_SCIENCE_LANES')
        p=[r['b4_physical'] for r in z]
        need(all(v['active_controls']==r['active_controls'] for v,r in zip(p,z)),
             'B4_SCIENCE_ACTIVE')
        return dict(episodes=n,finite=sum(bool(r['finite']) for r in z),
            survived=sum(bool(r['survived']) for r in z),
            fatal=sum(bool(r['events']['fatal']) for r in z),
            stood=sum(bool(r['finite'] and v['peak_height_m'] is not None and
                           v['peak_height_m']>=plan['task']['recovery_spec']['upright_height']) for r,v in zip(z,p)),
            stabilized=sum(bool(r['finite'] and r['events']['stabilized']) for r in z),
            resumed=sum(bool(r['finite'] and r['events']['resume_controls']) for r in z),
            functional_handoff=sum(bool(r['functional_handoff']) for r in z),
            durable_functional=sum(bool(r['durable_functional']) for r in z),
            strict_durable=sum(bool(r['finite'] and r['durable_functional'] and r['survived'] and
                not r['events']['fatal'] and v['zero_excess_full_horizon']) for r,v in zip(z,p)),
            primary_functional=sum(bool(r['gait_cycle']['primary_functional']) for r in z),
            primary_functional_zero_excess=sum(bool(r['gait_cycle']['primary_functional_and_zero_excess']) for r in z),
            fixed_window_height_m=sum(v['fixed_window_height_m'] for v in p)/n,
            support_coverage=sum(v['support_coverage'] for v in p)/n,
            mean_joint_excess_rad=sum(v['mean_joint_excess_rad']*v['active_controls'] for v in p)/
                max(1,sum(v['active_controls'] for v in p)),
            max_joint_excess_rad=max(v['max_joint_excess_rad'] for v in p),
            max_ctrl_excess_rad=max(v['max_ctrl_excess_rad'] for v in p),
            joint_exceed_controls=sum(v['joint_exceed_controls'] for v in p),
            ctrl_exceed_controls=sum(v['ctrl_exceed_controls'] for v in p),
            zero_excess_full_horizon_episodes=sum(v['zero_excess_full_horizon'] for v in p),
            mean_tracking_rmse=[sum(r['tracking_rmse'][i] for r in z)/n for i in range(3)]
                if all(r['tracking_rmse'] is not None for r in z) else None)
    cases={}
    for case in plan['a5_cases']:
        name=case['label'];a,b=[summarize([r for r in rows if r['case']==name and r['policy']==label])
                               for label in plan['policies']]
        gates=dict(finite=b['finite']==n,terminal_retention=b['survived']>=a['survived'] and b['fatal']<=a['fatal'],
                   absolute_target_excess=b['max_ctrl_excess_rad']<=c['physical_excess_tolerance_rad'],
                   joint_excess_retention=b['max_joint_excess_rad']<=a['max_joint_excess_rad']+c['physical_excess_tolerance_rad'] and
                       b['mean_joint_excess_rad']<=a['mean_joint_excess_rad']+c['physical_excess_tolerance_rad'],
                   functional_retention=b['primary_functional']>=a['primary_functional'] and
                       b['primary_functional_zero_excess']>=a['primary_functional_zero_excess'])
        if name in ('bridge_heldout','kneel_heldout'):
            gates.update(height_retention=b['fixed_window_height_m']+c['scientific_height_tolerance_m']>=a['fixed_window_height_m'],
                support_retention=b['support_coverage']+c['science_comparison_tolerance']>=a['support_coverage'] and
                    (name!='bridge_heldout' or b['support_coverage']>=c['minimum_bridge_support_coverage']),
                stand_stabilize_resume=all(b[k]>=max(1,a[k]) for k in ('stood','stabilized','resumed','functional_handoff')),
                strict_durable_recovery=b['strict_durable']>=max(a['strict_durable'],c['minimum_strict_durable_episodes_per_recovery_case']))
        elif name in ('crouch_retention','near_crouch_heldout','asymmetric_left_heldout','asymmetric_right_heldout'):
            gates['recovery_retention']=all(b[k]>=a[k] for k in ('stabilized','functional_handoff','durable_functional','strict_durable'))
            if (name=='near_crouch_heldout' and not plan.get('redesign_b2')):gates['learning_gain']=any(b[k]>a[k] for k in ('functional_handoff','durable_functional','strict_durable'))
        if plan.get('cp3_pd'):
            for arm,summary in zip(plan['policies'],(a,b)):
                z=[r for r in rows if r['case']==name and r['policy']==arm]
                summary['mean_slip_mps']=sum(r['mean_slip_mps'] for r in z)/n if all(r['mean_slip_mps'] is not None for r in z) else None
                if name=='bridge_heldout':
                    for key in ('bilateral_controls','transfer_controls'):
                        summary[key]=sum(r['b4_physical'][key] for r in z)
                    for key in ('bilateral_both_up_controls','transfer_both_up_controls'):
                        present=[key in r['b4_physical'] for r in z]
                        need(all(present) or not any(present),'CP3_ORIENTATION_COVERAGE')
                        if all(present):summary[key]=sum(r['b4_physical'][key] for r in z)
                    if plan.get('cp3_transfer'):
                        summary['oriented_by_plant']={}
                        for side,key in enumerate(('left','right')):
                            group=[r for r in z if r['bank_index']%2==side]
                            need(len(group)==n//2,'TRANSFER_SIDE_COUNT')
                            summary['oriented_by_plant'][key]=dict(
                                sustained=sum(r['b4_physical']['longest_oriented_transfer']>=3 for r in group),
                                stabilized=sum(bool(r['events']['stabilized']) for r in group),
                                original_success=sum(bool(r['events']['success']) for r in group))
                    summary['longest_transfer']=max(r['b4_physical']['longest_transfer'] for r in z)
                    summary['transfer_episodes']=sum(r['b4_physical']['transfer_controls']>0 for r in z)
            if name=='bridge_heldout':
                gates['transfer_gain']=b['transfer_controls']>a['transfer_controls'] and b['transfer_episodes']>=a['transfer_episodes']
                gates['durable_learning_gain']=b['strict_durable']>a['strict_durable']
                if plan.get('cp3_transfer'):
                    gates['sustained_oriented_transfer']=all(
                        b['oriented_by_plant'][side]['sustained']>=max(1,a['oriented_by_plant'][side]['sustained'])
                        for side in ('left','right'))
            else:
                gates['support_retention']=b['support_coverage']+c['science_comparison_tolerance']>=a['support_coverage']
                gates['joint_exposure_retention']=b['joint_exceed_controls']<=a['joint_exceed_controls']
                gates['slip_retention']=all(x['mean_slip_mps'] is not None for x in (a,b)) and (
                    b['mean_slip_mps']<=a['mean_slip_mps']+c['science_comparison_tolerance'])
                gates['tracking_retention']=all(x['mean_tracking_rmse'] is not None for x in (a,b)) and all(
                    y<=x+c['science_comparison_tolerance'] for x,y in zip(a['mean_tracking_rmse'],b['mean_tracking_rmse']))
        cases[name]=dict(parent=a,candidate=b,gates=gates,all_gates_met=all(gates.values()))
    if plan.get('redesign_b2'):
        pair=[cases[n] for n in ('asymmetric_left_heldout','asymmetric_right_heldout')]
        gain=any(sum(c['candidate'][k] for c in pair)>sum(c['parent'][k] for c in pair) for k in ('functional_handoff','durable_functional','strict_durable'))
        for case_review in pair:
            case_review['gates']['paired_asymmetric_learning_gain']=gain;case_review['all_gates_met']=all(case_review['gates'].values())
    need(sum(x['parent']['episodes']+x['candidate']['episodes'] for x in cases.values())==len(rows),
         'B4_SCIENCE_CASE_IDENTITY')
    return dict(schema='IARL_V1_B4_SCIENTIFIC_REVIEW_1',cases=cases,
        fixed_window_controls=h,physical_excess_tolerance_rad=c['physical_excess_tolerance_rad'],
        all_review_gates_met=all(v['all_gates_met'] for v in cases.values()),
        scientific_acceptance=False,mastery_certified=False,automatic_promotion=False,
        stage_c_authorized=False,zero_sgd=True)


def b4_verify_probe_readback(np,slot,plan,probe,bank):
    import io
    with np.load(io.BytesIO(read_pinned(slot/'b2_probe.npz',probe['trace'])),allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    for label in ('legacy','anchored'):
        b2_verify_probe_clock(np,arrays[label+'_live'],arrays[label+'_clock'],arrays[label+'_truncation'],
            plan['b2_probe']['controls'],plan['b2_probe']['lanes'])
    shared=b2_verify_shared_probe(np,arrays,plan['b2_probe'])
    b3_verify_probe_bank(np,arrays,bank)
    recomputed=b3_probe_report(np,arrays,plan['b2_probe'],plan['b3_contract'])
    ranges=b2_admitted_joint_ranges(np,plan,arrays['model_joint_range'])
    need(all(probe[k]==v for k,v in {**shared,**recomputed}.items()) and
         probe['joint_attribution']==b2_joint_attribution(np,arrays,ranges) and
         probe['wrapped_clock_verified'] is True and probe['zero_sgd'] is True,
         'B4_PROBE_READBACK')
    return recomputed


def b_bank(plan,name):
    import numpy as np
    data=json.loads(read_pinned(Path(plan['b_retained']['slot'])/name,plan['b_retained']['pins'][name]))
    for k in ('qpos','qvel','ctrl'):data[k]=np.asarray(data[k],np.float32)
    return data


def redesign_b1_bank(plan,slot,name,count):
    import numpy as np
    b=json.loads(read_pinned(slot/name,plan['redesign_banks'][name]))
    transfer=plan.get('cp3_transfer')
    source=plan['cp3_pd']['pd_reference_model_sha256'] if transfer else plan['redesign_model_sha256']
    need(b['model_sha256']==source and b['posture']==['crouch']*count,'REDESIGN_BANK_MODEL')
    for k,n in (('qpos',36),('qvel',35),('ctrl',29)):
        b[k]=np.asarray(b[k],np.float32);need(b[k].shape==(count,n) and np.isfinite(b[k]).all(),'REDESIGN_BANK_ARRAY')
    need(len({q.tobytes() for q in b['qpos']})==count,'REDESIGN_BANK_DISTINCT')
    if transfer:
        constraint=json.loads(read_pinned(Path(plan['b2_prior']['slot'])/'b_constraint_review.json',
                                           plan['b2_r3_evidence']['constraint_pin']))
        joint,ctrl=cp3_bank_bounds(constraint,plan['cp3_pd'])
        for x,bounds in ((b['qpos'][:,7:],joint),(b['ctrl'],ctrl)):
            need(np.all(x>=bounds[:,0]) and np.all(x<=bounds[:,1]),'TRANSFER_RESET_RANGE')
        expected=([False]*8+[True]*8 if count==16 else [name.startswith('b2_')]*4)
        need(b.get('b2_handoff_mask',[False]*count)==expected,'TRANSFER_HANDOFF_MASK')
    return b


def b_mixed_bank(plan,slot=None):
    import numpy as np
    if plan.get('cp3_pd'):
        bridge=b3_read_bank(Path(plan['cp3_bank_dir']),plan,'bridge_train.json',
                            plan['b_retained']['banks']['bridge_train.json'],cp3_pd=plan['cp3_pd'])
        if not plan.get('cp3_transfer'):return bridge
        base=redesign_b1_bank(plan,slot,plan['cp3_transfer']['training_bank'],16)
        mixed={k:np.concatenate((base[k],bridge[k])) for k in ('qpos','qvel','ctrl')}
        return dict(mixed,posture=base['posture']+bridge['posture'],bridge_side=[-1]*16+bridge['bridge_side'],
                    b2_handoff_mask=base['b2_handoff_mask']+[False]*4,model_sha256=bridge['model_sha256'],
                    reference_model_sha256=base['model_sha256'])
    if plan.get('redesign_b1'):
        need(slot is not None,'REDESIGN_BANK_SLOT')
        return redesign_b1_bank(plan,slot,'b2_train.json',16) if plan.get('redesign_b2') else redesign_b1_bank(plan,slot,'b1_train.json',8)
    c=read_bank(plan,'train_bank.json');k=b_bank(plan,'kneel_train.json')
    if plan.get('b3_support'):
        need(slot is not None,'B3_TRAIN_BANK_SLOT')
        admission=json.loads((slot/(b_admission_name(plan)+'.json')).read_bytes())
        bridge=b3_read_bank(slot,plan,'bridge_train.json',admission['banks']['bridge_train.json'])
        bank=dict(model_sha256=RECOVERY_PRIOR_MODEL,posture=c['posture']+k['posture']+bridge['posture'],
            bridge_side=[-1]*8+bridge['bridge_side'],
            **{x:np.concatenate((c[x],k[x],bridge[x]),axis=0) for x in ('qpos','qvel','ctrl')})
        if plan.get('b_consolidated') and plan.get('b_consolidated_deep') is not None:
            deep=json.loads(read_pinned(slot/'deep_crouch_bank.json',plan['b_consolidated_deep']))
            need(deep['posture']==['crouch']*4 and deep['model_sha256']==RECOVERY_PRIOR_MODEL and deep['physical_settle'] is True,'B_CONSOLIDATED_DEEP_BANK')
            for x,n in (('qpos',36),('qvel',35),('ctrl',29)):
                d=np.asarray(deep[x],np.float32);need(d.shape==(4,n) and np.isfinite(d).all(),'B_CONSOLIDATED_DEEP_ARRAY')
                bank[x]=np.concatenate((bank[x],d),axis=0)
            bank['posture']+=['crouch']*4;bank['bridge_side'] += [-1]*4
            need(len({q.tobytes() for q in bank['qpos']})==16,'B_CONSOLIDATED_BANK_DUPLICATE')
        return bank
    return dict(model_sha256=RECOVERY_PRIOR_MODEL,posture=c['posture']+k['posture'],
                **{x:np.concatenate((c[x],k[x]),axis=0) for x in ('qpos','qvel','ctrl')})


def plan_for_digest(digest):
    path=STORAGE/('iarl_v1_terrain_plan_'+digest+'.json')
    need(path.resolve()==path and path.is_file() and not path.is_symlink()
         and path.stat().st_size<=65536,'PLAN_FILE')
    raw=path.read_bytes()
    need(sha(raw)==digest,'APPROVED_DIGEST')
    saved=json.loads(raw)
    if saved['schema']==CP3_SCHEMA:
        from .stage_b_consolidated import cp3_host_check
        current=cp3_host_check(bridge_check='ppo')
    elif saved['schema']==B4_SCHEMA:current=make_b4_plan()
    else:raise RuntimeError('B4_ONLY_CONDITIONAL_PPO_AUTHORIZED')
    need(raw==canonical(current),'PLAN_DRIFT')
    return current,raw


def verify_claim(slot,digest):
    need(slot==STORAGE/('iarl_v1_terrain_once_'+digest) and slot.resolve()==slot
         and slot.is_dir() and not slot.is_symlink(),'SLOT')
    raw=(slot/'plan.json').read_bytes()
    plan,approved=plan_for_digest(digest)
    need(raw==approved,'CLAIM_PLAN_DRIFT')
    claim=json.loads((slot/'claim.json').read_bytes())
    need(claim==dict(plan_sha256=digest,supervisor_pid=os.getppid())
         and not (slot/'worker.json').exists(),'WORKER_CLAIM')
    record(slot/'worker.json',dict(plan_sha256=digest,pid=os.getpid()))
    return plan


def exact(jax,np,a,b,label):
    need(jax.tree_util.tree_structure(a)==jax.tree_util.tree_structure(b),label+'_TREE')
    for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)):
        x,y=(np.asarray(jax.device_get(v)) for v in (x,y))
        need(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all()
             and x.tobytes(order='C')==y.tobytes(order='C'),label+'_BYTES')


def numeric_json(np,values):
    result={}
    for k,v in values.items():
        a=np.asarray(v)
        if a.ndim==0 and a.dtype.kind in 'iufb':
            need(np.isfinite(a).all(),'METRIC_NONFINITE_'+k)
            result[k]=a.item()
    return result


def evaluation_scan(jax,jp,env,policy,params,init,horizon,*,recovery=False,resume_learning=False,gait_cycle=False,functional_handoff=False,kneel_learning=False,b3_support=False,b4_science=False,b2_foot_ids=None):
    """One no-AutoReset evaluation scan; mask all rows after first terminal.

    Inactive lanes use the original initial state as a computational dummy;
    the dispatched controls and actual active-exposure rows are distinguished.
    No dummy result can contribute to success or tracking.
    """
    # All policies receive the same materialized reset, outside policy JIT.
    need(not b4_science or gait_cycle,'B4_SCIENCE_TRACE_SCOPE')
    n=init.data.qpos.shape[0]
    metrics=('terrain_tracking_x2','terrain_tracking_y2','terrain_tracking_yaw2',
             'terrain_world_vx','terrain_slip','terrain_ctrl_excess','terrain_joint_excess')
    events=(RECOVERY_EVENTS+A2_DIAGNOSTICS+(tr.A3_GAIT_EVENTS if resume_learning else ())+(tr.A5_EVENTS if functional_handoff else ())+(tr.B_EVENTS if kneel_learning else ())+(tr.B3_EVENTS if b3_support else ())) if recovery else ()
    def choose(mask,a,b):
        return jax.tree_util.tree_map(lambda x,y:jp.where(
            mask.reshape(mask.shape+(1,)*(x.ndim-mask.ndim)),x,y),a,b)
    def one(c,tick):
        state,live,count,sums,fault,totals,first_event,success_witness,extrema,joint_extrema,best,phase_counts,phase_sums,post_success_fault,gait_sums=c
        safe=choose(live,state,init)
        action,_=policy((params[0],params[1].policy),deterministic=True)(
            safe.obs,jax.random.PRNGKey(0))
        after=env.step(safe,action)
        values=jp.stack(tuple(after.metrics[k] for k in metrics),axis=-1)
        # Do not accept a step just because its underlying operands were
        # finite: squared tracking/derived reductions can also overflow.
        good=(after.metrics['terrain_valid']==1)&jp.all(jp.isfinite(values),axis=-1)
        good=good&jp.all(jp.isfinite(action),axis=-1)&jp.isfinite(after.reward)
        if resume_learning:
            gait_values=jp.stack(tuple(after.metrics['getup_'+k] for k in tr.A3_GAIT_VALUES),axis=-1)
            good=good&jp.all(jp.isfinite(gait_values)&jp.isfinite(gait_sums+gait_values),axis=-1)
        if gait_cycle:
            bw=after.metrics['terrain_bodyweight_n']
            cmd=safe.info['command']
            trace=jp.stack((jp.ones(n),after.done,after.info['truncation'],after.metrics['getup_fatal'],after.metrics['getup_timeout'],
                after.metrics['getup_stabilized'],after.metrics['getup_resume_controls'],after.metrics['getup_upright'],
                after.metrics['getup_a4_nonfoot'],after.metrics['getup_a4_support'],
                after.metrics['terrain_left_normal_n']/bw,after.metrics['terrain_right_normal_n']/bw,
                after.metrics['getup_a4_tracking'],after.metrics['getup_a4_vx_error'],
                after.metrics['getup_a4_vy_error'],after.metrics['getup_a4_yaw_error'],after.metrics['getup_a4_forward'],
                values[:,4],values[:,5],values[:,6],after.data.qpos[:,0]-safe.data.qpos[:,0],
                cmd[:,0],cmd[:,1],cmd[:,2],after.metrics['getup_a4_native_reward'],
                after.metrics['getup_a4_legacy_reward'],after.reward),axis=-1).astype(jp.float32)
            good=good&jp.all(jp.isfinite(trace),axis=-1)&(bw>0)
        if b4_science:
            m=after.metrics
            total=(m['terrain_left_normal_n']+m['terrain_right_normal_n']+
                   m['terrain_left_shin_n']+m['terrain_right_shin_n'])/bw
            physical=jp.stack((m['terrain_height'],total,m['terrain_other_ground_n']/bw,
                               m['terrain_other_ground_active']),axis=-1).astype(jp.float32)
            if b2_foot_ids is not None:
                ids=jp.asarray(b2_foot_ids);xyz=after.data.geom_xpos[:,ids,:];rot=after.data.geom_xmat[:,ids].reshape(n,2,3,3)
                extra=jp.concatenate((xyz.reshape(n,6),rot[:,:,2,2],jp.stack((m['terrain_left_shin_n']/bw,m['terrain_right_shin_n']/bw),axis=-1)),axis=-1)
                if 'terrain_left_shin_gap' in m:
                    extra=jp.concatenate((extra,jp.stack((m['terrain_left_shin_gap'],m['terrain_right_shin_gap']),axis=-1)),axis=-1)
                physical=jp.concatenate((physical,extra),axis=-1).astype(jp.float32)
            good=good&jp.all(jp.isfinite(physical),axis=-1)
        proposed=sums+values
        good=good&jp.all(jp.isfinite(proposed),axis=-1)
        valid=live&good
        sums=jp.where(valid[:,None],proposed,sums)
        count=count+valid.astype(jp.int32)
        if resume_learning:gait_sums=jp.where(valid[:,None],gait_sums+gait_values,gait_sums)
        fault=fault|(live&~good)
        live_next=valid&(after.done==0)
        if recovery:
            hit=jp.stack(tuple(after.metrics['getup_'+k]>0 for k in events),axis=-1)&jp.where(
                jp.asarray([k.startswith('fatal') or k=='command_protocol_fault' for k in events])[None,:],live[:,None],valid[:,None])
            x=jp.stack(tuple(after.metrics['getup_'+k] for k in ('pelvis_height','up_alignment','target_span')),axis=-1)
            extrema=jp.maximum(extrema,jp.where(valid[:,None],x,-jp.inf))
            # Compact per-joint maxima: negate lower extrema to reuse max.
            operands=jp.stack((-after.data.ctrl,after.data.ctrl,-after.data.qpos[:,7:],
                               after.data.qpos[:,7:],jp.abs(after.data.actuator_force)),axis=1)
            joint_extrema=jp.maximum(joint_extrema,jp.where(valid[:,None,None],operands,-jp.inf))
            totals=totals+hit.astype(jp.int32)
            first_event=jp.where(hit&(first_event<0),tick,first_event)
            success=valid&(after.metrics['getup_success']>0)
            evidence=jp.stack((after.metrics['getup_tracking_ticks'],
                               after.metrics['getup_support_switches']),axis=-1).astype(jp.int32)
            success_witness=jp.where(success[:,None],evidence,success_witness)
            streak=jp.stack(tuple(after.metrics['getup_'+k] for k in ('stable_ticks','tracking_ticks','support_switches')),axis=-1).astype(jp.int32)
            phase_mask=jp.stack((after.metrics['getup_stand_controls']>0,
                                 after.metrics['getup_resume_controls']>0,
                                 after.metrics['getup_resume_controls']>0),axis=-1)
            best=jp.maximum(best,jp.where(valid[:,None]&phase_mask,streak,0))
            stand=after.metrics['getup_stand_controls']>0
            resume=after.metrics['getup_resume_controls']>0
            phase_valid=valid[:,None]&jp.stack((stand,resume,~stand&~resume),axis=-1)
            phase_counts=phase_counts+phase_valid.astype(jp.int32)
            phase_sums=phase_sums+jp.where(phase_valid[:,:,None],values[:,None,:3],0.)
            # A completed recovery followed by a terminal failure is not
            # evidence of retained locomotion through the full horizon.
            post_success_fault=post_success_fault|(live&(~good|(after.done!=0))&
                (first_event[:,events.index('success')]>=0)&~success&
                ~(good&(after.info['truncation']>0)&(tick==horizon-1)))
        emitted=jp.where(valid[:,None],trace,0.) if gait_cycle else None
        if b4_science:emitted=(emitted,jp.where(valid[:,None],physical,0.))
        return (choose(valid,after,state),live_next,count,sums,fault,totals,first_event,success_witness,extrema,joint_extrema,best,phase_counts,phase_sums,post_success_fault,gait_sums),emitted
    z=(init,jp.ones(n,jp.bool_),jp.zeros(n,jp.int32),
       jp.zeros((n,len(metrics)),jp.float32),jp.zeros(n,jp.bool_),
       jp.zeros((n,len(events)),jp.int32),jp.full((n,len(events)),-1,jp.int32),jp.zeros((n,2),jp.int32),jp.full((n,3),-jp.inf,jp.float32),
       jp.full((n,5,29),-jp.inf,jp.float32),jp.zeros((n,3),jp.int32),
       jp.zeros((n,3),jp.int32),jp.zeros((n,3,3),jp.float32),jp.zeros(n,jp.bool_),
       jp.zeros((n,len(tr.A3_GAIT_VALUES) if resume_learning else 0),jp.float32))
    (end,live,count,sums,fault,totals,first_event,success_witness,extrema,joint_extrema,best,phase_counts,phase_sums,post_success_fault,gait_sums),trace=jax.lax.scan(one,z,jp.arange(horizon,dtype=jp.int32))
    # EpisodeWrapper's terminal at the horizon is a timeout, not a fall.
    timeout=(end.info['truncation']>0)&(count==horizon)&~fault
    result=dict(count=count,sums=sums,fault=fault,
                survived=(live|timeout)&(count==horizon)&~fault,
                initial_qpos=init.data.qpos,initial_qvel=init.data.qvel,
                initial_obs=init.obs['state'],
                initial_privileged_obs=init.obs['privileged_state'],
                initial_valid=init.metrics['terrain_valid'],
                initial_min_dist=init.metrics['terrain_min_plane_dist'],
                final_qpos=end.data.qpos)
    if recovery:
        result.update(event_totals=totals,first_event=first_event,success_witness=success_witness,extrema=extrema,joint_extrema=joint_extrema,best_streaks=best,
            phase_counts=phase_counts,phase_sums=phase_sums,post_success_fault=post_success_fault,
            seeded=init.info['terrain_seeded_start'],seed_index=init.info['terrain_seed_index'])
    if resume_learning:result['gait_sums']=gait_sums
    if b4_science:result['a4_trace'],result['b4_trace']=trace
    elif gait_cycle:result['a4_trace']=trace
    if functional_handoff:
        result['a5_accepted']=end.info['terrain_a5_window']['accepted']
        result['a5_strict_paid']=end.info['terrain_recovery']['paid']
    return result


def evaluate_pair(api,make_env,nets,original,candidate,slot,plan,*,middle=None):
    jax,jp,np=api['jax'],api['jp'],api['np']
    wrapper,registry=api['wrapper'],api['registry']
    from brax.envs.wrappers.training import EpisodeWrapper
    from paper_config import ENV
    original_randomizer=registry.get_domain_randomizer(ENV)
    angles=np.repeat(np.asarray(ANGLES,np.float32),REPEATS)
    n=len(angles);results=[];groups=[]
    arms=[('M37',original)]
    if middle is not None:arms.append(('V1_TERRAIN_R19',middle))
    arms.append(('V1_TERRAIN',candidate))
    policy=api['networks'].make_inference_fn(nets)
    for heading_index,heading in enumerate((0.,math.pi)):
        for speed_index,speed in enumerate((.2,.6)):
            env=make_env(evaluation=(heading,speed))
            keys=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(EVAL_SEED),
                                    2*heading_index+speed_index),n)
            model_keys=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(EVAL_SEED+1),
                                          2*heading_index+speed_index),n)
            randomizer=tr.slope_randomizer(jax,jp,original_randomizer,env._floor_geom_id,angles=angles)
            batched=wrapper.BraxDomainRandomizationVmapWrapper(env,
                              functools.partial(randomizer,rng=model_keys))
            task=EpisodeWrapper(batched,episode_length=HORIZON,action_repeat=1)
            # Same model realization, same reset data/obs/RNG/history.
            # No policy-dependent reset compilation and no relaxed tolerance.
            init=jax.jit(task.reset)(keys)
            jax.block_until_ready(init)
            witness=jax.device_get(dict(initial_qpos=init.data.qpos,
                initial_qvel=init.data.qvel,initial_obs=init.obs['state'],
                initial_privileged_obs=init.obs['privileged_state']))
            need(all(np.isfinite(v).all() for v in witness.values())
                 and np.all(np.asarray(init.metrics['terrain_valid'])==1)
                 and float(np.min(np.asarray(init.metrics['terrain_min_plane_dist'])))>=
                     -plan['reset_penetration_limit_m'],'EVALUATION_RESET')
            reset_pins={k:sha(np.asarray(v).tobytes()) for k,v in witness.items()}
            run=jax.jit(lambda params,state:evaluation_scan(jax,jp,task,policy,params,state,HORIZON))
            group_rows=[]
            for label,params in arms:
                output=jax.device_get(run(params,init))
                exact(jax,np,witness,{k:output[k] for k in witness},'MATCHED_SHARED_RESET')
                for i,angle in enumerate(angles):
                    c=int(output['count'][i]);values=output['sums'][i].astype(np.float64)
                    finite=bool(not output['fault'][i] and np.isfinite(values).all())
                    denom=max(c,1)
                    group_rows.append(dict(policy=label,slope_deg=float(angle),heading_rad=heading,
                        nominal_grade_deg=float(angle)*(1 if heading_index==0 else -1),
                        command_mps=speed,seed_index=i%REPEATS,active_controls=c,
                        dispatched_controls=HORIZON,finite=finite,
                        survived=bool(output['survived'][i]) and finite,
                        tracking_rmse=(np.sqrt(values[:3]/denom).tolist() if c and finite else None),
                        world_x_displacement=float(output['final_qpos'][i,0]-output['initial_qpos'][i,0])
                            if finite else None,
                        mean_slip_mps=float(values[4]/denom) if c and finite else None,
                        mean_ctrl_excess=float(values[5]/denom) if c and finite else None,
                        mean_joint_excess=float(values[6]/denom) if c and finite else None))
            group=dict(schema='IARL_V1_TERRAIN_SHARED_RESET_GROUP_1',
                       heading_rad=heading,command_mps=speed,initial_sha256=reset_pins,
                       rows=group_rows,zero_sgd=True)
            group_name='evaluation_group_%02d.json'%len(groups)
            groups.append(dict(name=group_name,**record(slot/group_name,group)))
            results.extend(group_rows)
            print('TERRAIN_EVAL_GROUP',heading,speed,flush=True)
            del run,task,batched,env,init,output
            jax.clear_caches()
    # Raw lane rows are small, independent evaluation uses no training samples.
    summaries=[]
    for label,_ in arms:
        for grade in ANGLES:
            rows=[x for x in results if x['policy']==label and x['nominal_grade_deg']==grade]
            summaries.append(dict(policy=label,grade_deg=grade,episodes=len(rows),
                survived=sum(x['survived'] for x in rows),invalid=sum(not x['finite'] for x in rows),
                active_controls=sum(x['active_controls'] for x in rows)))
    return dict(schema='IARL_V1_SLOPE_MATCHED_EVAL_1',rows=results,summary=summaries,
                groups=groups,matched_reset_exact=True,shared_reset=True,
                new_training_steps=0,optimizer_updates=0,pushes_disabled=True,zero_sgd=True,
                mastery_certified=False,held_out_angles=[-15,15])


def prepare_native(plan):
    """Shared short check and Owner worker bootstrap/policy import."""
    # Historical plan/bootstrap remains CUDA-only. Register a CPU device
    # locally before importing JAX so debug/io callbacks can execute.
    # CUDA remains first and is still the required default compute backend.
    need(os.environ.get('JAX_PLATFORMS')=='cuda' and 'jax' not in sys.modules
         and 'jaxlib' not in sys.modules and plan['worker_jax_platforms']==WORKER_PLATFORMS,
         'CALLBACK_PLATFORM_BOOTSTRAP')
    os.environ['JAX_PLATFORMS']=WORKER_PLATFORMS
    sys.path.insert(0,str(Path(plan['nvcc']['path']).parent))
    from nvcc_compat import apply
    need(receipt(Path(inspect.getfile(apply)))=={k:plan['nvcc'][k] for k in ('bytes','sha256')},'NVCC_DRIFT')
    print('NVCC',apply(),flush=True)
    import jax
    import jax.numpy as jp
    import numpy as np
    import optax
    from flax import serialization
    from brax.training.agents.ppo import networks,losses,train as ppo
    from brax.training.acme import running_statistics
    from mujoco_playground import locomotion,registry,wrapper
    from orbax import checkpoint as ocp
    from paper_config import ENV
    from train import build_paper_config
    from m463_gate3_cp_eval import h4_shared_frozen_loader
    from m463_instrument_brax import _add_m470_fullstate_hooks
    need(jax.__version__=='0.4.35' and jax.default_backend()=='gpu' and
         jax.process_count()==jax.local_device_count()==1 and not jax.config.x64_enabled,'BACKEND')
    need(bool(jax.local_devices(backend='cpu')),'CALLBACK_CPU_DEVICE')
    print('V1_TERRAIN_BACKENDS',jax.default_backend(),WORKER_PLATFORMS,flush=True)
    raw=Path(inspect.getfile(ppo.train)).read_bytes()
    need(sha(raw)==plan['brax_train_sha256'],'PPO_SOURCE')
    paper=build_paper_config()
    need(json.loads(json.dumps(dict(paper.network_factory)))==plan['parent_config']['network_factory'],'NETWORK')
    path=ROOT/h.PARENT/h.POLICY
    pinned=h.pin(path,h.PINS[h.POLICY])
    loader=h4_shared_frozen_loader(29,paper,networks,running_statistics,serialization,jax,jp,np,typed=True)
    nets,(norm,actor,critic)=loader(path)
    from m462_typed_orbax_stage import checkpoint_parts
    source_parts=checkpoint_parts(serialization.msgpack_restore(pinned))
    for source,typed,label in zip(source_parts,(norm,actor,critic),('NORM','ACTOR','CRITIC')):
        exact(jax,np,source,serialization.to_state_dict(typed),label)
    need(float(np.asarray(norm.count))==h.INITIAL['normalizer'],'NORMALIZER_COUNT')
    original=(norm,losses.PPONetworkParams(policy=actor,value=critic))
    return dict(jax=jax,jp=jp,np=np,optax=optax,serialization=serialization,
                networks=networks,losses=losses,locomotion=locomotion,registry=registry,
                wrapper=wrapper,ocp=ocp,ENV=ENV,paper=paper,nets=nets,original=original,
                raw=raw,add_fullstate_hooks=_add_m470_fullstate_hooks)


def generated_ppo_source(raw,add_fullstate_hooks,*,recovery=False,resume_learning=False,kneel_learning=False,b3_support=False,consolidated=False,transfer=False,humanup=False):
    # Reuse M470 exact reset-edge checkpoint hook and the pinned PPO algorithm.
    generated=add_fullstate_hooks(raw.decode())
    generated=h.once(generated,'    m470_state_checkpoint_fn: Callable[..., None] = lambda *args: None,',
        '    m470_state_checkpoint_fn: Callable[..., None] = lambda *args: None,\n'
        '    terrain_initial_fn: Callable[..., None] = lambda *args: None,')
    generated=h.once(generated,'  if num_timesteps == 0:\n',
        '  terrain_initial_fn(training_state)\n  if num_timesteps == 0:\n')
    # Keep the original PPO update, but reject a nonfinite collected rollout
    # before its loss can consume reward. Valid rollouts stay device-side.
    generated=h.once(generated,"extra_fields=('truncation',),",
        "extra_fields=('truncation','terrain_valid'),")
    anchor='    assert data.discount.shape[1:] == (unroll_length,)\n'
    generated=h.once(generated,anchor,anchor+'''    terrain_ok = jnp.all(data.extras['state_extras']['terrain_valid']==1)
    for terrain_leaf in jax.tree_util.tree_leaves(data):
      terrain_ok = terrain_ok & jnp.all(jnp.isfinite(terrain_leaf))
    def terrain_reject(reward):
      def fail(flag):
        if not bool(flag):
          raise RuntimeError('V1_TERRAIN_NONFINITE_ROLLOUT')
        return True
      ok = jax.experimental.io_callback(fail,jax.ShapeDtypeStruct((),jnp.bool_),terrain_ok)
      return jnp.where(ok,reward,jnp.full_like(reward,jnp.nan))
    terrain_reward = jax.lax.cond(terrain_ok,lambda reward:reward,terrain_reject,data.reward)
    data = types.Transition(observation=data.observation,action=data.action,
        reward=terrain_reward,discount=data.discount,next_observation=data.next_observation,
        extras=data.extras)
''')
    if recovery:
        keys=('getup_fall_event','getup_stabilized','getup_success',
              'getup_seeded_getup_success','getup_physical_fall_success',
              'getup_timeout','getup_fatal','getup_curriculum_success','getup_fatal_native',
              'getup_fatal_witness','getup_fatal_invalid','getup_fatal_forbidden')
        if resume_learning:
            keys+=tuple('getup_'+k for k in ('resume_controls','resume_tracking_error',
                'resume_low_speed','tracking_streak_break','command_protocol_fault')+
                tr.A3_GAIT_EVENTS+('resume_reward_delta','linear_error2','yaw_error2','resume_slip'))
        if kneel_learning:keys+=tuple('getup_'+k for k in tr.A5_EVENTS+tr.B_EVENTS+tr.B_VALUES)
        if b3_support:keys+=tuple('getup_'+k for k in tr.B3_EVENTS)
        if consolidated:keys+=tuple('getup_'+k for k in tr.BCL_EVENTS)
        if humanup:keys+=tuple('getup_'+k for k in tr.HUMANUP_METRICS)
        if transfer:keys+=('getup_b3_transfer_bonus','getup_b3_retreat_cost')+tuple('getup_b3_'+k+'_bonus' for k in tr.B3_CREDIT_CAPS)
        fields=('truncation','terrain_valid')+keys+(('getup_b3_pose',) if transfer else ())
        generated=h.once(generated,"extra_fields=('truncation','terrain_valid'),",
                         "extra_fields="+repr(fields)+",")
        # Counts are actual pre-AutoReset transitions; existing epoch
        # reduction reports their mean per rollout, not repeated SGD rows.
        line='    return (new_training_state, state, new_key), metrics'
        generated=h.once(generated,line,
            "    metrics = {**metrics, **{k+'_per_rollout': jnp.sum(data.extras['state_extras'][k]) for k in "+
            repr(keys)+"}}\n"+line)
        if transfer:
            generated=h.once(generated,line,"""    b3_rows = data.extras['state_extras']
    for pose in range(1, 5):
      mask = b3_rows['getup_b3_pose'] == pose
      prefix = f'b3_pose_{pose}_'
      metrics[prefix+'rows'] = jnp.sum(mask)
      for field in ('transfer_bonus', 'reach_bonus', 'retreat_cost'):
        metrics[prefix+field] = jnp.sum(jnp.where(mask, b3_rows['getup_b3_'+field], 0.))
"""+line)
    if consolidated:
        from .stage_b_consolidated import need as bcl_need
        bcl_need(recovery and kneel_learning and b3_support,'GAE_SCOPE')
        gae_anchor='    (optimizer_state, params, _), metrics = jax.lax.scan(\n        functools.partial(\n            sgd_step, data=data, normalizer_params=normalizer_params\n        ),\n'
        generated=h.once(generated,gae_anchor,"    # Passive raw GAE audit: exact first-update critic/normalizer/reward and\n    # original Brax compute_gae; 128 deterministic unrolls, no RNG or loss input change.\n    bcl_idx=jnp.arange(128)*(data.reward.shape[0]//128)\n    bcl_data=jax.tree_util.tree_map(lambda x:jnp.swapaxes(x[bcl_idx],0,1),data)\n    bcl_values=ppo_network.value_network.apply(normalizer_params,training_state.params.value,bcl_data.observation)\n    bcl_boot=ppo_network.value_network.apply(normalizer_params,training_state.params.value,jax.tree_util.tree_map(lambda x:x[-1],bcl_data.next_observation))\n    bcl_trunc=bcl_data.extras['state_extras']['truncation']\n    _,bcl_adv=ppo_losses.compute_gae(truncation=bcl_trunc,termination=(1-bcl_data.discount)*(1-bcl_trunc),rewards=bcl_data.reward*reward_scaling,values=bcl_values,bootstrap_value=bcl_boot,lambda_=gae_lambda,discount=discounting)\n    bcl_audit={}\n    for bcl_name,bcl_key in (('bridge','getup_b3_bridge_control'),('kneel','getup_b3_bilateral_control'),('original_crouch','getup_bcl_original_crouch_control'),('deep_crouch','getup_bcl_deep_crouch_control'),('nominal','getup_b_nominal_control')):\n      bcl_mask=bcl_data.extras['state_extras'][bcl_key]>0\n      bcl_full=data.extras['state_extras'][bcl_key]>0\n      bcl_audit['bcl_'+bcl_name+'_sample_rows']=jnp.sum(bcl_mask)\n      bcl_audit['bcl_'+bcl_name+'_raw_adv_sum']=jnp.sum(jnp.where(bcl_mask,bcl_adv,0.))\n      bcl_audit['bcl_'+bcl_name+'_positive_adv_rows']=jnp.sum(bcl_mask&(bcl_adv>0))\n      bcl_audit['bcl_'+bcl_name+'_reward_sum']=jnp.sum(jnp.where(bcl_full,data.reward,0.))\n      bcl_audit['bcl_'+bcl_name+'_rows']=jnp.sum(bcl_full)\n    bcl_audit['bcl_gae_nonfinite']=jnp.sum(~jnp.isfinite(bcl_adv))\n"+gae_anchor)
        generated=h.once(generated,line,'    metrics = {**metrics, **bcl_audit}\n'+line)
    compile(generated,'<V1 terrain PPO>','exec')
    return generated


def environment_factory(api,plan,slot,claim_name,*,fallen_bank=None,cp3_pd=None,humanup_reference=None):
    if cp3_pd is None:cp3_pd=plan.get('cp3_pd')
    locomotion=api['locomotion'];ENV=api['ENV']
    seen=[]
    def make_env(evaluation=None,recovery_mode='mixed',expanded=True,bounded_nominal=False,training_lifecycle=False):
        cfg=locomotion.get_default_config(ENV)
        need(cfg.reward_config.to_dict()==plan['parent_reward'] and bool(cfg.push_config.enable)
             and float(cfg.action_scale)==.5,'ORIGINAL_CONFIG')
        cfg.push_config.enable=False
        def claim(env,config):
            need(config is cfg and (slot/claim_name).is_file() and env not in seen,'CONSTRUCTOR')
            seen.append(env)
        env=tr.build_native_environment(ROOT,cfg,claim,evaluation=evaluation,
            recovery=fallen_bank is not None,fallen_bank=fallen_bank,recovery_mode=recovery_mode,
            progressive=fallen_bank is not None and plan.get('progressive',False),expanded=expanded,
            phase_commands=plan.get('phase_commands',False),resume_learning=plan.get('resume_learning',False),
            objective_alignment=plan.get('objective_alignment',False),
            functional_handoff=plan.get('functional_handoff',False),bounded_nominal=bounded_nominal,
            kneel_learning=plan.get('kneel_learning',False),b2_mapping=plan.get('b2_mapping',False),
            b2_reward=plan.get('b2_reward',False),b2_probe_mode=plan.get('b2_probe_mode',False),
            b2_wrist_authority=plan.get('b2_wrist_authority',False),
            b3_support=plan.get('b3_support',False),b3_limit_guard=plan.get('b3_limit_guard',False),
            b3_transfer_guard=plan.get('b3_transfer_guard',False),
            b_consolidated=plan.get('b_consolidated',False),
            b_consolidated_authority=plan.get('b_consolidated_authority',False),
            b_consolidated_failure=bool(training_lifecycle and plan.get('b_consolidated_failure',False)),
            redesign_gain=plan.get('redesign_gain'),redesign_legacy_bank=bool(plan.get('redesign_legacy_bank',False)),redesign_b1=bool(plan.get('redesign_b1',False)),redesign_b2=bool(plan.get('redesign_b2',False)),redesign_b2_handoff=bool((plan.get('redesign_b2') or plan.get('cp3_transfer')) and plan.get('redesign_b2_handoff')),
            cp3_transfer=bool(plan.get('cp3_transfer')),transfer_reward=bool(training_lifecycle and plan.get('cp3_transfer')),
            redesign_a5_retry=bool(training_lifecycle and plan.get('redesign_a5_retry',False)),
            redesign_a5_dual_probe=bool(plan.get('redesign_a5_dual_probe',False)),
            redesign_r4_reward=plan.get('redesign_r4_reward') if training_lifecycle else None,cp3_pd=cp3_pd,
            humanup_reference=humanup_reference)
        need(seen[-1] is env,'ENVIRONMENT_ID')
        if fallen_bank is not None and 'recovery_check' in plan:
            expected=plan.get('redesign_model_sha256',plan['recovery_check']['model_sha256'])
            receipt_model=env._recovery_contact_receipt
            actual=receipt_model.get('base_model_sha256') if plan.get('redesign_legacy_bank') else receipt_model['model_sha256']
            need(actual==expected,
                 'RECOVERY_RUNTIME_MODEL_DRIFT')
        seen.clear() # do not retain compiled evaluation envs between groups
        return env
    return make_env


def checked_reset(api,plan,environment):
    """Same reset gate for the production and focused check paths."""
    jax,np,wrapper=api['jax'],api['np'],api['wrapper']
    class ResetChecked(wrapper.Wrapper):
        def reset(self,rng):
            state=self.env.reset(rng)
            def check(valid,dist):
                need(bool(np.all(valid==1)) and np.isfinite(dist).all()
                     and float(np.min(dist))>=-plan['reset_penetration_limit_m'],'RESET_CONTACT')
            if plan.get('kneel_learning'):
                def check_b(valid,dist,index,kneel,ctrl,joint,left,right,bw):
                    bad=(valid!=1)|~np.isfinite(dist)|(dist<-plan['reset_penetration_limit_m'])
                    print('B_RESET_COUNTS',json.dumps(dict(lanes=int(np.size(valid)),kneel=int(np.sum(kneel)),
                        crouch=int(np.sum((index>=0)&~kneel)),nominal=int(np.sum(index<0)),bad=int(np.sum(bad)))),flush=True)
                    if np.any(bad):
                        ix=np.flatnonzero(bad)[:16]
                        print('B_RESET_BAD',json.dumps(dict(lanes=ix.tolist(),seed_index=np.ravel(index)[ix].tolist(),
                            kneel=np.ravel(kneel)[ix].tolist(),valid=np.ravel(valid)[ix].tolist(),
                            dist=np.ravel(dist)[ix].tolist(),ctrl=np.ravel(ctrl)[ix].tolist(),joint=np.ravel(joint)[ix].tolist(),
                            left_shin_n=np.ravel(left)[ix].tolist(),right_shin_n=np.ravel(right)[ix].tolist(),
                            bodyweight_n=np.ravel(bw)[ix].tolist())),flush=True)
                    check(valid,dist)
                    if plan.get('redesign_b1'):need(np.all(ctrl<=1e-6) and np.all(joint<=1e-6),'B1_RESET_LIMITS')
                jax.debug.callback(check_b,state.metrics['terrain_valid'],state.metrics['terrain_min_plane_dist'],
                    state.info['terrain_seed_index'],state.info['terrain_b_kneel'],state.metrics['terrain_ctrl_excess'],
                    state.metrics['terrain_joint_excess'],state.metrics['terrain_left_shin_n'],
                    state.metrics['terrain_right_shin_n'],state.metrics['terrain_bodyweight_n'])
            else:jax.debug.callback(check,state.metrics['terrain_valid'],state.metrics['terrain_min_plane_dist'])
            return state
    return ResetChecked(environment)


def recovery_autoreset(api,wrapped):
    """Preserve terminal reward/metrics and advanced RNG; restore cached
    reset data, obs AND episode-local history together. Reuse pinned wrapper."""
    jax,jp,wrapper=api['jax'],api['jp'],api['wrapper']
    need(isinstance(wrapped,wrapper.BraxAutoResetWrapper),'RECOVERY_AUTORESET_TYPE')
    class RecoveryAutoReset(wrapper.BraxAutoResetWrapper):
        def reset(self,rng):
            state=super().reset(rng)
            excluded={'first_state','first_obs','rng','steps','truncation','terrain_valid'}
            excluded.update(k for k in state.info if k.startswith('getup_'))
            state.info['terrain_first_info']={k:v for k,v in state.info.items() if k not in excluded}
            return state
        def step(self,state,action):
            after=super().step(state,action)
            def restore(x,y):
                done=after.done.astype(jp.bool_)
                mask=done.reshape(done.shape+(1,)*(x.ndim-done.ndim))
                return jp.where(mask,x,y)
            info=dict(after.info)
            for k,v in info['terrain_first_info'].items():
                info[k]=jax.tree_util.tree_map(restore,v,info[k])
            return after.replace(info=info)
    return RecoveryAutoReset(wrapped.env)


def training_wrapper(api,plan,environment,**kwargs):
    wrapped=api['wrapper'].wrap_for_brax_training(environment,**kwargs)
    if plan['schema'] in (RECOVERY_SCHEMA,A3_SCHEMA,B_SCHEMA,B2_SCHEMA,B3_SCHEMA,B4_SCHEMA,CP3_SCHEMA,HUMANUP_SCHEMA):wrapped=recovery_autoreset(api,wrapped)
    return checked_reset(api,plan,wrapped)


def load_recovery_parent(api,plan,*,row=None,slot=None):
    jax,np,serialization=api['jax'],api['np'],api['serialization']
    row=plan['recovery_parent'] if row is None else row
    pin=row['policy']
    if slot is None:slot=plan.get('recovery_parent_slot') or plan['retained_recovery']['slot']
    raw=read_pinned(Path(slot)/pin['name'],pin)
    pair=serialization.from_bytes(api['original'],raw)
    exact(jax,np,serialization.msgpack_restore(raw),serialization.to_state_dict(pair),'RECOVERY_PARENT_BYTES')
    need(float(np.asarray(pair[0].count))==row['normalizer_count'],'RECOVERY_PARENT_COUNT')
    return pair


def read_bank(plan,name):
    import numpy as np
    check=plan['recovery_check']
    data=json.loads(read_pinned(Path(check['path'])/name,check['banks'][name]))
    for k in ('qpos','qvel','ctrl'):data[k]=np.asarray(data[k],np.float32)
    return data


def worker(slot,digest):
    plan=verify_claim(slot,digest)
    if plan['schema']==CP3_SCHEMA:
        from .stage_b_consolidated import archive_members
        name='iarl_v1_b2_final_confirm_check_kjVVDLTY'
        policy=plan['recovery_parent']['policy']
        key='selected_parent/'+policy['name']
        parts=archive_members(STORAGE/(name+'.tar.gz'),plan['parent_archive_sha256'],name,
                              [key,*plan.get('redesign_banks',{})])
        for filename,pin in plan.get('redesign_banks',{}).items():
            need(write(slot/filename,parts[filename])==pin,'TRANSFER_ARCHIVE_BANK')
        write(slot/policy['name'],parts[key])
        record(slot/'b4_admission.json',dict(banks=plan['b_retained']['banks'],
            native=plan['native_archive_sha256'],parent=policy,model=tr.CP3_PD_SHA))
        return train_recovery(prepare_native(plan),slot,dict(plan,recovery_parent_slot=str(slot)))
    need(plan['schema']==B4_SCHEMA,'B4_ONLY_CONDITIONAL_PPO_AUTHORIZED')
    api=prepare_native(plan)
    active=b4_admission(api,slot,plan)
    return train_recovery(api,slot,active)


def b2_select_parent(np,rows,parents):
    """Screen on development bank only. Frozen order resolves exact ties."""
    def z(label,case):
        out=[r for r in rows if r['policy']==label and r['case']==case]
        need(len(out)==4,'B2_SELECTION_COVERAGE')
        return out
    def count(v,k):return sum(bool(r['events'][k]) for r in v)
    def mean(v,k):return float(np.mean([r[k] for r in v]))
    def valid_rows(v):
        return len(v)==20 and all(r['finite'] and not r['events']['command_protocol_fault']
            and r['active_controls']>0 and np.isfinite(r['tracking_rmse']).all()
            and np.isfinite(r['max_height_up_target_span']).all()
            and np.isfinite([r['mean_ctrl_excess'],r['mean_joint_excess']]).all() for r in v)
    base=parents[0]['label'];reports=[]
    need(valid_rows([r for r in rows if r['policy']==base]),'B2_INVALID_RETENTION_REFERENCE')
    for p in parents:
        label=p['label'];reasons=[]
        own=[r for r in rows if r['policy']==label]
        if not valid_rows(own):
            reports.append(dict(label=label,eligible=False,reasons=['invalid'],rank=None));continue
        for case in ('flat_retention','uphill_retention','downhill_retention'):
            v=z(label,case);ref=z(base,case)
            if sum(r['survived'] for r in v)<sum(r['survived'] for r in ref):reasons.append(case+'_survival')
            for k in ('primary_functional','primary_functional_and_zero_excess'):
                if sum(r['gait_cycle'][k] for r in v)<sum(r['gait_cycle'][k] for r in ref)-1:
                    reasons.append(case+'_'+k)
            for k in ('mean_ctrl_excess','mean_joint_excess'):
                if mean(v,k)>mean(ref,k)+1e-6:reasons.append(case+'_'+k)
            a=np.asarray([r['tracking_rmse'] for r in v]);q=np.asarray([r['tracking_rmse'] for r in ref])
            if np.any(np.sqrt(np.mean(a*a,axis=0))>1.2*np.sqrt(np.mean(q*q,axis=0))+.02):
                reasons.append(case+'_tracking')
        v=z(label,'crouch_retention');ref=z(base,'crouch_retention')
        for k in ('stabilized','functional_handoff'):
            if count(v,k)<count(ref,k)-1:reasons.append('crouch_'+k)
        for k in ('mean_ctrl_excess','mean_joint_excess'):
            if mean(v,k)>mean(ref,k)+1e-6:reasons.append('crouch_'+k)
        if count(v,'fatal')>count(ref,'fatal'):reasons.append('crouch_fatal')
        if sum(r['durable_functional'] for r in v)<sum(r['durable_functional'] for r in ref)-1:
            reasons.append('crouch_durable_functional')
        v=z(label,'kneel_development')
        rank=[count(v,'stabilized'),count(v,'functional_handoff'),-count(v,'fatal'),
              sum(r['events']['b_kneel_loaded_feet'] for r in v)/max(1,sum(r['active_controls'] for r in v)),
              float(np.mean([r['max_height_up_target_span'][0] for r in v])),
              -mean(v,'mean_joint_excess')]
        reports.append(dict(label=label,eligible=not reasons,reasons=reasons,rank=rank))
    eligible=[(i,r) for i,r in enumerate(reports) if r['eligible']]
    need(bool(eligible),'B2_NO_ELIGIBLE_PARENT')
    i,_=max(eligible,key=lambda x:tuple(x[1]['rank']))
    return parents[i],reports


def b2_probe_report(np,arrays,contract):
    """Independent host score over fixed exposure. Invalid/padded rows cannot improve score."""
    result={}
    matched=all(np.array_equal(arrays['legacy_'+k],arrays['anchored_'+k]) and
                np.isfinite(arrays['legacy_'+k]).all() for k in ('initial_ctrl','initial_qpos','initial_qvel'))
    for label in ('legacy','anchored'):
        d={k[len(label)+1:]:v for k,v in arrays.items() if k.startswith(label+'_')}
        live=d['live'].astype(bool);valid=d['valid'].astype(bool)
        h=contract['controls'];n=contract['lanes']
        need(live.shape==(h,n) and np.all(live[0]) and not np.any(live[1:]&~live[:-1]),'B2_PROBE_PREFIX')
        need(d['ctrl'].shape==(h,n,29) and d['initial_ctrl'].shape==(n,29),'B2_PROBE_TARGET_LAYOUT')
        ok=live&valid
        numeric=('ctrl','qpos','qvel','action','force','height','up','feet','shins','bw','joint_excess','ctrl_excess')
        finite=all(np.isfinite(d[k][live]).all() for k in numeric) and all(
            np.isfinite(d[k]).all() for k in ('initial_ctrl','initial_qpos','initial_qvel','lower','upper'))
        if finite and np.all(d['bw'][live]>0):
            feet=np.divide(d['feet'],d['bw'][...,None],out=np.zeros_like(d['feet']),where=d['bw'][...,None]>0)
            loaded=ok&(np.max(feet,axis=-1)>=contract['foot_load_bw'])
            streak=np.zeros(n,int);best=np.zeros(n,int)
            for row in loaded:
                streak=np.where(row,streak+1,0);best=np.maximum(best,streak)
            coverage=float(loaded.mean())
            mean_height=float(np.where(ok,d['height'],0.).mean())
            mean_joint=float(np.where(ok,d['joint_excess'],0.).sum()/max(1,ok.sum()))
            max_joint=float(np.max(np.where(ok,d['joint_excess'],0.)))
            max_ctrl=float(np.max(np.where(ok,d['ctrl_excess'],0.)))
        else:
            finite=False;best=np.zeros(n,int);coverage=mean_height=mean_joint=max_joint=max_ctrl=None
        jump=np.max(np.abs(d['ctrl'][0]-d['initial_ctrl']),axis=-1)
        # B2 mapping ends on the first measured stabilization. Measure slew
        # only while that mapping is active, including the stabilizing control.
        before_stable=(np.cumsum(d['stabilized'].astype(bool),axis=0)-d['stabilized'].astype(bool))==0
        delta=np.abs(np.diff(np.concatenate((d['initial_ctrl'][None],d['ctrl']),axis=0),axis=0))
        max_slew=float(np.max(np.where((live&before_stable)[...,None],delta,0.)))
        exit_mask=live&np.concatenate((np.zeros_like(live[:1]),d['stabilized'][:-1].astype(bool)&before_stable[:-1]),axis=0)
        exit_jump=float(np.max(delta[exit_mask])) if np.any(exit_mask) else None
        finite=finite and np.isfinite(max_slew) and np.isfinite(d['lower']).all() and np.isfinite(d['upper']).all()
        gap=np.max(np.maximum(np.maximum(d['lower']-d['initial_ctrl'],d['initial_ctrl']-d['upper']),0.),axis=-1)
        result[label]=dict(valid=bool(finite and np.all(~live|valid)),active_controls=int(live.sum()),
            fatal=int(np.sum(live&d['fatal'].astype(bool))),terminal=int(np.sum(live&d['done'].astype(bool))),
            first_jump_rad=jump.tolist() if np.isfinite(jump).all() else None,
            max_pre_stabilization_target_slew_rad=max_slew if np.isfinite(max_slew) else None,
            post_stabilization_exit_controls=int(exit_mask.sum()),
            post_stabilization_exit_jump_rad=exit_jump if exit_jump is not None and np.isfinite(exit_jump) else None,
            fixed_window_height_m=mean_height,first_foot_coverage=coverage,
            longest_first_foot_streak=best.tolist(),mean_joint_excess=mean_joint,
            max_joint_excess=max_joint,max_ctrl_excess=max_ctrl,
            envelope_gap_rad=gap.tolist() if np.isfinite(gap).all() else None)
    a=result['legacy'];b=result['anchored']
    gates=dict(valid_both=a['valid'] and b['valid'] and matched)
    if gates['valid_both']:
        gates.update(legacy_jump=max(a['first_jump_rad'])>contract['first_jump_rad'],
            initial_continuity=max(b['first_jump_rad'])<=contract['first_target_tolerance'] and
                b['max_pre_stabilization_target_slew_rad']<=contract['slew_rad']+contract['slew_tolerance'],
            no_worse_terminal=b['fatal']<=a['fatal'] and b['terminal']<=a['terminal'],
            no_worse_excess=b['mean_joint_excess']<=a['mean_joint_excess']+1e-6 and
                b['max_joint_excess']<=a['max_joint_excess']+1e-6 and b['max_ctrl_excess']<=1e-6,
            loaded_streak=max(b['longest_first_foot_streak'])>=contract['required_consecutive_loaded_controls'],
            progress=b['fixed_window_height_m']>=a['fixed_window_height_m']+contract['height_gain_m'] or
                b['first_foot_coverage']>=a['first_foot_coverage']+contract['foot_coverage_gain'])
    return dict(arms=result,gates=gates,matched_initial_state=bool(matched),accepted=all(gates.values()) and len(gates)==7)


def b2_verify_probe_clock(np,live,clock,truncation,horizon,lanes):
    """Actual EpisodeWrapper clock on active rows; no artificial horizon done."""
    live=np.asarray(live,bool);clock=np.asarray(clock);truncation=np.asarray(truncation)
    need(live.shape==clock.shape==truncation.shape==(horizon,lanes),'B2_PROBE_CLOCK_LAYOUT')
    need(np.all(live[0]) and not np.any(live[1:]&~live[:-1]) and
         np.all(clock[live]==np.broadcast_to(np.arange(1,horizon+1)[:,None],live.shape)[live])
         and np.all(truncation[live]==0),'B2_PROBE_WRAPPED_CLOCK_STEP')


def b2_probe_initial_arrays(state):
    """Measured reset operands; no reconstruction or coordinate injection."""
    out=dict(initial_qpos=state.data.qpos,initial_qvel=state.data.qvel,
        initial_ctrl=state.data.ctrl,initial_obs=state.obs['state'],
        initial_privileged_obs=state.obs['privileged_state'],
        initial_anchor=state.info['terrain_b2_anchor'],initial_rng=state.info['rng'],
        initial_command=state.info['command'],initial_seed_index=state.info['terrain_seed_index'],
        initial_clock=state.info['steps'],initial_tick=state.info['terrain_recovery_tick'])
    out.update({'initial_metric__'+k:v for k,v in state.metrics.items()})
    return out


def b2_verify_shared_probe(np,arrays,contract):
    """Compare actual branch operands and first frozen action, not reset recipes."""
    n=contract['lanes'];h=contract['controls']
    def same(a,b,k):
        x=np.asarray(a);y=np.asarray(b)
        need(x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all() and
             np.isfinite(y).all() and x.tobytes(order='C')==y.tobytes(order='C'),
             'B2_SHARED_RESET_'+k)
    keys={k[len('reset_'):] for k in arrays if k.startswith('reset_initial_')}
    need({'initial_qpos','initial_qvel','initial_ctrl','initial_obs','initial_privileged_obs',
          'initial_anchor','initial_rng','initial_command','initial_seed_index','initial_clock',
          'initial_tick','initial_metric__terrain_valid'}<=keys,'B2_SHARED_RESET_FIELDS')
    for label in ('legacy','anchored'):
        need({k[len(label)+1:] for k in arrays if k.startswith(label+'_initial_')}==keys,
             'B2_SHARED_RESET_KEYS_'+label)
        for k in sorted(keys):same(arrays['reset_'+k],arrays[label+'_'+k],label+'_'+k)
        live=np.asarray(arrays[label+'_live'],bool);mode=np.asarray(arrays[label+'_mapping_enabled'])
        need(live.shape==mode.shape==(h,n) and np.all(mode[live]==(label=='anchored')),
             'B2_PROBE_SWITCH_'+label)
    same(arrays['reset_initial_anchor'],arrays['reset_initial_ctrl'],'ANCHOR')
    same(arrays['legacy_action'][0],arrays['anchored_action'][0],'FIRST_ACTION')
    need(np.all(arrays['reset_initial_clock']==0) and np.all(arrays['reset_initial_tick']==0) and
         np.all(arrays['reset_initial_metric__terrain_valid']==1),'B2_SHARED_RESET_ADMISSION')
    ids=np.asarray(arrays['reset_initial_seed_index'])
    need(ids.shape==(n,) and np.all((ids>=0)&(ids<4)) and
         np.array_equal(np.bincount(ids,minlength=4),np.full(4,n//4)),'B2_SHARED_RESET_BANK')
    return dict(shared_reset=True,initial_fields=len(keys),first_action_exact=True,
                mapping_switch_verified=True)


def b2_reachability_probe(api,slot,plan,parent,*,bank=None):
    """One admitted reset, one model and one compiled scan; mapping-only comparison."""
    import io
    from brax.envs.wrappers.training import EpisodeWrapper,VmapWrapper
    jax,jp,np=api['jax'],api['jp'],api['np']
    c=plan['b2_probe'];n=c['lanes'];horizon=c['controls']
    pool=jax.random.split(jax.random.PRNGKey(c['seed']),256)
    def bank_index(key):
        for _ in range(4):key,_=jax.random.split(key)
        _,k2=jax.random.split(jax.random.fold_in(key,2601603))
        return jax.random.randint(k2,(),0,4)
    ids=np.asarray(jax.vmap(bank_index)(pool))
    chosen=[int(i) for j in range(4) for i in np.flatnonzero(ids==j)[:n//4]]
    need(len(chosen)==n,'B2_PROBE_KEYS');keys=pool[np.asarray(chosen)]
    if bank is None:bank=b_bank(plan,'kneel_train.json')
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    arrays={};completed=[];pin=None
    def save_trace():
        stream=io.BytesIO();np.savez_compressed(stream,**arrays)
        return write(slot/'b2_probe.npz',stream.getvalue())
    try:
        trial=dict(plan,b2_mapping=True,b2_reward=False,b2_probe_mode=True)
        env=environment_factory(api,trial,slot,'worker.json',fallen_bank=bank)(
            evaluation=(0.,.2),recovery_mode='kneel',bounded_nominal=True)
        task=EpisodeWrapper(VmapWrapper(env),episode_length=horizon+1,action_repeat=1)
        arrays['model_joint_range']=np.asarray(env.mjx_model.jnt_range[1:])
        ranges=b2_admitted_joint_ranges(np,plan,arrays['model_joint_range'])
        init=jax.jit(task.reset)(keys);jax.block_until_ready(init)
        for k,v in b2_probe_initial_arrays(init).items():arrays['reset_'+k]=np.asarray(jax.device_get(v))
        need(all(np.isfinite(v).all() for v in arrays.values()),'B2_PROBE_RESET_NONFINITE')
        need(np.all(np.asarray(init.info['steps'])==0) and np.all(np.asarray(init.info['truncation'])==0)
             and np.all(np.asarray(init.info['terrain_recovery_tick'])==0),'B2_PROBE_WRAPPED_CLOCK_RESET')
        need(np.all(np.asarray(init.metrics['terrain_valid'])==1) and
             np.array_equal(np.bincount(np.asarray(init.info['terrain_seed_index']),minlength=4),np.full(4,n//4)),
             'B2_PROBE_RESET')
        need(np.array_equal(np.asarray(init.info['terrain_b2_anchor']),np.asarray(init.data.ctrl)),
             'B2_PROBE_ANCHOR')
        def choose(mask,a,b):
            return jax.tree_util.tree_map(lambda x,y:jp.where(mask.reshape(mask.shape+(1,)*(x.ndim-1)),x,y),a,b)
        def scan(shared,anchored):
            # Both invocations receive the same immutable reset pytree. Only this
            # explicit probe flag differs; there is no second reset or model.
            state=shared.replace(info={**shared.info,
                'terrain_b2_probe_anchored':jp.full((n,),anchored,jp.bool_)})
            witness=b2_probe_initial_arrays(state)
            ends=jax.vmap(env._progressive_target)
            lo=ends(state,-jp.ones((n,29),jp.float32));hi=ends(state,jp.ones((n,29),jp.float32))
            def body(carry,_):
                before,live=carry;safe=choose(live,before,state)
                action,_=policy(safe.obs,jax.random.PRNGKey(0))
                after=task.step(safe,action);m=after.metrics
                valid=(m['terrain_valid']==1)&(m['getup_command_protocol_fault']==0)&jp.all(jp.isfinite(action),axis=-1)
                row=dict(live=live,valid=valid,done=after.done,fatal=m['getup_fatal'],stabilized=m['getup_stabilized'],
                    qpos=after.data.qpos,qvel=after.data.qvel,ctrl=after.data.ctrl,force=after.data.actuator_force,
                    action=action,height=m['terrain_height'],up=m['getup_up_alignment'],
                    clock=after.info['steps'],truncation=after.info['truncation'],
                    mapping_enabled=after.info['terrain_b2_probe_anchored'],
                    feet=jp.stack((m['terrain_left_normal_n'],m['terrain_right_normal_n']),axis=-1),
                    shins=jp.stack((m['terrain_left_shin_n'],m['terrain_right_shin_n']),axis=-1),
                    bw=m['terrain_bodyweight_n'],joint_excess=m['terrain_joint_excess'],ctrl_excess=m['terrain_ctrl_excess'])
                if plan.get('b3_support'):
                    row.update(other_ground=m['terrain_other_ground_n'],other_active=m['terrain_other_ground_active'])
                return (choose(live&valid,after,before),live&valid&(after.done==0)),row
            history=jax.lax.scan(body,(state,jp.ones(n,jp.bool_)),None,length=horizon)[1]
            return dict(**history,**witness,lower=lo,upper=hi)
        run=jax.jit(scan)
        for label in ('legacy','anchored'):
            out=jax.device_get(run(init,jp.asarray(label=='anchored',jp.bool_)))
            for k,v in out.items():arrays[label+'_'+k]=np.asarray(v)
            completed.append(label)
            b2_verify_probe_clock(np,out['live'],out['clock'],out['truncation'],horizon,n)
        pin=save_trace()
        shared=b2_verify_shared_probe(np,arrays,c)
        if plan.get('b3_support'):b3_verify_probe_bank(np,arrays,bank)
        out=(b3_probe_report(np,arrays,c,plan['b3_contract']) if plan.get('b3_support')
             else b2_probe_report(np,arrays,c))
        out['joint_attribution']=b2_joint_attribution(np,arrays,ranges)
        out.update(trace=pin,reset_model='one exact admitted model and reset, no domain randomization',
            zero_sgd=True,wrapped_clock='Brax EpisodeWrapper/VmapWrapper; horizon+1; action_repeat=1',
            wrapped_clock_verified=True,**shared)
        record(slot/'b2_probe.json',out)
    except Exception as exc:
        # Persist the real reset and any completed arm before failing closed.
        if pin is None and arrays:pin=save_trace()
        record(slot/'b2_probe.json',dict(accepted=False,completed_arms=completed,trace=pin,
            error=type(exc).__name__+': '+str(exc),zero_sgd=True))
        raise
    finally:
        jax.clear_caches()
    return out


def b2_admission(api,slot,plan):
    binding=retained_b2_screening(plan,destination=slot)
    dev=slot/'selection'
    selected=binding['selected']
    pair=load_recovery_parent(api,plan,row=selected['row'],slot=selected['slot'])
    record(slot/'b2_screening_retained.json',binding)
    print('B2_SCREENING_REUSED',selected['label'],flush=True)
    probe=b2_reachability_probe(api,slot,plan,pair)
    admission=dict(accepted=probe['accepted'],selected=selected,selection=receipt(dev/'evaluation.json'),
        selection_report=receipt(slot/'b2_selection.json'),probe=receipt(slot/'b2_probe.json'),zero_sgd=True,
        retained_screening=receipt(slot/'b2_screening_retained.json'),new_screening_controls=0)
    record(slot/'b2_admission.json',admission)
    need(admission['accepted'],'B2_REACHABILITY_NOT_DEMONSTRATED')
    row=selected['row']
    return dict(plan,recovery_parent=row,recovery_parent_slot=selected['slot'],
        history_steps=row['historical_steps']+row['steps'])


def cp3_bank_bounds(constraint,pd):
    import numpy as np
    raw=json.dumps({k:v for k,v in pd.items() if k!='model_sha256'},sort_keys=True,separators=(',',':')).encode()
    need(sha(raw)==pd['model_sha256']==tr.CP3_PD_SHA,'CP3_MODEL_PIN')
    correction=pd['redesign_correction']
    need(constraint['joint_names'][7]==correction['joint']=='right_hip_roll_joint','CP3_HIP_ABI')
    bounds=[]
    for key,index,new in [('jnt_range',8,'new_joint_range'),('actuator_ctrlrange',7,'new_ctrl_range')]:
        arr=np.array(constraint['cpu'][key],np.float64,copy=True)
        arr[index]=correction[new]
        need(sha(arr.tobytes())==pd['array_pins'][key]['sha256'],'CP3_'+key)
        bounds.append(arr[-29:].astype(np.float32))
    return bounds


def b3_bank_margins(bank,names,joint,ctrl,target_margin):
    """Check retained coordinates against the destination model without clipping."""
    import numpy as np
    need(len(names)==len(set(names))==29 and joint.shape==ctrl.shape==(29,2),'B3_DEST_ABI')
    lo=np.maximum(joint[:,0],ctrl[:,0])
    hi=np.minimum(joint[:,1],ctrl[:,1])
    need(np.isfinite([lo,hi]).all() and np.all(lo<hi) and target_margin>=.05,'B3_DEST_RANGE')
    rows=[dict(index=i,violations=[]) for i in range(4)]
    for key,width in (('qvel',35),('qpos',36),('ctrl',29)):
        a=bank[key]
        need(a.shape==(4,width) and np.isfinite(a).all(),'B3_DEST_'+key)
        if key=='qvel':continue
        values=a[:,-29:]
        margins=np.minimum(values-lo,hi-values)
        required=target_margin if key=='ctrl' else .05
        for i,row in enumerate(rows):
            row[key+'_margin_rad']=float(margins[i].min())
            for j in np.flatnonzero(margins[i]<required-1e-6):
                row['violations'].append(dict(field=key,joint=names[j],value=float(values[i,j]),
                    bounds=[float(lo[j]),float(hi[j])],required_rad=required,margin_rad=float(margins[i,j])))
    return rows


def b3_read_bank(slot,plan,name,pin,*,cp3_pd=None):
    import numpy as np
    need(name in ('bridge_train.json','bridge_eval.json'),'B3_BANK_NAME')
    x=json.loads(read_pinned(slot/name,pin))
    c=plan['b3_contract']
    need(x['seed']==c['bank_seeds'][int(name=='bridge_eval.json')] and
         x['model_sha256']==(tr.CP3_PD_SHA if cp3_pd is not None else RECOVERY_PRIOR_MODEL) and x['physical_settle'] is True and
         x['posture']==['kneel']*4 and x['bridge_side']==[0,1,0,1] and
         len(x['contact_witnesses'])==4,'B3_BANK_SCHEMA')
    for k,n in (('qpos',36),('qvel',35),('ctrl',29)):
        x[k]=np.asarray(x[k],np.float32)
        need(x[k].shape==(4,n) and np.isfinite(x[k]).all(),'B3_BANK_ARRAY')
    constraint=json.loads(read_pinned(Path(plan['b2_prior']['slot'])/'b_constraint_review.json',
                                     plan['b2_r3_evidence']['constraint_pin']))
    ranges=np.asarray(constraint['mjx']['jnt_range'][1:],np.float32)
    ctrl_range=np.asarray(constraint['mjx']['actuator_ctrlrange'],np.float32)
    if cp3_pd is not None:
        ranges,ctrl_range=cp3_bank_bounds(constraint,cp3_pd)
        margins=b3_bank_margins(x,constraint['joint_names'],ranges,ctrl_range,c['bank_static_target_margin_rad'])
        need(not any(row['violations'] for row in margins),'CP3_BANK_MARGIN')
    lo=np.maximum(ranges[:,0],ctrl_range[:,0]);hi=np.minimum(ranges[:,1],ctrl_range[:,1])
    need(ranges.shape==ctrl_range.shape==(29,2) and np.all(lo<hi) and
         np.all(x['qpos'][:,7:]>=lo+.05-1e-6) and np.all(x['qpos'][:,7:]<=hi-.05+1e-6) and
         np.all(x['ctrl']>=lo+.05-1e-6) and np.all(x['ctrl']<=hi-.05+1e-6),'B3_BANK_ACTUAL_MARGIN')
    for i,w in enumerate(x['contact_witnesses']):
        bw=w['bodyweight_n']
        for key,size in (('static_initial_root_wrench',6),('static_root_wrench',6),
                         ('static_inverse_loads_n',3),('static_forward_qacc_root',6),
                         ('static_seed_qpos',36),('static_seed_ctrl',29),
                         ('settled_qpos',36),('settled_qvel',35),('settled_ctrl',29)):
            a=np.asarray(w[key])
            need(a.shape==(size,) and np.isfinite(a).all(),'B3_STATIC_WITNESS_'+key)
        need(np.array_equal(np.asarray(w['settled_qpos'],np.float32)[2:],x['qpos'][i,2:]) and
             np.array_equal(np.asarray(w['settled_qvel'],np.float32),x['qvel'][i]) and
             np.array_equal(np.asarray(w['settled_ctrl'],np.float32),x['ctrl'][i]) and
             np.array_equal(np.asarray(w['static_seed_ctrl'],np.float32),x['ctrl'][i]) and
             np.array_equal(np.asarray(w['static_seed_ctrl']),np.asarray(w['settled_ctrl'])),
             'B3_STATIC_SETTLED_BINDING')
        vv=np.asarray(w['settled_qvel'])
        need(abs(float(np.linalg.norm(vv[:6]))-w['root_speed'])<=1e-9 and
             abs(float(np.max(np.abs(vv[6:])))-w['max_joint_speed'])<=1e-9,
             'B3_STATIC_SPEED_READBACK')
        sq=np.asarray(w['static_seed_qpos'][7:]);sc=np.asarray(w['static_seed_ctrl'])
        need(abs(float(np.min(np.minimum(sq-lo,hi-sq)))-w['static_seed_position_margin'])<=1e-6 and
             abs(float(np.min(np.minimum(sc-lo,hi-sc)))-w['static_seed_control_margin'])<=1e-6,
             'B3_STATIC_SEED_MARGIN_READBACK')
        need(w['accepted'] is True and w['posture']=='bridge' and
             0<=w['attempt']<c['bank_attempt_cap'] and w['attempt']%2==i%2 and
             w['requested_side']==w['measured_side']==i%2 and
             1<=w['fk_nfev']<=c['bank_fk_max_nfev'] and
             np.isfinite([w['fk_cost'],w['fk_support_height_delta_m'],w['fk_com_error_m'],
                 w['fk_foot_up'],w['fk_estimated_pelvis_z'],w['initial_margin_rad'],
                 w['position_margin_rad'],w['control_margin_rad']]).all() and
             w['initial_margin_rad']>=.05-1e-6 and
             1<=w['static_nfev']<=c['bank_static_max_nfev'] and
             w['static_nfev']<=w['static_calls']<=17*c['bank_static_max_nfev']+2 and
             np.isfinite([w['static_initial_cost'],w['static_cost'],w['static_joint_torque_error_max'],
                 w['static_forward_qacc_joint_max'],w['static_seed_position_margin'],
                 w['static_seed_control_margin']]).all() and
             w['static_cost']<=w['static_initial_cost']+1e-6 and
             w['static_seed_position_margin']>=.05-1e-6 and
             w['static_seed_control_margin']>=c['bank_static_target_margin_rad']-1e-6 and
             0<=w['position_margin_joint']<29 and 0<=w['control_margin_joint']<29 and
             abs(w['min_target_position_margin_rad']-min(w['position_margin_rad'],w['control_margin_rad']))<=1e-12 and
             abs(w['position_margin_rad']-float(np.min(np.minimum(x['qpos'][i,7:]-lo,hi-x['qpos'][i,7:]))))<=1e-6 and
             abs(w['control_margin_rad']-float(np.min(np.minimum(x['ctrl'][i]-lo,hi-x['ctrl'][i]))))<=1e-6 and
             np.isfinite(bw) and bw>0 and
             int(tr.b3_bridge_side(np,np.asarray(w['foot_normal_n']),np.asarray(w['shin_normal_n']),bw))==i%2 and
             .20<=w['pelvis_z']<.55 and w['up']>=.70 and w['normal_n']>.5*bw and
             not w['other_ground_active'] and w['other_ground_n']<=.01*bw and
             w['min_dist']>=-.08 and w['min_forbidden_gap_m']>.005 and
             w['root_speed']<=.5 and w['max_joint_speed']<=2. and
             w['min_target_position_margin_rad']>=.05,'B3_BANK_PHYSICAL_WITNESS')
    return x


def b3_check_bank_overlap(np,plan,train,held):
    # Disjoint byte-level physical starts, including both historical banks.
    train_q=np.concatenate((read_bank(plan,'train_bank.json')['qpos'],
                            b_bank(plan,'kneel_train.json')['qpos'],train['qpos']))
    held_q=np.concatenate((read_bank(plan,'eval_bank.json')['qpos'],
                           b_bank(plan,'kneel_eval.json')['qpos'],held['qpos']))
    need(len({v.tobytes() for v in train_q})==len(train_q) and
         len({v.tobytes() for v in held_q})==len(held_q) and
         not any(np.array_equal(a,b) for a in train_q for b in held_q),'B3_BANK_OVERLAP')


def b3_native_bridge_loads(np,metrics,ids):
    ids=np.asarray(ids)
    bw=np.asarray(metrics['terrain_bodyweight_n'])
    feet=np.stack((metrics['terrain_left_normal_n'],metrics['terrain_right_normal_n']),axis=-1)
    shins=np.stack((metrics['terrain_left_shin_n'],metrics['terrain_right_shin_n']),axis=-1)
    need(ids.shape==bw.shape and feet.shape==shins.shape==ids.shape+(2,) and
         np.all((ids>=0)&(ids<4)) and np.isfinite(bw).all() and np.all(bw>0) and
         np.isfinite(feet).all() and np.isfinite(shins).all() and
         np.all(feet>=0) and np.all(shins>=0) and
         all(int(tr.b3_bridge_side(np,f,k,b))==int(i)%2 for f,k,b,i in zip(feet,shins,bw,ids)) and
         np.all(np.asarray(metrics['terrain_ground_normal_n'])>.5*bw) and
         np.all(np.asarray(metrics['terrain_other_ground_n'])<=.01*bw) and
         np.all(np.asarray(metrics['terrain_other_ground_active'])==0),'B3_NATIVE_BRIDGE_LOADS')


def b3_verify_probe_bank(np,arrays,bank):
    ids=np.asarray(arrays['reset_initial_seed_index'])
    need(np.all((ids>=0)&(ids<4)) and
         np.allclose(arrays['reset_initial_qpos'][:,2:],bank['qpos'][ids,2:],rtol=0.,atol=1e-6) and
         np.allclose(arrays['reset_initial_qvel'],bank['qvel'][ids],rtol=0.,atol=1e-6) and
         np.allclose(arrays['reset_initial_ctrl'],bank['ctrl'][ids],rtol=0.,atol=1e-6),
         'B3_PROBE_BANK_BINDING')


def b3_probe_report(np,arrays,probe_contract,contract):
    """New bridge admission, not a changed B2 historical score."""
    historical=b2_probe_report(np,arrays,probe_contract)
    metrics={k[len('reset_initial_metric__'):]:v for k,v in arrays.items()
             if k.startswith('reset_initial_metric__')}
    b3_native_bridge_loads(np,metrics,arrays['reset_initial_seed_index'])
    coverage={}
    for label in ('legacy','anchored'):
        get=lambda k:np.asarray(arrays[label+'_'+k])
        live=get('live').astype(bool);valid=get('valid').astype(bool)
        bw=get('bw');feet=get('feet');shins=get('shins');other=get('other_ground');active=get('other_active')
        need(bw.shape==other.shape==active.shape==live.shape and
             feet.shape==shins.shape==live.shape+(2,) and
             all(np.isfinite(x[live]).all() for x in (bw,feet,shins,other,active)) and
             np.all(bw[live]>0) and np.all(feet[live]>=0) and np.all(shins[live]>=0) and
             np.all(other[live]>=0) and np.all(np.isin(active[live],(0,1))),'B3_SUPPORT_WITNESS')
        support=(np.sum(feet+shins,axis=-1)>=contract['minimum_support_bw']*bw)&(other<=.01*bw)&(active==0)
        coverage[label]=float(np.mean(live&valid&support))
    old=historical['gates'];a=historical['arms']['legacy'];b=historical['arms']['anchored']
    tol=contract['comparison_tolerance']
    gates={k:bool(old.get(k,False)) for k in
           ('valid_both','initial_continuity','no_worse_terminal','no_worse_excess','loaded_streak')}
    gates['support_retention']=coverage['anchored']>=contract['minimum_support_coverage'] and coverage['anchored']+tol>=coverage['legacy']
    gates['height_retention']=bool(a['fixed_window_height_m'] is not None and b['fixed_window_height_m'] is not None and
                                  b['fixed_window_height_m']+tol>=a['fixed_window_height_m'])
    return dict(arms=historical['arms'],matched_initial_state=historical['matched_initial_state'],
        b2_historical_scorer_on_bridge=old,support_coverage=coverage,gates=gates,
        accepted=all(gates.values()),scope='development bridge admission only')


def b3_admission(api,slot,plan):
    np=api['np']
    selected=plan['b2_retained_screening']['selected']
    pair=load_recovery_parent(api,plan,row=selected['row'],slot=selected['slot'])
    # Reuse the two physical banks admitted by R3. Exact pins were verified
    # when the new plan was generated and again in plan_for_digest.
    retained=plan['b3_retained_banks']
    prior=Path(retained['slot'])
    pins={}
    for name in ('bridge_train.json','bridge_eval.json'):
        raw=read_pinned(prior/name,retained['banks'][name])
        pins[name]=write(slot/name,raw)
        need(pins[name]==retained['banks'][name],'B3_RETAINED_BANK_COPY')
    print('B3_RETAINED_PHYSICAL_BANKS 8/8; new CPU bank attempts 0',flush=True)
    train=b3_read_bank(slot,plan,'bridge_train.json',pins['bridge_train.json'])
    held=b3_read_bank(slot,plan,'bridge_eval.json',pins['bridge_eval.json'])
    b3_check_bank_overlap(np,plan,train,held)
    probe=b2_reachability_probe(api,slot,plan,pair,bank=train)
    admission=dict(accepted=probe['accepted'],selected=selected,banks=pins,
        retained_banks=retained,new_bank_attempts=0,
        probe=receipt(slot/'b2_probe.json'),retained_r4=plan['b3_r4_evidence'],
        new_screening_controls=0,zero_sgd=True)
    record(slot/'b3_admission.json',admission)
    need(admission['accepted'],'B3_SUPPORT_TRANSFER_NOT_DEMONSTRATED')
    return plan


def b4_admission(api,slot,plan):
    """Reuse authenticated R5 controls; the existing mixed native smoke is still mandatory."""
    np=api['np']
    retained=plan['b3_retained_banks'];prior=Path(retained['slot'])
    evidence=plan['b4_r5_probe_evidence'];r5=Path(evidence['slot'])
    pins={}
    for name,pin in retained['banks'].items():
        pins[name]=write(slot/name,read_pinned(prior/name,pin))
        need(pins[name]==pin,'B4_RETAINED_BANK_COPY')
    train=b3_read_bank(slot,plan,'bridge_train.json',pins['bridge_train.json'])
    held=b3_read_bank(slot,plan,'bridge_eval.json',pins['bridge_eval.json'])
    b3_check_bank_overlap(np,plan,train,held)
    for name in ('b2_probe.json','b2_probe.npz'):
        pin=evidence['pins'][name]
        need(write(slot/name,read_pinned(r5/name,pin))==pin,'B4_RETAINED_PROBE_COPY')
    probe=json.loads(read_pinned(slot/'b2_probe.json',evidence['pins']['b2_probe.json']))
    b4_verify_probe_readback(np,slot,plan,probe,train)
    decision=b4_exploratory_report(probe,plan['b4_contract'])
    admission=dict(**decision,selected=plan['b2_retained_screening']['selected'],banks=pins,
        retained_banks=retained,retained_r5=evidence,probe=evidence['pins']['b2_probe.json'],
        new_bank_attempts=0,new_probe_controls=0,new_screening_controls=0,zero_sgd=True)
    record(slot/'b4_admission.json',admission)
    need(admission['accepted'],'B4_EXPLORATORY_ADMISSION')
    print('B4_EXPLORATORY_ADMISSION PASS; R5 remains STOP; new bank/probe controls 0; mixed smoke required',flush=True)
    return plan


def b_constraint_review(api,slot,env,plan):
    """Inspect the admitted compiled model, not a new hardware force cap."""
    import mujoco
    np=api['np'];m=env.mj_model;x=env.mjx_model
    names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(1,m.njnt)]
    need(m.njnt==30 and m.nu==29 and np.array_equal(m.jnt_qposadr[1:],np.arange(7,36)) and
         np.array_equal(m.actuator_trnid[:,0],np.arange(1,30)) and
         np.all(m.actuator_trntype==int(mujoco.mjtTrn.mjTRN_JOINT)),'B_JOINT_ACTUATOR_ABI')
    need(np.all(m.jnt_limited[1:]) and not (int(m.opt.disableflags)&int(mujoco.mjtDisableBit.mjDSBL_LIMIT)) and
         not (int(m.opt.disableflags)&int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)),'B_JOINT_LIMIT_DISABLED')
    arrays=('jnt_range','jnt_limited','jnt_margin','jnt_solref','jnt_solimp','jnt_actfrcrange',
            'jnt_actfrclimited','actuator_ctrlrange','actuator_ctrllimited','actuator_forcerange',
            'actuator_forcelimited','actuator_gear','actuator_gainprm','actuator_biasprm')
    cpu={k:np.asarray(getattr(m,k)).tolist() for k in arrays if hasattr(m,k)}
    native={k:np.asarray(getattr(x,k)).tolist() for k in arrays if hasattr(x,k)}
    for k in ('jnt_range','jnt_limited','actuator_ctrlrange','actuator_ctrllimited','actuator_forcelimited','actuator_forcerange'):
        actual=np.asarray(getattr(x,k));expected=np.asarray(getattr(m,k)).astype(actual.dtype)
        need(np.array_equal(actual,expected),'B_NATIVE_CONSTRAINT_'+k)
    if plan.get('redesign_b2') or plan.get('cp3_pd'):
        attribution=None
    else:
        prior=json.loads(read_pinned(Path(plan['b_retained']['slot'])/'evaluation.json',
                                     plan['b_retained']['pins']['evaluation.json']))
        kneel=[r for r in prior['rows'] if r['mode']=='kneel']
        ext=np.asarray([r['joint_extrema'] for r in kneel],np.float64)
        need(ext.shape==(16,5,29) and np.isfinite(ext).all(),'B_A5_JOINT_EXTREMA')
        lo=m.jnt_range[1:,0];hi=m.jnt_range[1:,1]
        e=np.maximum(np.maximum(lo+ext[:,2,:],ext[:,3,:]-hi),0.)
        # CPU joint ranges are the nominal reference; this is attribution of
        # saved extrema, not a substep constraint/force verification.
        attribution=[dict(joint=name,max_saved_position_excess_rad=float(e[:,i].max()),
                          peak_saved_actuator_force=float(ext[:,4,i].max()))
                     for i,name in enumerate(names)]
    report=dict(schema='IARL_V1_B_CONSTRAINT_REVIEW_1',model_sha256=env._recovery_contact_receipt['model_sha256'],
        joint_names=names,cpu=cpu,mjx=native,solver=dict(**{k:float(getattr(m.opt,k)) for k in
            ('timestep','tolerance','ls_tolerance','iterations','ls_iterations','solver','integrator','disableflags','enableflags')}),
        joint_limits_enabled=True,actuator_force_limited_count=int(np.sum(m.actuator_forcelimited)),
        joint_force_limited_count=(int(np.sum(m.jnt_actfrclimited[1:])) if hasattr(m,'jnt_actfrclimited') else None),
        joint_force_limit_mjx_fields_present=all(hasattr(x,k) for k in ('jnt_actfrclimited','jnt_actfrcrange')),
        a5_kneel_extrema=attribution if not plan.get('redesign_b1') else None,force_safety_certified=False,physics_changed=bool(plan.get('redesign_b1') and not plan.get('redesign_b2')),historical_extrema_scope='old model only' if plan.get('redesign_b1') or plan.get('cp3_pd') else 'same model')
    record(slot/'b_constraint_review.json',report)


def b_native_smoke(api,slot,plan,make_env,parent,generated,*,cp3_banks=None):
    """One short in-worker mixed AutoReset check; no optimizer."""
    jax,jp,np=api['jax'],api['jp'],api['np']
    if cp3_banks is not None:
        n=8
        env=make_env(evaluation=(0.,.2),recovery_mode='kneel',bounded_nominal=True)
        from .stage_b_consolidated import balanced_keys
        keys=balanced_keys(jax,plan['eval_seed'],size=n)
        wrapped=recovery_autoreset(api,api['wrapper'].wrap_for_brax_training(env,episode_length=2,action_repeat=1))
    else:
        env=make_env(bounded_nominal=True,training_lifecycle=bool(plan.get('b_consolidated_failure') or plan.get('redesign_a5_retry') or plan.get('redesign_r4_reward') or plan.get('cp3_transfer')))
        b_constraint_review(api,slot,env,plan)
        n=plan['b_smoke']['lanes']
        keys=jax.random.split(jax.random.PRNGKey(plan['train_seed']+1),n)
        mk=jax.random.split(jax.random.PRNGKey(plan['train_seed']+2),n)
        rand=tr.slope_randomizer(jax,jp,api['registry'].get_domain_randomizer(api['ENV']),
                                 env._floor_geom_id,recovery=True,cp3_pd=plan.get('cp3_pd'))
        wrapped=training_wrapper(api,plan,env,episode_length=2,action_repeat=1,
                                 randomization_fn=functools.partial(rand,rng=mk))
    # Exercise the same Brax metric accumulator that the initial PPO evaluation uses.
    from brax.envs.wrappers.training import EvalWrapper
    wrapped=EvalWrapper(wrapped)
    init=jax.jit(wrapped.reset)(keys);jax.block_until_ready(init)
    seeded=np.asarray(init.info['terrain_seeded_start'])
    kneel=np.asarray(init.info['terrain_b_kneel'])
    bridge_counts={}
    if cp3_banks is not None:
        import io
        arrays={'reset_'+k:np.asarray(v) for k,v in b2_probe_initial_arrays(init).items()}
        stream=io.BytesIO()
        np.savez_compressed(stream,**arrays)
        write(slot/'reset.npz',stream.getvalue())
        ix=arrays['reset_initial_seed_index']
        need(np.all(arrays['reset_initial_metric__terrain_valid']==1) and
             np.all(arrays['reset_initial_metric__terrain_min_plane_dist']>=-plan['reset_penetration_limit_m']) and
             np.array_equal(ix,np.arange(n)) and np.all(seeded&kneel) and
             np.all(np.asarray(init.info['terrain_b3_bridge'])) and
             np.all(np.asarray(init.info['terrain_recovery']['curriculum'])) and
             all(np.isfinite(v).all() for v in arrays.values()),'CP3_RESET')
        for split,bank in enumerate(cp3_banks):
            part={k:v[4*split:4*split+4] for k,v in arrays.items() if k in
                  ('reset_initial_qpos','reset_initial_qvel','reset_initial_ctrl','reset_initial_seed_index')}
            part['reset_initial_seed_index']=part['reset_initial_seed_index']-4*split
            b3_verify_probe_bank(np,part,bank)
        b3_native_bridge_loads(np,init.metrics,ix%4)
        need(all(np.all(np.asarray(init.metrics[k])<=1e-6) for k in
                 ('terrain_ctrl_excess','terrain_joint_excess')),'CP3_RESET_LIMITS')
    else:
        if plan.get('cp3_pd'):
            ix=np.asarray(init.info['terrain_seed_index'])
            bridge=np.asarray(init.info['terrain_b3_bridge'])
            offset=16 if plan.get('cp3_transfer') else 0
            need(np.array_equal(bridge,seeded&(ix>=offset)) and np.array_equal(kneel,bridge)
                 and set(ix[bridge].tolist())==set(range(offset,offset+4)) and np.any(~seeded)
                 and np.all(np.asarray(init.info['terrain_recovery']['curriculum'])==seeded),'CP3_MIXED_RESET')
            if offset:
                need(all(np.any((ix>=k)&(ix<k+4)) for k in range(0,16,4)),'TRANSFER_SMOKE_STRATA')
            loads={k:np.asarray(v)[bridge] for k,v in init.metrics.items() if k.startswith('terrain_')}
            b3_native_bridge_loads(np,loads,ix[bridge]-offset)
            bridge_counts=dict(bridge=int(bridge.sum()),per_pose=np.bincount(ix[seeded],minlength=offset+4).tolist())
        elif plan.get('b3_support'):
            ix=np.asarray(init.info['terrain_seed_index'])
            bridge=np.asarray(init.info['terrain_b3_bridge'])
            if plan.get('redesign_b1'):
                need(not np.any(kneel|bridge) and np.any(seeded&(ix<4)) and np.any(seeded&(ix>=4)),'REDESIGN_B1_RESET_STRATA')
            else:need(np.array_equal(bridge,kneel&(ix>=8)) and
                 np.any(bridge&(ix%2==0)) and np.any(bridge&(ix%2==1)) and
                 np.any(kneel&~bridge),'B3_MIXED_RESET_STRATA')
            if plan.get('b_consolidated'):
                deep=seeded&~kneel&(ix>=(4 if plan.get('redesign_b1') else 12))
                need(bool(np.any(deep))==bool(plan.get('b_consolidated_deep') or plan.get('redesign_b1')) and np.any(seeded&~kneel&(ix<4)),'B_CONSOLIDATED_SMOKE_STRATA')
                bridge_counts['deep_crouch']=int(deep.sum())
                bridge_counts['original_crouch']=int((seeded&~kneel&(ix<4)).sum())
                if plan.get('redesign_b2'):
                    bridge_counts.update(asymmetric=int((seeded&(ix>=8)).sum()),near_crouch=int((seeded&(ix>=4)&(ix<8)).sum()),asymmetric_left=int((seeded&(ix>=8)&(ix<12)).sum()),asymmetric_right=int((seeded&(ix>=12)).sum()))
                    need(all(bridge_counts[k]>0 for k in ('asymmetric_left','asymmetric_right','near_crouch','original_crouch')),'B2_SMOKE_STRATA')
                    left=np.asarray(init.metrics['terrain_left_normal_n']);right=np.asarray(init.metrics['terrain_right_normal_n']);bw=np.asarray(init.metrics['terrain_bodyweight_n']);lmask=seeded&(ix>=8)&(ix<12);rmask=seeded&(ix>=12);fraction=left/np.maximum(left+right,1e-9)
                    record(slot/'b2_smoke_loads.json',dict(seed_index=ix.tolist(),left_bw=(left/bw).tolist(),right_bw=(right/bw).tolist(),left_fraction=fraction.tolist()))
                    need(np.all(fraction[lmask]>.55) and np.all(fraction[rmask]<.45) and np.all((np.minimum(left,right)/bw)[lmask|rmask]>=.05),'B2_RANDOMIZED_LOAD_SIDE')
            bridge_counts.update(bridge=int(bridge.sum()),bilateral=int((kneel&~bridge).sum()),
                               bridge_left=int((bridge&(ix%2==0)).sum()),bridge_right=int((bridge&(ix%2==1)).sum()))
        if not plan.get('cp3_pd'):
            need((np.any(kneel) or plan.get('redesign_b1')) and np.any(seeded&~kneel) and np.any(~seeded) and
                 np.all(np.asarray(init.info['terrain_recovery']['curriculum'])==seeded),'B_MIXED_RESET')
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    def one(state):
        action,_=policy(state.obs,jax.random.PRNGKey(0))
        return wrapped.step(state,action)
    def scan_two(state):
        def body(carry,_):
            next_state=one(carry)
            return next_state,next_state
        return jax.lax.scan(body,state,None,length=2)
    run=jax.jit(scan_two);after,history=run(init);jax.block_until_ready(after)
    mid=jax.tree_util.tree_map(lambda x:x[0],history)
    start_metrics=init.info['eval_metrics'].episode_metrics
    end_metrics=after.info['eval_metrics'].episode_metrics
    need(start_metrics.keys()==end_metrics.keys() and all(start_metrics[k].dtype==end_metrics[k].dtype
        and start_metrics[k].shape==end_metrics[k].shape for k in start_metrics),'B_EVAL_METRIC_CARRY')
    continuing=np.asarray(mid.done)==0;done=np.asarray(after.done)==1
    if cp3_banks is not None:
        trace={k:np.asarray(history.info[k]) for k in ('steps','truncation','terrain_valid',
               'getup_success','getup_functional_handoff','getup_command_protocol_fault','getup_fatal')}
        trace.update(done=np.asarray(history.done),reward=np.asarray(history.reward))
        trace.update({k:np.asarray(v) for k,v in history.metrics.items() if k.startswith('terrain_')})
        stream=io.BytesIO()
        np.savez_compressed(stream,**trace)
        write(slot/'controls.npz',stream.getvalue())
        need(np.all(continuing) and np.all(done) and np.all(trace['steps']==np.array([[1],[2]]))
             and np.all(trace['truncation']==np.array([[0],[1]])) and not np.any(trace['getup_fatal'])
             and all(np.isfinite(v).all() for v in trace.values()),'CP3_EPISODE_CLOCK')
        for key in ('terrain_joint_excess','terrain_ctrl_excess'):
            need(np.max(trace[key])<=1e-6,'CP3_'+key)
        for key in ('qvel','ctrl'):
            exact(jax,np,getattr(init.data,key),getattr(after.data,key),'CP3_AUTORESET_'+key)
        for key in ('terrain_seed_index','terrain_recovery_tick','terrain_seeded_start'):
            exact(jax,np,init.info[key],after.info[key],'CP3_AUTORESET_'+key)
    need(np.any(continuing&(seeded if plan.get('redesign_b1') else kneel)) and np.all(done[continuing]) and
         np.all(np.asarray(mid.info['terrain_valid'])==1) and np.all(np.asarray(after.info['terrain_valid'])==1) and
         not np.any(np.asarray(mid.info['getup_command_protocol_fault'])) and
         not np.any(np.asarray(after.info['getup_command_protocol_fault'])) and
         not np.any(np.asarray(after.info['getup_success'])) and
         not np.any(np.asarray(after.info['getup_functional_handoff'])),'B_MIXED_TERMINAL')
    def subset(tree):return jax.tree_util.tree_map(lambda x:np.asarray(x)[done],tree)
    exact(jax,np,subset(init.data.qpos),subset(after.data.qpos),'B_AUTORESET_QPOS')
    exact(jax,np,subset(init.obs),subset(after.obs),'B_AUTORESET_OBS')
    for k in ('terrain_recovery','terrain_a3_gait','terrain_a5_window','terrain_b_kneel','terrain_b_potential','terrain_desired_command','command')+(('terrain_b2_anchor',) if plan.get('b2_mapping') else ())+(('terrain_b3_bridge',) if plan.get('b3_support') else ()):
        exact(jax,np,subset(init.info[k]),subset(after.info[k]),'B_AUTORESET_'+k)
    if plan.get('cp3_transfer'):
        exact(jax,np,subset(init.info['terrain_transfer_credit']),subset(after.info['terrain_transfer_credit']),
              'TRANSFER_AUTORESET_CREDIT')
    if plan.get('b_consolidated'):
        for k in ('terrain_bcl_loss_streak','terrain_bcl_loss_seen','terrain_bcl_stall_streak','terrain_bcl_stall_bottom'):
            exact(jax,np,subset(init.info[k]),subset(after.info[k]),'B_AUTORESET_'+k)
        for z in (mid,after):
            for g,control in (('bridge','b3_bridge_control'),('kneel','b3_bilateral_control')):
                vals=[np.asarray(z.info['getup_bcl_'+g+'_'+k]) for k in ('before_loss_supported','before_loss_other','after_loss')]
                need(np.array_equal(sum(vals),np.asarray(z.info['getup_'+control])),'B_OPPORTUNITY_SMOKE_CONSERVATION')
    need(not np.array_equal(np.asarray(init.info['rng']),np.asarray(after.info['rng'])),'B_AUTORESET_RNG')
    if cp3_banks is not None:
        record(slot/'b_smoke.json',dict(schema='CP3_FROZEN_BRIDGE_LIFECYCLE_1',lanes=n,controls=2*n,
            verified_autoresets=int(done.sum()),reset=receipt(slot/'reset.npz'),controls_trace=receipt(slot/'controls.npz'),
            new_training_steps=0,optimizer_updates=0))
        return
    record(slot/'b_smoke.json',dict(schema='IARL_V1_B_MIXED_SMOKE_1',lanes=n,controls=2*n,
        kneel=int(kneel.sum()),crouch=int((seeded&~kneel).sum()),nominal=int((~seeded).sum()),
        mixed_autoreset_verified=True,evalwrapper_scan_verified=True,**bridge_counts,
        eval_metric_count=len(start_metrics),projected_ppo_sha256=sha(generated.encode()),
        optimizer_updates=0,new_training_steps=0,constraints=receipt(slot/'b_constraint_review.json')))
    del run,wrapped,env,init,mid,after,history,start_metrics,end_metrics
    jax.clear_caches()


def humanup_training_projection(generated):
    """Passive horizon counters and rejection of nonfinite actual PPO state.

    The admitted collector, policy loss, PPO update and reward are unchanged.
    Check the returned optimizer/params and all minibatch metrics before
    permitting any subsequent rollout. No separate speculative native pass.
    """
    # Check the actual first shuffled minibatch, before its first Adam
    # update. Reuse identical loss, normalizer, parameters and RNG; only
    # one duplicate backward pass and no extra physics/optimizer steps.
    anchor='    (_, metrics), params, optimizer_state = gradient_update_fn(\n'
    gradient_gate="""    hu_adam = [v for v in jax.tree_util.tree_leaves(optimizer_state,
        is_leaf=lambda v:isinstance(v,optax.ScaleByAdamState))
        if isinstance(v,optax.ScaleByAdamState)]
    assert len(hu_adam)==1
    def hu_admit(p):
      (hu_loss, hu_loss_metrics), hu_grad = jax.value_and_grad(loss_fn,has_aux=True)(
          p,normalizer_params,data,key_loss)
      hu_actor=optax.global_norm(hu_grad.policy)
      hu_critic=optax.global_norm(hu_grad.value)
      hu_ok=jnp.isfinite(hu_loss)&jnp.isfinite(hu_actor)&jnp.isfinite(hu_critic)&(hu_actor>0)&(hu_critic>0)
      for leaf in jax.tree_util.tree_leaves((hu_grad,hu_loss_metrics)):
        hu_ok=hu_ok&jnp.all(jnp.isfinite(leaf))
      def hu_report(ok,actor,critic):
        print('HUMANUP_FIRST_GRADIENT',bool(ok),float(actor),float(critic),flush=True)
        if not bool(ok):
          raise RuntimeError('HUMANUP_FIRST_GRADIENT_REJECTED_ZERO_ADAM')
        return True
      verified=jax.experimental.io_callback(hu_report,jax.ShapeDtypeStruct((),jnp.bool_),
          hu_ok,hu_actor,hu_critic)
      return jax.tree_util.tree_map(lambda x:jnp.where(verified,x,jnp.zeros_like(x)),p)
    params=jax.lax.cond(hu_adam[0].count==0,hu_admit,lambda p:p,params)
"""
    generated=h.once(generated,anchor,gradient_gate+anchor)
    line='    return (new_training_state, state, new_key), metrics'
    replacement="""    hu = data.extras['state_extras']
    hu_phase = hu['getup_humanup_phase']
    metrics = {**metrics, 'humanup_phase_complete_rows': jnp.sum(hu_phase >= 1.),
        'humanup_phase_max': jnp.max(hu_phase),
        'humanup_timeout_rows': jnp.sum(hu['truncation']),
        'humanup_rows': jnp.sum(hu['terrain_valid'])}
    hu_ok = jnp.asarray(True)
    for hu_leaf in jax.tree_util.tree_leaves((new_training_state, metrics)):
      hu_ok = hu_ok & jnp.all(jnp.isfinite(hu_leaf))
    def hu_reject(flag):
      def fail(ok):
        if not bool(ok):
          raise RuntimeError('HUMANUP_NONFINITE_PPO_STATE_OR_LOSS')
        return True
      return jax.experimental.io_callback(fail,jax.ShapeDtypeStruct((),jnp.bool_),flag)
    hu_ok = jax.lax.cond(hu_ok, lambda flag: flag, hu_reject, hu_ok)
    new_training_state = jax.tree_util.tree_map(
        lambda x: jnp.where(hu_ok,x,jnp.zeros_like(x)),new_training_state)
"""
    generated=h.once(generated,line,replacement+line)
    compile(generated,'<HumanUP isolated PPO>','exec')
    return generated


def humanup_checkpoint_namespace(slot,parent,plan):
    """Check every future immutable output before any native PPO dispatch."""
    slot,parent=Path(slot),Path(parent)
    resume=plan.get('humanup_resume')
    retained=int(resume['checkpoint']['steps']) if resume else 0
    future=[i*plan['task']['steps_per_rollout'] for i in plan['checkpoint_rollouts']
            if i*plan['task']['steps_per_rollout']>retained]
    need(bool(future),'HUMANUP_CHECKPOINT_EMPTY')
    names=[pattern%step for step in future for pattern in (
        'policy_%09d.msgpack','fullstate_%09d.msgpack','checkpoint_%09d.json',
        'training_progress_%09d.json','humanup_learning_curve_%09d.json')]
    for name in names:
        path=slot/name
        need(path.resolve()!=parent.resolve() and not path.exists() and not path.is_symlink(),
             'HUMANUP_CHECKPOINT_NAMESPACE_'+name)
    for name in ('initial.json','training.json','worker_complete.json','terrain_brax_generated.py',
                 'humanup_learning_curve.json.next'):
        need(not (slot/name).exists() and not (slot/name).is_symlink(),
             'HUMANUP_CHECKPOINT_NAMESPACE_'+name)
    if not resume:
        for name in ('training_progress_000000000.json','humanup_learning_curve.json','warmstart.orbax'):
            need(not (slot/name).exists() and not (slot/name).is_symlink(),
                 'HUMANUP_CHECKPOINT_NAMESPACE_'+name)


def train_recovery(api,slot,plan):
    """Reuse the A3 PPO route for bounded Stage B; no second trainer."""
    recovery=True
    humanup=plan['schema']==HUMANUP_SCHEMA
    resume=plan.get('humanup_resume') if humanup else None
    resume_steps=2621440 if resume else 0
    if humanup:
        task=plan['task']
        rollouts=30 if resume else 20
        need(plan.get('humanup_owner_authorized') is True and
            task==dict(envs=8192,unroll=32,minibatch_lanes=1024,minibatches=8,epochs=5,
                steps_per_rollout=262144,updates_per_rollout=40,proposed_rollouts_per_stage=rollouts,
                proposed_steps_per_stage=rollouts*262144) and plan['episode_length']==500 and
            plan['training_eval_count']==5 and plan['training_resets_per_eval']==0 and
            plan['new_training_steps_cap']==5242880 and
            plan['checkpoint_rollouts']==list(range(5,rollouts+1,5)) and
            plan['expected_adam_updates']==40*rollouts,
            'HUMANUP_PPO_AUTHORITY')
        if resume:
            from .stage_b_contact import HUMANUP_FAILED_PPO_DIGEST
            need(resume['prior_plan_sha256']==HUMANUP_FAILED_PPO_DIGEST and
                resume['segment_controls_per_lane']==640 and resume['segment_steps']==5242880 and
                resume['segment_adam_updates']==800 and resume['collector_restart_count']==1 and
                not resume['exact_resume_supported'] and resume['discarded_steps']==1310720 and
                resume['discarded_adam_updates']==200 and
                [r['steps'] for r in resume['retained_checkpoints']]==[1310720,resume_steps] and
                [r['adam'] for r in resume['retained_checkpoints']]==[200,400] and
                resume['checkpoint']==resume['retained_checkpoints'][-1],
                'HUMANUP_RESUME_AUTHORITY')
            for row in resume['retained_checkpoints']:
                pin=resume['retained_receipts']['checkpoint_%09d.json'%row['steps']]
                need(json.loads(read_pinned(slot/('checkpoint_%09d.json'%row['steps']),pin))==row,
                     'HUMANUP_RESUME_CHECKPOINT_RECEIPT')
                for key in ('policy','fullstate'):
                    read_pinned(slot/row[key]['name'],row[key])
            read_pinned(slot/'humanup_learning_curve.json',resume['retained_receipts']['humanup_learning_curve.json'])
        humanup_checkpoint_namespace(slot,Path(plan['recovery_parent_slot'])/plan['recovery_parent']['policy']['name'],plan)
    if plan.get('redesign_b1'):
        if plan.get('redesign_b2_full_horizon'):
            task=plan['task']
            need(plan.get('redesign_owner_authorized') is True and plan.get('redesign_b2') and not plan.get('redesign_legacy_bank') and task['envs']==8192 and task['unroll']==32 and task['minibatch_lanes']==1024 and task['minibatches']==8 and task['epochs']==5 and task['steps_per_rollout']==262144 and task['updates_per_rollout']==40 and task['proposed_rollouts_per_stage']==20 and task['proposed_steps_per_stage']==5242880 and plan['new_training_steps_cap']==5242880 and plan['expected_adam_updates']==800 and plan['checkpoint_rollouts']==[5,10,15,20] and plan['training_eval_count']==5 and plan['training_resets_per_eval']==0,'REDESIGN_B2_FULL_HORIZON_AUTHORITY')
        else:
            need(plan.get('redesign_owner_authorized') is True and not plan.get('redesign_legacy_bank') and plan['task']['proposed_steps_per_stage']==1310720 and plan['checkpoint_rollouts']==[5],'REDESIGN_B1_AUTHORITY')
    api['original']=load_recovery_parent(api,plan)
    jax,jp,np,optax=api['jax'],api['jp'],api['np'],api['optax']
    serialization,networks,losses=api['serialization'],api['networks'],api['losses']
    wrapper,registry,ENV=api['wrapper'],api['registry'],api['ENV']
    ocp,paper,nets,original=api['ocp'],api['paper'],api['nets'],api['original']
    staged=slot/'warmstart.orbax'
    if not resume:
        orbax=ocp.PyTreeCheckpointer()
        orbax.save(str(staged),item=original)
        exact(jax,np,original,orbax.restore(str(staged),item=original),'ORIGINAL_ORBAX')
    generated=generated_ppo_source(api['raw'],api['add_fullstate_hooks'],recovery=recovery,
        resume_learning=not humanup,kneel_learning=not humanup,b3_support=plan.get('b3_support',False),consolidated=plan.get('b_consolidated',False),transfer=bool(plan.get('cp3_transfer')),humanup=humanup)
    if humanup:
        need(sha(generated.encode())==plan['humanup_admission']['generated_ppo']['sha256'],
             'HUMANUP_ADMITTED_GENERATOR_DRIFT')
        generated=humanup_training_projection(generated)
        need(dict(bytes=len(generated.encode()),sha256=sha(generated.encode()))==plan['humanup_training_generator'],
             'HUMANUP_TRAINING_GENERATOR_DRIFT')
    need(generated.count('env_state = reset_fn(key_envs) if num_resets_per_eval > 0 else env_state')==1,
         'B_CONTINUOUS_COLLECTOR_SOURCE')
    gen_path=slot/'terrain_brax_generated.py'
    if plan.get('redesign_b1') or 'r4_generated_sha256' in plan:
        need(sha(generated.encode())==plan.get('r4_generated_sha256'),'R4_GENERATOR_PIN')
    gen_receipt=write(gen_path,generated.encode())
    import importlib.util
    module_name='research.active_recovery._terrain_brax_generated'
    spec=importlib.util.spec_from_file_location(module_name,gen_path)
    module=importlib.util.module_from_spec(spec);sys.modules[module_name]=module
    spec.loader.exec_module(module)
    if humanup:
        train_bank=json.loads(read_pinned(slot/'supine_bank.json',plan['humanup_admission']['bank']))
        for k in ('qpos','qvel'):train_bank[k]=np.asarray(train_bank[k],np.float32)
        reference=json.loads(read_pinned(slot/'humanup_reference.json',plan['reference']))
        make_env=environment_factory(api,plan,slot,'worker.json',fallen_bank=train_bank,humanup_reference=reference)
        env=make_env(recovery_mode='supine',training_lifecycle=True)
        eval_env=make_env(recovery_mode='supine',training_lifecycle=True)
        floor=env._floor_geom_id
        original_randomizer=registry.get_domain_randomizer(ENV)
        need(original_randomizer is not None,'ORIGINAL_DOMAIN_RANDOMIZER')
        def randomizer(model,rng):
            return tr.slope_randomizer(jax,jp,original_randomizer,floor,recovery=True,
                cp3_pd=plan['cp3_pd'],angles=jp.zeros(rng.shape[0],jp.float32))(model,rng)
    else:
        train_bank=b_mixed_bank(plan,slot=slot)
        make_env=environment_factory(api,plan,slot,'worker.json',fallen_bank=train_bank)
        b_native_smoke(api,slot,plan,make_env,original,generated)
        if plan.get('redesign_b1') or plan.get('cp3_transfer'):
            env=make_env(bounded_nominal=True,training_lifecycle=True)
        else:
            env=make_env(bounded_nominal=True,training_lifecycle=bool(plan.get('b_consolidated_failure')))
        eval_env=make_env(bounded_nominal=True)  # R4 failure termination disabled in all evaluators
        floor=env._floor_geom_id
        original_randomizer=registry.get_domain_randomizer(ENV)
        need(original_randomizer is not None,'ORIGINAL_DOMAIN_RANDOMIZER')
        randomizer=tr.slope_randomizer(jax,jp,original_randomizer,floor,recovery=recovery,cp3_pd=plan.get('cp3_pd'))
    def wrap(environment,**kwargs):
        return training_wrapper(api,plan,environment,**kwargs)
    def adam_count(ts):
        vals=[x for x in jax.tree_util.tree_leaves(ts.optimizer_state,
                 is_leaf=lambda v:isinstance(v,optax.ScaleByAdamState))
              if isinstance(x,optax.ScaleByAdamState)]
        need(len(vals)==1,'ADAM_LAYOUT')
        return int(np.asarray(jax.device_get(vals[0].count)))
    from .stage_b_consolidated import PilotHold,pilot_review,PILOT
    consolidated=plan.get('b_consolidated',False)
    pilot_pair=None;last_metrics={}
    checkpoints=list(resume['retained_checkpoints']) if resume else []
    started=time.monotonic()
    task=plan['task']
    steps_per_rollout=task['steps_per_rollout']
    total_steps=task['proposed_steps_per_stage']
    checkpoint_steps=[i*steps_per_rollout for i in plan['checkpoint_rollouts']]
    historical_steps=plan.get('history_steps',h.INITIAL['steps'])
    def initial(ts):
        if resume:
            row=resume['checkpoint'];pin=row['fullstate']
            raw=read_pinned(slot/pin['name'],pin)
            exact(jax,np,serialization.msgpack_restore(raw)['training_state'],
                  serialization.to_state_dict(ts),'HUMANUP_RESTORE_STATE')
            exact(jax,np,load_recovery_parent(api,plan,row=row,slot=str(slot)),
                  (ts.normalizer_params,ts.params),'HUMANUP_RESTORE_POLICY')
            need(int(ts.env_steps)==resume_steps and adam_count(ts)==400,'HUMANUP_RESTORE_COUNTER')
        else:
            exact(jax,np,original,(ts.normalizer_params,ts.params),'ACTUAL_PPO_INITIAL')
            need(int(ts.env_steps)==0 and adam_count(ts)==0,'FRESH_OPTIMIZER')
        if humanup:
            need(receipt(slot/'humanup_p1_check.json')==plan['humanup_admission']['report'],
                 'HUMANUP_NATIVE_ADMISSION_DRIFT')
        else:
            need(json.loads((slot/'b_smoke.json').read_bytes())['projected_ppo_sha256']==sha(generated.encode()),'B_SMOKE_PPO_DRIFT')
        initial_report=dict(policy_exact=True,steps=resume_steps,adam=adam_count(ts),
                            normalizer_count=float(ts.normalizer_params.count))
        if resume:initial_report.update(restored_training_state_exact=True,collector_reset=True,exact_resume_supported=False)
        record(slot/'initial.json',initial_report)
    def milestone_report(path,obj,step):
        # Each milestone is immutable; only its latest view is atomically replaced.
        path=Path(path)
        archive=path.with_name(path.stem+'_%09d'%step+path.suffix)
        raw=canonical(obj)
        write(archive,raw)
        tmp=path.with_name(path.name+'.next')
        write(tmp,raw)
        os.replace(tmp,path)
        need(path.read_bytes()==raw,'MILESTONE_LATEST_READBACK')
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    def save(step,payload):
        nonlocal pilot_pair
        ts=payload['training_state'];step=int(step);count=adam_count(ts)
        need(float(ts.normalizer_params.count)==float(original[0].count)+step,'CHECKPOINT_NORMALIZER_COUNT')
        need(len(checkpoints)<len(checkpoint_steps) and step==checkpoint_steps[len(checkpoints)]
             and int(ts.env_steps)==step and count==step//steps_per_rollout*task['updates_per_rollout'],
             'CHECKPOINT_COUNTER')
        pair=(ts.normalizer_params,ts.params)
        for x in jax.tree_util.tree_leaves(payload):
            need(np.isfinite(np.asarray(jax.device_get(x))).all(),'CHECKPOINT_FINITE')
        policy_raw=serialization.to_bytes(pair);full_raw=serialization.to_bytes(payload)
        p=slot/('policy_%09d.msgpack'%step);q=slot/('fullstate_%09d.msgpack'%step)
        pr=write(p,policy_raw);qr=write(q,full_raw)
        exact(jax,np,payload,serialization.from_bytes(payload,q.read_bytes()),'FULLSTATE_READBACK')
        exact(jax,np,pair,serialization.from_bytes(pair,p.read_bytes()),'POLICY_READBACK')
        info=dict(steps=step,adam=count,normalizer_count=float(ts.normalizer_params.count),
                  policy=dict(name=p.name,**pr),fullstate=dict(name=q.name,**qr),
                  reset_boundary=False,exact_resume_supported=False,
                  checkpoint_kind='policy_optimizer_rng_snapshot_without_collector',
                  historical_steps=historical_steps,new_training_steps=step)
        record(slot/('checkpoint_%09d.json'%step),info);checkpoints.append(info)
        if humanup:
            rows=last_metrics['training/humanup_rows']
            need(abs(rows-steps_per_rollout)<.1,'HUMANUP_PPO_ROW_CONSERVATION')
            metrics={k:v for k,v in last_metrics.items() if k.startswith(('training/getup_humanup_','training/humanup_','eval/episode_getup_humanup_'))}
            summary=dict(steps=step,controls_per_lane=step//task['envs'],adam=count,
                interval_rollouts=5,rows_per_rollout=rows,metrics=metrics,
                tracking_mean=last_metrics['training/getup_humanup_score_per_rollout']/rows,
                regularization_mean=last_metrics['training/getup_humanup_regularization_per_rollout']/rows,
                phase_complete_rows_per_rollout=last_metrics['training/humanup_phase_complete_rows'],
                phase_max_mean_per_rollout=last_metrics['training/humanup_phase_max'],
                timeout_rows_per_rollout=last_metrics['training/humanup_timeout_rows'],
                native_terminal_rows_per_rollout=last_metrics['training/getup_humanup_terminal_per_rollout'],
                stable_rows_per_rollout=last_metrics['training/getup_humanup_stable_per_rollout'],
                scientific_acceptance=False)
            summary.update(segment_origin_step=resume_steps,segment_controls_per_lane=(step-resume_steps)//task['envs'])
            curve_path=slot/'humanup_learning_curve.json'
            curve=json.loads(curve_path.read_bytes()) if curve_path.exists() else []
            need(len(curve)==len(checkpoints)-1,'HUMANUP_CURVE_ORDER')
            curve.append(summary);milestone_report(curve_path,curve,step)
        elif plan.get('redesign_b2_full_horizon'):
            need(consolidated and last_metrics.get('training/bcl_gae_nonfinite')==0,'B2_R3_GAE_AUDIT')
            groups=('bridge','kneel','original_crouch','deep_crouch','nominal')
            # Epoch means are float32. Use the original numerical tolerances.
            need(abs(sum(last_metrics['training/bcl_'+g+'_rows'] for g in groups)-steps_per_rollout)<.1 and abs(sum(last_metrics['training/bcl_'+g+'_sample_rows'] for g in groups)-128*32)<.1,'B2_R3_EXPOSURE_ACCOUNTING')
            exposure={k:last_metrics['training/getup_b2r_'+k+'_control_per_rollout'] for k in ('asymmetric','near','left','right')}
            need(all(v>0 for v in exposure.values()) and abs(exposure['left']+exposure['right']-exposure['asymmetric'])<.1 and abs(exposure['near']+exposure['asymmetric']-last_metrics['training/bcl_deep_crouch_rows'])<.1,'B2_R3_EXPOSURE_CONSERVATION')
            prev=checkpoints[-2]['steps'] if len(checkpoints)>1 else 0
            rollouts=(step-prev)//steps_per_rollout
            need(rollouts==5,'B2_R3_INTERVAL')
            keys=('stabilized','resume_controls','resume_tracking_error','resume_low_speed','tracking_streak_break','loaded_switch','functional_handoff','post_handoff_control','post_handoff_fall','timeout','fatal','fatal_invalid','command_protocol_fault','success','b_joint_excess_control')
            counters={k:float(last_metrics['training/getup_'+k+'_per_rollout']) for k in keys}
            row=dict(steps=step,rollouts=step//steps_per_rollout,controls_per_lane=step//task['envs'],adam=count,interval_rollouts=rollouts,interval_steps=step-prev,mean_per_rollout=counters,interval_event_totals={k:v*rollouts for k,v in counters.items()},mean_exposure_per_rollout=exposure,interval_exposure={k:v*rollouts for k,v in exposure.items()},gae_nonfinite=last_metrics['training/bcl_gae_nonfinite'],training_sps=last_metrics.get('training/sps'),eval_reward=last_metrics.get('eval/episode_reward'),eval_functional_handoff=last_metrics.get('eval/episode_getup_functional_handoff'),eval_timeout=last_metrics.get('eval/episode_getup_timeout'),checkpoint=info,progress=receipt(slot/('training_progress_%09d.json'%step)),metric_scope='five-rollout interval mean; built-in mixed-bank evaluation is development, not independent held-out')
            curve_path=slot/'b2_full_horizon_curve.json'
            curve=json.loads(curve_path.read_bytes()) if curve_path.exists() else []
            need(len(curve)==len(checkpoints)-1,'B2_R3_CURVE_ORDER');curve.append(row);milestone_report(curve_path,curve,step)
            milestone_report(slot/'b2_exposure.json',exposure,step)
            milestone_report(slot/'pilot_decision.json',dict(reason='R4 continuous full-horizon schedule',continue_training=step<total_steps,completed_steps=step,planned_steps=total_steps,scientific_acceptance=False),step)
        elif consolidated and step==PILOT:
            pilot_pair=pair
            need(last_metrics.get('training/bcl_gae_nonfinite')==0,'B_CONSOLIDATED_GAE_AUDIT')
            groups=('bridge','kneel','original_crouch','deep_crouch','nominal')
            need(abs(sum(last_metrics['training/bcl_'+g+'_rows'] for g in groups)-steps_per_rollout)<.1 and abs(sum(last_metrics['training/bcl_'+g+'_sample_rows'] for g in groups)-128*32)<.1,'B_CONSOLIDATED_EXPOSURE_ACCOUNTING')
            jax.clear_caches()
            for g,control in (('bridge','b3_bridge_control'),('kneel','b3_bilateral_control')):
                phase=sum(last_metrics['training/getup_bcl_'+g+'_'+k+'_per_rollout'] for k in ('before_loss_supported','before_loss_other','after_loss'))
                need(abs(phase-last_metrics['training/getup_'+control+'_per_rollout'])<.1,'B_OPPORTUNITY_ROLLOUT_CONSERVATION')
            if plan.get('b_consolidated_failure'):
                counts={}
                for g in ('bridge','kneel'):
                    counts[g]={k:float(last_metrics['training/getup_bcl_'+g+'_'+k+'_per_rollout'])*5 for k in ('first_control','after_loss','before_loss_other','before_loss_supported','failure_terminal','supported_after_loss')}
                need(all(0<=v['failure_terminal']<=v['first_control']+1e-6 and v['failure_terminal']<=v['after_loss']+1e-6 for v in counts.values()),'R4_FAILURE_ACCOUNTING')
                record(slot/'r4_pilot_lifecycle.json',dict(counts=counts,observed_failure_terminals=sum(v['failure_terminal'] for v in counts.values()),scientific_acceptance=False))
            if plan.get('cp3_pd'):
                rows={g:round(5*last_metrics['training/bcl_'+g+'_rows']) for g in groups}
                details={}
                if plan.get('cp3_transfer'):
                    strata={k:round(5*last_metrics['training/getup_b2r_'+k+'_control_per_rollout'])
                            for k in ('near','left','right')}
                    bonus=float(last_metrics['training/getup_b3_transfer_bonus_per_rollout'])*5
                    need(min(strata.values())>0 and sum(strata.values())==rows['deep_crouch'] and
                         rows['original_crouch']>0 and math.isfinite(bonus) and bonus>=0,'TRANSFER_EXPOSURE')
                    parts={k:float(last_metrics['training/getup_b3_'+k+'_bonus_per_rollout'])*5
                           for k in tr.B3_CREDIT_CAPS}
                    cost=float(last_metrics['training/getup_b3_retreat_cost_per_rollout'])*5
                    starts=round(5*last_metrics['training/getup_bcl_bridge_first_control_per_rollout'])
                    need(0<=cost<=starts*tr.B3_RETREAT_CAP+1e-4,'TRANSFER_RETREAT_COST')
                    poses={str(i):{key:float(last_metrics[f'training/b3_pose_{i}_{key}'])*5
                                   for key in ('rows','transfer_bonus','reach_bonus','retreat_cost')}
                           for i in range(1,5)}
                    details=dict(strata=strata,bridge_bonus_total=bonus,bridge_bonus_parts=parts,
                                 bridge_retreat_cost=cost,bridge_poses=poses)
                else:need(rows['nominal']+rows['bridge']==PILOT,'CP3_ORIGINAL_ROWS')
                need(sum(rows.values())==PILOT==step==total_steps and rows['bridge']>0 and
                     rows['nominal']>0 and rows['kneel']==0,'CP3_EXPOSURE')
                record(slot/'pilot_decision.json',dict(rows=rows,continue_training=False,scientific_acceptance=False,**details))
                return
            if plan.get('redesign_b1'):
                if plan.get('redesign_b2'):
                    exposure={k:last_metrics['training/getup_b2r_'+k+'_control_per_rollout'] for k in ('asymmetric','near','left','right')}
                    need(all(v>0 for v in exposure.values()) and abs(exposure['left']+exposure['right']-exposure['asymmetric'])<.1 and abs(exposure['near']+exposure['asymmetric']-last_metrics['training/bcl_deep_crouch_rows'])<.1,'B2_EXPOSURE_CONSERVATION')
                    record(slot/'b2_exposure.json',exposure)
                record(slot/'pilot_decision.json',dict(reason='Bounded redesign pilot finished; independent evaluation follows',continue_training=False,scientific_acceptance=False))
                raise PilotHold('REDESIGN_B1_REVIEW')
            if not pilot_review(sys.modules[__name__],api,slot,plan,original,pair):
                raise PilotHold('PILOT_NO_CONTINUATION')
            pilot_pair=None
    def progress(step,metrics):
        clean=numeric_json(np,metrics)
        if consolidated or humanup:
            last_metrics.clear();last_metrics.update(clean)
            record(slot/('training_progress_%09d.json'%int(step)),dict(step=int(step),metrics=clean))
        elapsed=max(time.monotonic()-started,1e-9)
        dispatched=int(step)-resume_steps
        print('V1_TERRAIN_PROGRESS',json.dumps(dict(new_steps=int(step),target=total_steps,
              retained_steps=resume_steps,segment_steps=dispatched,
              elapsed_seconds=elapsed,end_to_end_sps=dispatched/elapsed,
              eta_seconds=((total_steps-int(step))*elapsed/dispatched if dispatched>0 else None),
              progress_percent=100*dispatched/(total_steps-resume_steps),metrics=clean),
              allow_nan=False,sort_keys=True),flush=True)
    cfg=dict(plan['parent_config'])
    cfg.pop('network_factory')
    if recovery:cfg['entropy_cost']=plan['entropy_cost']
    # Config report is historical metadata; do not silently discard unknown PPO keys.
    cfg.update(num_timesteps=total_steps-resume_steps,num_envs=task['envs'],unroll_length=task['unroll'],
               batch_size=task['minibatch_lanes'],num_minibatches=task['minibatches'],
               num_updates_per_batch=task['epochs'],num_evals=plan['training_eval_count'],
               num_eval_envs=plan['training_eval_envs'],num_resets_per_eval=plan['training_resets_per_eval'],
               seed=plan['train_seed'],max_devices_per_host=1)
    if humanup:cfg['episode_length']=plan['episode_length']
    cfg.update(environment=env,eval_env=eval_env,wrap_env_fn=wrap,
               network_factory=functools.partial(networks.make_ppo_networks,**dict(paper.network_factory)),
               randomization_fn=randomizer,restore_checkpoint_path=str(staged),
               progress_fn=progress,m470_state_checkpoint_fn=save,terrain_initial_fn=initial)
    if resume:
        cfg.update(restore_checkpoint_path=None,m470_resume_state_path=str(slot/resume['checkpoint']['fullstate']['name']),
                   m470_resume_expected_steps=resume_steps)
    need(set(cfg)<=set(inspect.signature(module.train).parameters),'PPO_CONFIG_KEYS')
    pilot_hold=False
    try:
        _,(normalizer,actor,critic),metrics=module.train(**cfg)
        candidate=(normalizer,losses.PPONetworkParams(policy=actor,value=critic))
    except PilotHold:
        need(not plan.get('redesign_b2_full_horizon') and consolidated and pilot_pair is not None,'B_CONSOLIDATED_PILOT_HOLD_SCOPE')
        candidate=pilot_pair;metrics=last_metrics;pilot_hold=True
    actual_steps=PILOT if pilot_hold else total_steps
    need(len(checkpoints)==(1 if pilot_hold else len(checkpoint_steps)) and checkpoints[-1]['steps']==actual_steps
         and checkpoints[-1]['adam']==actual_steps//steps_per_rollout*task['updates_per_rollout']
         and (pilot_hold or checkpoints[-1]['adam']==plan['expected_adam_updates']),'PPO_COMPLETION')
    final_raw=(slot/checkpoints[-1]['policy']['name']).read_bytes()
    exact(jax,np,candidate,serialization.from_bytes(candidate,final_raw),'FINAL_POLICY')
    training_elapsed=time.monotonic()-started
    report=dict(schema='IARL_V1_RECOVERY_TRAIN_1' if recovery else 'IARL_V1_TERRAIN_TRAIN_1',new_training_steps=actual_steps,
                actual_adam_updates=checkpoints[-1]['adam'],historical_steps=historical_steps,
                checkpoints=checkpoints,generated=gen_receipt,elapsed_seconds=training_elapsed,
                end_to_end_sps=actual_steps/training_elapsed,metrics=numeric_json(np,metrics),
                scientific_acceptance=False,collector_continuous=True,
                forced_epoch_resets=plan['training_resets_per_eval'])
    if humanup:
        report.update(schema='IARL_V1_HUMANUP_TEACHER_TRAIN_1',
            native_admission=plan['humanup_admission'],reference=plan['reference'],
            learning_curve=receipt(slot/'humanup_learning_curve.json'),episode_length=plan['episode_length'],
            first_actual_minibatch_gradient_gate=True,optimizer_state_and_loss_finite_guard=True,independent_evaluation=False,
            teacher_only=True,locomotion_replacement_authorized=False,exact_resume_supported=False)
    else:
        report.update(b_smoke=receipt(slot/'b_smoke.json'),
                      constraint_review=receipt(slot/'b_constraint_review.json'))
    if plan.get('cp3_pd'):
        for label,old,new in (('actor',original[1].policy,candidate[1].policy),
                              ('critic',original[1].value,candidate[1].value)):
            delta=sum(float(np.square(np.asarray(a,np.float64)-np.asarray(b,np.float64)).sum())
                      for a,b in zip(jax.tree_util.tree_leaves(old),jax.tree_util.tree_leaves(new)))
            need(math.isfinite(delta) and delta>0,'CP3_NO_CHANGE_'+label)
            report[label+'_delta_l2']=math.sqrt(delta)
    if resume:
        report.update(retained_steps=resume_steps,retained_adam_updates=400,
            segment_training_steps=actual_steps-resume_steps,segment_adam_updates=checkpoints[-1]['adam']-400,
            discarded_steps=resume['discarded_steps'],discarded_adam_updates=resume['discarded_adam_updates'],
            actual_compute_steps=actual_steps+resume['discarded_steps'],
            actual_compute_adam_updates=checkpoints[-1]['adam']+resume['discarded_adam_updates'],
            end_to_end_sps=(actual_steps-resume_steps)/training_elapsed,
            collector_continuous=False,segment_collector_continuous=True,collector_restart_count=1,
            restored_optimizer=True,prior_failed_plan=resume['prior_plan_sha256'])
    if consolidated:
        report.update(consolidated=True,pilot_hold=pilot_hold,planned_step_cap=total_steps,pilot_decision=receipt(slot/'pilot_decision.json'),elapsed_includes_pilot_evaluation=not bool(plan.get('cp3_pd')),exact_resume_supported=False)
    record(slot/'training.json',report)
    jax.clear_caches()
    if humanup:
        record(slot/'worker_complete.json',dict(training=receipt(slot/'training.json'),
              learning_curve=report['learning_curve'],status='TEACHER_PILOT_REVIEW_REQUIRED',
              scientific_acceptance=False,independent_evaluation=False))
        print('IARL_HUMANUP_PPO_COMPLETE TEACHER_PILOT_REVIEW_REQUIRED',flush=True)
        return
    # Independent banks only after PPO; no evaluation feedback to trainer.
    if plan.get('cp3_pd'):
        held=crouch=b3_read_bank(Path(plan['cp3_bank_dir']),plan,'bridge_eval.json',
                                plan['b_retained']['banks']['bridge_eval.json'],cp3_pd=plan['cp3_pd'])
    elif plan.get('redesign_b1'):
        held=redesign_b1_bank(plan,slot,'b1_eval.json',4);crouch=redesign_b1_bank(plan,slot,'a_eval.json',4)
    else:held=b_bank(plan,'kneel_eval.json');crouch=read_bank(plan,'eval_bank.json')
    def eval_factory(evaluation=None,recovery_mode='mixed',case=None):
        bank=held if recovery_mode=='kneel' or (plan.get('redesign_b1') and case and case['label']=='near_crouch_heldout') else crouch
        if plan.get('cp3_transfer') and recovery_mode=='crouch':
            bank=redesign_b1_bank(plan,slot,case['bank'],4)
        if plan.get('redesign_b2') and case and case['label'] in ('asymmetric_left_heldout','asymmetric_right_heldout'):
            bank=redesign_b1_bank(plan,slot,'b2_left_eval.json' if case['label']=='asymmetric_left_heldout' else 'b2_right_eval.json',4)
        if not plan.get('cp3_pd') and plan.get('b3_support') and case and case.get('bank')=='bridge_eval.json':
            admission=json.loads((slot/(b_admission_name(plan)+'.json')).read_bytes())
            bank=b3_read_bank(slot,plan,'bridge_eval.json',admission['banks']['bridge_eval.json'])
        return environment_factory(api,plan,slot,'worker.json',fallen_bank=bank)(
            evaluation=evaluation,recovery_mode=recovery_mode,bounded_nominal=True)
    baseline=(load_recovery_parent(api,plan,row=plan['r4_b1_comparator'],slot=str(slot/'B1_PILOT'))
              if plan.get('redesign_b2') else original)
    ev=evaluate_recovery(api,eval_factory,nets,baseline,candidate,slot,plan,
        arms=((plan['policies'][0],baseline),(plan['policies'][1],candidate)))
    ev.update(trace_fields=list(tr.A4_TRACE_FIELDS),gait_contract=plan['gait_contract'],b_retained=plan['b_retained'])
    if plan['schema']==B2_SCHEMA:ev.update(b2_admission=receipt(slot/'b2_admission.json'))
    if plan['schema']==B3_SCHEMA:ev.update(b3_admission=receipt(slot/'b3_admission.json'))
    if plan['schema'] in (B4_SCHEMA,CP3_SCHEMA):
        if plan.get('redesign_b2'):ev.update(b2_redesign_admission=receipt(slot/'b2_check_admission.json'))
        else:ev.update(b4_admission=receipt(slot/'b4_admission.json'))
        science=b4_scientific_report(ev['rows'],plan)
        ev['b4_science_fields']=list(B4_SCIENCE_FIELDS)+(list(B2_CONTACT_FIELDS) if plan.get('redesign_b2') or plan.get('cp3_pd') else [])
        if plan['b4_contract'].get('shin_gap'):ev['b4_science_fields'].extend(SHIN_GAP_FIELDS)
        ev['b4_science']=record(slot/'b4_science.json',science)
    record(slot/'evaluation.json',ev)
    record(slot/'worker_complete.json',dict(training=receipt(slot/'training.json'),
              evaluation=receipt(slot/'evaluation.json'),zero_sgd_evaluation=True))
    print('V1_TERRAIN_WORKER_COMPLETE',flush=True)


def evaluate_retained(api,slot,plan):
    """No train call, no optimizer initialization, no historical slot writes."""
    jax,np,serialization=api['jax'],api['np'],api['serialization']
    original=api['original']
    retained=plan['retained_training']
    need(retained==retained_training(),'RETAINED_INPUT_DRIFT')
    candidates=[]
    for row in retained['checkpoints']:
        pin=row['policy']
        raw=read_pinned(Path(retained['slot'])/pin['name'],pin)
        pair=serialization.from_bytes(original,raw)
        decoded=serialization.msgpack_restore(raw)
        exact(jax,np,decoded,serialization.to_state_dict(pair),'RETAINED_POLICY')
        need(float(np.asarray(pair[0].count))==row['normalizer_count'],'RETAINED_NORMALIZER')
        candidates.append(pair)
    make_env=environment_factory(api,plan,slot,'worker.json')
    result=evaluate_pair(api,make_env,api['nets'],original,candidates[1],slot,plan,
                         middle=candidates[0])
    need(len(result['rows'])==plan['eval_episodes'] and
         sum(r['dispatched_controls'] for r in result['rows'])==
             plan['eval_dispatched_controls_cap'],'RETAINED_EVAL_COVERAGE')
    result.update(retained_training=retained,operation=plan['operation'])
    record(slot/'evaluation.json',result)
    record(slot/'worker_complete.json',dict(evaluation=receipt(slot/'evaluation.json'),
        retained_training=retained,new_training_steps=0,optimizer_updates=0,
        zero_sgd_evaluation=True))
    print('V1_TERRAIN_EVALUATION_ONLY_COMPLETE',flush=True)


def evaluate_recovery(api,make_env,nets,original,candidate,slot,plan,*,arms=None):
    """Frozen R38/candidate comparison on shared, no-AutoReset states.

    Seeded get-up, observed fall after an actual perturbation, and ordinary
    flat/easy-slope retention are separate strata. Not every push causes a fall.
    """
    jax,jp,np=api['jax'],api['jp'],api['np']
    wrapper,registry=api['wrapper'],api['registry']
    from brax.envs.wrappers.training import EpisodeWrapper
    repeats=plan['recovery_eval_repeats'];horizon=plan['eval_horizon']
    a3=plan.get('resume_learning',False)
    a4=plan.get('gait_cycle',False)
    a5=plan.get('functional_handoff',False)
    stage_b=plan.get('kneel_learning',False)
    b4_science=plan['schema'] in (B4_SCHEMA,CP3_SCHEMA)
    events=RECOVERY_EVENTS+A2_DIAGNOSTICS+(tr.A3_GAIT_EVENTS if a3 else ())+(tr.A5_EVENTS if a5 else ())+(tr.B_EVENTS if stage_b else ())+(tr.B3_EVENTS if plan.get('b3_support') else ())
    if arms is None:arms=(('RECOVERY_R38',original),('V1_PROGRESSIVE_A',candidate))
    policy=api['networks'].make_inference_fn(nets)
    rows=[];groups=[]
    for group,mode in enumerate(plan['recovery_modes']):
        case=plan['a5_cases'][group] if a5 else None
        seed_group=case['seed_group'] if a5 else group
        eval_seed=case.get('seed',plan['eval_seed']) if plan.get('cp3_transfer') else plan['eval_seed']
        angles=np.repeat(np.array([case.get('angle',0.)] if plan.get('kneel_learning') else
            ([0.,5.,-5.] if mode=='upright' and not a4 else [0.]),np.float32),repeats)
        n=len(angles)
        env=make_env(evaluation=(0.,.2),recovery_mode=mode,case=case) if a5 else make_env(evaluation=(0.,.2),recovery_mode=mode)
        rand=tr.slope_randomizer(jax,jp,registry.get_domain_randomizer(api['ENV']),
                                 env._floor_geom_id,angles=angles,recovery=True,cp3_pd=plan.get('cp3_pd'))
        keys=lambda offset:jax.random.split(jax.random.fold_in(
            jax.random.PRNGKey(eval_seed+offset),seed_group),n)
        task=EpisodeWrapper(wrapper.BraxDomainRandomizationVmapWrapper(env,
            functools.partial(rand,rng=keys(1))),episode_length=horizon,action_repeat=1)
        reset_keys=keys(0)
        if plan.get('balanced_bank_repeats') and mode in ('crouch','prone','supine','left','right','kneel'):
            # Select keys by the exact existing reset-index draw, before physics.
            pool=jax.random.split(jax.random.fold_in(jax.random.PRNGKey(eval_seed),100+seed_group),256)
            def bank_index(key):
                # Exact pinned Joystick.reset consumes four splits before
                # the injected _terrain_seed_pose call. The Vmap wrapper
                # and projected reset chain pass the lane key unchanged.
                for _ in range(4):key,_=jax.random.split(key)
                _,k2=jax.random.split(jax.random.fold_in(key,2601603))
                return jax.random.randint(k2,(),0,4)
            indices=np.asarray(jax.vmap(bank_index)(pool))
            chosen=[int(i) for j in range(4) for i in np.flatnonzero(indices==j)[:repeats//4]]
            need(len(chosen)==repeats,'A2_BALANCED_KEYS')
            reset_keys=pool[np.asarray(chosen)]
        init=jax.jit(task.reset)(reset_keys);jax.block_until_ready(init)
        if plan.get('balanced_bank_repeats') and mode in ('crouch','prone','supine','left','right','kneel'):
            # Verify the actual reset output, not only the predicted RNG index.
            ids=np.asarray(init.info['terrain_seed_index'])
            need(np.array_equal(np.bincount(ids,minlength=4),np.full(4,repeats//4)),'A2_BALANCED_RESET')
        witness=jax.device_get(dict(initial_qpos=init.data.qpos,
            initial_qvel=init.data.qvel,initial_obs=init.obs['state'],
            initial_privileged_obs=init.obs['privileged_state']))
        seeded=np.asarray(init.info['terrain_seeded_start'])
        if a5:
            # Persist measured reset evidence even if native admission stops.
            reset_fields=('terrain_valid','terrain_min_plane_dist','terrain_height','terrain_ctrl_excess',
                'terrain_joint_excess','terrain_ground_normal_n','terrain_left_normal_n','terrain_right_normal_n',
                'terrain_left_shin_n','terrain_right_shin_n','terrain_other_ground_n','terrain_other_ground_active',
                'terrain_bodyweight_n')
            reset_data=dict(case=case['label'],mode=mode,bank_index=np.asarray(init.info['terrain_seed_index']).tolist(),
                initial_sha256={k:sha(v.tobytes()) for k,v in witness.items()},
                initial_ctrl_sha256=sha(np.asarray(init.data.ctrl).tobytes()),
                metrics={k:np.asarray(init.metrics[k]).tolist() for k in reset_fields},
                qpos=np.asarray(init.data.qpos).tolist(),qvel=np.asarray(init.data.qvel).tolist(),
                ctrl=np.asarray(init.data.ctrl).tolist())
            record(slot/('reset_group_%02d.json'%group),reset_data)
            if (plan.get('redesign_b2') or plan.get('cp3_transfer')) and case['label'].startswith('asymmetric_'):
                lm=np.asarray(init.metrics['terrain_left_normal_n']);rm=np.asarray(init.metrics['terrain_right_normal_n']);bw=np.asarray(init.metrics['terrain_bodyweight_n']);fraction=lm/np.maximum(lm+rm,1e-9)
                need(np.all(fraction>.55 if case['label']=='asymmetric_left_heldout' else fraction<.45) and np.all(np.minimum(lm,rm)/bw>=.05),'B2_EVAL_LOAD_SIDE')
                need(np.all(np.asarray(init.metrics['terrain_ctrl_excess'])<=1e-6) and np.all(np.asarray(init.metrics['terrain_joint_excess'])<=1e-6),'B2_EVAL_RESET_LIMITS')
            if mode=='kneel':
                need(np.all(np.asarray(init.metrics['terrain_ctrl_excess'])<=1e-6) and
                     np.all(np.asarray(init.metrics['terrain_joint_excess'])<=1e-6),'A5_KNEEL_RESET_LIMITS')
        need(np.all(seeded==(mode in ('prone','supine','left','right','crouch','kneel')))
             and np.all(np.asarray(init.metrics['terrain_valid'])==1)
             and float(np.min(np.asarray(init.metrics['terrain_min_plane_dist'])))>=
                -plan['reset_penetration_limit_m'],'RECOVERY_EVAL_RESET')
        run=jax.jit(lambda pair,state:evaluation_scan(jax,jp,task,policy,pair,state,horizon,recovery=True,resume_learning=a3,gait_cycle=a4,functional_handoff=a5,kneel_learning=stage_b,b3_support=plan.get('b3_support',False),b4_science=b4_science,b2_foot_ids=(int(env._left_foot_geom_id),int(env._right_foot_geom_id)) if plan.get('redesign_b2') or plan.get('cp3_pd') else None))
        group_rows=[]
        for name,pair in arms:
            out=jax.device_get(run(pair,init))
            exact(jax,np,witness,{k:out[k] for k in witness},'RECOVERY_MATCHED_RESET')
            trace_pin=None
            if a4:
                import io
                trace=np.asarray(out['a4_trace'],np.float32)
                need(trace.shape==(horizon,n,len(tr.A4_TRACE_FIELDS)) and np.isfinite(trace).all(),'A4_TRACE')
                stream=io.BytesIO();np.save(stream,trace,allow_pickle=False)
                trace_name='a4_trace_%02d_%s.npy'%(group,name)
                write(slot/trace_name,stream.getvalue())
                trace_pin=dict(name=trace_name,**receipt(slot/trace_name))
            if b4_science:
                physical=np.asarray(out['b4_trace'],np.float32)
                width=len(B4_SCIENCE_FIELDS)+(len(B2_CONTACT_FIELDS) if plan.get('redesign_b2') or plan.get('cp3_pd') else 0)
                if plan['b4_contract'].get('shin_gap'):width+=len(SHIN_GAP_FIELDS)
                need(physical.shape==(horizon,n,width) and np.isfinite(physical).all(),'B4_SCIENCE_TRACE')
                stream=io.BytesIO();np.save(stream,physical,allow_pickle=False)
                name4='b4_trace_%02d_%s.npy'%(group,name)
                physical_pin=dict(name=name4,**write(slot/name4,stream.getvalue()))
            for i,grade in enumerate(angles):
                c=int(out['count'][i]);sums=out['sums'][i].astype(np.float64)
                valid=bool(not out['fault'][i] and np.isfinite(sums).all())
                counts={k:int(out['event_totals'][i,j]) for j,k in enumerate(events)}
                first={k:(None if out['first_event'][i,j]<0 else int(out['first_event'][i,j]))
                       for j,k in enumerate(events)}
                need(counts['success']<=1 and counts['fall_event']<=1 and
                     counts['success']==counts['seeded_getup_success']+counts['physical_fall_success']+counts['curriculum_success']
                     and (not counts['curriculum_success'] or mode in ('crouch','kneel'))
                     and (not counts['seeded_getup_success'] or mode not in ('crouch','kneel'))
                     and (not counts['seeded_getup_success'] or bool(seeded[i]))
                     and (not counts['physical_fall_success'] or (not bool(seeded[i]) and counts['fall_event']==1))
                     and (not counts['success'] or (first['stabilized'] is not None and
                            first['success']>first['stabilized'] and
                            out['success_witness'][i,0]>=plan['task']['recovery_spec']['resume_ticks'] and
                            out['success_witness'][i,1]>=plan['task']['recovery_spec']['min_support_switches'])),'RECOVERY_EVENT_IDENTITY')
                pc=out['phase_counts'][i];ps=out['phase_sums'][i].astype(np.float64)
                need(int(pc.sum())==c and int(pc[0])==counts['stand_controls'] and
                     int(pc[1])==counts['resume_controls'],'A2_PHASE_ACCOUNTING')
                need(not valid or np.isfinite(ps).all(),'A2_PHASE_NONFINITE')
                phase_report={k:dict(controls=int(pc[j]),tracking_rmse=(np.sqrt(ps[j]/pc[j]).tolist()
                    if pc[j] and valid else None)) for j,k in enumerate(('stand','resume','other'))}
                gait_report={}
                if a3:
                    gc=counts['gait_controls']
                    need(sum(counts[k] for k in ('raw_left','raw_right','raw_double','raw_air'))==gc
                         and gc<=counts['resume_controls'] and counts['gait_credit']<=2 and
                         counts['gait_credit']<=counts['loaded_switch'],'A3_GAIT_ACCOUNTING')
                    gait_report=dict(controls=gc,means={k:(float(out['gait_sums'][i,j])/gc
                         if gc and valid else None) for j,k in enumerate(tr.A3_GAIT_VALUES) if k!='resume_reward_delta'},
                         reward_delta_sum=float(out['gait_sums'][i,tr.A3_GAIT_VALUES.index('resume_reward_delta')]) if valid else None)
                a4_report={}
                if a4:
                    a4_report=tr.a4_trace_report(np,trace[:,i,:],mode)
                    need(a4_report['valid_controls']==c,'A4_TRACE_ACTIVE')
                    # An invalid episode cannot be promoted from a valid prefix.
                    if not valid:
                        a4_report['primary_functional']=False
                        a4_report['primary_functional_and_zero_excess']=False
                        a4_report['strict_motion_witness']=False
                    a4_report.update(trace=trace_pin,trace_lane=i)
                extra={}
                if a5:
                    accepted=bool(out['a5_accepted'][i]);pulse=counts['functional_handoff']
                    need(pulse==int(accepted) and pulse<=1 and bool(out['a5_strict_paid'][i])==bool(counts['success']),
                         'A5_LIFECYCLE_IDENTITY')
                    need(not valid or accepted==bool(mode in ('crouch','kneel') and a4_report['primary_functional_and_zero_excess']),
                         'A5_ONLINE_HOST_PARITY')
                    if accepted:
                        need(first['functional_handoff']==a4_report['start_tick']+199 and
                             counts['post_handoff_control']==c-first['functional_handoff']-1,
                             'A5_HANDOFF_CONTINUATION')
                    continuation=None
                    durable=False
                    if accepted:
                        tail=trace[first['functional_handoff']+1:c,i,:].astype(np.float64)
                        col={k:j for j,k in enumerate(tr.A4_TRACE_FIELDS)}
                        if len(tail):
                            upright=bool(np.all(tail[:,col['upright']]==1)&np.all(tail[:,col['nonfoot']]==0))
                            excess=[float(tail[:,col[k]].max()) for k in ('ctrl_excess','joint_excess')]
                            later=a4_report['windows'][2:]
                            continuation=dict(controls=len(tail),upright_no_nonfoot=upright,max_excess=excess,
                                rmse=[float(np.sqrt(np.mean(tail[:,col[k]]**2))) for k in ('vx_error','vy_error','yaw_error')],
                                world_dx=float(tail[:,col['world_dx']].sum()),mean_slip=float(tail[:,col['slip']].mean()),
                                complete_windows=len(later),functional_zero_excess_windows=sum(w['functional_and_zero_excess'] for w in later))
                            durable=bool(valid and out['survived'][i] and upright and not counts['post_handoff_fall'] and
                                max(excess)<=1e-6 and len(later)>=1 and all(w['functional_and_zero_excess'] for w in later))
                    extra=dict(case=case['label'],bounded_nominal=case['bounded'],functional_handoff=accepted,
                        post_handoff_controls=counts['post_handoff_control'],post_handoff=continuation,
                        handoff_survived_horizon=bool(accepted and valid and out['survived'][i]),durable_functional=durable,
                        joint_extrema=[[float(v) if np.isfinite(v) else None for v in rr]
                                       for rr in out['joint_extrema'][i]])
                if b4_science:
                    extra['b4_physical']=b4_episode_physical(np,trace[:,i,:],physical[:,i,:] if plan.get('cp3_pd') else physical[:,i,:len(B4_SCIENCE_FIELDS)],plan['b4_contract'],transfer=bool(plan.get('cp3_pd')))
                    extra['b4_physical_trace']=physical_pin
                group_rows.append(dict(policy=name,mode=mode,slope_deg=float(grade),**extra,
                    seed_index=i%repeats,seeded=bool(seeded[i]),bank_index=int(out['seed_index'][i]),
                    active_controls=c,dispatched_controls=horizon,finite=valid,
                    survived=bool(out['survived'][i]) and valid,events=counts,first_event=first,
                    max_height_up_target_span=[float(v) if np.isfinite(v) else None for v in out['extrema'][i]],
                    best_stable_ticks=int(out['best_streaks'][i,0]),
                    best_tracking_ticks=int(out['best_streaks'][i,1]),
                    best_support_switches=int(out['best_streaks'][i,2]),
                    phase_tracking=phase_report,raw_gait=gait_report,gait_cycle=a4_report,post_success_fault=bool(out['post_success_fault'][i]),
                    durable_success=bool(counts['success'] and valid and out['survived'][i] and not out['post_success_fault'][i]),
                    resume_tracking_ticks=int(out['success_witness'][i,0]),
                    resume_support_switches=int(out['success_witness'][i,1]),
                    tracking_rmse=np.sqrt(sums[:3]/c).tolist() if c and valid else None,
                    world_x_displacement=float(out['final_qpos'][i,0]-out['initial_qpos'][i,0]) if valid else None,
                    mean_slip_mps=float(sums[4]/c) if c and valid else None,
                    mean_ctrl_excess=float(sums[5]/c) if c and valid else None,
                    mean_joint_excess=float(sums[6]/c) if c and valid else None))
        report=dict(mode=mode,initial_sha256={k:sha(v.tobytes()) for k,v in witness.items()},
                    rows=group_rows,zero_sgd=True)
        if a5:
            report.update(case=case['label'],joint_extrema_order=['negative_target_min','target_max','negative_qpos_min','qpos_max','abs_force_max'],
                initial_ctrl_sha256=sha(np.asarray(init.data.ctrl).tobytes()),
                model_force_range=np.asarray(env.mj_model.actuator_forcerange).tolist(),
                model_force_limited=np.asarray(env.mj_model.actuator_forcelimited).tolist(),
                reset_receipt=receipt(slot/('reset_group_%02d.json'%group)),reset_loads={k:np.asarray(init.metrics[k]).tolist() for k in
                    ('terrain_ground_normal_n','terrain_left_normal_n','terrain_right_normal_n','terrain_left_shin_n',
                     'terrain_right_shin_n','terrain_other_ground_n','terrain_other_ground_active','terrain_bodyweight_n')})
            if mode=='kneel':
                loads=report['reset_loads'];bw=np.asarray(loads['terrain_bodyweight_n'])
                bridge_case=plan.get('b3_support') and case.get('bank')=='bridge_eval.json'
                if bridge_case:b3_native_bridge_loads(np,loads,np.asarray(init.info['terrain_seed_index']))
                need((bridge_case or (np.all(np.asarray(loads['terrain_left_shin_n'])>.01*bw) and
                     np.all(np.asarray(loads['terrain_right_shin_n'])>.01*bw))) and
                     np.all(np.asarray(loads['terrain_ground_normal_n'])>.5*bw) and
                     np.all(np.asarray(loads['terrain_other_ground_n'])<=.01*bw) and
                     not any(loads['terrain_other_ground_active']) and
                     np.all(np.asarray(init.info['terrain_recovery']['curriculum'])) and
                     not np.any(np.asarray(init.info['terrain_recovery']['seeded_fall'])),
                     'A5_NATIVE_KNEEL_LOADS')
            if group==1 and not plan.get('kneel_learning'):
                old=json.loads((slot/'evaluation_group_00.json').read_bytes())
                need(old['initial_sha256']==report['initial_sha256'] and old['initial_ctrl_sha256']==report['initial_ctrl_sha256'],
                     'A5_NOMINAL_MATCHED_RESET')
        name='evaluation_group_%02d.json'%group
        groups.append(dict(name=name,**record(slot/name,report)));rows.extend(group_rows)
        print('RECOVERY_EVAL_GROUP',mode,flush=True)
        if plan.get('phase_commands'):
            need(not any(r['events']['command_protocol_fault'] for r in group_rows),'A2_COMMAND_PROTOCOL_FAULT')
        del run,task,env,init,out
        jax.clear_caches()
    need(len(rows)==plan['eval_episodes'] and
         sum(row['dispatched_controls'] for row in rows)==plan['eval_dispatched_controls_cap'],
         'RECOVERY_EVAL_COVERAGE')
    summary=[]
    for label,_ in arms:
        for group,mode in enumerate(plan['recovery_modes']):
            z=[r for r in rows if r['policy']==label and r['mode']==mode and
               (not a5 or r['case']==plan['a5_cases'][group]['label'])]
            summary.append(dict(policy=label,mode=mode,episodes=len(z),
                **(dict(case=plan['a5_cases'][group]['label'],functional_handoff=sum(r['functional_handoff'] for r in z),
                       durable_functional=sum(r['durable_functional'] for r in z)) if a5 else {}),
                valid=sum(r['finite'] for r in z),survived=sum(r['survived'] for r in z),
                actual_falls=sum(r['events']['fall_event'] for r in z),
                perturbed=sum(r['events']['perturbation'] for r in z),
                stabilized=sum(r['events']['stabilized']>0 for r in z),
                seeded_success=sum(r['events']['seeded_getup_success'] for r in z),
                curriculum_success=sum(r['events']['curriculum_success'] for r in z),
                physical_success=sum(r['events']['physical_fall_success'] for r in z),
                durable_success=sum(r['durable_success'] for r in z),
                **(dict(primary_functional=sum(r['gait_cycle']['primary_functional'] for r in z),
                         primary_functional_and_zero_excess=sum(r['gait_cycle']['primary_functional_and_zero_excess'] for r in z),
                         strict_motion_witness=sum(r['gait_cycle']['strict_motion_witness'] for r in z)) if a4 else {}),
                **({k:sum(r['events'][k] for r in z) for k in tr.A3_GAIT_EVENTS} if a3 else {}),
                **({k:sum(r['events'][k] for r in z) for k in tr.B_EVENTS} if stage_b else {}),
                **({k:sum(r['events'][k] for r in z) for k in tr.B3_EVENTS} if plan.get('b3_support') else {})))
    return dict(schema='IARL_V1_GETUP_MATCHED_EVAL_1',rows=rows,groups=groups,summary=summary,
                shared_reset=True,autoreset=False,new_training_steps=0,optimizer_updates=0,
                zero_sgd=True,mastery_certified=False)


def evaluate_a5(api,slot,plan):
    import mujoco
    np=api['np']
    parent=load_recovery_parent(api,plan)
    held=read_bank(plan,'eval_bank.json')
    banks={};bank_pins={}
    def make_env(evaluation=None,recovery_mode='mixed',case=None):
        bank=held
        if case.get('bank'):
            if not banks:
                base=environment_factory(api,plan,slot,'worker.json')()
                receipt_model=tr.configure_recovery_contact(base,to_mjx=False)
                need(receipt_model['model_sha256']==RECOVERY_PRIOR_MODEL,'A5_MODEL_DRIFT')
                record(slot/'recovery_contact_model.json',receipt_model)
                for name,seed in zip(('kneel_train.json','kneel_eval.json'),plan['kneel_contract']['seeds']):
                    x=tr.build_crouch_bank(mujoco,base.mj_model,seed=seed,model_sha256=RECOVERY_PRIOR_MODEL,
                                         per_posture=4,posture='kneel')
                    banks[name]=x
                    bank_pins[name]=record(slot/name,{**x,**{k:x[k].tolist() for k in ('qpos','qvel','ctrl')}})
                need(not any(np.array_equal(a,b) for a in banks['kneel_train.json']['qpos']
                             for b in banks['kneel_eval.json']['qpos']),'A5_KNEEL_BANK_OVERLAP')
                del base
            bank=banks[case['bank']]
        return environment_factory(api,plan,slot,'worker.json',fallen_bank=bank)(
            evaluation=evaluation,recovery_mode=recovery_mode,bounded_nominal=case['bounded'])
    result=evaluate_recovery(api,make_env,api['nets'],parent,parent,slot,plan,
                             arms=(('PROGRESSIVE_R10',parent),))
    result.update(operation=plan['operation'],retained=plan['a5_retained'],gait_contract=plan['gait_contract'],
        functional_contract=plan['functional_contract'],kneel_banks=bank_pins,
        trace_fields=list(tr.A4_TRACE_FIELDS),trace_layout='time,lane,field; float32 NPY')
    record(slot/'evaluation.json',result)
    record(slot/'worker_complete.json',dict(evaluation=receipt(slot/'evaluation.json'),
        retained=plan['a5_retained'],kneel_banks=bank_pins,new_training_steps=0,optimizer_updates=0))
    print('IARL_V1_STAGE_A5_ADMISSION_COMPLETE',flush=True)


def evaluate_a4(api,slot,plan):
    arms=[(a['label'],load_recovery_parent(api,plan,row=a['checkpoint'],slot=a['slot']))
          for a in plan['a4_arms']]
    factory=environment_factory(api,plan,slot,'worker.json',fallen_bank=read_bank(plan,'eval_bank.json'))
    result=evaluate_recovery(api,factory,api['nets'],arms[0][1],arms[-1][1],slot,plan,arms=arms)
    result.update(operation=plan['operation'],retained=plan['a4_retained'],gait_contract=plan['gait_contract'],
                  trace_fields=list(tr.A4_TRACE_FIELDS),trace_layout='time,lane,field; float32 NPY',
                  reward_contract=plan['a4_reward_contract'])
    record(slot/'evaluation.json',result)
    record(slot/'worker_complete.json',dict(evaluation=receipt(slot/'evaluation.json'),
        retained=plan['a4_retained'],new_training_steps=0,optimizer_updates=0))
    print('IARL_V1_STAGE_A4_EVAL_COMPLETE',flush=True)


def evaluate_a2(api,slot,plan):
    """Early worker branch: no optimizer initialization or PPO invocation."""
    jax,np,serialization=api['jax'],api['np'],api['serialization']
    original=load_recovery_parent(api,plan)
    arms=[('RECOVERY_R38',original)]
    for label,row in zip(plan['policies'][1:],plan['a2_retained']['checkpoints']):
        pin=row['policy']
        raw=read_pinned(Path(plan['a2_retained']['slot'])/pin['name'],pin)
        pair=serialization.from_bytes(api['original'],raw)
        exact(jax,np,serialization.msgpack_restore(raw),serialization.to_state_dict(pair),'A2_POLICY_BYTES')
        need(float(np.asarray(pair[0].count))==row['normalizer_count'],'A2_NORMALIZER')
        arms.append((label,pair))
    factory=environment_factory(api,plan,slot,'worker.json',fallen_bank=read_bank(plan,'eval_bank.json'))
    result=evaluate_recovery(api,factory,api['nets'],original,arms[-1][1],slot,plan,arms=arms)
    result.update(operation=plan['operation'],phase_commands=True,retained=plan['a2_retained'])
    record(slot/'evaluation.json',result)
    record(slot/'worker_complete.json',dict(evaluation=receipt(slot/'evaluation.json'),
        retained=plan['a2_retained'],new_training_steps=0,optimizer_updates=0))
    print('IARL_V1_STAGE_A2_EVAL_COMPLETE',flush=True)


def a3_plan_check(plan):
    """One bounded integration check of the actual A3 environment and
    generated trainer source. No learning and no repeated model admission."""
    import tempfile
    import unittest
    from m462_ppo_warmstart_run import sample_gpu
    before=sample_gpu()
    need(before['total_mib']==12288 and 'RTX 3060' in before['name'] and
         before['used_mib']<plan['sampled_gpu_mib_cap'],'A3_CHECK_GPU')
    slot=Path(tempfile.mkdtemp(prefix='iarl_v1_a3_check_',dir=STORAGE))
    record(slot/'check.claim.json',dict(source=plan['source'],scope='A3_MIXED_AND_RESUME_ZERO_SGD'))
    print('IARL_V1_A3_CHECK_SLOT='+str(slot),flush=True)
    suite=unittest.defaultTestLoader.loadTestsFromName('research.active_recovery.test_terrain_recovery.TerrainRecoveryTest')
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    need(tests.wasSuccessful() and tests.testsRun>=19,'A3_FOCUSED_REGRESSIONS')
    api=prepare_native(plan)
    jax,jp,np=api['jax'],api['jp'],api['np']
    wrapper,registry=api['wrapper'],api['registry']
    parent=load_recovery_parent(api,plan)
    generated=generated_ppo_source(api['raw'],api['add_fullstate_hooks'],recovery=True,resume_learning=True)
    # Ensure that this pinned trainer actually carries env_state across
    # epochs when num_resets_per_eval=0. No extra reset hidden in a hook.
    need(generated.count('env_state = reset_fn(key_envs) if num_resets_per_eval > 0 else env_state')==1,
         'A3_CONTINUOUS_COLLECTOR_SOURCE')
    task=plan['task']
    need(plan['training_resets_per_eval']==0 and
         (plan['training_eval_count']-1)*5==task['proposed_rollouts_per_stage']==20 and
         plan['checkpoint_rollouts']==[5,10,15,20] and
         task['steps_per_rollout']*20==plan['new_training_steps_cap'] and
         task['updates_per_rollout']*20==plan['expected_adam_updates'],'A3_PPO_SCHEDULE')
    train=read_bank(plan,'train_bank.json')
    env=environment_factory(api,plan,slot,'check.claim.json',fallen_bank=train)()
    n=32
    keys=jax.random.split(jax.random.PRNGKey(2601962),n)
    mk=jax.random.split(jax.random.PRNGKey(2601963),n)
    rand=tr.slope_randomizer(jax,jp,registry.get_domain_randomizer(api['ENV']),env._floor_geom_id,recovery=True)
    mixed=training_wrapper(api,plan,env,episode_length=2,action_repeat=1,
                           randomization_fn=functools.partial(rand,rng=mk))
    init=jax.jit(mixed.reset)(keys);jax.block_until_ready(init)
    seeded=np.asarray(init.info['terrain_seeded_start'])
    need(np.any(seeded) and np.any(~seeded) and
         np.all(np.asarray(init.info['terrain_recovery']['curriculum'])==seeded),'A3_MIXED_RESET')
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    def one(state):
        action,_=policy(state.obs,jax.random.PRNGKey(0))
        return mixed.step(state,action)
    run=jax.jit(one);mid=run(init);jax.block_until_ready(mid)
    after=run(mid);jax.block_until_ready(after)
    continuing=np.asarray(mid.done)==0
    done=np.asarray(after.done)==1
    need(np.any(continuing&seeded) and np.all(done[continuing]) and
         np.all(np.asarray(mid.info['terrain_valid'])==1) and
         np.all(np.asarray(after.info['terrain_valid'])==1) and
         not np.any(np.asarray(mid.info['getup_command_protocol_fault'])) and
         not np.any(np.asarray(after.info['getup_command_protocol_fault'])) and
         not np.any(np.asarray(after.info['getup_success'])),'A3_MIXED_TERMINAL')
    def subset(tree):return jax.tree_util.tree_map(lambda x:np.asarray(x)[done],tree)
    exact(jax,np,subset(init.data.qpos),subset(after.data.qpos),'A3_AUTORESET_QPOS')
    exact(jax,np,subset(init.obs),subset(after.obs),'A3_AUTORESET_OBS')
    for k in ('terrain_recovery','terrain_a3_gait','terrain_desired_command','command'):
        exact(jax,np,subset(init.info[k]),subset(after.info[k]),'A3_AUTORESET_'+k)
    need(not np.array_equal(np.asarray(init.info['rng']),np.asarray(after.info['rng'])),'A3_AUTORESET_RNG')
    del run,mixed,env,init,mid,after
    jax.clear_caches()
    # Actual Resume exposure using the same balanced held-out crouch keys
    # as A2, one frozen parent arm only and a short horizon.
    factory=environment_factory(api,plan,slot,'check.claim.json',fallen_bank=read_bank(plan,'eval_bank.json'))
    small=dict(plan,recovery_modes=['crouch'],eval_horizon=256,eval_episodes=8,
               eval_dispatched_controls_cap=2048)
    ev=evaluate_recovery(api,factory,api['nets'],parent,parent,slot,small,
                         arms=(('PROGRESSIVE_R10',parent),))
    rows=ev['rows'];resume=sum(x['events']['resume_controls'] for x in rows)
    gait=sum(x['events']['gait_controls'] for x in rows)
    need(all(x['finite'] for x in rows) and resume>0 and gait>0,'A3_RESUME_SMOKE')
    gpu=sample_gpu()
    need(gpu['total_mib']==12288 and gpu['used_mib']<plan['sampled_gpu_mib_cap'],'A3_CHECK_GPU_FINAL')
    result=dict(schema='IARL_V1_A3_NATIVE_SMOKE_1',source=plan['source'],
        base_plan_sha256=sha(canonical(plan)),model_sha256=RECOVERY_PRIOR_MODEL,
        focused_tests=tests.testsRun,projected_ppo_sha256=sha(generated.encode()),
        mixed_lanes=n,mixed_dispatched_controls=2*n,mixed_autoreset_verified=True,
        evaluation_episodes=8,evaluation_dispatched_controls=2048,evaluation_finite=True,
        resume_controls=resume,gait_controls=gait,evaluation_group=receipt(slot/'evaluation_group_00.json'),
        gpu_samples=[before,gpu],new_training_steps=0,optimizer_updates=0,
        scientific_acceptance=False)
    record(slot/'check.json',result)
    print('IARL_V1_A3_CHECK_COMPLETE '+str(slot),flush=True)
    return slot


def recovery_check():
    """Reuse admitted whole-body model and full-fall banks. Generate only
    Stage A states, then a short matched reachability and lifecycle check."""
    import tempfile
    import unittest
    plan=recovery_base_plan()
    from m462_ppo_warmstart_run import sample_gpu
    before=sample_gpu()
    need(before['total_mib']==12288 and before['used_mib']<plan['sampled_gpu_mib_cap'],'RECOVERY_CHECK_GPU')
    slot=Path(tempfile.mkdtemp(prefix='iarl_v1_recovery_check_',dir=STORAGE))
    record(slot/'check.claim.json',dict(scope='PROGRESSIVE_A_REACHABILITY_ZERO_SGD',source=plan['source']))
    print('IARL_V1_RECOVERY_CHECK_SLOT='+str(slot),flush=True)
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(
        'research.active_recovery.test_terrain_recovery.TerrainRecoveryTest'))
    need(tests.wasSuccessful() and tests.testsRun>=11,'RECOVERY_TESTS')
    api=prepare_native(plan)
    import mujoco
    jax,jp,np=api['jax'],api['jp'],api['np']
    wrapper,registry=api['wrapper'],api['registry']
    parent=load_recovery_parent(api,plan)
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    gen=generated_ppo_source(api['raw'],api['add_fullstate_hooks'],recovery=True)
    base=environment_factory(api,plan,slot,'check.claim.json')()
    model=tr.configure_recovery_contact(base,to_mjx=False)
    need(model['model_sha256']==RECOVERY_PRIOR_MODEL,'PROGRESSIVE_MODEL_DRIFT')
    model_pin=record(slot/'recovery_contact_model.json',model)
    previous=plan['retained_recovery']['check']
    retained=json.loads(read_pinned(Path(previous['path'])/'eval_bank.json',previous['banks']['eval_bank.json']))
    for k in ('qpos','qvel'):retained[k]=np.asarray(retained[k],np.float32)
    train=tr.build_crouch_bank(mujoco,base.mj_model,seed=RECOVERY_BANK_SEEDS[0],
                              model_sha256=model['model_sha256'],per_posture=4)
    held=tr.build_crouch_bank(mujoco,base.mj_model,seed=RECOVERY_BANK_SEEDS[1],
                             model_sha256=model['model_sha256'],per_posture=4)
    need(not any(np.array_equal(a,b) for a in train['qpos'] for b in held['qpos']),'CROUCH_BANK_OVERLAP')
    eval_bank={**retained,'posture':retained['posture']+held['posture'],
               'qpos':np.concatenate((retained['qpos'],held['qpos'])),
               'qvel':np.concatenate((retained['qvel'],held['qvel'])),
               'ctrl':np.concatenate((retained['qpos'][:,7:],held['ctrl'])),
               'contact_witnesses':retained['contact_witnesses']+held['contact_witnesses'],
               'crouch_seed':held['seed']}
    banks={}
    for name,bank in (('train_bank.json',train),('eval_bank.json',eval_bank)):
        banks[name]=record(slot/name,{**bank,**{k:bank[k].tolist() for k in ('qpos','qvel','ctrl')}})
    from brax.envs.wrappers.training import EpisodeWrapper
    def setup(bank,mode,n,seed,expanded=True,mixed=False,episode_length=1000):
        env=environment_factory(api,plan,slot,'check.claim.json',fallen_bank=bank)(
            evaluation=None if mixed else (0.,.2),recovery_mode=mode,expanded=expanded)
        mk=jax.random.split(jax.random.PRNGKey(seed),n)
        rk=jax.random.split(jax.random.PRNGKey(seed+1),n)
        rand=tr.slope_randomizer(jax,jp,registry.get_domain_randomizer(api['ENV']),env._floor_geom_id,
            angles=None if mixed else np.zeros(n,np.float32),recovery=True)
        kwargs=dict(episode_length=episode_length,action_repeat=1)
        if mixed:
            task=training_wrapper(api,plan,env,randomization_fn=functools.partial(rand,rng=mk),**kwargs)
        else:
            task=EpisodeWrapper(wrapper.BraxDomainRandomizationVmapWrapper(env,
                functools.partial(rand,rng=mk)),**kwargs)
        return env,task,rk
    n=plan['bank_check_lanes'];reaches=[];checks=[]
    target_envelope=dict(joint_names=[base.mj_model.joint(i).name for i in range(1,30)],
        default_pose=np.asarray(base._default_pose).tolist(),joint_range=base.mj_model.jnt_range[1:].tolist(),
        ctrl_range=base.mj_model.actuator_ctrlrange.tolist(),force_range=base.mj_model.actuator_forcerange.tolist())
    # Both policies are identical here; compare only the action mapping.
    # Reuse a materialized reset for the same randomizer keys and model.
    for mode,bank,seed in (('crouch',held,2601940),('prone',retained,2601942)):
        if mode=='crouch':
            # Constructor expects either the crouch-only or combined bank.
            bank=held
        env,task,keys=setup(bank,mode,n,seed)
        init=jax.jit(task.reset)(keys);jax.block_until_ready(init)
        need(np.all(np.asarray(init.metrics['terrain_valid'])==1) and
             np.all(np.asarray(init.info['terrain_seeded_start'])) and
             set(np.asarray(init.info['terrain_seed_index']).tolist())==set(range(4)),'PROGRESSIVE_BANK_NATIVE')
        initial=jax.device_get(dict(initial_qpos=init.data.qpos,initial_qvel=init.data.qvel,
            initial_obs=init.obs['state'],initial_privileged_obs=init.obs['privileged_state']))
        for expanded in (False,True):
            e,t,k=setup(bank,mode,n,seed,expanded=expanded)
            other=jax.jit(t.reset)(k);jax.block_until_ready(other)
            # Different reset compilation can cause last-bit differences;
            # enforce one shared actual reset and equal physical model.
            need(e._recovery_contact_receipt['model_sha256']==model['model_sha256'],
                 'REACHABILITY_MODEL')
            need(np.all(np.asarray(other.metrics['terrain_valid'])==1),'REACHABILITY_RESET')
            ev=jax.device_get(jax.jit(lambda pair,state:evaluation_scan(
                jax,jp,t,api['networks'].make_inference_fn(api['nets']),pair,state,128,recovery=True))(parent,init))
            exact(jax,np,initial,{k:ev[k] for k in initial},'REACHABILITY_SHARED_RESET')
            need(not np.any(ev['fault']),'REACHABILITY_NONFINITE')
            reaches.append(dict(mode=mode,expanded=expanded,lanes=n,dispatched_controls=n*128,
                active_controls=ev['count'].tolist(),bank_indices=ev['seed_index'].tolist(),
                initial_height=initial['initial_qpos'][:,2].tolist(),
                maxima=[[float(x) if np.isfinite(x) else None for x in row] for row in ev['extrema']],
                event_names=list(RECOVERY_EVENTS+A2_DIAGNOSTICS),event_totals=ev['event_totals'].tolist(),
                joint_extrema_order=['negative_target_min','target_max','negative_qpos_min','qpos_max','abs_force_max'],
                joint_extrema=[[[float(x) if np.isfinite(x) else None for x in v] for v in row] for row in ev['joint_extrema']]))
            del e,t,k,other,ev
            jax.clear_caches()
        checks.append(dict(mode=mode,all_bank_indices_verified=True,lanes=n))
        del env,task,keys,init
    reach_pin=record(slot/'reachability.json',dict(schema='IARL_V1_PROGRESSIVE_TARGET_PAIRED_1',
        model_sha256=model['model_sha256'],target_envelope=target_envelope,arms=reaches,zero_sgd=True,mastery_certified=False))
    # Check the actual mixed training wrapper at bounded width; do not
    # repeat the 8192-lane physical qualification already completed.
    n=plan['mixed_check_lanes']
    env,mixed,keys=setup(train,'mixed',n,2601950,mixed=True,episode_length=2)
    initial=jax.jit(mixed.reset)(keys);jax.block_until_ready(initial)
    seeded=np.asarray(initial.info['terrain_seeded_start']);flat=np.arange(n)%8<6
    need(np.any(seeded) and np.any(flat&~seeded) and not np.any(seeded&~flat),'RECOVERY_MIXED_STRATA')
    need(np.all(np.asarray(initial.info['terrain_recovery']['curriculum'])==seeded) and
         set(np.asarray(initial.info['terrain_seed_index'])[seeded].tolist())==set(range(4)),
         'CURRICULUM_SEED_IDENTITY')
    def one(state):
        action,_=policy(state.obs,jax.random.PRNGKey(0))
        return mixed.step(state,action)
    run=jax.jit(one);mid=run(initial);jax.block_until_ready(mid)
    continuing=seeded&(np.asarray(mid.done)==0)
    need(np.any(continuing) and np.all(np.asarray(mid.info['terrain_recovery']['age'])[continuing]==1),
         'RECOVERY_SAME_EPISODE')
    after=run(mid);jax.block_until_ready(after)
    done=np.asarray(after.done)==1
    need(np.all(done[continuing]) and np.all(np.asarray(mid.info['terrain_valid'])==1) and
         np.all(np.asarray(after.info['terrain_valid'])==1) and
         not np.any(np.asarray(mid.info['getup_success'])) and
         not np.any(np.asarray(after.info['getup_success'])),'RECOVERY_AUTORESET_TERMINAL')
    def subset(tree):return jax.tree_util.tree_map(lambda x:np.asarray(x)[done],tree)
    exact(jax,np,subset(initial.data.qpos),subset(after.data.qpos),'RECOVERY_AUTORESET_QPOS')
    exact(jax,np,subset(initial.obs),subset(after.obs),'RECOVERY_AUTORESET_OBS')
    for k in initial.info['terrain_first_info']:
        exact(jax,np,subset(initial.info[k]),subset(after.info[k]),'RECOVERY_AUTORESET_'+k)
    need(not np.array_equal(np.asarray(initial.info['rng']),np.asarray(after.info['rng'])),'RECOVERY_AUTORESET_RNG')
    gpu=sample_gpu()
    need(gpu['total_mib']==12288 and gpu['used_mib']<plan['sampled_gpu_mib_cap'],'RECOVERY_CHECK_GPU_FINAL')
    result=dict(schema='IARL_V1_RECOVERY_SHORT_CHECK_1',source=plan['source'],
        base_plan_sha256=sha(canonical(plan)),banks=banks,checks=checks,reachability=reach_pin,
        contact_model=model_pin,model_sha256=model['model_sha256'],whole_body_contact_verified=True,
        focused_tests=tests.testsRun,all_bank_indices_verified=True,autoreset_verified=True,
        same_episode_verified=True,mixed_verified=True,evaluation_scan_verified=True,
        mixed_lanes=n,mixed_seeded_lanes=int(seeded.sum()),gpu_samples=[before,gpu],
        new_training_steps=0,optimizer_updates=0,projected_ppo_sha256=sha(gen.encode()),
        scientific_acceptance=False)
    record(slot/'check.json',result)
    print('IARL_V1_RECOVERY_CHECK_COMPLETE '+str(slot),flush=True)


def short_check():
    """One bounded integration smoke, no optimizer or learner updates.

    Same pinned source, M37 import, projection, slope model and collector ABI
    as Owner training. Five physical resets and five controls. No evaluation
    mastery claim, no consumption of the Owner training digest.
    """
    import tempfile
    plan=make_plan()
    slot=Path(tempfile.mkdtemp(prefix='iarl_v1_terrain_check_',dir=STORAGE))
    record(slot/'check.claim.json',dict(scope='FIVE_RESETS_FIVE_CONTROLS_ZERO_SGD',
                                        source=plan['source']))
    print('IARL_V1_TERRAIN_CHECK_SLOT='+str(slot),flush=True)
    import unittest
    suite=unittest.defaultTestLoader.loadTestsFromName(
        'research.active_recovery.test_terrain_recovery.TerrainRecoveryTest')
    results=unittest.TextTestRunner(verbosity=2).run(suite)
    need(results.wasSuccessful() and results.testsRun>=8,'FOCUSED_REGRESSION')
    from m462_ppo_warmstart_run import sample_gpu
    before=sample_gpu()
    need(before['total_mib']==12288 and before['used_mib']<plan['sampled_gpu_mib_cap'],'CHECK_GPU')
    api=prepare_native(plan)
    jax,jp,np=api['jax'],api['jp'],api['np']
    wrapper,registry,ENV=api['wrapper'],api['registry'],api['ENV']
    gen=generated_ppo_source(api['raw'],api['add_fullstate_hooks'])
    compile(gen,'<V1 terrain checked PPO projection>','exec')
    make_env=environment_factory(api,plan,slot,'check.claim.json')
    env=make_env()
    angles=np.asarray([0.,5.,-5.,10.,-10.],np.float32)
    model_keys=jax.random.split(jax.random.PRNGKey(2601640),5)
    reset_keys=jax.random.split(jax.random.PRNGKey(2601641),5)
    randomizer=tr.slope_randomizer(jax,jp,registry.get_domain_randomizer(ENV),
                                  env._floor_geom_id,angles=angles)
    from brax.envs.wrappers.training import EpisodeWrapper
    batched=wrapper.BraxDomainRandomizationVmapWrapper(env,
                                 functools.partial(randomizer,rng=model_keys))
    task=checked_reset(api,plan,EpisodeWrapper(batched,episode_length=1000,action_repeat=1))
    # Exercise io_callback's real GPU-to-CPU placement as well (the PPO
    # failure branch uses this primitive). No physics or optimizer here.
    probe=jax.jit(lambda x:jax.experimental.io_callback(
        lambda v:np.asarray(v,dtype=np.int32),jax.ShapeDtypeStruct((),jp.int32),x))
    need(int(jax.device_get(probe(jp.asarray(1,jp.int32))))==1,'IO_CALLBACK_PROBE')
    policy=api['networks'].make_inference_fn(api['nets'])(
        (api['original'][0],api['original'][1].policy),deterministic=True)
    @jax.jit
    def one(keys):
        s=task.reset(keys)
        observation=s.obs
        valid=s.metrics['terrain_valid'];dist=s.metrics['terrain_min_plane_dist']
        a,_=policy(observation,jax.random.PRNGKey(0))
        nxt=task.step(s,a)
        return (observation,a,valid,dist,
                nxt.metrics['terrain_valid'],nxt.metrics['terrain_min_plane_dist'],
                nxt.data.qpos,nxt.info['terrain_valid'])
    obs,a,valid,dist,after,after_dist,qpos,transport=jax.device_get(one(reset_keys))
    need(obs['state'].shape==(5,103) and obs['privileged_state'].shape==(5,216)
         and a.shape==(5,29) and qpos.shape==(5,36)
         and np.isfinite(a).all() and np.all(valid==1) and np.all(after==1)
         and np.all(transport==after) and np.isfinite(dist).all()
         and float(np.min(dist))>=-plan['reset_penetration_limit_m'],'SHORT_NATIVE')
    after_gpu=sample_gpu()
    need(after_gpu['total_mib']==12288 and after_gpu['used_mib']<plan['sampled_gpu_mib_cap'],'CHECK_GPU_FINAL')
    result=dict(schema='IARL_V1_TERRAIN_SHORT_CHECK_1',source=plan['source'],
                focused_tests=results.testsRun,gpu_samples=[before,after_gpu],
                worker_jax_platforms=WORKER_PLATFORMS,default_backend=jax.default_backend(),
                reset_callback_exercised=True,io_callback_exercised=True,
                angles=angles.tolist(),physical_resets=5,physical_controls=5,
                reset_min_plane_dist=dist.tolist(),post_min_plane_dist=after_dist.tolist(),
                observation_shapes={k:list(v.shape) for k,v in obs.items()},
                action_shape=list(a.shape),new_training_steps=0,optimizer_updates=0,
                projected_ppo_sha256=sha(gen.encode()),scientific_acceptance=False)
    print('IARL_V1_TERRAIN_CHECK_COMPLETE '+str(record(slot/'check.json',result)),flush=True)


def supervise(digest):
    from m462_ppo_warmstart_run import sample_gpu
    need(len(digest)==64 and all(x in '0123456789abcdef' for x in digest),'DIGEST')
    plan,raw=plan_for_digest(digest)
    slot=STORAGE/('iarl_v1_terrain_once_'+digest)
    slot.mkdir(mode=0o700) # exclusive consumption, no automatic retries
    write(slot/'plan.json',raw)
    record(slot/'claim.json',dict(plan_sha256=digest,supervisor_pid=os.getpid()))
    print('IARL_V1_TERRAIN_SLOT='+str(slot),flush=True)
    t=time.monotonic();process=None;peak=0;error=None;rc=None
    try:
        def resources():
            nonlocal peak
            g=sample_gpu()
            need(g['total_mib']==12288 and 'RTX 3060' in g['name'],'GPU_ID')
            peak=max(peak,g['used_mib'])
            need(g['used_mib']<plan['sampled_gpu_mib_cap'],'GPU_CAP')
            need(shutil.disk_usage(STORAGE).free>=FREE_RESERVE,'DISK_RESERVE')
            need(sum(p.stat().st_size for p in slot.rglob('*') if p.is_file())<=OUTPUT_CAP,'OUTPUT_CAP')
            need(time.monotonic()-t<plan['deadline_seconds'],'DEADLINE')
            if (slot/'worker.log').exists():need((slot/'worker.log').stat().st_size<=LOG_CAP,'LOG_CAP')
        resources()
        with (slot/'worker.log').open('xb') as log:
            process=subprocess.Popen([sys.executable,'-B','-m','research.active_recovery.terrain_runtime','--worker',digest],
                     cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            offset=0
            def display():
                nonlocal offset
                with (slot/'worker.log').open('rb') as stream:
                    stream.seek(offset)
                    data=stream.read()
                    if data:
                        print(data.decode(errors='replace'),end='',flush=True)
                        offset=stream.tell()
            while process.poll() is None:
                resources();display()
                time.sleep(2)
            rc=process.wait();display()
        resources()
        need(rc==0 and (slot/'worker_complete.json').is_file(),'WORKER_FAILED')
        complete=json.loads((slot/'worker_complete.json').read_bytes())
        need(complete['evaluation']==receipt(slot/'evaluation.json'),'FINAL_EVAL_RECEIPT')
        if plan['schema'] in (B2_SCHEMA,B3_SCHEMA,B4_SCHEMA,CP3_SCHEMA):
            import io
            import numpy as np
            need(complete['training']==receipt(slot/'training.json') and complete['zero_sgd_evaluation'] is True,'B_TRAIN_RECEIPT')
            train=json.loads((slot/'training.json').read_bytes())
            cp3=plan['schema']==CP3_SCHEMA
            if cp3:
                admission=json.loads((slot/'b4_admission.json').read_bytes())
                need(admission==dict(banks=plan['b_retained']['banks'],native=plan['native_archive_sha256'],
                    parent=plan['recovery_parent']['policy'],model=tr.CP3_PD_SHA),'CP3_ADMISSION')
                initial=json.loads((slot/'initial.json').read_bytes())
                need(initial==dict(policy_exact=True,steps=0,adam=0,normalizer_count=plan['recovery_parent']['normalizer_count'])
                     and len(train['checkpoints'])==1 and train['historical_steps']==plan['history_steps']
                     and train['generated']==receipt(slot/'terrain_brax_generated.py')
                     and train['generated']['sha256']==plan['r4_generated_sha256'],'CP3_INITIAL')
                cp=train['checkpoints'][0]
                need(cp['steps']==1310720 and cp['adam']==200 and cp['normalizer_count']==initial['normalizer_count']+cp['steps']
                     and cp['policy']['sha256']!=plan['recovery_parent']['policy']['sha256'] and
                     train['actor_delta_l2']>0 and train['critic_delta_l2']>0,'CP3_LEARNING')
                decision=json.loads(read_pinned(slot/'pilot_decision.json',train['pilot_decision']))
                counts=decision['rows']
                need(counts['bridge']>0 and counts['nominal']>0 and counts['kneel']==0 and
                     sum(counts.values())==cp['steps'],'CP3_PILOT_ROWS')
                if plan.get('cp3_transfer'):
                    for filename,pin in plan['redesign_banks'].items():read_pinned(slot/filename,pin)
                    parts=decision['bridge_bonus_parts']
                    starts=round(5*train['metrics']['training/getup_bcl_bridge_first_control_per_rollout'])
                    cost=decision['bridge_retreat_cost']
                    poses=decision['bridge_poses']
                    need(set(poses)=={'1','2','3','4'},'TRANSFER_POSE_KEYS')
                    for key,total in [('rows',counts['bridge']),('transfer_bonus',decision['bridge_bonus_total']),
                                      ('reach_bonus',parts['reach']),('retreat_cost',cost)]:
                        need(all(0<=v[key]==5*train['metrics'][f'training/b3_pose_{i}_{key}']
                                 for i,v in poses.items()) and
                             math.isclose(sum(v[key] for v in poses.values()),total,
                                          rel_tol=0 if key=='rows' else 1e-5,
                                          abs_tol=.1 if key=='rows' else 1e-6),'TRANSFER_POSE_'+key)
                    need(plan['cp3_transfer']['retreat_cap']==tr.B3_RETREAT_CAP and
                         cost==5*train['metrics']['training/getup_b3_retreat_cost_per_rollout'] and
                         0<=cost<=starts*tr.B3_RETREAT_CAP+1e-4 and
                         decision['bridge_bonus_total']+cost<=starts*.50+1e-4,'TRANSFER_RETREAT_ACCOUNTING')
                    need(plan['cp3_transfer']['caps']==tr.B3_CREDIT_CAPS and set(parts)==set(tr.B3_CREDIT_CAPS)
                         and all(0<=parts[k]<=starts*cap+1e-4 and
                                 parts[k]==5*train['metrics']['training/getup_b3_'+k+'_bonus_per_rollout']
                                 for k,cap in tr.B3_CREDIT_CAPS.items())
                         and math.isclose(sum(parts.values()),decision['bridge_bonus_total'],rel_tol=1e-5,abs_tol=1e-6),
                         'TRANSFER_BONUS_ACCOUNTING')
                    strata=decision['strata']
                    need(set(strata)=={'near','left','right'} and min(strata.values())>0 and
                         sum(strata.values())==counts['deep_crouch'] and counts['original_crouch']>0 and
                         all(round(5*train['metrics']['training/bcl_'+k+'_rows'])==v for k,v in counts.items()),
                         'TRANSFER_PILOT_ROWS')
                else:need(counts['bridge']+counts['nominal']==cp['steps'],'CP3_ORIGINAL_ROWS')
            elif plan['schema']==B4_SCHEMA:
                admission=json.loads((slot/'b4_admission.json').read_bytes())
                retained=plan['b3_retained_banks'];evidence=plan['b4_r5_probe_evidence']
                need(admission['banks']==retained['banks'] and admission['retained_banks']==retained and
                     admission['retained_r5']==evidence and admission['selected']==plan['b2_retained_screening']['selected'] and
                     admission['probe']==evidence['pins']['b2_probe.json'] and
                     admission['zero_sgd'] is True and admission['new_bank_attempts']==0 and
                     admission['new_probe_controls']==0 and admission['new_screening_controls']==0 and
                     train['historical_steps']==plan['history_steps'],'B4_ADMISSION_RECEIPT')
                bridge_train=b3_read_bank(slot,plan,'bridge_train.json',admission['banks']['bridge_train.json'])
                bridge_eval=b3_read_bank(slot,plan,'bridge_eval.json',admission['banks']['bridge_eval.json'])
                b3_check_bank_overlap(np,plan,bridge_train,bridge_eval)
                probe=json.loads(read_pinned(slot/'b2_probe.json',admission['probe']))
                need(probe['trace']==evidence['pins']['b2_probe.npz'],'B4_R5_TRACE_PIN')
                b4_verify_probe_readback(np,slot,plan,probe,bridge_train)
                decision=b4_exploratory_report(probe,plan['b4_contract'])
                need(decision['accepted'] and all(admission[k]==v for k,v in decision.items()),'B4_ADMISSION_READBACK')
            elif plan['schema']==B3_SCHEMA:
                admission=json.loads((slot/'b3_admission.json').read_bytes())
                need(admission['accepted'] is True and admission['zero_sgd'] is True and
                     admission['new_screening_controls']==0 and admission['retained_r4']==plan['b3_r4_evidence'] and
                     admission['selected']==plan['b2_retained_screening']['selected'] and
                     train['historical_steps']==plan['history_steps'] and
                     admission['banks']==plan['b3_retained_banks']['banks'] and
                     admission['retained_banks']==plan['b3_retained_banks'] and
                     admission['new_bank_attempts']==0,'B3_ADMISSION_RECEIPT')
                bridge_train=b3_read_bank(slot,plan,'bridge_train.json',admission['banks']['bridge_train.json'])
                bridge_eval=b3_read_bank(slot,plan,'bridge_eval.json',admission['banks']['bridge_eval.json'])
                b3_check_bank_overlap(np,plan,bridge_train,bridge_eval)
                probe=json.loads(read_pinned(slot/'b2_probe.json',admission['probe']))
                with np.load(io.BytesIO(read_pinned(slot/'b2_probe.npz',probe['trace'])),allow_pickle=False) as data:
                    arrays={k:data[k] for k in data.files}
                for label in ('legacy','anchored'):
                    b2_verify_probe_clock(np,arrays[label+'_live'],arrays[label+'_clock'],arrays[label+'_truncation'],
                        plan['b2_probe']['controls'],plan['b2_probe']['lanes'])
                shared=b2_verify_shared_probe(np,arrays,plan['b2_probe'])
                b3_verify_probe_bank(np,arrays,bridge_train)
                recomputed=b3_probe_report(np,arrays,plan['b2_probe'],plan['b3_contract'])
                ranges=b2_admitted_joint_ranges(np,plan,arrays['model_joint_range'])
                need(recomputed['accepted'] and all(probe[k]==v for k,v in {**shared,**recomputed}.items()) and
                     probe['joint_attribution']==b2_joint_attribution(np,arrays,ranges) and
                     probe['wrapped_clock_verified'] is True,'B3_PROBE_READBACK')
            else:
                admission=json.loads((slot/'b2_admission.json').read_bytes())
                need(admission['accepted'] is True and admission['selected'] in plan['b2_parents'] and
                     admission['selection']==receipt(slot/'selection'/'evaluation.json') and
                     admission['probe']==receipt(slot/'b2_probe.json') and
                     train['historical_steps']==admission['selected']['row']['historical_steps']+admission['selected']['row']['steps'],
                     'B2_ADMISSION_RECEIPT')
                selection=json.loads(read_pinned(slot/'selection'/'evaluation.json',admission['selection']))
                chosen,reports=b2_select_parent(np,selection['rows'],plan['b2_parents'])
                selection_report=json.loads(read_pinned(slot/'b2_selection.json',admission['selection_report']))
                need(chosen==admission['selected']==selection_report['selected'] and reports==selection_report['reports'],
                     'B2_SELECTION_READBACK')
                probe=json.loads(read_pinned(slot/'b2_probe.json',admission['probe']))
                with np.load(io.BytesIO(read_pinned(slot/'b2_probe.npz',probe['trace'])),allow_pickle=False) as data:
                    for label in ('legacy','anchored'):
                        b2_verify_probe_clock(np,data[label+'_live'],data[label+'_clock'],data[label+'_truncation'],
                            plan['b2_probe']['controls'],plan['b2_probe']['lanes'])
                    arrays={k:data[k] for k in data.files}
                    shared=b2_verify_shared_probe(np,arrays,plan['b2_probe'])
                    need(all(probe[k]==v for k,v in shared.items()),'B2_SHARED_PROBE_READBACK')
                    recomputed=b2_probe_report(np,arrays,plan['b2_probe'])
                    ranges=b2_admitted_joint_ranges(np,plan,arrays['model_joint_range'])
                    need(probe['joint_attribution']==b2_joint_attribution(np,arrays,ranges),
                         'B2_JOINT_ATTRIBUTION_READBACK')
                need(recomputed['accepted'] and all(probe[k]==v for k,v in recomputed.items()) and
                     probe['wrapped_clock_verified'] is True,'B2_PROBE_READBACK')
                need(admission['new_screening_controls']==0 and
                     json.loads(read_pinned(slot/'b2_screening_retained.json',admission['retained_screening']))==plan['b2_retained_screening'],
                     'B2_SCREENING_RETAINED_RECEIPT')
            need(train['new_training_steps']==(1310720 if cp3 else 5242880) and train['actual_adam_updates']==(200 if cp3 else 800) and
                 train['collector_continuous'] is True and train['forced_epoch_resets']==0,'B_TRAIN_COMPLETION')
            for k,name in (('b_smoke','b_smoke.json'),('constraint_review','b_constraint_review.json')):
                read_pinned(slot/name,train[k])
            for cp in train['checkpoints']:
                need(json.loads((slot/('checkpoint_%09d.json'%cp['steps'])).read_bytes())==cp,'B_CHECKPOINT_RECEIPT')
                for k in ('policy','fullstate'):read_pinned(slot/cp[k]['name'],cp[k])
            result=json.loads((slot/'evaluation.json').read_bytes())
            admission_name=b_admission_name(plan)
            need(len(result['rows'])==plan['eval_episodes'] and
                 sum(r['dispatched_controls'] for r in result['rows'])==plan['eval_dispatched_controls_cap'] and
                 all(r['finite'] for r in result['rows']) and
                 result['zero_sgd'] is True and result['b_retained']==plan['b_retained'] and
                 result[admission_name]==receipt(slot/(admission_name+'.json')),'B_EVAL_COVERAGE')
            groups=[json.loads(read_pinned(slot/pin['name'],pin)) for pin in result['groups']]
            need([g['case'] for g in groups]==[c['label'] for c in plan['a5_cases']] and
                 [r for g in groups for r in g['rows']]==result['rows'],'B_GROUP_IDENTITY')
            width=16 if cp3 else 8
            fields=list(B4_SCIENCE_FIELDS)+(list(B2_CONTACT_FIELDS) if cp3 else [])
            if cp3 and plan['b4_contract'].get('shin_gap'):fields.extend(SHIN_GAP_FIELDS)
            for group,g in enumerate(groups):
                reset=json.loads(read_pinned(slot/('reset_group_%02d.json'%group),g['reset_receipt']))
                if cp3:
                    case=plan['a5_cases'][group]
                    need(g['case']==reset['case']==case['label'] and g['mode']==reset['mode']==case['mode']
                         and g['initial_sha256']==reset['initial_sha256'] and
                         g['initial_ctrl_sha256']==reset['initial_ctrl_sha256'],'CP3_SHARED_RESET')
                    if plan.get('cp3_transfer') and case['mode']=='crouch':
                        for k in ('qpos','qvel','ctrl'):
                            reset_digest=reset['initial_ctrl_sha256'] if k=='ctrl' else reset['initial_sha256']['initial_'+k]
                            need(sha(np.asarray(reset[k],np.float32).tobytes())==reset_digest,'TRANSFER_RESET_'+k)
                        if g['case'].startswith('asymmetric_'):
                            loads=reset['metrics']
                            left,right,bw=[np.asarray(loads['terrain_'+k]) for k in
                                ('left_normal_n','right_normal_n','bodyweight_n')]
                            fraction=left/np.maximum(left+right,1e-9)
                            need(np.all(np.minimum(left,right)>=.05*bw) and
                                 np.all(fraction>.55 if g['case']=='asymmetric_left_heldout' else fraction<.45),
                                 'TRANSFER_SIDE_READBACK')
                    expected=[i//4 for i in range(width)] if case['mode'] in ('kneel','crouch') else [-1]*width
                    need(reset['bank_index']==expected and all(r['bank_index']==expected[r['gait_cycle']['trace_lane']]
                        and r['slope_deg']==case.get('angle',0.) and r['case']==g['case'] for r in g['rows']),
                        'CP3_MATCHED_CASE')
                if plan['schema'] in (B3_SCHEMA,B4_SCHEMA,CP3_SCHEMA) and g['case']=='bridge_heldout':
                    b3_native_bridge_loads(np,reset['metrics'],reset['bank_index'])
                for label in plan['policies']:
                    rows=[r for r in g['rows'] if r['policy']==label]
                    need(len(rows)==width and sorted(r['gait_cycle']['trace_lane'] for r in rows)==list(range(width)),'B_TRACE_LANES')
                    pin=rows[0]['gait_cycle']['trace']
                    trace=np.load(io.BytesIO(read_pinned(slot/pin['name'],pin)),allow_pickle=False)
                    need(trace.dtype==np.float32 and trace.shape==(600,width,len(tr.A4_TRACE_FIELDS)),'B_TRACE_LAYOUT')
                    if plan['schema'] in (B4_SCHEMA,CP3_SCHEMA):
                        pp=rows[0]['b4_physical_trace']
                        physical=np.load(io.BytesIO(read_pinned(slot/pp['name'],pp)),allow_pickle=False)
                        need(physical.dtype==np.float32 and physical.shape==(600,width,len(fields)),'B4_TRACE_LAYOUT')
                    for row in rows:
                        rep=row['gait_cycle'];lane=rep['trace_lane']
                        if plan['schema'] in (B4_SCHEMA,CP3_SCHEMA):
                            need(row['b4_physical_trace']==pp and row['b4_physical']==
                                 b4_episode_physical(np,trace[:,lane,:],physical[:,lane,:],plan['b4_contract'],transfer=cp3),
                                 'B4_TRACE_READBACK')
                        if cp3:
                            valid=trace[:row['active_controls'],lane].astype(np.float64)
                            need(len(valid)>0 and np.allclose(np.sqrt(np.mean(valid[:,13:16]**2,axis=0)),
                                 row['tracking_rmse'],rtol=2e-6,atol=2e-6) and
                                 np.isclose(valid[:,17].mean(),row['mean_slip_mps'],rtol=2e-6,atol=2e-6),
                                 'CP3_TRACKING_READBACK')
                        need(rep['trace']==pin and tr.a4_trace_report(np,trace[:,lane,:],row['mode'])==
                             {k:v for k,v in rep.items() if k not in ('trace','trace_lane')},'B_TRACE_READBACK')
            if plan['schema'] in (B4_SCHEMA,CP3_SCHEMA):
                science=json.loads(read_pinned(slot/'b4_science.json',result['b4_science']))
                need(result['b4_science_fields']==fields and
                     science==b4_scientific_report(result['rows'],plan),'B4_SCIENCE_READBACK')
                if cp3:
                    failed=[name+':'+k for name,v in science['cases'].items() for k,ok in v['gates'].items() if not ok]
                    print('CP3_SCIENCE_REVIEW',json.dumps(dict(failed=failed,automatic_promotion=False)),flush=True)
        elif plan['schema']==A5_SCHEMA:
            need(complete['retained']==plan['a5_retained'] and complete['new_training_steps']==complete['optimizer_updates']==0
                 and not (slot/'training.json').exists(),'A5_ZERO_SGD')
            import io
            import numpy as np
            result=json.loads((slot/'evaluation.json').read_bytes())
            need(len(result['rows'])==40 and all(r['finite'] for r in result['rows']),'A5_FINITE_COVERAGE')
            groups=[json.loads(read_pinned(slot/pin['name'],pin)) for pin in result['groups']]
            need([g['case'] for g in groups]==[c['label'] for c in plan['a5_cases']] and
                 [r for g in groups for r in g['rows']]==result['rows'],'A5_GROUP_IDENTITY')
            need(complete['kneel_banks']==result['kneel_banks'] and set(result['kneel_banks'])=={'kneel_train.json','kneel_eval.json'},'A5_BANK_INVENTORY')
            for name,pin in result['kneel_banks'].items():read_pinned(slot/name,pin)
            for group,g in enumerate(groups):
                read_pinned(slot/('reset_group_%02d.json'%group),g['reset_receipt'])
                pin=g['rows'][0]['gait_cycle']['trace']
                trace=np.load(io.BytesIO(read_pinned(slot/pin['name'],pin)),allow_pickle=False)
                need(trace.dtype==np.float32 and trace.shape==(600,8,len(tr.A4_TRACE_FIELDS)),'A5_TRACE_LAYOUT')
                for row in g['rows']:
                    rep=row['gait_cycle'];lane=rep['trace_lane']
                    need(rep['trace']==pin and tr.a4_trace_report(np,trace[:,lane,:],row['mode'])==
                         {k:v for k,v in rep.items() if k not in ('trace','trace_lane')},'A5_TRACE_READBACK')
            need(groups[0]['initial_sha256']==groups[1]['initial_sha256'] and
                 groups[0]['initial_ctrl_sha256']==groups[1]['initial_ctrl_sha256'],'A5_NOMINAL_RESET_IDENTITY')
        elif plan['schema']==A4_SCHEMA:
            need(complete['retained']==plan['a4_retained'] and complete['new_training_steps']==complete['optimizer_updates']==0
                 and not (slot/'training.json').exists(),'A4_ZERO_SGD')
            result=json.loads((slot/'evaluation.json').read_bytes())
            need(len(result['rows'])==96 and all(r['finite'] for r in result['rows']),'A4_FINITE_COVERAGE')
            import io
            import numpy as np
            groups=[json.loads(read_pinned(slot/pin['name'],pin)) for pin in result['groups']]
            need(len(groups)==2 and [x['mode'] for x in groups]==plan['recovery_modes'] and
                 [r for g in groups for r in g['rows']]==result['rows'],'A4_GROUP_IDENTITY')
            traces={r['gait_cycle']['trace']['name']:r['gait_cycle']['trace'] for r in result['rows']}
            need(set(traces)=={'a4_trace_%02d_%s.npy'%(g,label) for g in range(2)
                              for label in plan['policies']},'A4_TRACE_INVENTORY')
            for name,pin in traces.items():
                trace=np.load(io.BytesIO(read_pinned(slot/name,pin)),allow_pickle=False)
                selected=[r for r in result['rows'] if r['gait_cycle']['trace']['name']==name]
                need(trace.dtype==np.float32 and trace.shape==(600,8,len(tr.A4_TRACE_FIELDS)) and
                     sorted(r['gait_cycle']['trace_lane'] for r in selected)==list(range(8)),
                     'A4_TRACE_LAYOUT')
                for row in selected:
                    rep=row['gait_cycle'];lane=rep['trace_lane']
                    need(tr.a4_trace_report(np,trace[:,lane,:],row['mode'])==
                         {k:v for k,v in rep.items() if k not in ('trace','trace_lane')},
                         'A4_TRACE_REPORT_READBACK')
        elif plan['schema']==A2_SCHEMA:
            need(complete['retained']==plan['a2_retained'] and
                 complete['new_training_steps']==complete['optimizer_updates']==0 and
                 not (slot/'training.json').exists(),'A2_ZERO_SGD')
        elif plan['schema']==EVAL_ONLY_SCHEMA:
            need(complete['retained_training']==plan['retained_training']==retained_training()
                 and complete['new_training_steps']==complete['optimizer_updates']==0
                 and not (slot/'training.json').exists(),'FINAL_ZERO_SGD')
        else:
            need(complete['training']==receipt(slot/'training.json'),'FINAL_TRAIN_RECEIPT')
            train=json.loads((slot/'training.json').read_bytes())
            need(train['new_training_steps']==plan['new_training_steps_cap'] and
                 train['actual_adam_updates']==plan['expected_adam_updates'] and
                 train['collector_continuous'] is True and train['forced_epoch_resets']==0,
                 'A3_TRAIN_COMPLETION')
    except BaseException as exc:
        error=repr(exc)
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
        if process is not None:rc=process.returncode
    record(slot/'terminal.json',dict(status='COMPLETE' if error is None else 'STOP',
         error=error,worker_rc=rc,peak_sampled_gpu_mib=peak,elapsed_seconds=time.monotonic()-t,
         plan_sha256=digest,scientific_acceptance=False))
    if error is not None:raise RuntimeError(error)
    print('IARL_V1_TERRAIN_COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--plan',action='store_true')
    group.add_argument('--eval-plan',action='store_true')
    group.add_argument('--a2-eval-plan',action='store_true')
    group.add_argument('--a3-plan',action='store_true')
    group.add_argument('--a4-plan',action='store_true')
    group.add_argument('--a5-plan',action='store_true')
    group.add_argument('--b-plan',action='store_true')
    group.add_argument('--b2-plan',action='store_true') # legacy launcher spelling
    group.add_argument('--b3-plan',action='store_true')
    group.add_argument('--cp3-plan',action='store_true')
    group.add_argument('--check',action='store_true')
    group.add_argument('--recovery-check',action='store_true')
    group.add_argument('--recovery-plan')
    group.add_argument('--run')
    group.add_argument('--worker')
    args=parser.parse_args()
    if args.plan or args.eval_plan or args.a2_eval_plan or args.a3_plan or args.a4_plan or args.a5_plan or args.b_plan or args.recovery_plan or args.check or args.recovery_check:
        raise RuntimeError('B4_ONLY_CONDITIONAL_PPO_AUTHORIZED')
    if args.cp3_plan:
        from .stage_b_consolidated import cp3_host_check
        raw=canonical(cp3_host_check(bridge_check='ppo'))
        digest=sha(raw)
        path=STORAGE/('iarl_v1_terrain_plan_'+digest+'.json')
        if not path.exists():write(path,raw)
        plan_for_digest(digest)
        print('B3_CP3_PLAN_FILE='+str(path))
        print('B3_CP3_PLAN_SHA256='+digest)
    elif args.b2_plan or args.b3_plan:
        import unittest
        suite=unittest.defaultTestLoader.loadTestsFromName('research.active_recovery.test_terrain_recovery.TerrainRecoveryTest')
        tests=unittest.TextTestRunner(verbosity=2).run(suite)
        need(tests.wasSuccessful() and tests.testsRun>=61,'B4_FOCUSED_REGRESSIONS')
        plan=make_b4_plan()
        raw=canonical(plan);digest=sha(raw)
        path=STORAGE/('iarl_v1_terrain_plan_'+digest+'.json')
        if path.exists():need(not path.is_symlink() and path.read_bytes()==raw,'EXISTING_PLAN')
        else:write(path,raw)
        print('IARL_V1_B2_PLAN_FILE='+str(path),flush=True)
        print('IARL_V1_B2_PLAN_SHA256='+digest,flush=True) # existing launcher ABI
        print('IARL_V1_B3_PLAN_SHA256='+digest,flush=True) # compatibility
        print('IARL_V1_B4_PLAN_SHA256='+digest,flush=True)
    elif args.run:supervise(args.run)
    else:
        d=args.worker
        need(len(d)==64 and all(x in '0123456789abcdef' for x in d),'WORKER_DIGEST')
        worker(STORAGE/('iarl_v1_terrain_once_'+d),d)



# HumanUP-R3 M1 isolated Stage I native teacher. Nothing below dispatches
# training or imports a legacy locomotion checkpoint. The owner admission
# calls these functions only after the exact new digest is consumed.
HUMANUP_M1_SEED=2601923
HUMANUP_M1_CHECK_HORIZON=32
HUMANUP_M1_TIMEOUT=500
HUMANUP_M1_PERF_LANES=128
HUMANUP_M1_PPO_ENVS=8192
HUMANUP_M1_PPO_ROLLOUT=32
HUMANUP_M1_PPO_UNROLLS=20
HUMANUP_M1_PPO_EPOCHS=5
HUMANUP_M1_PPO_MINIBATCHES=4
HUMANUP_M1_PPO_MICROBATCHES=4
HUMANUP_M1_PPO_LR=2e-4
HUMANUP_M1_PPO_KL_TARGET=.008
HUMANUP_M1_PPO_MAX_GRAD_NORM=1.0
HUMANUP_M1_PPO_DAGGER_FREQ=20
HUMANUP_M1_PPO_CHECKPOINTS=(5,10,15,20)
HUMANUP_M1_PPO_GROUPS=('actor','critic','priv','std')
HUMANUP_M1_HIST_GROUPS=('history',)
HUMANUP_M1_P2_STANDING_STD_SCALE=.25
HUMANUP_M1_P2_FALLEN_STD_SCHEDULE=((0,1,.15,'U1_U2_015'),(2,4,.20,'U3_U5_020'),(5,19,.25,'U6_U20_025'))
HUMANUP_M1_P2_EARLY_FATAL_RATE=.075
HUMANUP_M1_P2_EARLY_CONSECUTIVE=2
HUMANUP_M1_P2_EARLY_ROOT_Z=.08
HUMANUP_M1_P2_EARLY_HEAD_Z=.13
HUMANUP_M1_P3_INIT_SEED=HUMANUP_M1_SEED+300
HUMANUP_M1_P3_HEAD_BOUND=1e-3
HUMANUP_M1_P3_FALLEN_STD=.15
HUMANUP_M1_P3_STANDING_STD=.25
HUMANUP_M1_P3_EPS_RAW=.02
HUMANUP_M1_P3_EPS_SPAN_FRAC=.05
HUMANUP_M1_P3_PROBE_FALLEN=64
HUMANUP_M1_P3_PROBE_STANDING=16
HUMANUP_M1_P3_PROBE_HORIZON=64
HUMANUP_M1_P3_SEVERE_FATAL_RATE=.15
HUMANUP_M1_P3_SEVERE_CONSECUTIVE=4
HUMANUP_M1_P3_SEVERE_MIN_UNROLL=5
HUMANUP_M1_P3_SEVERE_BILAT_DWELL=5
HUMANUP_M1_P3_SEVERE_SINGLE_FOOT=.01
HUMANUP_M1_P3_ADMIT_FALLEN_FATAL=.10
HUMANUP_M1_P3_ADMIT_STANDING_FATAL=.07
HUMANUP_M1_P3_ADMIT_STANDING_BILAT=.50
HUMANUP_M1_GROUND_LOAD_GROUPS=(
    'feet','shin_knee','hip_thigh_pelvis','torso',
    'shoulder_upper_arm','elbow_forearm','remainder')
HUMANUP_M1_P3_ACT_EXPANDED_JOINTS=(
    'left_hip_pitch_joint','left_hip_roll_joint','left_hip_yaw_joint',
    'right_hip_pitch_joint','right_hip_roll_joint','right_hip_yaw_joint',
    'left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint','left_elbow_joint',
    'right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint','right_elbow_joint')
HUMANUP_M1_P3_ACT_RETAINED_JOINTS=(
    'left_knee_joint','left_ankle_pitch_joint','left_ankle_roll_joint',
    'right_knee_joint','right_ankle_pitch_joint','right_ankle_roll_joint',
    'waist_yaw_joint','waist_roll_joint','waist_pitch_joint')
HUMANUP_M1_P3_ACT_EXPANDED_STD=.25
HUMANUP_M1_P3_ACT_RETAINED_STD=.15
HUMANUP_M1_P3_ACT_FALLEN_PAIRS=3277
HUMANUP_M1_P3_ACT_STANDING_PAIRS=819
HUMANUP_M1_P3_ACT_HORIZON=64
HUMANUP_M1_P3_ACT_CHUNK=32
HUMANUP_M1_P3_ACT_CRN_SEED=HUMANUP_M1_SEED+310
HUMANUP_M1_P3_ACT_DWELL_CONTROLS=3
HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA=.0075
HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA=.010
HUMANUP_M1_P3_ACT_EXPECTED_VECTOR=(
    .25,.25,.25,.15,.15,.15,
    .25,.25,.25,.15,.15,.15,
    .15,.15,.15,
    .25,.25,.25,.25,.25,.25,.25,.25)
# P1 Stage I — HumanUP Environment Mapping (Candidate B ONLY, isolated simulation mode)
HUMANUP_M1_STAGE1_ENV_MAP_FALLEN=6554
HUMANUP_M1_STAGE1_ENV_MAP_STANDING=1638
HUMANUP_M1_STAGE1_ENV_MAP_HORIZON=64
HUMANUP_M1_STAGE1_ENV_MAP_CHUNK=32
HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED=HUMANUP_M1_SEED+400
HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED=HUMANUP_M1_SEED+410
HUMANUP_M1_STAGE1_JOINT_STRICT_RAD=.00025
HUMANUP_M1_STAGE1_JOINT_ABORT_MAX_RAD=.020
HUMANUP_M1_STAGE1_JOINT_ABORT_SPAN_FRAC=.015
HUMANUP_M1_STAGE1_SEVERE_ROOT_SPEED=10.0
HUMANUP_M1_STAGE1_SEVERE_ROOT_Z_LO=-.25
HUMANUP_M1_STAGE1_SEVERE_ROOT_Z_HI=3.0
# P0/P1/P2 Candidate B LF0 contact-proof, technical attribution, and bounded matched diagnostic
HUMANUP_M1_TECH_CAUSE_BITS=(
    'nonfinite_state',                 # bit 0 (1)
    'contact_decoder_unknown_active',  # bit 1 (2)
    'external_force_nonzero',          # bit 2 (4)
    'actuator_force_cap_exceeded',     # bit 3 (8)
    'command_cap_exceeded',            # bit 4 (16)
    'mapped_self_lf0_invalid',         # bit 5 (32)
    'floor_lf0_invalid',               # bit 6 (64)
    'other_contact_lf0_invalid',       # bit 7 (128)
    'action_obs_reward_nonfinite',     # bit 8 (256)
)
HUMANUP_M1_EP1_REASON_NAMES={
    0:'survived_horizon',1:'source_boundary',2:'hard_joint',3:'hard_pen',
    4:'hard_guard',5:'hard_chatter',6:'hard_sroot',7:'timeout',
    8:'hard_self',9:'tech_fault_only',
}
HUMANUP_M1_S1_HF2_DIAG_LANES=(3194,7424,1117,2,3426,7293,6578,18)
HUMANUP_M1_S1_HF2_DIAG_MAX_CTRL=18
HUMANUP_M1_S1_HF2_DIAG_ALT_ITERS=8
# HF3 — 14-lane dual-mode matched verification (P0 foot + P1 waist + combined vs HF2 baseline)
HUMANUP_M1_S1_HF3_GROUND_LANES=(0,1,1117,7424,2,3194,3426)
HUMANUP_M1_S1_HF3_JOINT_LANES=(7293,6578,18)
HUMANUP_M1_S1_HF3_RETENTION_LANES=(6489,1901,7698,7953)
HUMANUP_M1_S1_HF3_ALL_LANES=HUMANUP_M1_S1_HF3_GROUND_LANES+HUMANUP_M1_S1_HF3_JOINT_LANES+HUMANUP_M1_S1_HF3_RETENTION_LANES
HUMANUP_M1_S1_HF3_CORE_CTRL=18
HUMANUP_M1_S1_HF3_RETENTION_CTRL=48
HUMANUP_M1_S1_HF3_LANE_HORIZONS=(HUMANUP_M1_S1_HF3_CORE_CTRL,)*10+(HUMANUP_M1_S1_HF3_RETENTION_CTRL,)*4
HUMANUP_M1_S1_HF3_ARM_PROFILES=(
    ('A_hf2','hf2_base'),
    ('B_foot_only','hf3_foot_only'),
    ('C_waist_only','hf3_waist_only'),
    ('D_combined','hf3_combined'),
)
# HF4 — 14-lane dual-mode matched verification rebased on D_combined (hf3_combined)
HUMANUP_M1_S1_HF4_ARM_PROFILES=(
    ('D_combined','hf3_combined'),
    ('E_foot','hf4_foot_moderate'),
    ('F_upper','hf4_upper_support'),
    ('G_combined','hf4_combined'),
)
HUMANUP_M1_S1_HF4_TORSO_LANES=(0,1117,2,3194)
HUMANUP_M1_S1_HF4_SHOULDER_LANES=(1,3426,18)
HUMANUP_M1_S1_HF4_D_SURVIVOR_LANES=(7424,7293,6578)
HUMANUP_M1_S1_HF4_FOOT_HARD_LANES=(6489,1901)
HUMANUP_M1_S1_HF4_STANDING_RETENTION_LANES=(7698,7953)


def humanup_m1_stage1_joint_envelope(joints,limits):
    """Simulation-only per-joint hard-abort numerical envelope for Stage I env mapping.
    Formula: hard_abort_i = min(0.020 rad, 0.015 * (hi_i - lo_i)) (<1.15 deg cap, <=1.5% span,
    <60% of the 2.5% HumanUP soft-limit margin on every joint).
    Grounded in authenticated MuJoCo/MJX compliant solver evidence:
      - R5 1ms substep trace (efc_type==3): active limit force 9.74 Nm at 0.000574 rad (0.033 deg).
      - Prior runs (R2/R3/R4-R3/R5/P3/wP9JR4A7): observed compliant residuals 0.000315..0.004851 rad.
    Historical 0.00025 rad remains unchanged as shadow strict metric; physical joint limits,
    q_target clamping, and effort*0.8 torque caps remain unchanged.
    """
    import numpy as np
    jlist=list(joints)
    lim=np.asarray(limits,dtype=np.float64)
    if len(jlist)!=23 or lim.shape!=(23,2) or not np.isfinite(lim).all():
        raise ValueError('M1_STAGE1_ENV_LIMIT_ABI')
    if tuple(jlist)!=tr.HUMANUP_JOINTS:
        raise ValueError('M1_STAGE1_ENV_JOINTS_ORDER')
    span=lim[:,1]-lim[:,0]
    if not np.all(span>0.):raise ValueError('M1_STAGE1_ENV_LIMIT_SPAN')
    soft_margin=.025*span
    abort_vec=np.minimum(HUMANUP_M1_STAGE1_JOINT_ABORT_MAX_RAD,
                         HUMANUP_M1_STAGE1_JOINT_ABORT_SPAN_FRAC*span)
    if not (np.all(abort_vec>HUMANUP_M1_STAGE1_JOINT_STRICT_RAD)
            and np.all(abort_vec<soft_margin)
            and np.all(abort_vec<=HUMANUP_M1_STAGE1_JOINT_ABORT_MAX_RAD+1e-12)):
        raise ValueError('M1_STAGE1_ENV_ABORT_ENVELOPE_INVARIANT')
    per_joint=[dict(
        index=i,joint=jlist[i],
        lower_rad=float(lim[i,0]),upper_rad=float(lim[i,1]),span_rad=float(span[i]),
        soft_limit_margin_rad=float(soft_margin[i]),
        shadow_strict_rad=float(HUMANUP_M1_STAGE1_JOINT_STRICT_RAD),
        hard_abort_rad=float(abort_vec[i]),
        hard_abort_deg=float(np.degrees(abort_vec[i])),
        hard_abort_span_pct=float(100.*abort_vec[i]/span[i])) for i in range(23)]
    manifest=dict(
        formula='min(0.020 rad, 0.015 * (upper - lower))',
        scope='simulation-only Stage I learning mapping; NOT hardware certification or strict-safe waiver',
        shadow_strict_rad=float(HUMANUP_M1_STAGE1_JOINT_STRICT_RAD),
        max_cap_rad=float(HUMANUP_M1_STAGE1_JOINT_ABORT_MAX_RAD),
        max_cap_deg=float(np.degrees(HUMANUP_M1_STAGE1_JOINT_ABORT_MAX_RAD)),
        span_fraction=float(HUMANUP_M1_STAGE1_JOINT_ABORT_SPAN_FRAC),
        archived_observed_compliant_range_rad=[0.000315,0.004851],
        archived_solver_active_limit_evidence='R5 matched_action_contrast.npz efc_type==3 active efc_force=9.74 Nm on waist_pitch_joint at 0.000574 rad',
        severe_root_sanity_hard_gate=dict(
            root_speed_gt_mps=float(HUMANUP_M1_STAGE1_SEVERE_ROOT_SPEED),
            root_z_lt_m=float(HUMANUP_M1_STAGE1_SEVERE_ROOT_Z_LO),
            root_z_gt_m=float(HUMANUP_M1_STAGE1_SEVERE_ROOT_Z_HI),
            note='separates divergent physics from source task boundary (2.5 m/s, [0, 1.2] m)'),
        per_joint=per_joint)
    return abort_vec.astype(np.float32),manifest


def humanup_m1_p3_actuator_scale_vector(joints):
    """Resolve Stage I actuator-targeted fallen exploration scale by authenticated joint names.
    14 joints @ 0.25 (bilateral hip pitch/roll/yaw + shoulder pitch/roll/yaw + elbow);
    9 joints @ 0.15 (bilateral knee + ankle pitch/roll + waist yaw/roll/pitch).
    Asserts exact 14/9 partition, exact L/R symmetry, and exact source joint order.
    """
    import numpy as np
    jlist=list(joints)
    if len(jlist)!=23 or len(set(jlist))!=23:raise ValueError('M1_P3_ACT_JOINT_COUNT')
    exp_set=set(HUMANUP_M1_P3_ACT_EXPANDED_JOINTS)
    ret_set=set(HUMANUP_M1_P3_ACT_RETAINED_JOINTS)
    if (exp_set&ret_set) or len(exp_set)!=14 or len(ret_set)!=9:raise ValueError('M1_P3_ACT_GROUP_DEF')
    scales=[]
    exp_mask=[]
    ret_mask=[]
    by_name={}
    for name in jlist:
        if name in exp_set:
            s=HUMANUP_M1_P3_ACT_EXPANDED_STD;exp_mask.append(True);ret_mask.append(False)
        elif name in ret_set:
            s=HUMANUP_M1_P3_ACT_RETAINED_STD;exp_mask.append(False);ret_mask.append(True)
        else:
            raise ValueError(f'M1_P3_ACT_UNKNOWN_JOINT:{name}')
        scales.append(s);by_name[name]=s
    if sum(exp_mask)!=14 or sum(ret_mask)!=9:raise ValueError('M1_P3_ACT_PARTITION_COUNT')
    # Verify exact L/R symmetry on every paired limb joint
    for name,val in by_name.items():
        if name.startswith('left_'):
            other='right_'+name[len('left_'):]
            if other not in by_name or by_name[other]!=val:
                raise ValueError(f'M1_P3_ACT_LR_ASYMMETRY:{name}')
    vec=np.asarray(scales,dtype=np.float32)
    expected=np.asarray(HUMANUP_M1_P3_ACT_EXPECTED_VECTOR,dtype=np.float32)
    if not np.array_equal(vec,expected):
        raise ValueError('M1_P3_ACT_SOURCE_ORDER_MISMATCH')
    meta=dict(
        joints=jlist,
        scale_vector=[float(x) for x in vec],
        expanded_count=14,retained_count=9,
        expanded_scale=float(HUMANUP_M1_P3_ACT_EXPANDED_STD),
        retained_scale=float(HUMANUP_M1_P3_ACT_RETAINED_STD),
        expanded_joints=[j for j,m in zip(jlist,exp_mask) if m],
        retained_joints=[j for j,m in zip(jlist,ret_mask) if m],
        lr_symmetric=True,source_order_verified=True)
    return vec,np.asarray(exp_mask,dtype=bool),np.asarray(ret_mask,dtype=bool),meta


def humanup_m1_classify_body_group(name,*,is_foot=False):
    """Unique anatomical ground-contact group for one MuJoCo body name."""
    if is_foot:return 'feet'
    s=str(name or '').lower()
    if ('knee' in s) or ('shin' in s) or ('ankle_pitch' in s):return 'shin_knee'
    if ('hip' in s) or ('thigh' in s) or ('pelvis' in s):return 'hip_thigh_pelvis'
    if ('torso' in s) or ('waist' in s):return 'torso'
    if ('shoulder' in s) or ('upper_arm' in s):return 'shoulder_upper_arm'
    if ('elbow' in s) or ('forearm' in s) or ('wrist' in s) or ('hand' in s):return 'elbow_forearm'
    return 'remainder'


def humanup_m1_body_ground_groups(mj,model,receipt):
    """Build exhaustive 7-group unique partition over all bodies 0..model.nbody-1
    for ground-only contact normal decomposition. Foot bodies map exclusively to group 0 ('feet').
    """
    import numpy as np
    foot_set=set(int(b) for b in receipt['foot_bodies'])
    g_idx={g:i for i,g in enumerate(HUMANUP_M1_GROUND_LOAD_GROUPS)}
    ids=np.zeros((model.nbody,),dtype=np.int32)
    body_to_group={};group_bodies={g:[] for g in HUMANUP_M1_GROUND_LOAD_GROUPS}
    for bid in range(model.nbody):
        bname=mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,bid) or f'body_{bid}'
        grp=humanup_m1_classify_body_group(bname,is_foot=(bid in foot_set))
        ids[bid]=g_idx[grp]
        body_to_group[str(bid)]=dict(body_id=bid,name=bname,group=grp,group_id=g_idx[grp])
        group_bodies[grp].append(dict(body_id=bid,name=bname))
    # Verify exact foot_bodies == group 0 membership
    feet_ids={bid for bid in range(model.nbody) if ids[bid]==0}
    if feet_ids!=foot_set:raise ValueError('M1_BODY_GROUP_FEET_MISMATCH')
    manifest=dict(
        groups=list(HUMANUP_M1_GROUND_LOAD_GROUPS),
        nbody=int(model.nbody),
        foot_bodies=sorted(foot_set),
        group_bodies=group_bodies,
        unclassified_bodies=group_bodies['remainder'],
        body_to_group=body_to_group,
        unique_exhaustive_partition=True)
    return ids,manifest


def humanup_m1_p3_bounds(xp,limits,default=tr.HUMANUP_M1_DEFAULT):
    """Exact feasible source-action interval [L, U] per joint and interior margin for center c."""
    lim=xp.asarray(limits,xp.float32);qdef=xp.asarray(default,xp.float32)
    if lim.shape!=(23,2) or qdef.shape!=(23,):raise ValueError('M1_P3_BOUNDS_ABI')
    lo=xp.maximum(xp.asarray(-10.,xp.float32),2.*(lim[:,0]-qdef))
    hi=xp.minimum(xp.asarray(10.,xp.float32),2.*(lim[:,1]-qdef))
    span=hi-lo
    if bool(xp.any(span<=0.)):raise ValueError('M1_P3_BOUNDS_INVALID')
    eps=xp.minimum(xp.asarray(HUMANUP_M1_P3_EPS_RAW,xp.float32),HUMANUP_M1_P3_EPS_SPAN_FRAC*span)
    return lo,hi,lo+eps,hi-eps,eps


def humanup_m1_p3_condition(xp,raw_obs,anchor,lo_in,hi_in):
    """Observable posture center c (strictly inside [L, U]) and latent std scale.
    Standing prior center is 0 (q_default); fallen center is R43 anchor shifted inside [L+eps, U-eps].
    No hidden lane ID; NO alpha_mean attenuation on learnable residual mean.
    """
    if raw_obs.shape[-1]!=868 or anchor.shape!=(23,):raise ValueError('M1_CONDITION_ABI')
    up=xp.cos(raw_obs[...,3])*xp.cos(raw_obs[...,4])
    b=xp.clip((up-.65)/.25,0.,1.)[...,None]
    c0=(1.-b)*anchor
    c=xp.clip(c0,lo_in,hi_in)
    sigma_scale=(1.-b)*HUMANUP_M1_P3_FALLEN_STD+b*HUMANUP_M1_P3_STANDING_STD
    return c,sigma_scale


def humanup_m1_p3_transform(xp,z,c,lo,hi,*,arm):
    """Deterministic policy-independent latent->env action map:
    B: direct Gaussian a_env = c + z (existing raw clip & target clamp in humanup_m1_action).
    C: smooth C^1 monotone map strictly inside (L, U) with unit slope at z=0.
    """
    if arm=='B':return c+z
    if arm=='C':
        pos=hi-c;neg=c-lo
        return xp.where(z>=0.,c+pos*xp.tanh(z/pos),c+neg*xp.tanh(z/neg))
    raise ValueError(f'M1_P3_ARM:{arm}')


def humanup_m1_p3_prior_condition(xp,raw_obs,anchor,*,fallen_std_scale=HUMANUP_M1_P3_FALLEN_STD):
    """Observable posture conditioning for corrected P3 direct-Gaussian B (CP4 fallen prior + full residual):
    b = clip((up - 0.65) / 0.25, 0, 1); center = 0.9*(1 - b)*R43_anchor (NO interior margin clipping);
    sigma_scale = (1 - b)*fallen_std_scale + b*0.25. Supports scalar (legacy isotropic 0.15, returns (...,1))
    and per-joint vector (23,) or (...,23) for actuator-targeted exploration. At b=1, sigma_scale==0.25 for all joints.
    """
    if raw_obs.shape[-1]!=868 or anchor.shape!=(23,):raise ValueError('M1_CONDITION_ABI')
    up=xp.cos(raw_obs[...,3])*xp.cos(raw_obs[...,4])
    b=xp.clip((up-.65)/.25,0.,1.)[...,None]
    center=.9*(1.-b)*anchor
    f_scale=xp.asarray(fallen_std_scale,xp.float32)
    if f_scale.ndim>=1 and f_scale.shape[-1]!=23:raise ValueError('M1_CONDITION_STD_SCALE_ABI')
    sigma_scale=(1.-b)*f_scale+b*HUMANUP_M1_P3_STANDING_STD
    return b,center,sigma_scale


def humanup_m1_p3_extract_cp4_head(jp,cp4_params):
    """Extract frozen CP4 actor output head constants (outside Adam trainable ownership)."""
    h=cp4_params['actor'][3]
    return dict(w=jp.asarray(h['w'],jp.float32),b=jp.asarray(h['b'],jp.float32))


def humanup_m1_p3_partial_init(jax,jp,cp4_params,key,*,zero_head=False):
    """Partial warm-start from P1 CP4: copy priv, history, and actor trunk (:3);
    freshly initialize residual actor output head (exact zeros when zero_head=True,
    or small uniform +-1e-3 for legacy P3), fresh critic, and trainable std=1.
    """
    fresh=humanup_m1_rma_init(jax,jp,key)
    if zero_head:
        head=dict(w=jp.zeros((128,23),jp.float32),b=jp.zeros((23,),jp.float32))
    else:
        k_head,_=jax.random.split(key)
        head=dict(
            w=jax.random.uniform(k_head,(128,23),minval=-HUMANUP_M1_P3_HEAD_BOUND,
                maxval=HUMANUP_M1_P3_HEAD_BOUND,dtype=jp.float32),
            b=jp.zeros((23,),jp.float32))
    copy_tree=lambda t:jax.tree_util.tree_map(lambda x:jp.asarray(x,jp.float32),t)
    actor=tuple(copy_tree(cp4_params['actor'][:3]))+(head,)
    return dict(priv=copy_tree(cp4_params['priv']),history=copy_tree(cp4_params['history']),
        actor=actor,critic=fresh['critic'],std=jp.ones((23,),jp.float32))


def humanup_m1_p2_std_scales(local_unroll):
    """Frozen pre-declared M1-PPO-P2 exploration std schedule (local U1..U20 -> global 20..39)."""
    for lo,hi,f_scale,phase in HUMANUP_M1_P2_FALLEN_STD_SCHEDULE:
        if lo<=local_unroll<=hi:
            return float(f_scale),float(HUMANUP_M1_P2_STANDING_STD_SCALE),phase
    raise ValueError(f'M1_P2_SCHEDULE_RANGE:{local_unroll}')


def humanup_m1_gaussian(xp,mean,std,raw):
    """Unsquashed source Normal; never score the clipped PD command."""
    logp=xp.sum(-.5*((raw-mean)/std)**2-xp.log(std)-.5*math.log(2*math.pi),axis=-1)
    entropy=xp.sum(xp.log(std)+.5*math.log(2*math.pi*math.e),axis=-1)
    return logp,entropy


def humanup_m1_gae(xp,rewards,values,next_values,done,timeout,valid,*,fallen_mask=None):
    """Source PPORMA timeout correction uses CURRENT V, not terminal V.
    Valid is a rollout mask for genuinely stopped admission lanes only.
    The production collector must fill slots via real episode boundaries.
    When fallen_mask is supplied, normalizes raw GAE advantages independently
    within valid fallen and valid standing strata (zero mean, unit unbiased std
    per stratum) so cross-stratum Critic baseline lag cannot shift standing
    mean advantage away from zero.
    """
    if not (rewards.shape==values.shape==next_values.shape==done.shape==timeout.shape==valid.shape):
        raise ValueError('M1_GAE_ABI')
    if fallen_mask is not None and fallen_mask.shape!=valid.shape:
        raise ValueError('M1_GAE_STRATUM_ABI')
    corrected=rewards+.99*values*timeout
    advantage=xp.zeros_like(values[0]);out=[]
    for i in range(rewards.shape[0]-1,-1,-1):
        not_done=1.-done[i].astype(values.dtype)
        advantage=xp.where(valid[i],corrected[i]+.99*not_done*next_values[i]-values[i]+
                           .99*.95*not_done*advantage,0.)
        out.append(advantage)
    adv=xp.stack(out[::-1]);returns=adv+values
    if fallen_mask is None:
        # Source unbiased batch std over real transitions only.
        n=xp.sum(valid);avg=xp.sum(xp.where(valid,adv,0.))/xp.maximum(n,1)
        var=xp.sum(xp.where(valid,(adv-avg)**2,0.))/xp.maximum(n-1,1)
        normalized=xp.where(valid,(adv-avg)/(xp.sqrt(var)+1e-8),0.)
        return returns,normalized,adv
    fm=xp.asarray(fallen_mask,dtype=bool)
    v_b=xp.asarray(valid,dtype=bool)
    z0=xp.zeros_like(adv)
    eps_a=xp.asarray(1e-8,dtype=adv.dtype)
    def _norm_stratum(m):
        sn=xp.sum(m)
        savg=xp.sum(xp.where(m,adv,z0))/xp.maximum(sn,1)
        svar=xp.sum(xp.where(m,(adv-savg)**2,z0))/xp.maximum(sn-1,1)
        return xp.where(m&(sn>1),(adv-savg)/(xp.sqrt(svar)+eps_a),z0)
    normalized=(_norm_stratum(v_b&fm)+_norm_stratum(v_b&(~fm))).astype(adv.dtype)
    return returns,normalized,adv


def humanup_m1_rma_init(jax,jp,key):
    """Source architecture and PyTorch Linear/Conv1d fan-in initialization.
    Actual inherited flags fix_action_std=False/action_std_curriculum=False
    mean initial trainable std=1 (not the config minimum std vector).
    """
    def layer(k,shape):
        fan=math.prod(shape[:-1]);bound=1./math.sqrt(fan)
        a,b=jax.random.split(k)
        return dict(w=jax.random.uniform(a,shape,minval=-bound,maxval=bound,dtype=jp.float32),
                    b=jax.random.uniform(b,(shape[-1],),minval=-bound,maxval=bound,dtype=jp.float32))
    shapes=[(54,64),(64,20),(74,30),(4,30,20),(2,20,10),(30,20),
            (94,512),(512,256),(256,128),(128,23),
            (868,512),(512,256),(256,128),(128,1)]
    layers=[layer(k,s) for k,s in zip(jax.random.split(key,len(shapes)),shapes)]
    return dict(priv=tuple(layers[:2]),history=tuple(layers[2:6]),actor=tuple(layers[6:10]),
                critic=tuple(layers[10:]),std=jp.ones((23,),jp.float32))


def humanup_m1_rma_apply(jax,jp,params,obs,*,history=False):
    """Actor raw Gaussian mean and full-observation critic. Conv flatten
    is channels-first like Torch (10 channels x 3 output time positions).
    """
    if obs.ndim!=2 or obs.shape[1]!=868:raise ValueError('M1_RMA_OBS')
    def linear(x,l):return x@l['w']+l['b']
    def mlp(x,ls,final_elu=False):
        for i,l in enumerate(ls):
            x=linear(x,l)
            if i<len(ls)-1 or final_elu:x=jax.nn.elu(x)
        return x
    priv=mlp(obs[:,74:128],params['priv'],True)
    hs=params['history'];hist=jax.nn.elu(linear(obs[:,128:].reshape(-1,10,74),hs[0]))
    for l,stride in zip(hs[1:3],(2,1)):
        hist=jax.nn.elu(jax.lax.conv_general_dilated(hist,l['w'],(stride,),'VALID',
            dimension_numbers=('NWC','WIO','NWC'))+l['b'])
    hist=jax.nn.elu(linear(hist.transpose(0,2,1).reshape(-1,30),hs[3]))
    latent=hist if history else priv
    mean=mlp(jp.concatenate((obs[:,:74],latent),axis=1),params['actor'])
    value=mlp(obs,params['critic'])[:,0]
    return mean,value,priv,hist


def humanup_m1_condition(xp,raw_obs,anchor):
    """Observable posture-conditioned affine Gaussian. No hidden reset ID,
    time schedule or action override. Above up=.9 recover original source.
    The global fixed anchor is the admitted fallen candidate action.
    """
    if raw_obs.shape[-1]!=868 or anchor.shape!=(23,):raise ValueError('M1_CONDITION_ABI')
    up=xp.cos(raw_obs[...,3])*xp.cos(raw_obs[...,4])
    alpha=(1.-.9*xp.clip((.9-up)/.25,0.,1.))[...,None]
    return (1.-alpha)*anchor,alpha


def humanup_m1_condition_decoupled(xp,raw_obs,anchor,fallen_std_scale,standing_std_scale=HUMANUP_M1_P2_STANDING_STD_SCALE):
    """Posture-decoupled Gaussian conditioning (M1-PPO-P2):
    Mean conditioning preserves exact P1 formula; exploration std scales independently by posture.
    Observable posture only (no hidden lane ID, no stratum-specific anchor).
    """
    if raw_obs.shape[-1]!=868 or anchor.shape!=(23,):raise ValueError('M1_CONDITION_ABI')
    up=xp.cos(raw_obs[...,3])*xp.cos(raw_obs[...,4])
    b=xp.clip((up-.65)/.25,0.,1.)[...,None]
    alpha_mean=.10+.90*b
    alpha_std=(1.-b)*fallen_std_scale+b*standing_std_scale
    return (1.-alpha_mean)*anchor,alpha_mean,alpha_std


def humanup_m1_rma_losses(jax,jp,params,batch,counter,*,prior_head=None,entropy_coef=.01):
    """Source PPORMA clipped surrogate/value/entropy/priv loss and separate
    history DAgger loss. Supports P1 (condition_alpha), P2 (condition_alpha_mean/std),
    P3 latent-z (full learnable mean residual + condition_sigma_scale), and
    corrected P3 B-direct (prior_head + condition_b + full 1:1 residual).
    """
    std=params['std']
    if prior_head is not None and 'latent_z' in batch and 'condition_b' in batch:
        res,old_out,value,priv,hist=humanup_m1_rma_apply_prior(
            jax,jp,params,batch['obs'],jp.asarray(False),prior_head)
        mean=(1.-batch['condition_b'])*.1*old_out+res
        std=batch['condition_sigma_scale']*std
        sample=batch['latent_z']
    else:
        mean,value,priv,hist=humanup_m1_rma_apply(jax,jp,params,batch['obs'])
        if 'latent_z' in batch:
            std=batch['condition_sigma_scale']*std
            sample=batch['latent_z']
        else:
            if 'condition_bias' in batch:
                alpha_m=batch['condition_alpha_mean'] if 'condition_alpha_mean' in batch else batch['condition_alpha']
                alpha_s=batch['condition_alpha_std'] if 'condition_alpha_std' in batch else alpha_m
                mean=batch['condition_bias']+alpha_m*mean
                std=alpha_s*std
            sample=batch['raw']
    logp,entropy=humanup_m1_gaussian(jp,mean,std,sample)
    ratio=jp.exp(logp-batch['logp'])
    surrogate=jp.maximum(-batch['adv']*ratio,-batch['adv']*jp.clip(ratio,.8,1.2))
    clipped=batch['value']+jp.clip(value-batch['value'],-.2,.2)
    value_loss=jp.maximum((value-batch['returns'])**2,(clipped-batch['returns'])**2)
    def norm(x):
        s=jp.sum(x*x,axis=-1)
        return jp.where(s>0,jp.sqrt(jp.where(s>0,s,1.)),0.)
    priv_loss=norm(priv-jax.lax.stop_gradient(hist))
    hist_loss=norm(hist-jax.lax.stop_gradient(priv))
    coef=.1*jp.clip((counter-2000.)/3000.,0.,1.)
    mask=batch['valid'];n=jp.maximum(jp.sum(mask),1)
    def avg(x):return jp.sum(jp.where(mask,x,0.))/n
    kl=jp.sum(jp.log(std/batch['std']+1e-5)+(batch['std']**2+
               (batch['mean']-mean)**2)/(2*std**2)-.5,axis=-1)
    clip_hit=(jp.abs(ratio-1.)>.2).astype(jp.float32)
    loss=avg(surrogate+value_loss-jp.asarray(entropy_coef,jp.float32)*entropy+coef*priv_loss)
    parts=dict(surrogate=avg(surrogate),value=avg(value_loss),entropy=avg(entropy),
        priv=avg(priv_loss),hist=avg(hist_loss),kl=avg(kl),priv_coef=coef,clip_frac=avg(clip_hit))
    if 'fallen_mask' in batch:
        fm=mask&batch['fallen_mask'];sm=mask&~batch['fallen_mask']
        fn=jp.maximum(jp.sum(fm),1);sn=jp.maximum(jp.sum(sm),1)
        parts.update(
            kl_fallen=jp.sum(jp.where(fm,kl,0.))/fn,
            kl_standing=jp.sum(jp.where(sm,kl,0.))/sn,
            clip_frac_fallen=jp.sum(jp.where(fm,clip_hit,0.))/fn,
            clip_frac_standing=jp.sum(jp.where(sm,clip_hit,0.))/sn)
    return loss,avg(hist_loss),parts


def humanup_m1_reset_indices(xp,lane_ids,standing_fraction,num_envs,fallen_draws):
    """Fixed source standing stratum at true reset; 4 actual fallen banks."""
    return xp.where(lane_ids<xp.floor(num_envs*standing_fraction),4,fallen_draws)


HUMANUP_M1_HF5_FLOOR_RESIDUAL_FLOOR=1e-4
HUMANUP_M1_HF5_FLOOR_RESIDUAL_CAP=5e-4
HUMANUP_M1_HF5_FLOOR_RESIDUAL_SCALE_COEF=4e-6
HUMANUP_M1_HF5_FLOOR_RESIDUAL_MAX_DEPTH_M=1e-3
HUMANUP_M1_HF5_FLOOR_PROVISIONAL_MAX_DEPTH_M=0.008
HUMANUP_M1_HF5_FLOOR_RESIDUAL_TOL=HUMANUP_M1_HF5_FLOOR_RESIDUAL_CAP
HUMANUP_M1_HF5_PROV_LOCAL_CAP=2
HUMANUP_M1_HF5_PROV_STEP_CAP=8
HUMANUP_M1_HF5_PROV_GLOBAL_CAP=64


def humanup_m1_hf5_known_pair_sets(receipt,model=None):
    """Derive explicit known contact pair sets (floor, mapped_self, other_self) from actual
    model/receipt (NEVER assume arbitrary non-floor/non-mapped pairs are known)."""
    import numpy as np
    floor_id=int(receipt['floor_id'])
    ground_ids=[int(g) for g in receipt.get('ground_ids',[])]
    floor_pairs=tuple(sorted({(min(floor_id,g),max(floor_id,g)) for g in ground_ids}))
    ms_pairs=tuple(sorted({(min(int(a),int(b)),max(int(a),int(b))) for a,b in receipt.get('mapped_self_ids',[])}))
    ms_set=set(ms_pairs)
    if 'other_self_ids' in receipt:
        other_pairs=tuple(sorted({(min(int(a),int(b)),max(int(a),int(b))) for a,b in receipt['other_self_ids']} - ms_set))
    elif 'self_pairs' in receipt and 'primitives' in receipt and len(receipt['primitives'])==len(ground_ids):
        name_to_gid={str(p['name']):int(gid) for p,gid in zip(receipt['primitives'],ground_ids)}
        all_self=set()
        for a_nm,b_nm in receipt['self_pairs']:
            need(a_nm in name_to_gid and b_nm in name_to_gid,'M1_HF5_KNOWN_SELF_PAIR_NAME')
            ga,gb=name_to_gid[a_nm],name_to_gid[b_nm]
            all_self.add((min(ga,gb),max(ga,gb)))
        need(ms_set.issubset(all_self),'M1_HF5_MAPPED_SELF_NOT_IN_SELF_PAIRS')
        other_pairs=tuple(sorted(all_self-ms_set))
    else:
        other_pairs=()
    if model is not None and hasattr(model,'pair_geom1') and hasattr(model,'pair_geom2'):
        p1=np.asarray(model.pair_geom1,dtype=np.int32);p2=np.asarray(model.pair_geom2,dtype=np.int32)
        model_pairs={(min(int(a),int(b)),max(int(a),int(b))) for a,b in zip(p1,p2)}
        for grp,pset in (('floor',floor_pairs),('mapped_self',ms_pairs),('other_self',other_pairs)):
            if pset:
                need(set(pset).issubset(model_pairs),f'M1_HF5_KNOWN_PAIR_NOT_IN_MODEL:{grp}')
    default_ms_im=(0.001 if receipt.get('stage1_hf_profile')=='hf5_self_margin' else 0.0)
    expected_ms_im=float(receipt.get('mapped_self_includemargin_m',default_ms_im))
    digest_obj=dict(
        floor_pairs=[[int(a),int(b)] for a,b in floor_pairs],
        mapped_self_pairs=[[int(a),int(b)] for a,b in ms_pairs],
        other_self_pairs=[[int(a),int(b)] for a,b in other_pairs],
        expected_ms_im=round(expected_ms_im,9))
    return dict(
        floor_pairs=floor_pairs,mapped_self_pairs=ms_pairs,other_self_pairs=other_pairs,
        expected_ms_im=expected_ms_im,
        known_pairs_sha256=sha(canonical(digest_obj)))


def hf5_exact_row_residual_fp32(J_row,qacc,aref):
    """Return exact dyadic residual from stored FP32 operands, not solver truth."""
    from fractions import Fraction
    import numpy as np
    J=np.asarray(J_row);q=np.asarray(qacc);a=np.asarray(aref)
    if J.dtype!=np.float32 or q.dtype!=np.float32 or a.dtype!=np.float32:
        raise ValueError('not_binary32')
    if J.ndim!=1 or J.shape!=q.shape or a.shape!=() or J.size==0:
        raise ValueError('shape')
    if not (np.isfinite(J).all() and np.isfinite(q).all() and np.isfinite(a)):
        raise ValueError('nonfinite')
    return sum((Fraction(float(x))*Fraction(float(y)) for x,y in zip(J,q)),Fraction(0))-Fraction(float(a))


def hf5_verify_exact_unloaded_rows(J,qacc,aref,force,row_type,row_idx,r32,tau32,*,dim,address,cone=0,stationary=False):
    """All actual contact rows, never only the row with minimum residual.
    Device parity/geometry/sign/coverage checked separately at integration boundary.
    No hidden rounding of non-float32 inputs; returns fail-closed reason.
    """
    from fractions import Fraction
    import numpy as np
    arrays=[np.asarray(x) for x in (J,qacc,aref,force,r32,tau32)]
    J,q,a,f,r,t=arrays;kinds=np.asarray(row_type);ids=np.asarray(row_idx)
    n=1 if dim==1 else (4 if dim==3 and cone==0 else 0)
    if n==0 or address<0 or q.ndim!=1 or q.size==0 or J.shape!=(n,q.size):
        return False,'shape_or_dim',[]
    if any(x.shape!=(n,) for x in (a,f,r,t,kinds,ids)):
        return False,'row_count',[]
    if any(x.dtype!=np.float32 for x in arrays):
        return False,'not_binary32',[]
    if kinds.dtype.kind not in 'iu' or ids.dtype.kind not in 'iu':
        return False,'bad_integer_dtype',[]
    if not all(np.isfinite(x).all() for x in arrays):
        return False,'nonfinite',[]
    if not np.array_equal(ids,np.arange(address,address+n)) or not np.all(kinds==(5 if dim==1 else 6)):
        return False,'row_address_or_type',[]
    if np.any(f!=0):
        return False,'nonzero_force',[]
    flo=np.float32(1e-4);cap=np.float32(5e-4)
    if np.any(t<flo) or np.any(t>cap) or np.any(r<-t):
        return False,'not_bounded_negative',[]
    if stationary:
        if np.any(r<0):
            return False,'stationary_device_negative',[]
    elif not np.any(r<0):
        return False,'not_bounded_negative',[]
    exact=[];tau_exacts=[]
    for i in range(n):
        e=hf5_exact_row_residual_fp32(J[i],q,a[i])
        s=sum((abs(Fraction(float(x))*Fraction(float(y))) for x,y in zip(J[i],q)),Fraction(0))+abs(Fraction(float(a[i])))
        tau_ex=min(Fraction(float(cap)),max(Fraction(float(flo)),Fraction(float(np.float32(4e-6)))*s))
        expected=float(tau_ex)
        if abs(float(t[i])-expected)>max(1e-10,expected*1e-5):
            return False,'tau_inconsistent',[]
        if abs(Fraction(float(r[i]))-e)>Fraction(1,250000)*s+Fraction(1,10**12):
            return False,'stored_residual_inconsistent',[]
        exact.append(e);tau_exacts.append(tau_ex)
    if any(e<0 for e in exact):
        if any(e<-te for e,te in zip(exact,tau_exacts)):
            return False,'exact_negative_exceeds_tau',exact
        return False,'exact_negative',exact
    return True,'all_exact_nonnegative',exact


# HF5 only: near-zero sign mismatch is a separate provisional class, not an LF0 waiver.
HUMANUP_M1_HF5_STATIONARY_VN_MPS=1e-6

def humanup_m1_hf5_provisional_residual_candidates(xp,proof,fl_known_mask,ms_mask,other_self_mask,
        dist,margin,rel_vn,valid,unknown_active,*,expected_ms_im=0.001,
        floor_max_depth_m=HUMANUP_M1_HF5_FLOOR_PROVISIONAL_MAX_DEPTH_M,floor_analytic_gap=None,
        dim=None,address=None,efc_force=None,efc_type=None,efc_J=None,efc_aref=None,qacc=None,cone=0,
        row_ops=None,nv=29):
    """Device-side provisional eligibility for same-state exact dyadic host revalidation across
    known floor (15), mapped_self (8), and other known explicit self pairs (89).
    NEVER certifies on device; host MUST revalidate ALL captured events & ALL actual rows before SGD/eval."""
    ncon=int(fl_known_mask.shape[0])
    nv_i=(int(qacc.shape[0]) if qacc is not None else (int(row_ops['qacc'].shape[0]) if row_ops is not None else int(nv)))
    zb=xp.zeros((ncon,),dtype=bool);zf=xp.zeros((ncon,),dtype=xp.float32);zi=xp.zeros((ncon,),dtype=xp.int32)
    zmi=xp.full((ncon,),-1,dtype=xp.int32)
    empty=dict(eligible=zb,cat=zi,elig_fl=zb,elig_ms=zb,elig_os=zb,elig_sep=zb,elig_app=zb,
        fl_sep=zb,fl_app=zb,neg_max=zf,tau_max=zf,ratio_max=zf,
        worst_efc_idx=zmi,worst_r=zf,worst_s=zf,worst_tau=zf,worst_f=zf,worst_type=zmi,
        worst_aref=zf,worst_J=xp.zeros((ncon,nv_i),dtype=xp.float32))
    if row_ops is None:
        if any(x is None for x in (dim,address,efc_force,efc_type,efc_J,efc_aref,qacc)):
            return empty
        row_ops=_humanup_m1_contact_row_operands(xp,dim,address,efc_force,efc_type,efc_J,efc_aref,qacc,cone=cone)
    rr_p=proof['res_min'];rv=proof['row_mean_vn']
    if (rr_p.dtype!=xp.float32 or rv.dtype!=xp.float32 or dist.dtype!=xp.float32
            or margin.dtype!=xp.float32 or rel_vn.dtype!=xp.float32
            or row_ops['f_sub'].dtype!=xp.float32 or row_ops['J_sub'].dtype!=xp.float32
            or row_ops['a_sub'].dtype!=xp.float32 or row_ops['qacc'].dtype!=xp.float32):
        return empty
    if ncon==0:
        return empty
    m_row=row_ops['m_row'];r_sub=row_ops['r_sub'];s_sub=row_ops['s_sub'];tau_sub=row_ops['tau_sub']
    f_sub=row_ops['f_sub'];t_sub=row_ops['t_sub'];J_sub=row_ops['J_sub'];a_sub=row_ops['a_sub']
    exp_type=row_ops['exp_type'];addr_ok=row_ops['addr_ok'];qacc_v=row_ops['qacc']
    flr=xp.asarray(HUMANUP_M1_HF5_FLOOR_RESIDUAL_FLOOR,dtype=xp.float32)
    cap=xp.asarray(HUMANUP_M1_HF5_FLOOR_RESIDUAL_CAP,dtype=xp.float32)
    row_ops_fin=(xp.all(xp.isfinite(qacc_v))
        &xp.all((~m_row)|(xp.all(xp.isfinite(J_sub),axis=-1)&xp.isfinite(a_sub)&xp.isfinite(f_sub)
            &xp.isfinite(r_sub)&xp.isfinite(s_sub)&xp.isfinite(tau_sub)&(tau_sub>=flr)&(tau_sub<=cap)),axis=1))
    all_zero_mult=xp.all((~m_row)|((f_sub==0.)&(t_sub==exp_type[:,None])),axis=1)
    any_neg_r=xp.any(m_row&(r_sub<0.),axis=1)
    all_within_tau=xp.all((~m_row)|(r_sub>=-tau_sub),axis=1)
    dir_sep=xp.isfinite(rel_vn)&xp.isfinite(rv)&(rel_vn>=0.)&(rv>=0.)
    dir_app=xp.isfinite(rel_vn)&xp.isfinite(rv)&(rel_vn<0.)&(rv<0.)
    ms_im_f=xp.asarray(float(expected_ms_im),dtype=xp.float32)
    # Category-specific margin & depth rules: known floor within physical envelope (8mm) on BOTH
    # solver contact dist and actual analytic gap (when provided); self-contact unchanged.
    fl_dlim=xp.asarray(float(floor_max_depth_m),dtype=xp.float32)
    fl_m_ok=fl_known_mask&(margin==0.)&xp.isfinite(dist)&(dist>=-fl_dlim)&(dist<0.)
    if floor_analytic_gap is not None:
        fl_m_ok=fl_m_ok&xp.isfinite(floor_analytic_gap)&(floor_analytic_gap>=-fl_dlim)
    ms_m_ok=ms_mask&(~fl_known_mask)&xp.isfinite(margin)&(xp.abs(margin-ms_im_f)<=xp.asarray(1e-6,xp.float32))&xp.isfinite(dist)&(dist<margin)
    os_m_ok=other_self_mask&(~fl_known_mask)&(~ms_mask)&(margin==0.)&xp.isfinite(dist)&(dist<0.)
    geom_m_ok=fl_m_ok|ms_m_ok|os_m_ok
    cat=xp.where(fl_known_mask,1,xp.where(ms_mask,2,xp.where(other_self_mask,3,0))).astype(xp.int32)
    base_ok=(geom_m_ok&proof['invalid']&proof['active']&valid&(~unknown_active)
        &proof['row_ok']&(~proof['overlap'])&(~proof['loaded'])
        &(proof['total_normal']==0.)
        &addr_ok&row_ops_fin&all_zero_mult)
    elig_sep=base_ok&any_neg_r&all_within_tau&dir_sep
    elig_app=base_ok&any_neg_r&all_within_tau&dir_app
    eps=xp.asarray(HUMANUP_M1_HF5_STATIONARY_VN_MPS,xp.float32)
    stationary=(~dir_sep)&(~dir_app)&xp.isfinite(rel_vn)&xp.isfinite(rv)&(xp.abs(rel_vn)<=eps)&(xp.abs(rv)<=eps)
    # No small-negative tolerance for this new category; all rows must be
    # device nonnegative AND host exact nonnegative before any SGD/eval accept.
    elig_stationary=base_ok&stationary&(~any_neg_r)&(rr_p>=0.)
    eligible=elig_sep|elig_app|elig_stationary
    # Keep existing residual-negative diagnostic counters separate from stationary ledger events.
    negative_eligible=elig_sep|elig_app
    elig_fl=negative_eligible&(cat==1);elig_ms=negative_eligible&(cat==2);elig_os=negative_eligible&(cat==3)
    fl_sep=elig_fl&dir_sep;fl_app=elig_fl&dir_app
    neg_sub=xp.where(m_row&(r_sub<0.),-r_sub,xp.asarray(0.,xp.float32))
    tau_neg_sub=xp.where(m_row&(r_sub<0.),tau_sub,xp.asarray(0.,xp.float32))
    ratio_sub=xp.where(m_row&(r_sub<0.),neg_sub/xp.maximum(tau_sub,xp.asarray(1e-12,xp.float32)),xp.asarray(0.,xp.float32))
    return dict(
        eligible=eligible,cat=cat,elig_fl=elig_fl,elig_ms=elig_ms,elig_os=elig_os,
        elig_sep=elig_sep,elig_app=elig_app,fl_sep=fl_sep,fl_app=fl_app,
        neg_max=xp.where(eligible,xp.max(neg_sub,axis=1).astype(xp.float32),zf),
        tau_max=xp.where(eligible,xp.max(tau_neg_sub,axis=1).astype(xp.float32),zf),
        ratio_max=xp.where(eligible,xp.max(ratio_sub,axis=1).astype(xp.float32),zf),
        worst_efc_idx=row_ops['worst_efc_idx'],worst_r=row_ops['worst_r'],
        worst_s=row_ops['worst_s'],worst_tau=row_ops['worst_tau'],
        worst_f=row_ops['worst_f'],worst_type=row_ops['worst_type'],
        worst_aref=row_ops['worst_aref'],worst_J=row_ops['worst_J'])


def humanup_m1_hf5_revalidate_provisional_ledger(prov_buf,*,known_pairs,expected_ms_im=0.001,cone=0,
        allow_prior_floor_engineering=True,floor_max_depth_m=HUMANUP_M1_HF5_FLOOR_PROVISIONAL_MAX_DEPTH_M,
        geom_names=None,max_events=HUMANUP_M1_HF5_PROV_GLOBAL_CAP):
    """Host-side exact dyadic revalidation of ALL provisional events BEFORE any optimizer update or eval accept.
    Fail-closed on ANY overflow, count mismatch, duplicate event key, unknown pair, structural/metadata error,
    or exact-negative residual (except already-approved shallow floor engineering rule, classified distinctly)."""
    import numpy as np
    cat_names={1:'floor',2:'mapped_self',3:'other_self'}
    if not isinstance(prov_buf,dict) or 'total_count' not in prov_buf:
        return dict(ok=False,status='HOLD_PROVISIONAL_BUFFER_MISSING',reasons=['provisional_buffer_missing'],
            total_events=0,captured_events=0,exact_revalidated_count=0,floor_prior_engineering_count=0,
            unresolved_count=0,overflow_any=True,local_overflow=False,step_overflow=False,global_overflow=False,
            by_category=dict(floor=0,mapped_self=0,other_self=0),
            by_direction=dict(separating=0,approaching=0),
            by_stratum=dict(fallen=0,standing=0),affected_controls=0,
            floor_max_depth_m=float(floor_max_depth_m),floor_max_observed_depth_m=0.0,
            floor_engineering_depth_band_counts=dict(le_1mm=0,gt_1mm_le_3mm=0,gt_3mm_le_8mm=0),
            floor_engineering_by_direction=dict(separating=0,approaching=0),events=[])
    pb={k:np.asarray(v) for k,v in prov_buf.items()}
    total_cnt=int(pb['total_count'])
    cap_cnt=int(pb['captured'])
    loc_ovf=bool(pb['local_overflow'])
    stp_ovf=bool(pb['step_overflow'])
    glb_ovf=bool(pb['global_overflow'])
    ovf_any=bool(loc_ovf or stp_ovf or glb_ovf)
    valid_slots=[i for i in range(int(pb['valid'].shape[0])) if bool(pb['valid'][i])]
    # Fast path: zero provisional events & zero overflow
    if total_cnt==0 and cap_cnt==0 and len(valid_slots)==0 and not ovf_any:
        return dict(ok=True,status='NO_PROVISIONAL_EVENTS',reasons=[],
            total_events=0,captured_events=0,exact_revalidated_count=0,floor_prior_engineering_count=0,
            unresolved_count=0,overflow_any=False,local_overflow=False,step_overflow=False,global_overflow=False,
            by_category=dict(floor=0,mapped_self=0,other_self=0),
            by_direction=dict(separating=0,approaching=0),
            by_stratum=dict(fallen=0,standing=0),affected_controls=0,
            floor_max_depth_m=float(floor_max_depth_m),floor_max_observed_depth_m=0.0,
            floor_engineering_depth_band_counts=dict(le_1mm=0,gt_1mm_le_3mm=0,gt_3mm_le_8mm=0),
            floor_engineering_by_direction=dict(separating=0,approaching=0),events=[])
    reasons=[]
    if ovf_any:
        reasons.append(f'provisional_buffer_overflow(local={loc_ovf},step={stp_ovf},global={glb_ovf})')
    if total_cnt!=cap_cnt or cap_cnt!=len(valid_slots) or len(valid_slots)>int(max_events):
        reasons.append(f'provisional_count_coverage_mismatch(total={total_cnt},captured={cap_cnt},valid={len(valid_slots)},cap={max_events})')
    if known_pairs is None:
        reasons.append('known_pairs_missing')
        fl_set=set();ms_set=set();os_set=set()
    else:
        fl_set=set(known_pairs.get('floor_pairs',()))
        ms_set=set(known_pairs.get('mapped_self_pairs',()))
        os_set=set(known_pairs.get('other_self_pairs',()))
    def _gn(gid):
        gi=int(gid)
        if gi<0:return None
        return str(geom_names[gi]) if (geom_names is not None and gi<len(geom_names)) else f'geom_{gi}'
    seen_keys=set();ctrl_keys=set()
    by_cat=dict(floor=0,mapped_self=0,other_self=0)
    by_dir=dict(separating=0,approaching=0)
    by_str=dict(fallen=0,standing=0)
    fl_eng_bands=dict(le_1mm=0,gt_1mm_le_3mm=0,gt_3mm_le_8mm=0)
    fl_eng_dir=dict(separating=0,approaching=0)
    fl_max_depth_obs=0.0
    n_exact=0;n_fl_prior=0;n_unres=0
    ev_records=[]
    for si in valid_slots:
        gc=int(pb['global_ctrl'][si]);lc=int(pb['local_ctrl'][si]);lid=int(pb['lane_id'][si])
        midx=int(pb['m1_index'][si]);sub=int(pb['substep'][si]);cid=int(pb['c_idx'][si])
        cat_i=int(pb['cat'][si]);g0=int(pb['geom0'][si]);g1=int(pb['geom1'][si])
        addr=int(pb['efc_addr'][si]);dim_i=int(pb['efc_dim'][si])
        dist_v=pb['dist'][si];marg_v=pb['margin'][si];rvn_v=pb['rel_vn'][si]
        rmvn_v=pb['row_mean_vn'][si];nrm_v=pb['normal'][si]
        stratum='fallen' if midx<4 else 'standing'
        by_str[stratum]+=1
        ctrl_keys.add((gc,lid))
        ev_key=(gc,lid,sub,cid)
        dup_key=(ev_key in seen_keys)
        seen_keys.add(ev_key)
        pair=(min(g0,g1),max(g0,g1))
        cname=cat_names.get(cat_i,'unknown')
        if cname in by_cat:by_cat[cname]+=1
        meta_err=None
        if dup_key:
            meta_err='duplicate_event_key'
        elif cat_i==1 and pair not in fl_set:
            meta_err='unknown_floor_pair'
        elif cat_i==2 and pair not in ms_set:
            meta_err='unknown_mapped_self_pair'
        elif cat_i==3 and pair not in os_set:
            meta_err='unknown_other_self_pair'
        elif cat_i not in (1,2,3):
            meta_err='invalid_category'
        elif any(x.dtype!=np.float32 or not np.isfinite(x) for x in (dist_v,marg_v,rvn_v,rmvn_v,nrm_v)):
            meta_err='nonfinite_or_nonfp32_metadata'
        elif float(nrm_v)!=0.0:
            meta_err='nonzero_total_normal'
        elif cat_i==1 and not (float(marg_v)==0.0 and -float(floor_max_depth_m)<=float(dist_v)<0.0):
            meta_err='floor_margin_or_depth_out_of_scope'
        elif cat_i==2 and not (abs(float(marg_v)-float(expected_ms_im))<=1e-6 and float(dist_v)<float(marg_v)):
            meta_err='mapped_self_margin_or_dist_invalid'
        elif cat_i==3 and not (float(marg_v)==0.0 and float(dist_v)<0.0):
            meta_err='other_self_margin_or_dist_invalid'
        else:
            rvn_f=float(rvn_v);rmvn_f=float(rmvn_v)
            if rvn_f>=0.0 and rmvn_f>=0.0:
                dir_s='separating';by_dir['separating']+=1
            elif rvn_f<0.0 and rmvn_f<0.0:
                dir_s='approaching';by_dir['approaching']+=1
            elif max(abs(rvn_f),abs(rmvn_f))<=float(np.float32(HUMANUP_M1_HF5_STATIONARY_VN_MPS)):
                dir_s='stationary';by_dir['stationary']=by_dir.get('stationary',0)+1
            else:
                dir_s='sign_mismatch';meta_err='velocity_sign_mismatch'
        if meta_err is not None:
            n_unres+=1
            reasons.append(f'slot{si}:{meta_err}')
            ev_records.append(dict(
                slot=si,classification='UNRESOLVED_REJECTED',reason=meta_err,
                global_ctrl=gc,local_ctrl=lc,lane_id=lid,stratum=stratum,substep=sub,contact_idx=cid,
                category=cname,geom0=g0,geom1=g1,geom0_name=_gn(g0),geom1_name=_gn(g1),
                efc_address=addr,efc_dim=dim_i,dist_m=float(dist_v),includemargin_m=float(marg_v),
                rel_vn_mps=float(rvn_v),row_mean_vn_mps=float(rmvn_v),exact_rows=[]))
            continue
        n_rows_exp=1 if dim_i==1 else (4 if dim_i==3 and int(cone)==0 else 0)
        rmask=np.asarray(pb['row_mask'][si],dtype=bool)
        if n_rows_exp==0 or rmask.shape!=(4,) or not (bool(np.all(rmask[:n_rows_exp])) and bool(np.all(~rmask[n_rows_exp:]))):
            n_unres+=1
            reasons.append(f'slot{si}:row_mask_mismatch')
            ev_records.append(dict(
                slot=si,classification='UNRESOLVED_REJECTED',reason='row_mask_mismatch',
                global_ctrl=gc,local_ctrl=lc,lane_id=lid,stratum=stratum,substep=sub,contact_idx=cid,
                category=cname,direction=dir_s,geom0=g0,geom1=g1,geom0_name=_gn(g0),geom1_name=_gn(g1),
                efc_address=addr,efc_dim=dim_i,dist_m=float(dist_v),includemargin_m=float(marg_v),
                rel_vn_mps=float(rvn_v),row_mean_vn_mps=float(rmvn_v),exact_rows=[]))
            continue
        ok_r,rsn_r,ex_list=hf5_verify_exact_unloaded_rows(
            pb['row_J'][si,:n_rows_exp],pb['qacc'][si],pb['row_aref'][si,:n_rows_exp],
            pb['row_force'][si,:n_rows_exp],pb['row_type'][si,:n_rows_exp],
            pb['row_idx'][si,:n_rows_exp],pb['row_r'][si,:n_rows_exp],pb['row_tau'][si,:n_rows_exp],
            dim=dim_i,address=addr,cone=cone,stationary=(dir_s=='stationary'))
        ex_rows=[dict(row_idx=int(pb['row_idx'][si,ri]),r32=float(pb['row_r'][si,ri]),
                      tau32=float(pb['row_tau'][si,ri]),exact_num=int(ex.numerator),
                      exact_den=int(ex.denominator),exact_float=float(ex))
                 for ri,ex in enumerate(ex_list)]
        if ok_r:
            cls_s=('EXACT_REVALIDATED_STATIONARY' if dir_s=='stationary' else 'EXACT_REVALIDATED');n_exact+=1
        elif rsn_r=='exact_negative' and cat_i==1 and allow_prior_floor_engineering and dir_s!='stationary':
            cls_s='FLOOR_PRIOR_ENGINEERING';n_fl_prior+=1
            dm=-float(dist_v)
            if dm<=0.001:fl_eng_bands['le_1mm']+=1
            elif dm<=0.003:fl_eng_bands['gt_1mm_le_3mm']+=1
            else:fl_eng_bands['gt_3mm_le_8mm']+=1
            if dir_s in fl_eng_dir:fl_eng_dir[dir_s]+=1
        else:
            cls_s='UNRESOLVED_REJECTED';n_unres+=1
            reasons.append(f'slot{si}:{cname}:{rsn_r}')
        if cat_i==1:
            fl_max_depth_obs=max(fl_max_depth_obs,-float(dist_v))
        ev_records.append(dict(
            slot=si,classification=cls_s,reason=rsn_r,
            global_ctrl=gc,local_ctrl=lc,lane_id=lid,stratum=stratum,substep=sub,contact_idx=cid,
            category=cname,direction=dir_s,geom0=g0,geom1=g1,geom0_name=_gn(g0),geom1_name=_gn(g1),
            efc_address=addr,efc_dim=dim_i,dist_m=float(dist_v),includemargin_m=float(marg_v),
            rel_vn_mps=float(rvn_v),row_mean_vn_mps=float(rmvn_v),exact_rows=ex_rows))
    ok_all=(len(reasons)==0 and n_unres==0 and (n_exact+n_fl_prior==total_cnt))
    if not ok_all and len(reasons)==0:
        reasons.append('provisional_conservation_mismatch')
    status_s=('EXACT_REVALIDATED_OK' if (ok_all and n_fl_prior==0) else
              ('PRIOR_FLOOR_ENGINEERING_OK' if ok_all else 'HOLD_PROVISIONAL_REVALIDATION_FAILED'))
    return dict(
        ok=ok_all,status=status_s,reasons=reasons,
        total_events=total_cnt,captured_events=cap_cnt,
        exact_revalidated_count=n_exact,floor_prior_engineering_count=n_fl_prior,
        unresolved_count=n_unres,overflow_any=ovf_any,
        local_overflow=loc_ovf,step_overflow=stp_ovf,global_overflow=glb_ovf,
        by_category=by_cat,by_direction=by_dir,by_stratum=by_str,
        affected_controls=len(ctrl_keys),
        floor_max_depth_m=float(floor_max_depth_m),
        floor_max_observed_depth_m=float(fl_max_depth_obs),
        floor_engineering_depth_band_counts=fl_eng_bands,
        floor_engineering_by_direction=fl_eng_dir,
        events=ev_records,
        note='Certifies exact dyadic arithmetic on stored FP32 operands only; NOT solver truth or hardware safety')


def _humanup_m1_contact_row_operands(xp,dim,address,efc_force,efc_type,efc_J,efc_aref,qacc,*,cone=0):
    """Gather up to 4 active contact constraint rows per contact slot using the exact pinned MJX 3.2.7
    row addressing of terrain_recovery.humanup_m1_lf0_contact_proof (WITHOUT modifying terrain_recovery.py).
    Computes per-row r_i = J_i@qacc - aref_i, s_i = sum_j |J_ij*qacc_j| + |aref_i|,
    tau_i = min(5e-4, max(1e-4, 4e-6 * s_i)), and per-contact worst-row operands.
    """
    dim=xp.asarray(dim,dtype=xp.int32);addr=xp.asarray(address,dtype=xp.int32)
    efc_f=xp.asarray(efc_force);efc_t=xp.asarray(efc_type,dtype=xp.int32)
    efc_J=xp.asarray(efc_J);efc_a=xp.asarray(efc_aref);qacc=xp.asarray(qacc)
    nefc=int(efc_f.shape[0]);ncon=int(dim.shape[0]);nv=int(qacc.shape[0])
    n_rows=xp.where(dim==1,1,xp.where((dim==3)&(int(cone)==0),4,0)).astype(xp.int32)
    exp_type=xp.where(dim==1,5,6).astype(xp.int32)
    addr_ok=(n_rows>0)&(addr>=0)&(addr+n_rows<=nefc)&(nefc>0)
    offs=xp.arange(4,dtype=xp.int32)[None,:]
    m_row=offs<n_rows[:,None]
    safe_max=max(nefc-1,0)
    idx=xp.clip(addr[:,None]+offs,0,safe_max)
    if nefc>0 and ncon>0:
        res_all=efc_J@qacc-efc_a
        J_sub=efc_J[idx]
        a_sub=efc_a[idx]
        f_sub=efc_f[idx]
        t_sub=efc_t[idx]
        r_sub=res_all[idx]
        s_sub=xp.sum(xp.abs(J_sub*qacc[None,None,:]),axis=-1)+xp.abs(a_sub)
    else:
        dt=efc_f.dtype
        J_sub=xp.zeros((ncon,4,nv),dtype=dt)
        a_sub=xp.zeros((ncon,4),dtype=dt)
        f_sub=xp.zeros((ncon,4),dtype=dt)
        t_sub=xp.zeros((ncon,4),dtype=xp.int32)
        r_sub=xp.zeros((ncon,4),dtype=dt)
        s_sub=xp.zeros((ncon,4),dtype=dt)
    flr=xp.asarray(HUMANUP_M1_HF5_FLOOR_RESIDUAL_FLOOR,dtype=xp.float32)
    cap=xp.asarray(HUMANUP_M1_HF5_FLOOR_RESIDUAL_CAP,dtype=xp.float32)
    coef=xp.asarray(HUMANUP_M1_HF5_FLOOR_RESIDUAL_SCALE_COEF,dtype=xp.float32)
    tau_sub=xp.minimum(cap,xp.maximum(flr,coef*s_sub.astype(xp.float32)))
    if ncon>0:
        r_masked=xp.where(m_row,r_sub,xp.asarray(1e9,r_sub.dtype))
        w_loc=xp.argmin(r_masked,axis=1).astype(xp.int32)
        c_ar=xp.arange(ncon,dtype=xp.int32)
        w_efc_idx=xp.where(addr_ok,idx[c_ar,w_loc],xp.asarray(-1,xp.int32))
        w_r=xp.where(addr_ok,r_sub[c_ar,w_loc].astype(xp.float32),xp.asarray(0.,xp.float32))
        w_s=xp.where(addr_ok,s_sub[c_ar,w_loc].astype(xp.float32),xp.asarray(0.,xp.float32))
        w_tau=xp.where(addr_ok,tau_sub[c_ar,w_loc].astype(xp.float32),xp.asarray(0.,xp.float32))
        w_f=xp.where(addr_ok,f_sub[c_ar,w_loc].astype(xp.float32),xp.asarray(0.,xp.float32))
        w_t=xp.where(addr_ok,t_sub[c_ar,w_loc].astype(xp.int32),xp.asarray(-1,xp.int32))
        w_a=xp.where(addr_ok,a_sub[c_ar,w_loc].astype(xp.float32),xp.asarray(0.,xp.float32))
        w_J=xp.where(addr_ok[:,None],J_sub[c_ar,w_loc,:].astype(xp.float32),xp.zeros((ncon,nv),xp.float32))
    else:
        w_loc=xp.zeros((0,),xp.int32);w_efc_idx=xp.zeros((0,),xp.int32)
        zf=xp.zeros((0,),xp.float32);w_r=zf;w_s=zf;w_tau=zf;w_f=zf;w_a=zf
        w_t=xp.zeros((0,),xp.int32);w_J=xp.zeros((0,nv),xp.float32)
    return dict(n_rows=n_rows,exp_type=exp_type,addr_ok=addr_ok,m_row=m_row,idx=idx,
        J_sub=J_sub,a_sub=a_sub,f_sub=f_sub,t_sub=t_sub,r_sub=r_sub,s_sub=s_sub,tau_sub=tau_sub,
        worst_local=w_loc,worst_efc_idx=w_efc_idx,worst_r=w_r,worst_s=w_s,worst_tau=w_tau,
        worst_f=w_f,worst_type=w_t,worst_aref=w_a,worst_J=w_J,qacc=qacc)


def humanup_m1_hf5_floor_residual_allowance(xp,proof,floor_mask,dist,margin,rel_vn,valid,unknown_active,*,
        dim=None,address=None,efc_force=None,efc_type=None,efc_J=None,efc_aref=None,qacc=None,cone=0,
        row_ops=None,nv=29):
    """Narrow opt-in HF5 extension engineering tolerance for shallow, unloaded, FP32 floor contacts
    (both exact LF0 directional branches: separating >=0 and approaching <0, zero sign mismatch)
    whose strict LF0 invalidation is due solely to bounded negative per-row acceleration residual
    r_i = J_i@qacc - aref_i >= -min(5e-4, max(1e-4, 4e-6 * (sum_j |J_ij*qacc_j| + |aref_i|))).
    Exact shared LF0 proof in terrain_recovery.py is NEVER modified."""
    ncon=int(floor_mask.shape[0])
    nv_i=(int(qacc.shape[0]) if qacc is not None else (int(row_ops['qacc'].shape[0]) if row_ops is not None else int(nv)))
    zb=xp.zeros((ncon,),dtype=bool);zf=xp.zeros((ncon,),dtype=xp.float32);zi=xp.full((ncon,),-1,dtype=xp.int32)
    empty=dict(allowed=zb,allow_sep=zb,allow_app=zb,neg_max=zf,tau_max=zf,ratio_max=zf,
        worst_efc_idx=zi,worst_r=zf,worst_s=zf,worst_tau=zf,worst_f=zf,worst_type=zi,
        worst_aref=zf,worst_J=xp.zeros((ncon,nv_i),dtype=xp.float32))
    if row_ops is None:
        if any(x is None for x in (dim,address,efc_force,efc_type,efc_J,efc_aref,qacc)):
            return empty
        row_ops=_humanup_m1_contact_row_operands(xp,dim,address,efc_force,efc_type,efc_J,efc_aref,qacc,cone=cone)
    rr_p=proof['res_min'];rv=proof['row_mean_vn']
    if (rr_p.dtype!=xp.float32 or rv.dtype!=xp.float32 or dist.dtype!=xp.float32
            or margin.dtype!=xp.float32 or rel_vn.dtype!=xp.float32
            or row_ops['f_sub'].dtype!=xp.float32 or row_ops['J_sub'].dtype!=xp.float32
            or row_ops['a_sub'].dtype!=xp.float32 or row_ops['qacc'].dtype!=xp.float32):
        return empty
    if ncon==0:
        return empty
    m_row=row_ops['m_row'];r_sub=row_ops['r_sub'];s_sub=row_ops['s_sub'];tau_sub=row_ops['tau_sub']
    f_sub=row_ops['f_sub'];t_sub=row_ops['t_sub'];J_sub=row_ops['J_sub'];a_sub=row_ops['a_sub']
    exp_type=row_ops['exp_type'];addr_ok=row_ops['addr_ok'];qacc_v=row_ops['qacc']
    flr=xp.asarray(HUMANUP_M1_HF5_FLOOR_RESIDUAL_FLOOR,dtype=xp.float32)
    cap=xp.asarray(HUMANUP_M1_HF5_FLOOR_RESIDUAL_CAP,dtype=xp.float32)
    row_ops_fin=(xp.all(xp.isfinite(qacc_v))
        &xp.all((~m_row)|(xp.all(xp.isfinite(J_sub),axis=-1)&xp.isfinite(a_sub)&xp.isfinite(f_sub)
            &xp.isfinite(r_sub)&xp.isfinite(s_sub)&xp.isfinite(tau_sub)&(tau_sub>=flr)&(tau_sub<=cap)),axis=1))
    all_zero_mult=xp.all((~m_row)|((f_sub==0.)&(t_sub==exp_type[:,None])),axis=1)
    any_neg_r=xp.any(m_row&(r_sub<0.),axis=1)
    all_within_tau=xp.all((~m_row)|(r_sub>=-tau_sub),axis=1)
    dir_sep=xp.isfinite(rel_vn)&xp.isfinite(rv)&(rel_vn>=0.)&(rv>=0.)
    dir_app=xp.isfinite(rel_vn)&xp.isfinite(rv)&(rel_vn<0.)&(rv<0.)
    eligible=(floor_mask&proof['invalid']&proof['active']&valid&(~unknown_active)
        &proof['row_ok']&(~proof['overlap'])&(~proof['loaded'])
        &(proof['total_normal']==0.)&(margin==0.)
        &xp.isfinite(dist)&(dist>=-HUMANUP_M1_HF5_FLOOR_RESIDUAL_MAX_DEPTH_M)&(dist<0.)
        &addr_ok&row_ops_fin&all_zero_mult&any_neg_r&all_within_tau)
    allow_sep=eligible&dir_sep
    allow_app=eligible&dir_app
    allowed=allow_sep|allow_app
    neg_sub=xp.where(m_row&(r_sub<0.),-r_sub,xp.asarray(0.,xp.float32))
    tau_neg_sub=xp.where(m_row&(r_sub<0.),tau_sub,xp.asarray(0.,xp.float32))
    ratio_sub=xp.where(m_row&(r_sub<0.),neg_sub/xp.maximum(tau_sub,xp.asarray(1e-12,xp.float32)),xp.asarray(0.,xp.float32))
    return dict(
        allowed=allowed,allow_sep=allow_sep,allow_app=allow_app,
        neg_max=xp.where(allowed,xp.max(neg_sub,axis=1).astype(xp.float32),zf),
        tau_max=xp.where(allowed,xp.max(tau_neg_sub,axis=1).astype(xp.float32),zf),
        ratio_max=xp.where(allowed,xp.max(ratio_sub,axis=1).astype(xp.float32),zf),
        worst_efc_idx=row_ops['worst_efc_idx'],worst_r=row_ops['worst_r'],
        worst_s=row_ops['worst_s'],worst_tau=row_ops['worst_tau'],
        worst_f=row_ops['worst_f'],worst_type=row_ops['worst_type'],
        worst_aref=row_ops['worst_aref'],worst_J=row_ops['worst_J'])


# HF5 U33 joint continuation: simulation-only runaway envelope; old per-joint
# gross threshold remains a shadow witness. This is NOT a HumanUP physical limit.
HUMANUP_M1_HF5_JOINT_EMERGENCY_RAD=.10
HUMANUP_M1_HF5_JOINT_EMERGENCY_MULT=5.

# Owner-approved U48 exploratory adaptation, not HumanUP source semantics.
HUMANUP_M1_HF5_LOW_HEAD_PENALTY_TERMS=('soft_symmetry_body','soft_symmetry_waist','ang_vel')
def humanup_m1_hf5_low_head_reward(xp,weighted,head_z):
    scale=xp.asarray(.5,head_z.dtype)+xp.asarray(.5,head_z.dtype)*xp.clip((head_z-.25)/.35,0.,1.)
    w={k:(v*scale if k in HUMANUP_M1_HF5_LOW_HEAD_PENALTY_TERMS else v) for k,v in weighted.items()}
    return sum(w.values()),w

# U129-U160 research adaptation: two separately accounted additive deltas.
HUMANUP_M1_HF5_WHOLE_BODY_TERMS=('hf5_inverted_surplus_delta','hf5_coordinated_head_delta')
HUMANUP_M1_HF5_COORD_HEIGHT_TERMS=('hf5_coord_height_delta',)
HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS=('hf5_loaded_lift_potential_delta',)
HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS=('hf5_stage1_nosym_delta',)
HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS=('hf5_stage1_liftoff_gate_delta','hf5_stage1_clean_pbrs_delta')
HUMANUP_M1_HF5_STAGE2_TRACK_TERMS=('hf5_stage2_track_delta',)
HUMANUP_M1_HF5_STAGE1_SITTING_FARM_TERMS=(
    'base_height_exp','head_height_exp','body_up_exp','stand_on_feet','feet_distance','feet_height','feet_contact_forces_increase')
HUMANUP_M1_HF5_STAGE1_FOOT_SHARE_FLOOR_N=30.0
HUMANUP_M1_HF5_STAGE1_ANTI_HEADSTAND_PENALTY=0.06
HUMANUP_M1_HF5_STAGE1_STD_MIN=0.15
HUMANUP_M1_HF5_STAGE1_STD_MAX=0.65
HUMANUP_M1_HF5_PRONE_STAGE1_STD_REINFLATE_FLOOR=0.35
HUMANUP_M1_HF5_PRONE_STAGE1_DAGGER_FREQ=8
HUMANUP_M1_HF5_PRONE_V3_ENTROPY_COEF=0.002
HUMANUP_M1_HF5_PRONE_V3_STD_MIN=0.08
HUMANUP_M1_HF5_PRONE_V3_STD_INIT_VEC=(
    0.26,0.26,0.24,0.30, 0.16,0.16,
    0.26,0.26,0.24,0.30, 0.16,0.16,
    0.09,0.09,0.09,
    0.28,0.28,0.24,0.28,
    0.28,0.28,0.24,0.28)
HUMANUP_M1_HF5_PRONE_V3_STD_MAX_VEC=(
    0.30,0.30,0.28,0.34, 0.16,0.16,
    0.30,0.30,0.28,0.34, 0.16,0.16,
    0.10,0.10,0.10,
    0.32,0.32,0.28,0.32,
    0.32,0.32,0.28,0.32)
HUMANUP_M1_S2_HANDOFF_PRONE_GRAV_X_THRESHOLD=0.15
HUMANUP_M1_HF5_PRONE_CANONICAL_JOINTS=dict(
    left_hip_pitch_joint=-0.08,left_hip_roll_joint=0.08,left_hip_yaw_joint=0.0,
    left_knee_joint=0.22,left_ankle_pitch_joint=0.32,left_ankle_roll_joint=0.0,
    right_hip_pitch_joint=-0.08,right_hip_roll_joint=-0.08,right_hip_yaw_joint=0.0,
    right_knee_joint=0.22,right_ankle_pitch_joint=0.32,right_ankle_roll_joint=0.0,
    waist_yaw_joint=0.0,waist_roll_joint=0.0,waist_pitch_joint=-0.04,
    left_shoulder_pitch_joint=0.60,left_shoulder_roll_joint=0.36,left_shoulder_yaw_joint=0.0,left_elbow_joint=-0.05,
    right_shoulder_pitch_joint=0.60,right_shoulder_roll_joint=-0.36,right_shoulder_yaw_joint=0.0,right_elbow_joint=-0.05)
HUMANUP_M1_HF5_STAGE2_STD_MIN=0.10
HUMANUP_M1_HF5_STAGE2_STD_MAX=0.45
HUMANUP_M1_HF5_STAGE2_V3_ENTROPY_COEF=0.002
HUMANUP_M1_HF5_STAGE2_V3_STD_MIN=0.10
HUMANUP_M1_HF5_STAGE2_V3_STD_MAX=0.35
HUMANUP_M1_HF5_STAGE2_V3_STD_MAX_VEC=tr.HUMANUP_M1_STD
HUMANUP_M1_HF5_STAGE2_V3_DAGGER_FREQ=8
HUMANUP_M1_HF5_STAGE2_V5_ENTROPY_COEF=0.0
HUMANUP_M1_HF5_STAGE2_V5_STD_MIN=0.08
HUMANUP_M1_HF5_STAGE2_V5_STD_MAX_VEC=tr.HUMANUP_M1_STD
HUMANUP_M1_HF5_STAGE2_V5_DAGGER_FREQ=4
HUMANUP_M1_HF5_STAGE2_SLOWDOWN=1.5
HUMANUP_M1_HF5_STAGE2_RAW_RISE_TICKS=100
HUMANUP_M1_HF5_STAGE2_SLOW_RISE_TICKS=150
HUMANUP_M1_HF5_STAGE2_BLEND_TICKS=60
HUMANUP_M1_HF5_STAGE2_PHASE_WINDOW_TICKS=8
HUMANUP_M1_HF5_LLP_GAMMA=0.99
HUMANUP_M1_HF5_LLP_SCALE=2.0
HUMANUP_M1_HF5_LLP_CLIP=0.12


def humanup_m1_hf5_build_stage2_reference_table(q_bank0_23,q_disc_500_23,rz_bank0,rz_disc_500,
        hz_bank0,hz_disc_500,q_stand_23,limits_23,*,rz_stand=0.7886,hz_stand=1.2200,
        raw_rise_ticks=HUMANUP_M1_HF5_STAGE2_RAW_RISE_TICKS,
        slow_rise_ticks=HUMANUP_M1_HF5_STAGE2_SLOW_RISE_TICKS,
        blend_ticks=HUMANUP_M1_HF5_STAGE2_BLEND_TICKS):
    """Deterministically build the 50 Hz HumanUP Stage II slowed-down get-up reference table
    from the Stage I discovered rollout (BEST_U571) without modifying terrain_recovery.py:
      - t = 0..slow_rise_ticks (0.00s..3.00s): 1.5x linear time-stretch of discovered rise t_raw = 0..100,
        cutting peak joint angular velocity by 33% and angular acceleration by 56%.
      - t = slow_rise_ticks+1..slow_rise_ticks+blend_ticks (3.02s..4.20s): C^1 cosine blend into
        symmetric locomotion-ready neutral stance HUMANUP_M1_DEFAULT (bank[4]).
      - t = slow_rise_ticks+blend_ticks+1..500 (4.22s..10.00s): hold HUMANUP_M1_DEFAULT cleanly."""
    import hashlib, numpy as _np
    q0=_np.asarray(q_bank0_23,_np.float32);qd500=_np.asarray(q_disc_500_23,_np.float32)
    qs=_np.asarray(q_stand_23,_np.float32);lim=_np.asarray(limits_23,_np.float32)
    rz500=_np.asarray(rz_disc_500,_np.float32);hz500=_np.asarray(hz_disc_500,_np.float32)
    need(q0.shape==(23,) and qd500.shape==(500,23) and qs.shape==(23,) and lim.shape==(23,2)
         and rz500.shape==(500,) and hz500.shape==(500,),'M1_HF5_STAGE2_REF_SHAPE')
    need(all(bool(_np.isfinite(a).all()) for a in (q0,qd500,qs,lim,rz500,hz500))
         and bool(_np.all(lim[:,0]<lim[:,1]))
         and bool(_np.all((qs>=lim[:,0])&(qs<=lim[:,1]))),'M1_HF5_STAGE2_REF_FINITE_LIMITS')
    raw_n=int(raw_rise_ticks);slow_n=int(slow_rise_ticks);blend_n=int(blend_ticks)
    need(20<=raw_n<=200 and raw_n<slow_n<=350 and 10<=blend_n<=200 and (slow_n+blend_n)<500,
         'M1_HF5_STAGE2_REF_SCHEDULE')
    q_full=_np.vstack([q0[None,:],qd500]).astype(_np.float32)
    rz_full=_np.concatenate([[_np.float32(rz_bank0)],rz500]).astype(_np.float32)
    hz_full=_np.concatenate([[_np.float32(hz_bank0)],hz500]).astype(_np.float32)
    q_tab=_np.zeros((501,23),_np.float32)
    rz_tab=_np.zeros((501,),_np.float32)
    hz_tab=_np.zeros((501,),_np.float32)
    for k in range(slow_n+1):
        s=(float(k)*float(raw_n))/float(slow_n)
        i0=int(_np.floor(s));i1=min(i0+1,raw_n);w=_np.float32(s-float(i0))
        q_tab[k]=(_np.float32(1.)-w)*q_full[i0]+w*q_full[i1]
        rz_tab[k]=(_np.float32(1.)-w)*rz_full[i0]+w*rz_full[i1]
        hz_tab[k]=(_np.float32(1.)-w)*hz_full[i0]+w*hz_full[i1]
    q_anc=q_tab[slow_n].copy();rz_anc=float(rz_tab[slow_n]);hz_anc=float(hz_tab[slow_n])
    for b_i in range(1,blend_n+1):
        alpha=_np.float32(.5*(1.-_np.cos(_np.pi*(float(b_i)/float(blend_n)))))
        q_tab[slow_n+b_i]=(_np.float32(1.)-alpha)*q_anc+alpha*qs
        rz_tab[slow_n+b_i]=_np.float32((1.-float(alpha))*rz_anc+float(alpha)*float(rz_stand))
        hz_tab[slow_n+b_i]=_np.float32((1.-float(alpha))*hz_anc+float(alpha)*float(hz_stand))
    q_tab[slow_n+blend_n+1:]=qs[None,:]
    rz_tab[slow_n+blend_n+1:]=_np.float32(rz_stand)
    hz_tab[slow_n+blend_n+1:]=_np.float32(hz_stand)
    raw_excess=float(_np.max(_np.maximum(_np.maximum(lim[:,0][None,:]-q_tab,q_tab-lim[:,1][None,:]),0.)))
    q_tab=_np.clip(q_tab,lim[:,0][None,:],lim[:,1][None,:]).astype(_np.float32)
    dt=float(tr.HUMANUP_M1_CONTROL_DT)
    raw_vel_pk=float(_np.max(_np.abs(_np.diff(q_full[:raw_n+1],axis=0))/dt))
    slow_vel_pk=float(_np.max(_np.abs(_np.diff(q_tab[:slow_n+blend_n+1],axis=0))/dt))
    raw_acc_pk=float(_np.max(_np.abs(_np.diff(q_full[:raw_n+1],n=2,axis=0))/(dt*dt)))
    slow_acc_pk=float(_np.max(_np.abs(_np.diff(q_tab[:slow_n+blend_n+1],n=2,axis=0))/(dt*dt)))
    payload_bytes=q_tab.tobytes()+rz_tab.tobytes()+hz_tab.tobytes()
    return dict(
        q_ref=q_tab,rz_ref=rz_tab,hz_ref=hz_tab,q_stand=qs.copy(),
        sha256=hashlib.sha256(payload_bytes).hexdigest(),
        q_ref_sha256=hashlib.sha256(q_tab.tobytes()).hexdigest(),
        audit=dict(
            horizon_ticks=500,raw_rise_ticks=raw_n,slow_rise_ticks=slow_n,
            slowdown_factor=round(float(slow_n)/float(raw_n),4),
            blend_ticks=blend_n,hold_start_tick=int(slow_n+blend_n),
            max_pre_clip_limit_excess_rad=raw_excess,
            raw_peak_joint_vel_rad_s=raw_vel_pk,
            slow_peak_joint_vel_rad_s=slow_vel_pk,
            raw_peak_joint_acc_rad_s2=raw_acc_pk,
            slow_peak_joint_acc_rad_s2=slow_acc_pk,
            standing_target_pose=qs.tolist()))


def humanup_m1_hf5_stage2_track_reward_and_delta(xp,*,weighted,q,qd,tau,limits,torque_limits,
        action,last_action,base_linear,base_angular,feet_xyz,feet_gravity,
        root_z,head_z,up,foot_load,other_load,q_ref_table,rz_ref_table,hz_ref_table,q_stand,
        tick,is_standing_lane,ordinary,phase_window=HUMANUP_M1_HF5_STAGE2_PHASE_WINDOW_TICKS):
    """HumanUP Stage II-v2 — Time-Free Markov State-Based Refinement & Bilateral Quiet Standing
    expressed as an additive ordinary-step delta over the 24 Stage I accounting terms
    (keeping terrain_recovery.py 100% untouched and preserving exact reward conservation):
      - 100% Markov (independent of elapsed tick so clock-free 868D Privileged & History actors
        never suffer clock-mismatch gradient noise or overspeed aborts).
      - Monotonic foot-supported height progress (weight 3.5*dt) + locomotion-ready symmetric
        HUMANUP_M1_DEFAULT pose convergence (weight 3.0*dt) + dedicated straight-waist alignment
        (weight 1.5*dt, 2x waist_pitch focus to unlock -0.506 rad / -40 Nm saturation), ALL gated
        by bilateral load balance bilat_bal = 4*F_L*F_R / max(F_L+F_R, 30)^2 so single-foot
        hopping loses >80% of standing reward while sitting/kneeling/air-miming/headstand score < 0.
      - Full pinned HumanUP Stage II hardware regularization (0.02 * regular from tr.humanup_getup_reward)
        plus direct ||base_linear|| > 1.2 m/s overspeed brake (-2.5 * excess^2) and anti-headstand guard.
      - Bilateral foot-stance spacing (2.5*feet*g_stand*bilat_bal), flat-foot orientation, anti-foot-lift
        penalty when standing (-15*g_stand*excess_z_above_55mm), and Stage I foot_slip restoration."""
    del q_ref_table,rz_ref_table,hz_ref_table,tick,is_standing_lane,phase_window
    dtype=q.dtype
    c=lambda v:xp.asarray(v,dtype=dtype)
    clip01=lambda v:xp.clip(v,c(0.),c(1.))
    l2=lambda v:xp.sqrt(xp.sum(xp.square(v),axis=-1)+c(1e-12))*(xp.sum(xp.square(v),axis=-1)>c(0.)).astype(dtype)

    fl_l=xp.maximum(foot_load[...,0],c(0.))
    fl_r=xp.maximum(foot_load[...,1],c(0.))
    ft=fl_l+fl_r
    ot=xp.maximum(other_load,c(0.))
    f_share=clip01(ft/xp.maximum(ft+ot,c(HUMANUP_M1_HF5_STAGE1_FOOT_SHARE_FLOOR_N)))
    ft_den=xp.maximum(ft,c(HUMANUP_M1_HF5_STAGE1_FOOT_SHARE_FLOOR_N))
    bilat_bal=clip01(c(4.)*fl_l*fl_r/(ft_den*ft_den))
    g_up=clip01(up/c(.25))*clip01((head_z-root_z-c(.04))/c(.12))
    g_rise=clip01((root_z-c(.22))/c(.16))*g_up*f_share
    g_stand=(clip01((root_z-c(.48))/c(.20))
             *clip01((up-c(.55))/c(.35))
             *clip01((head_z-root_z-c(.12))/c(.15))
             *f_share)

    dh_r=xp.maximum(c(.76)-root_z,c(0.))
    dh_h=xp.maximum(c(1.18)-head_z,c(0.))
    h_prog=c(.5)*(xp.exp(c(-4.)*dh_r*dh_r)+xp.exp(c(-2.5)*dh_h*dh_h))
    rise_bilat=(c(1.)-g_stand)+g_stand*(c(.55)+c(.45)*bilat_bal)
    rise_term=c(3.5)*h_prog*g_rise*rise_bilat

    err2=xp.sum(xp.square(q-q_stand),axis=-1)
    q_score=xp.exp(-err2/c(3.))
    waist_err2=(xp.square(q[...,12])+xp.square(q[...,13])+c(2.)*xp.square(q[...,14]))
    waist_score=xp.exp(c(-3.)*waist_err2)
    pd_tgt=q_stand+c(.5)*action
    tgt_exc=xp.maximum(limits[:,0]-pd_tgt,xp.maximum(pd_tgt-limits[:,1],c(0.)))
    dz_score=xp.exp(c(-1.5)*xp.sum(tgt_exc,axis=-1)-c(.25)*xp.sum(xp.square(action[...,12:15]),axis=-1))
    pose_gate=g_stand*(c(.35)+c(.65)*bilat_bal)
    pose_term=(c(1.75)*q_score+c(1.25)*waist_score+c(1.5)*dz_score)*pose_gate
    track=rise_term+pose_term
    eff_score=track/c(8.)

    mid=c(.5)*(limits[:,0]+limits[:,1])
    half=c(.475)*(limits[:,1]-limits[:,0])
    excess=xp.maximum(xp.abs(q-mid)-half,c(0.))
    tor=xp.maximum(xp.abs(tau)/torque_limits-c(.95),c(0.))
    ank=xp.asarray([4,5,10,11],xp.int32)
    bl_n=l2(base_linear)
    overspeed=xp.maximum(bl_n-c(.95),c(0.))
    inv_sev=xp.maximum(c(1.)-clip01((head_z-root_z)/c(.12)),clip01(-up/c(.50)))
    regular=(
        c(-.1)*bl_n
        +c(-3.5)*(overspeed*overspeed)
        +c(-1.5)*g_stand*xp.abs(q[...,14])
        +c(-.1)*xp.sum(xp.square(base_angular),axis=-1)
        +c(-.001)*xp.sum(xp.square(qd),axis=-1)
        +c(-.1)*l2(action-last_action)
        +c(-.003)*l2(tau)
        +c(-5.)*xp.sum(excess,axis=-1)
        +c(-5.)*xp.sum(tor,axis=-1)
        +c(-.0001)*l2(xp.abs(tau*qd))
        +c(-5.)*xp.sum(excess[...,ank],axis=-1)
        +c(-5.)*xp.sum(excess[...,15:],axis=-1)
        +c(-5.)*xp.sum(tor[...,15:],axis=-1)
        +c(-.01)*l2(tau[...,ank])
        +c(-.01)*l2(tau[...,15:])
        +c(-3.)*inv_sev)
    f_xy=feet_xyz[...,:2]
    dist=l2(f_xy[...,0,:]-f_xy[...,1,:])
    feet=c(.5)*(xp.exp(c(-100.)*xp.abs(xp.clip(dist-c(.25),c(-.5),c(0.))))
                +xp.exp(c(-100.)*xp.abs(xp.clip(dist-c(1.),c(0.),c(1.)))))
    f_up_xy=feet_gravity[...,:2]
    foot_tilt=l2(f_up_xy[...,0,:])+l2(f_up_xy[...,1,:])
    foot_lift=(xp.maximum(feet_xyz[...,0,2]-c(.055),c(0.))
               +xp.maximum(feet_xyz[...,1,2]-c(.055),c(0.)))
    foot_term=c(2.5)*feet*g_stand*bilat_bal-c(.5)*foot_tilt-c(15.)*g_stand*foot_lift
    foot_slip_pen=xp.minimum(weighted['foot_slip'],c(0.))
    r_stage2=c(.02)*(track+regular+foot_term)+foot_slip_pen
    base_sum=sum(weighted[k] for k in tr.HUMANUP_M1_WEIGHTS)
    ord_m=xp.asarray(ordinary,bool)
    delta=xp.where(ord_m,r_stage2-base_sum,c(0.))
    return r_stage2,delta,dict(
        track_score=eff_score,raw_joint_score=q_score,joint_err2=err2,
        height_gate=h_prog*g_rise,phase_gate=pose_gate,
        bilat_balance=bilat_bal,waist_score=waist_score,
        tracking_rew=c(.02)*track,regularization_rew=c(.02)*regular,
        foot_rew=c(.02)*foot_term+foot_slip_pen)


def humanup_m1_hf5_loaded_lift_potential(xp,root_z,com_z,up,foot_load,other_load,*,scale=HUMANUP_M1_HF5_LLP_SCALE):
    """Smooth bounded whole-body loaded-lift potential Phi(s) in [0, scale].
    Stage I motion-discovery compatible: no target pose/trajectory, allows temporary lowering
    and arm assistance (0.35 base + 0.65 foot_share), zeroed when inverted (up <= -0.65)."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    clip01=lambda x:xp.clip(x,c(0.),c(1.))
    pb=clip01(root_z/c(.728))
    pc=clip01(com_z/c(.70))
    h_lift=c(.5)*(pb+pc)
    u=clip01((up+c(.65))/c(1.55))
    ft=xp.sum(xp.maximum(foot_load,c(0.)),axis=-1)
    ot=xp.maximum(other_load,c(0.))
    fshare=clip01(ft/(ft+ot+c(1e-6)))
    return c(scale)*h_lift*u*(c(.35)+c(.65)*fshare)


def humanup_m1_hf5_loaded_lift_potential_delta(xp,weighted,prev_root_z,prev_com_z,prev_up,prev_foot_load,prev_other_load,
        root_z,com_z,up,foot_load,other_load,ordinary,*,gamma=HUMANUP_M1_HF5_LLP_GAMMA,
        scale=HUMANUP_M1_HF5_LLP_SCALE,clip_val=HUMANUP_M1_HF5_LLP_CLIP):
    """Additive delta replacing binary delta_base_height with bounded PBRS gamma*Phi(s') - Phi(s)
    on ordinary (full20 & ~source_fatal) steps only; 0 on fatal/emergency/Cat A."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    phi_prev=humanup_m1_hf5_loaded_lift_potential(xp,prev_root_z,prev_com_z,prev_up,prev_foot_load,prev_other_load,scale=scale)
    phi_next=humanup_m1_hf5_loaded_lift_potential(xp,root_z,com_z,up,foot_load,other_load,scale=scale)
    shaping=xp.clip(c(gamma)*phi_next-phi_prev,c(-clip_val),c(clip_val))
    return xp.where(ordinary,shaping-weighted['delta_base_height'],c(0.))


def humanup_m1_hf5_stage1_nosym_delta(xp,weighted,ordinary):
    """Additive delta zeroing soft_symmetry_body + soft_symmetry_waist on ordinary
    (full20 & ~source_fatal) steps only for Stage I asymmetric motion discovery;
    0 on fatal/emergency/Cat A. Preserves all 24 base reward terms in weighted_reward_24."""
    zero=xp.asarray(0.,dtype=weighted['soft_symmetry_body'].dtype)
    return xp.where(ordinary,-(weighted['soft_symmetry_body']+weighted['soft_symmetry_waist']),zero)


def humanup_m1_hf5_stage1_liftoff_gate_delta(xp,weighted,root_z,com_z,head_z,up,foot_load,other_load,
        regularization,ordinary):
    """Stage I upright foot-supported pelvis-liftoff gate + anti-headstand separation on ordinary steps:
    - Upright & head-above-pelvis gate g_up = clip(up/0.25, 0, 1) * clip((head_z - root_z - 0.04)/0.12, 0, 1)
      equals 0.0 when inverted (up <= 0) or head-down/pike/headstand (head_z <= root_z + 0.04), and 1.0
      as soon as up >= 0.25 (~75 deg forward lean allowed) and head_z >= root_z + 0.16 m.
    - Foot-support share f_share = clip((fl_l + fl_r) / max(fl_l + fl_r + other_load, 30 N), 0, 1)
      prevents camping upright on shins/knees or hands (f_share=0 when feet carry 0 N, 1.0 on pure foot stance).
    - Gates ALL 7 farmable positive terms (base_height_exp, head_height_exp, body_up_exp, stand_on_feet,
      feet_distance, feet_height, feet_contact_forces_increase) by g_lift = min(clip((root_z-0.22)/0.23),
      clip((com_z-0.22)/0.20)) * g_up * f_share so:
      * Seated frozen posture (rz < 0.22 or cz < 0.22) gets ZERO positive height/foot-stance subsidy even with
        1 heel resting on the floor (closing the U430 +0.00426/step frozen-sit positive-reward loophole).
      * Upright foot-supported standing (rz>=0.45, cz>=0.42, up>=0.25, hz-rz>=0.16, other_load=0, foot_load>=30 N)
        has g_lift == 1.0 (exact 0.0 delta = 100% pure HumanUP Stage I standing parity).
    - Keeps feet_orientation penalty active while seated/low so upturned heels while sitting remain strictly
      unprofitable (~ -0.0245/step even at action_rate=0) and planting both feet flat creates a smooth gradient
      toward liftoff, while forgiving torso pitch orientation during forward-lean CoM transfer:
      fwd_forgive = (1 - g_lift) * g_up * (-w_orientation).
    - Keeps monotonic inverted orientation fix (-0.02 * reg * up^2 for up < 0) PLUS bounded anti-headstand
      penalty -0.06 * reg * max(1 - clip((head_z - root_z)/0.12, 0, 1), clip(-up/0.50, 0, 1)) (~ -0.085/step
      in headstand, 3.5x worse than frozen sitting while V_inf ~ -8.5 > -10.0 fatal => ZERO suicide incentive)."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    clip01=lambda x:xp.clip(x,c(0.),c(1.))
    g_up=clip01(up/c(.25))*clip01((head_z-root_z-c(.04))/c(.12))
    ft=xp.sum(xp.maximum(foot_load,c(0.)),axis=-1)
    ot=xp.maximum(other_load,c(0.))
    f_share=clip01(ft/xp.maximum(ft+ot,c(HUMANUP_M1_HF5_STAGE1_FOOT_SHARE_FLOOR_N)))
    g_h=xp.minimum(clip01((root_z-c(.22))/c(.23)),clip01((com_z-c(.22))/c(.20)))
    g_lift=g_h*g_up*f_share
    farm_sum=sum(weighted[k] for k in HUMANUP_M1_HF5_STAGE1_SITTING_FARM_TERMS)
    reg=xp.asarray(regularization,dtype=dtype)
    inv_orient_fix=xp.where(up<c(0.),c(-.02)*reg*(up*up),c(0.))
    inv_sev=xp.maximum(c(1.)-clip01((head_z-root_z)/c(.12)),clip01(-up/c(.50)))
    anti_headstand=c(-HUMANUP_M1_HF5_STAGE1_ANTI_HEADSTAND_PENALTY)*reg*inv_sev
    fwd_forgive=(c(1.)-g_lift)*g_up*(-weighted['orientation'])
    return xp.where(ordinary,(g_lift-c(1.))*farm_sum+inv_orient_fix+anti_headstand+fwd_forgive,c(0.))


def humanup_m1_hf5_stage1_clean_potential(xp,root_z,com_z,head_z,up,*,scale=HUMANUP_M1_HF5_LLP_SCALE):
    """Contact-chatter-free upright pelvis+CoM liftoff potential Phi_clean(s) in [0, scale].
    Floor raised to (root_z=0.21, com_z=0.225) so steady upright sitting (rz=0.205, cz=0.223) has
    Phi_clean == 0.0 and full upward PBRS gradient concentrates cleanly on pelvis liftoff (0.21->0.728 m).
    Upright gate clip((up+0.10)/0.40, 0, 1) * clip((head_z - root_z - 0.04)/0.12, 0, 1) equals 1.0
    for all up >= +0.30 with head >= root_z + 0.16 m (zero penalty for forward torso pitch up to ~72 deg),
    0.0 when inverted or head-below-pelvis (up <= -0.10 or head_z <= root_z + 0.04)."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    clip01=lambda x:xp.clip(x,c(0.),c(1.))
    h_p=c(.5)*(clip01((root_z-c(.21))/c(.518))+clip01((com_z-c(.225))/c(.475)))
    u_g=clip01((up+c(.10))/c(.40))*clip01((head_z-root_z-c(.04))/c(.12))
    return c(scale)*h_p*u_g


def humanup_m1_hf5_stage1_clean_pbrs_delta(xp,weighted,prev_root_z,prev_com_z,prev_head_z,prev_up,
        root_z,com_z,head_z,up,ordinary,*,gamma=HUMANUP_M1_HF5_LLP_GAMMA,
        scale=HUMANUP_M1_HF5_LLP_SCALE,clip_val=HUMANUP_M1_HF5_LLP_CLIP):
    """Additive delta replacing binary delta_base_height with contact-free upright liftoff PBRS
    gamma*Phi_clean(s') - Phi_clean(s) on ordinary steps; 0 on fatal/emergency/Cat A."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    phi_prev=humanup_m1_hf5_stage1_clean_potential(xp,prev_root_z,prev_com_z,prev_head_z,prev_up,scale=scale)
    phi_next=humanup_m1_hf5_stage1_clean_potential(xp,root_z,com_z,head_z,up,scale=scale)
    shaping=xp.clip(c(gamma)*phi_next-phi_prev,c(-clip_val),c(clip_val))
    return xp.where(ordinary,shaping-weighted['delta_base_height'],c(0.))


def humanup_m1_hf5_prone_stage1_liftoff_gate_delta(xp,weighted,root_z,com_z,head_z,up,foot_load,other_load,
        regularization,ordinary,*,grav_x=None,root_speed=None,base_angular=None):
    """Option 2A-v3 Unified Prone Liftoff + Stage II Overspeed Brake & Quiet-Standing Guard:
    Closes all 3 failure mechanisms diagnosed in Option 2A-v1 (cc3UB786) and Option 2A-v2 (u23tQI8W):
    1) Stage II 0.95 m/s Overspeed Brake & Quiet Bilateral Standing Guard:
       - Restores Stage II's smooth velocity brake (-0.07 * max(root_speed - 0.95, 0)^2) across the full
         episode so rising/standing motions decelerate before the 2.50 m/s (-10.0) source_fault cliff
         (eliminating the f_src=429 and s_src=289 fatal explosions of pure Stage I).
       - At high upright posture (g_stand: rz >= 0.48 m, up >= 0.55, hz - rz >= 0.12 m), enforces
         bilateral load balance bilat_bal = 4*F_L*F_R/max(F_L+F_R, 30)^2, calm linear speed (<= 0.50 m/s),
         and calm angular rate (+0.06*bilat_bal*calm_align - 0.14*(1-bilat_bal) - 0.08*excess_v^2),
         preserving BEST_U622's 500/500 calm standing and locking in two-footed landings after get-up.
    2) Anti-Prone-Belly-Camping & Roll/Push-Up Transition Bridge:
       - Penalizes limp face-down belly-camping (-0.036*reg when rz < 0.18 m, hz < 0.19 m, grav_x > 0.25,
         f_share < 0.30; keeping passive belly-camp ~ -0.078/step => V_inf > -10.0, zero suicide incentive)
         while rewarding active shoulder-roll out of face-down (grav_x < 0.70) or cobra chest push-up
         (hz > 0.17 m, up > -0.05) and forgiving torso orientation during non-headstand transitions.
    3) True-Headstand-Only Separation:
       - Penalizes elevated-pelvis headstands (-0.08*reg when rz > 0.22 m & hz < 0.14 m, or rz > 0.24 m &
         up < -0.45) WITHOUT falsely penalizing horizontal prone rest or quadruped hip-hike (hz=0.28 < rz=0.34)."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    clip01=lambda x:xp.clip(x,c(0.),c(1.))
    gx=(xp.zeros_like(root_z) if grav_x is None else xp.asarray(grav_x,dtype=dtype))
    spd=(xp.zeros_like(root_z) if root_speed is None else xp.asarray(root_speed,dtype=dtype))
    if base_angular is None:
        ang_norm2=xp.zeros_like(root_z)
    else:
        ba=xp.asarray(base_angular,dtype=dtype)
        ang_norm2=xp.sum(ba*ba,axis=-1)

    fl_l=xp.maximum(foot_load[...,0],c(0.))
    fl_r=xp.maximum(foot_load[...,1],c(0.))
    ft=fl_l+fl_r
    ot=xp.maximum(other_load,c(0.))
    f_share=clip01(ft/xp.maximum(ft+ot,c(HUMANUP_M1_HF5_STAGE1_FOOT_SHARE_FLOOR_N)))
    ft_den=xp.maximum(ft,c(HUMANUP_M1_HF5_STAGE1_FOOT_SHARE_FLOOR_N))
    bilat_bal=clip01(c(4.)*fl_l*fl_r/(ft_den*ft_den))

    g_up_p=clip01((up+c(.10))/c(.35))*clip01((head_z-c(.14))/c(.16))
    g_h=xp.minimum(clip01((root_z-c(.16))/c(.26)),clip01((com_z-c(.17))/c(.23)))
    trans_supp=clip01(f_share+c(.25)*(c(1.)-f_share)*clip01((c(.45)-root_z)/c(.15))*clip01((root_z-c(.14))/c(.10)))
    g_lift=g_h*g_up_p*trans_supp
    farm_sum=sum(weighted[k] for k in HUMANUP_M1_HF5_STAGE1_SITTING_FARM_TERMS)
    reg=xp.asarray(regularization,dtype=dtype)

    headstand_sev=xp.maximum(
        clip01((root_z-c(.22))/c(.10))*clip01((c(.14)-head_z)/c(.06)),
        clip01((root_z-c(.24))/c(.12))*clip01((-up-c(.45))/c(.35)))
    anti_headstand=c(-.08)*reg*headstand_sev

    roll_escape=clip01((c(.70)-gx)/c(1.00))
    chest_push=clip01((head_z-c(.17))/c(.16))*clip01((up+c(.05))/c(.30))
    escape_active=clip01(xp.maximum(roll_escape,chest_push))*(c(1.)-headstand_sev)
    fwd_forgive=(c(1.)-g_lift)*xp.maximum(g_up_p,c(.85)*escape_active)*(-weighted['orientation'])

    belly_camp=(clip01((c(.18)-root_z)/c(.06))
                *clip01((c(.19)-head_z)/c(.06))
                *clip01((gx-c(.25))/c(.45))
                *clip01((c(.30)-f_share)/c(.30)))
    belly_pen=c(-.036)*reg*belly_camp

    g_stand=(clip01((root_z-c(.48))/c(.20))
             *clip01((up-c(.55))/c(.35))
             *clip01((head_z-root_z-c(.12))/c(.15))
             *f_share)
    escape_bonus=c(.045)*(c(.55)*roll_escape+c(.45)*chest_push)*(c(1.)-g_stand)*(c(1.)-headstand_sev)

    overspeed=xp.maximum(spd-c(.95),c(0.))
    overspeed_pen=c(-.07)*(overspeed*overspeed)
    calm_align=clip01((up-c(.85))/c(.13))*xp.exp(c(-.5)*ang_norm2)
    stand_v_exc=xp.maximum(spd-c(.50),c(0.))
    stand_s2_term=g_stand*(c(.06)*bilat_bal*calm_align
                           -c(.14)*(c(1.)-bilat_bal)
                           -c(.08)*(stand_v_exc*stand_v_exc)
                           -c(.015)*xp.maximum(ang_norm2-c(1.0),c(0.)))
    delta=((g_lift-c(1.))*farm_sum+anti_headstand+fwd_forgive
           +belly_pen+escape_bonus+overspeed_pen+stand_s2_term)
    return xp.where(ordinary,delta,c(0.))


def humanup_m1_hf5_prone_stage1_clean_potential(xp,root_z,com_z,head_z,up,*,
        grav_x=None,scale=HUMANUP_M1_HF5_LLP_SCALE):
    """Zero-deadzone Prone-to-Standing liftoff potential Phi_prone_v3(s) in [0, scale].
    Lowers height floors to (rz=0.05 m, cz=0.06 m, hz=0.05 m, up=-0.45) and adds continuous
    face-down roll-escape progress clip((0.999 - grav_x)/1.25, 0, 1) so even limp sagging
    face-down states (rz~0.096 m, hz~0.124 m, up~-0.27, grav_x~+0.81) have strictly positive
    upward & roll gradient nabla Phi > 0, while vetoing elevated-pelvis headstands to 0.0."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    clip01=lambda x:xp.clip(x,c(0.),c(1.))
    gx=(xp.zeros_like(root_z) if grav_x is None else xp.asarray(grav_x,dtype=dtype))
    r_esc=clip01((c(.999)-gx)/c(1.25))
    h_p=(c(.45)*clip01((root_z-c(.05))/c(.678))
         +c(.40)*clip01((com_z-c(.06))/c(.640))
         +c(.15)*clip01((head_z-c(.05))/c(1.130)))
    u_prog=clip01((up+c(.45))/c(1.35))
    hs_veto=c(1.)-xp.maximum(
        clip01((root_z-c(.22))/c(.10))*clip01((c(.14)-head_z)/c(.06)),
        clip01((root_z-c(.24))/c(.12))*clip01((-up-c(.45))/c(.35)))
    return c(scale)*(c(.18)*r_esc+c(.82)*h_p*(c(.30)+c(.70)*u_prog))*hs_veto


def humanup_m1_hf5_prone_stage1_clean_pbrs_delta(xp,weighted,prev_root_z,prev_com_z,prev_head_z,prev_up,
        root_z,com_z,head_z,up,ordinary,*,prev_grav_x=None,grav_x=None,gamma=HUMANUP_M1_HF5_LLP_GAMMA,
        scale=HUMANUP_M1_HF5_LLP_SCALE,clip_val=HUMANUP_M1_HF5_LLP_CLIP):
    """Additive delta replacing binary delta_base_height with Prone-to-Standing liftoff PBRS
    gamma*Phi_prone_v3(s') - Phi_prone_v3(s) on ordinary steps; 0 on fatal/emergency/Cat A."""
    dtype=root_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    phi_prev=humanup_m1_hf5_prone_stage1_clean_potential(
        xp,prev_root_z,prev_com_z,prev_head_z,prev_up,grav_x=prev_grav_x,scale=scale)
    phi_next=humanup_m1_hf5_prone_stage1_clean_potential(
        xp,root_z,com_z,head_z,up,grav_x=grav_x,scale=scale)
    shaping=xp.clip(c(gamma)*phi_next-phi_prev,c(-clip_val),c(clip_val))
    return xp.where(ordinary,shaping-weighted['delta_base_height'],c(0.))


def humanup_m1_build_prone_reset_bank_23(mj,np,model,supine_bank_23,receipt):
    """Construct and statically CPU-FK audit the 5-slot 23-DoF Prone-Recovery Specialist reset bank:
      - Slots 0..3: canonical face-down Prone resting state (pitch=+88.5 deg, grav_x=+0.9997 > +0.15,
        up=+0.0262, root_z~0.1259 m, head_z~0.1482 m, forearms + thighs + toes resting 2.0..5.1 mm above
        floor, >=49 mm clearance across all 97 self-contact pairs, >=0.20 rad margin from all 23 joint
        limits, qvel=0, ctrl=0).
      - Slot 4: exact byte-identical standing state from supine_bank_23[4] (HUMANUP_M1_DEFAULT @ z=0.7886 m).
    Zero mid-episode assist, zero dynamics steps; fail-closed on any floor penetration < -1mm, floating > 8mm,
    active self-contact overlap, or joint limit margin < 0.10 rad."""
    import hashlib
    from scipy.spatial.transform import Rotation
    qb_sup=np.asarray(supine_bank_23['qpos'],dtype=np.float32)
    vb_sup=np.asarray(supine_bank_23['qvel'],dtype=np.float32)
    cb_sup=np.asarray(supine_bank_23['ctrl'],dtype=np.float32)
    need(qb_sup.shape==(5,30) and vb_sup.shape==(5,29) and cb_sup.shape==(5,23),'M1_PRONE_BANK_PARENT_ABI')
    joints_23=list(receipt['joints'])
    lim_23=np.asarray(receipt['limits'],dtype=np.float64)
    need(len(joints_23)==23 and lim_23.shape==(23,2),'M1_PRONE_BANK_JOINT_ABI')

    R_prone=Rotation.from_euler('xyz',[0.0,88.5,0.0],degrees=True).as_matrix()
    q_xyzw=Rotation.from_matrix(R_prone).as_quat()
    qp0=np.zeros((30,),dtype=np.float64)
    qp0[0:3]=[0.0,0.0,0.12]
    qp0[3:7]=[q_xyzw[3],q_xyzw[0],q_xyzw[1],q_xyzw[2]]
    for j_i,j_nm in enumerate(joints_23):
        need(j_nm in HUMANUP_M1_HF5_PRONE_CANONICAL_JOINTS,'M1_PRONE_BANK_MISSING_JOINT:'+j_nm)
        qp0[7+j_i]=float(HUMANUP_M1_HF5_PRONE_CANONICAL_JOINTS[j_nm])
    j_margins=np.minimum(qp0[7:]-lim_23[:,0],lim_23[:,1]-qp0[7:])
    need(bool(np.all(j_margins>=0.10)),'M1_PRONE_BANK_JOINT_MARGIN_LOW')

    ground=np.asarray(receipt['ground_ids'],dtype=np.int32)
    floor_id=int(receipt['floor_id'])
    floor_z=float(model.geom_pos[floor_id,2])
    head_com_site=int(receipt['head_sites'][1])
    d=mj.MjData(model)
    d.qpos[:]=qp0;d.qvel[:]=0.0;d.ctrl[:]=0.0
    mj.mj_forward(model,d)
    gaps0=tr.humanup_m1_analytic_capsule_plane_gap(
        np,d.geom_xpos[ground],d.geom_xmat[ground],model.geom_size[ground],floor_z)
    dz=0.0020-float(np.min(gaps0))
    qp0[2]+=dz
    d.qpos[:]=qp0;d.qvel[:]=0.0;d.ctrl[:]=0.0
    mj.mj_forward(model,d)
    gaps=tr.humanup_m1_analytic_capsule_plane_gap(
        np,d.geom_xpos[ground],d.geom_xmat[ground],model.geom_size[ground],floor_z)
    min_gap=float(np.min(gaps))
    need(0.0010<=min_gap<=0.0050,'M1_PRONE_BANK_FLOOR_GAP_BOUNDS')

    name_to_gid={str(p['name']):int(gid) for p,gid in zip(receipt['primitives'],ground)}
    self_pair_gids=np.array([[name_to_gid[a],name_to_gid[b]] for a,b in receipt['self_pairs']],dtype=np.int32)
    min_self_gap,_=tr.humanup_m1_analytic_capsule_capsule_gap(
        np,d.geom_xpos,d.geom_xmat,model.geom_size,self_pair_gids)
    min_self_gap_f=float(min_self_gap)
    need(min_self_gap_f>=0.020,'M1_PRONE_BANK_SELF_CLEARANCE_LOW')

    pelvis_R=d.xmat[int(receipt['pelvis_body'])].reshape(3,3)
    grav_local=pelvis_R.T@np.array([0.0,0.0,-1.0],dtype=np.float64)
    up_cos=float(-grav_local[2])
    head_z=float(d.site_xpos[head_com_site,2]-floor_z)
    root_z=float(qp0[2]-floor_z)
    need(float(grav_local[0])>=0.85 and -0.15<=up_cos<=0.20 and root_z>=0.08 and head_z>=0.10,
         'M1_PRONE_BANK_KINEMATICS_INVALID')

    q_out=np.zeros((5,30),dtype=np.float32)
    v_out=np.zeros((5,29),dtype=np.float32)
    c_out=np.zeros((5,23),dtype=np.float32)
    for si in range(4):
        q_out[si]=qp0.astype(np.float32)
    q_out[4]=qb_sup[4]
    v_out[4]=vb_sup[4]
    c_out[4]=cb_sup[4]
    prone_bank=dict(qpos=q_out,qvel=v_out,ctrl=c_out)

    audited_bank,fk_audit=tr.humanup_m1_audit_and_repair_reset_bank(
        mj,model,prone_bank,receipt,pen_gate_m=0.003)
    need((not fk_audit['correction_applied']) and fk_audit['byte_identical_to_parent'],'M1_PRONE_BANK_AUDIT_DRIFT')
    need(len(fk_audit['post_audit_slots'])==5
         and all(float(r['analytic_min_gap_m'])>=-0.003-1e-6 for r in fk_audit['post_audit_slots']),
         'M1_PRONE_BANK_FLOOR_GAP_AT_RESET')
    need(np.array_equal(audited_bank['qpos'][4],qb_sup[4])
         and np.array_equal(audited_bank['qvel'][4],vb_sup[4])
         and np.array_equal(audited_bank['ctrl'][4],cb_sup[4]),'M1_PRONE_BANK_STANDING_SLOT_DRIFT')

    h=hashlib.sha256()
    for k in ('qpos','qvel','ctrl'):
        a=np.asarray(audited_bank[k],dtype=np.float64)
        h.update(k.encode()+b':'+str(a.shape).encode()+a.tobytes())
    prone_meta=dict(
        schema='IARL_HUMANUP_M1_HF5_PRONE_RESET_BANK_1',
        prone_reset_bank_23_verified=True,
        standing_slot4_byte_identical=True,
        derived_bank_sha256=h.hexdigest(),
        standing_slot4_identical_to_supine_bank=True,
        prone_slots=[0,1,2,3],
        pitch_deg=88.5,
        prone_root_z_m=round(root_z,6),
        prone_head_z_m=round(head_z,6),
        prone_grav_local=[round(float(x),6) for x in grav_local],
        prone_up_cos=round(up_cos,6),
        min_floor_gap_m=round(min_gap,6),
        min_all97_self_gap_m=round(min_self_gap_f,6),
        min_joint_limit_margin_rad=round(float(np.min(j_margins)),6),
        fk_audit=fk_audit)
    return audited_bank,prone_meta

def humanup_m1_hf5_coord_height_delta(xp,weighted,root_z,head_z,com_z,up,head_extra,ordinary):
    # U177-U192: redistribute 30% of height credit, not a pose/action target.
    c=lambda x:xp.asarray(x,dtype=head_z.dtype)
    clip=lambda x:xp.clip(x,c(0.),c(1.))
    pb,ph,pc=clip(root_z/c(.728)),clip(head_z/c(1.3)),clip(com_z/c(.70))
    progress=c(.5)*((pb+ph+pc)/c(3.)+xp.minimum(xp.minimum(pb,ph),pc))
    gate=clip((up+c(.65))/c(1.55))
    rmax=c(.1)*(xp.exp(c(.728))+xp.exp(c(1.3))-c(2.))
    old=weighted['base_height_exp']+weighted['head_height_exp']+head_extra
    return xp.where(ordinary,c(.30)*(rmax*progress*gate-old),c(0.))


def humanup_m1_hf5_whole_body_reward(xp,total,weighted,root_z,head_z,up,source_fatal,*,com_z=None):
    """Full20 post-physics reward only; preserve all 24 weighted source/low-head terms."""
    dtype=head_z.dtype
    c=lambda x:xp.asarray(x,dtype=dtype)
    clip01=lambda x:xp.clip(x,c(0.),c(1.))
    h=xp.clip(head_z,c(0.),c(1.3))
    severity=(clip01((root_z-c(.08))/c(.07))*clip01((c(.13)-h)/c(.08))*clip01(-up/c(.65)))
    protected=weighted['head_height_exp']+weighted['body_up_exp']
    withheld=severity*xp.maximum(total-protected,c(0.))
    # Monotone head mapping; exact identity outside [.05,.60].
    h_eff=xp.where(h<=c(.05),h,xp.where(h<=c(.13),c(.05)+c(4.)*(h-c(.05)),
        xp.where(h<c(.60),c(.37)+(c(.60)-c(.37))/(c(.60)-c(.13))*(h-c(.13)),h)))
    head_extra=clip01((root_z-c(.07))/c(.01))*xp.maximum(c(.1)*(xp.exp(h_eff)-xp.exp(h)),c(0.))
    extra={}
    if com_z is not None:
        dc=humanup_m1_hf5_coord_height_delta(xp,weighted,root_z,head_z,com_z,up,head_extra,~source_fatal)
        total=total+dc
        # Withholding is evaluated once after the redistribution, with the
        # original protected head/body-up credit retained.
        withheld=severity*xp.maximum(total-protected,c(0.))
        extra[HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0]]=dc
    d0=xp.where(source_fatal,c(0.),-withheld)
    d1=xp.where(source_fatal,c(0.),head_extra)
    adjusted=xp.where((d0==c(0.))&(d1==c(0.)),total,total+d0+d1)
    return adjusted,{**weighted,HUMANUP_M1_HF5_WHOLE_BODY_TERMS[0]:d0,HUMANUP_M1_HF5_WHOLE_BODY_TERMS[1]:d1,**extra}

# U160 frozen support-transfer counterfactual; U161-U176 opts into protected credit.
# Source stand_on_feet is a binary 2N/net-force/foot-height witness, not a
# transfer-of-weight witness. Keep the 24 source terms and express the
# candidate as a signed replacement delta and bounded orientation credit.
HUMANUP_M1_HF5_TRANSFER_TERMS=('hf5_transfer_support_delta','hf5_transfer_orientation_delta')

def humanup_m1_hf5_support_transfer_reward(xp,total,weighted,root_z,head_z,up,
        foot_load,other_load,bw,regularization,ordinary,*,protect_bilateral=False,com_z=None):
    """FP32, batched or scalar; input is existing U160 delivered reward/terms.
    Legacy frozen replay is the default; production U161 uses protect_bilateral=True.
    Invalid/fatal/emergency rows unchanged.
    Recompute previous inversion withholding AFTER replacing support credit
    (avoids double subtraction of support already withheld by U129).
    """
    dtype=head_z.dtype
    c=lambda a:xp.asarray(a,dtype=dtype)
    clip01=lambda a:xp.clip(a,c(0.),c(1.))
    h=clip01((head_z-c(.13))/c(.22))
    r=clip01((root_z-c(.08))/c(.07))
    u=clip01((up+c(.65))/c(1.55))
    g=h*r*u
    load=xp.maximum(foot_load,c(0.))/c(bw)[...,None]
    fl=xp.sum(load,axis=-1)
    other=xp.maximum(other_load,c(0.))/c(bw)
    share=clip01(fl/(fl+other+c(1e-6)))
    late=clip01((root_z-c(.45))/c(.20))*clip01((up-c(.65))/c(.25))
    balance=clip01(xp.min(load,axis=-1)/c(.10))
    # Single-foot or arm assistance is permitted during transfer; increasingly
    # prefer two-foot loading near upright, never impose a binary contact gate.
    support_score=g*clip01(fl/c(.80))*share*(c(1.)-c(.5)*late*(c(1.)-balance))
    support_credit=c(.05)*regularization*support_score
    orient_credit=c(.05)*g*(c(1.)-clip01((head_z-c(.60))/c(.50)))
    base_w={k:v for k,v in weighted.items() if k not in HUMANUP_M1_HF5_WHOLE_BODY_TERMS+HUMANUP_M1_HF5_TRANSFER_TERMS+HUMANUP_M1_HF5_COORD_HEIGHT_TERMS}
    if protect_bilateral:
        protection=(r*clip01((head_z-c(.13))/c(.12))*clip01((up+c(.30))/c(.30))
                    *balance*clip01(fl/c(.50))*clip01(share/c(.50)))
        support_credit=xp.maximum(support_credit,base_w['stand_on_feet']*protection)
    support_delta=xp.where(ordinary,support_credit-base_w['stand_on_feet'],c(0.))
    orient_delta=xp.where(ordinary,orient_credit,c(0.))
    base_total=sum(base_w.values())+support_delta+orient_delta
    adjusted,recomputed=humanup_m1_hf5_whole_body_reward(
        xp,base_total,base_w,root_z,head_z,up,~ordinary,com_z=com_z)
    out={**base_w,
         **{k:xp.where(ordinary,recomputed[k],weighted[k]) for k in HUMANUP_M1_HF5_WHOLE_BODY_TERMS},
         HUMANUP_M1_HF5_TRANSFER_TERMS[0]:support_delta,
         HUMANUP_M1_HF5_TRANSFER_TERMS[1]:orient_delta}
    if com_z is not None:out[HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0]]=recomputed[HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0]]
    return xp.where(ordinary,adjusted,total),out,dict(
        support_credit=xp.where(ordinary,support_credit,c(0.)),
        orientation_credit=orient_delta,foot_share=share,foot_load_bw=fl,
        transfer_score=xp.where(ordinary,support_score,c(0.)))


def humanup_m1_native_environment(jax,jp,mjx,model,bank,receipt,contact_decode,gates,*,diagnostic=False,r5=False,body_group_ids=None,stage1_env_mapping=False,joint_abort_vec=None,stage1_hf_map=False,stage1_hf5=False,hf5_ground_gross_m=.008,hf5_self_gross_m=.006,hf5_self_shadow_only=False,hf5_floor_residual_allowance=False,hf5_source_target=False,hf5_joint_continuation=False,hf5_low_head_penalty=False,hf5_whole_body_reward=False,hf5_support_transfer=False,hf5_root_cause=False,hf5_coord_height=False,hf5_loaded_lift_potential=False,hf5_stage1_nosym=False,hf5_stage1_liftoff=False,hf5_prone_stage1=False,hf5_stage2_track=False,stage2_ref=None):
    """MJX-native 23 motor, 50Hz task. No hidden pushes, reset or reference.
    Caller wraps with the pinned EpisodeWrapper(VmapWrapper) at 500 controls.
    State is a Playground State; finished lanes are not re-integrated.
    When body_group_ids (length model.nbody, values in 0..6) is provided, witness adds
    ground-only 7-group contact normal decomposition (ground_group_load) and com_z from subtree_com.
    When stage1_env_mapping=True (isolated Stage I learning mapping ONLY; default False preserves
    100% historical strict semantics):
      (i) Task terminal (root_speed>2.5, root_z outside [0,1.2]) is evaluated ONCE at control
          boundary (substep 20), while severe solver-sanity root bounds (>10 m/s, <-0.25 or >3.0 m)
          and all hard physical/technical gates abort immediately at substep.
      (ii) Finite joint residuals within joint_abort_vec continue through substeps and incur
          existing source dof_pos_limits reward at control boundary; excess > joint_abort_vec
          aborts immediately at substep.
      (iii) Old strict per-substep joint (>0.00025 rad) & task predicates and true 1ms integrated
          mechanical work sum(tau*qd*dt) are logged independently.
      HF5 U33 joint continuation is a separately scoped exception to (ii):
      all 23 old gross thresholds become shadow-only; valid finite excursions
      below the emergency envelope continue to substep 20 and use the existing
      endpoint source reward. Other technical and emergency gates are unchanged.
    When stage1_hf_map=True (requires stage1_env_mapping=True; isolated Stage I hard-fault mapping):
      (A) Retains exact 3mm enforced ground penetration gate + per-capsule deepest index + LF0-R8
          contact load/unloaded/invalid diagnostics.
      (B) Retains exact joint_abort_vec envelope + active joint-limit constraint force telemetry.
      (C) Retires legacy CP3 <0 guard boolean kill (omitted pairs), enforces conservative 3mm
          overlap cap + LF0-R8 valid/separating constraint check on the 8 mapped cross-side
          foot/shin source self-pairs, and logs pure geometric shadow distance for the 3 omitted
          legacy CP3 guard shapes (ZERO physics injected; never claims legacy strict PASS).
    """
    from mujoco_playground._src import mjx_env
    from ml_collections import config_dict
    need(not hf5_root_cause or (diagnostic and hf5_support_transfer and hf5_self_shadow_only),
         'M1_U176_DIAGNOSTIC_SCOPE')
    clock=receipt['physics_clock']
    sim_dt_f=float(clock['sim_dt']);decim_i=int(clock['decimation']);ctrl_dt_f=float(clock['control_dt'])
    clock_default=(model.opt.timestep==sim_dt_f==tr.HUMANUP_M1_PHYSICS_DT and
        decim_i==tr.HUMANUP_M1_DECIMATION and ctrl_dt_f==tr.HUMANUP_M1_CONTROL_DT)
    clock_hf3_dt05=(bool(stage1_hf_map) and abs(float(model.opt.timestep)-sim_dt_f)<1e-12 and
        abs(sim_dt_f-.0005)<1e-12 and decim_i==40 and abs(ctrl_dt_f-tr.HUMANUP_M1_CONTROL_DT)<1e-12)
    need((clock_default or clock_hf3_dt05) and abs(sim_dt_f*decim_i-ctrl_dt_f)<1e-12,'M1_R1_CLOCK_BINDING')
    bg_ids=None
    if body_group_ids is not None:
        import numpy as _np
        bg_np=_np.asarray(body_group_ids,dtype=_np.int32)
        need(bg_np.shape==(model.nbody,) and int(bg_np.min())>=0 and int(bg_np.max())<len(HUMANUP_M1_GROUND_LOAD_GROUPS),
             'M1_BODY_GROUP_IDS_ABI')
        bg_ids=jp.asarray(bg_np,jp.int32)
    j_abort=None
    if stage1_env_mapping:
        import numpy as _np
        need(joint_abort_vec is not None,'M1_STAGE1_JOINT_ABORT_VEC_REQUIRED')
        ja_np=_np.asarray(joint_abort_vec,dtype=_np.float32)
        need(ja_np.shape==(23,) and bool(_np.isfinite(ja_np).all())
             and bool(_np.all(ja_np>float(gates['joint_rad'])))
             and bool(_np.all(ja_np<=HUMANUP_M1_STAGE1_JOINT_ABORT_MAX_RAD+1e-7)),
             'M1_STAGE1_JOINT_ABORT_VEC_ABI')
        j_abort=jp.asarray(ja_np,jp.float32)
    if stage1_hf_map:
        need(stage1_env_mapping,'M1_STAGE1_HF_REQUIRES_ENV_MAPPING')
        need('mapped_self_ids' in receipt and len(receipt['mapped_self_ids'])==8,'M1_STAGE1_HF_MAPPED_SELF_ABI')
        need('legacy_guard_ordered_ids' in receipt and len(receipt['legacy_guard_ordered_ids'])==3,'M1_STAGE1_HF_LEGACY_GUARD_ABI')
    if stage1_hf5:
        need(stage1_env_mapping and stage1_hf_map,'M1_STAGE1_HF5_REQUIRES_HF_MAP')
        need(.003<float(hf5_ground_gross_m)<=.025 and .003<float(hf5_self_gross_m)<=.025,'M1_STAGE1_HF5_GROSS_BOUNDS')
    if hf5_self_shadow_only:
        need(stage1_hf5 and stage1_env_mapping and stage1_hf_map,'M1_STAGE1_HF5_SELF_SHADOW_REQUIRES_HF5')
    if hf5_floor_residual_allowance:
        need(stage1_hf5 and hf5_self_shadow_only and stage1_hf_map and stage1_env_mapping,'M1_STAGE1_HF5_FLOOR_RES_ALLOWANCE_SCOPE')
    if hf5_source_target:
        need(stage1_hf5 and hf5_self_shadow_only and stage1_hf_map and stage1_env_mapping
             and hf5_floor_residual_allowance,'M1_HF5_SOURCE_TARGET_SCOPE')
    if hf5_joint_continuation:
        need(hf5_source_target and stage1_hf5 and hf5_self_shadow_only and hf5_floor_residual_allowance
             and decim_i==20,'M1_HF5_JOINT_CONTINUATION_SCOPE')
    if hf5_support_transfer:
        need(stage1_hf5 and hf5_joint_continuation and hf5_whole_body_reward and hf5_low_head_penalty
             and body_group_ids is not None,'M1_HF5_SUPPORT_TRANSFER_SCOPE')
    if hf5_coord_height:need(hf5_support_transfer and not diagnostic,"M1_HF5_COORD_HEIGHT_SCOPE")
    if hf5_loaded_lift_potential:need(hf5_coord_height and not diagnostic,"M1_HF5_LOADED_LIFT_POTENTIAL_SCOPE")
    if hf5_stage1_liftoff:
        need(stage1_hf5 and hf5_joint_continuation and hf5_stage1_nosym and body_group_ids is not None
             and not (diagnostic or hf5_low_head_penalty or hf5_whole_body_reward or hf5_support_transfer or hf5_coord_height or hf5_loaded_lift_potential or hf5_stage2_track),
             "M1_HF5_STAGE1_LIFTOFF_SCOPE")
    if hf5_prone_stage1:
        need(hf5_stage1_liftoff and hf5_stage1_nosym and not hf5_stage2_track,"M1_HF5_PRONE_STAGE1_SCOPE")
    if hf5_stage1_nosym:need((hf5_loaded_lift_potential or hf5_stage1_liftoff) and not diagnostic and not hf5_stage2_track,"M1_HF5_STAGE1_NOSYM_SCOPE")
    _s2_q_jp=None;_s2_rz_jp=None;_s2_hz_jp=None;_s2_qs_jp=None
    if hf5_stage2_track:
        import numpy as _np
        need(stage1_hf5 and hf5_joint_continuation and body_group_ids is not None and isinstance(stage2_ref,dict)
             and not (diagnostic or hf5_low_head_penalty or hf5_whole_body_reward or hf5_support_transfer
                      or hf5_coord_height or hf5_loaded_lift_potential or hf5_stage1_nosym or hf5_stage1_liftoff),
             "M1_HF5_STAGE2_TRACK_SCOPE")
        _q_s2=_np.asarray(stage2_ref['q_ref'],_np.float32)
        _rz_s2=_np.asarray(stage2_ref['rz_ref'],_np.float32)
        _hz_s2=_np.asarray(stage2_ref['hz_ref'],_np.float32)
        _qs_s2=_np.asarray(stage2_ref['q_stand'],_np.float32)
        need(_q_s2.shape==(501,23) and _rz_s2.shape==(501,) and _hz_s2.shape==(501,) and _qs_s2.shape==(23,)
             and all(bool(_np.isfinite(x).all()) for x in (_q_s2,_rz_s2,_hz_s2,_qs_s2)),
             "M1_HF5_STAGE2_REF_ABI")
        _s2_q_jp=jp.asarray(_q_s2,jp.float32)
        _s2_rz_jp=jp.asarray(_rz_s2,jp.float32)
        _s2_hz_jp=jp.asarray(_hz_s2,jp.float32)
        _s2_qs_jp=jp.asarray(_qs_s2,jp.float32)
    extra_reward_terms=((HUMANUP_M1_HF5_WHOLE_BODY_TERMS if hf5_whole_body_reward else ())
                        +(HUMANUP_M1_HF5_TRANSFER_TERMS if hf5_support_transfer else ())
                        +(HUMANUP_M1_HF5_COORD_HEIGHT_TERMS if hf5_coord_height else ())
                        +(HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS if hf5_loaded_lift_potential else ())
                        +(HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS if hf5_stage1_nosym else ())
                        +(HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS if hf5_stage1_liftoff else ())
                        +(HUMANUP_M1_HF5_STAGE2_TRACK_TERMS if hf5_stage2_track else ()))
    # Keep j_abort for all existing per-joint shadow diagnostics/accounting.
    # Only the extreme simulation-integrity envelope is an enforced joint stop.
    # No joint range, actuator, solver or reward changes.
    j_emergency=(jp.minimum(jp.asarray(HUMANUP_M1_HF5_JOINT_EMERGENCY_RAD,jp.float32),
                            j_abort*HUMANUP_M1_HF5_JOINT_EMERGENCY_MULT)
                 if hf5_joint_continuation else j_abort)
    hf5_g_gross=jp.asarray(float(hf5_ground_gross_m),jp.float32)
    hf5_s_gross=jp.asarray(float(hf5_self_gross_m),jp.float32)
    mm=mjx.put_model(model)
    lim=jp.asarray(receipt['limits'],jp.float32);source_lim=jp.asarray(receipt['source_reward_limits'],jp.float32)
    _soft_mid=.5*(source_lim[:,0]+source_lim[:,1]);_soft_half=.475*(source_lim[:,1]-source_lim[:,0])
    soft_lo=_soft_mid-_soft_half;soft_hi=_soft_mid+_soft_half
    cap=jp.asarray(receipt['caps'],jp.float32);kp=jp.asarray(receipt['kp'],jp.float32);kd=jp.asarray(receipt['kd'],jp.float32)
    default=jp.asarray(tr.HUMANUP_M1_DEFAULT,jp.float32)
    # Reuse exact 23->29 mapping+obs kernels, zero slots for physically
    # removed wrists (never a virtual actuator). Source order is consecutive.
    ids=jp.arange(23,dtype=jp.int32);pad=lambda a:jp.concatenate((a,jp.zeros(6,dtype=a.dtype)))
    qdefault=pad(default);lo=pad(lim[:,0]);hi=pad(lim[:,1])
    floor=int(receipt['floor_id']);ground=jp.asarray(receipt['ground_ids'],jp.int32)
    guards=jp.asarray(receipt['guard_ids'],jp.int32);bodies=jp.asarray(receipt['foot_bodies'],jp.int32)
    mapped_self=jp.asarray(receipt['mapped_self_ids'],jp.int32) if stage1_hf_map else None
    _known_sets=humanup_m1_hf5_known_pair_sets(receipt,model if hf5_floor_residual_allowance else None) if stage1_hf_map else None
    _other_self_jp=(jp.asarray(_known_sets['other_self_pairs'],jp.int32).reshape(-1,2)
                    if (_known_sets is not None and len(_known_sets['other_self_pairs'])>0)
                    else jp.zeros((0,2),jp.int32))
    _expected_ms_im=(float(_known_sets['expected_ms_im']) if _known_sets is not None else 0.001)
    ms_rsum_8=(jp.maximum(mm.geom_size[mapped_self[:,0],0]+mm.geom_size[mapped_self[:,1],0],jp.asarray(1e-6,jp.float32)).astype(jp.float32)
               if stage1_hf_map else None)
    legacy_ord=jp.asarray(receipt['legacy_guard_ordered_ids'],jp.int32) if stage1_hf_map else None
    _foot_prim_idx_jp=None;_foot_geom_ids=None
    _upper_prim_idx_jp=None;_upper_geom_ids=None
    if stage1_hf_map and 'primitives' in receipt:
        _prim_names=[p['name'] for p in receipt['primitives']]
        need(all(fn in _prim_names for fn in tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS),'M1_STAGE1_HF_FOOT_PRIMS_ABI')
        _foot_prim_idx=[_prim_names.index(fn) for fn in tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS]
        _foot_prim_idx_jp=jp.asarray(_foot_prim_idx,jp.int32)
        _foot_geom_ids=jp.asarray([int(receipt['ground_ids'][i]) for i in _foot_prim_idx],jp.int32)
        if all(un in _prim_names for un in tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS):
            _upper_prim_idx=[_prim_names.index(un) for un in tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS]
            _upper_prim_idx_jp=jp.asarray(_upper_prim_idx,jp.int32)
            _upper_geom_ids=jp.asarray([int(receipt['ground_ids'][i]) for i in _upper_prim_idx],jp.int32)
    foot_sites=jp.asarray(receipt['foot_sites'],jp.int32);head_sites=jp.asarray(receipt['head_sites'],jp.int32)
    pelvis=int(receipt['pelvis_body']);root_ids=jp.asarray(model.body_rootid)
    geom_bodies=jp.asarray(model.geom_bodyid);bw=receipt['bodyweight_n']
    cone_type=int(getattr(model.opt,'cone',0))
    qbank=jp.asarray(bank['qpos'],jp.float32);vbank=jp.asarray(bank['qvel'],jp.float32)
    ubank=jp.asarray(bank['ctrl'],jp.float32)
    nv_dim=int(vbank.shape[1])
    gravity=jp.asarray([0.,0.,-1.],jp.float32)
    def measure(d):
        c=d.contact;geom=jp.asarray(c.geom)
        z=contact_decode(jp,d.efc_force,geom,jp.asarray(c.dim),jp.asarray(c.efc_address),
            c.dist,c.includemargin,c.frame.reshape(-1,3,3),c.friction,geom_bodies,model.nbody)
        # All active ground primitives are capsules on the authenticated plane.
        axis=d.geom_xmat[ground].reshape(-1,3,3)[:,2,2]
        sizes=mm.geom_size[ground]
        gap=d.geom_xpos[ground,2]-mm.geom_pos[floor,2]-sizes[:,0]-sizes[:,1]*jp.abs(axis)
        mp=jp.all(jp.sort(geom,axis=1)[:,None,:]==guards[None,:,:],axis=2)&jp.all(geom>=0,axis=1)[:,None]
        guard_gap=jp.min(jp.where(mp,c.dist[:,None],jp.asarray(1.,c.dist.dtype)))
        q=d.qpos[7:];force=d.qfrc_actuator[6:]
        joint_vec=jp.maximum(jp.maximum(lim[:,0]-q,q-lim[:,1]),0.)
        joint=jp.max(joint_vec)
        excess=jp.max(jp.maximum(jp.abs(force)-cap,0.))
        command=jp.max(jp.maximum(jp.abs(d.ctrl)-cap,0.))
        valid_finite=jp.all(jp.isfinite(d.qpos))&jp.all(jp.isfinite(d.qvel))&jp.all(jp.isfinite(force))&jp.all(
            jp.isfinite(gap))&jp.all(jp.isfinite(d.ctrl))&jp.all(jp.isfinite(z['body_net']))
        valid_finite=valid_finite&jp.all(jp.isfinite(c.dist))&jp.all(jp.isfinite(d.efc_force))
        if r5 or stage1_env_mapping:
            # R5 / Stage I mapping classifies numeric/decoder errors as technical, never a teachable terminal.
            for x in (d.qacc,d.qfrc_bias,d.qfrc_passive,d.qfrc_constraint,d.qfrc_smooth,d.subtree_com):
                valid_finite=valid_finite&jp.all(jp.isfinite(x))
        unknown_act_any=jp.any(z['unknown_active'])
        valid=valid_finite&(~unknown_act_any)
        no_external=jp.all(d.qfrc_applied==0)&jp.all(d.xfrc_applied==0)
        # Net world contact forces (same-state post-forward endpoint forces; NOT pre-integration Euler impulse).
        ground_contact=jp.any(geom==floor,axis=1)&z['valid']
        other=jp.where(geom[:,0]==floor,geom[:,1],geom[:,0])
        ob=geom_bodies[jp.clip(other,0,model.ngeom-1)]
        normal=jp.where(ground_contact,z['normal'],0.)
        foot_load=jp.stack([jp.sum(jp.where(ob==i,normal,0.)) for i in receipt['foot_bodies']])
        other_load=jp.sum(normal)-jp.sum(foot_load)
        R=d.xmat[pelvis].reshape(3,3);twist=d.cvel[pelvis]
        # cvel world twist about root subtree COM. Translate to body origin.
        root_p=d.xpos[pelvis];root_v=twist[3:]+jp.cross(twist[:3],root_p-d.subtree_com[root_ids[pelvis]])
        root_speed=jp.linalg.norm(root_v)
        if stage1_env_mapping:
            b0_nonfin=(~valid_finite)|(~jp.isfinite(root_speed))
            b1_unk=unknown_act_any
            b2_ext=~no_external
            b3_frc=excess>gates['force_nm']
            b4_cmd=command>gates['force_nm']
            tech_fault=b0_nonfin|b1_unk|b2_ext|b3_frc|b4_cmd
            tech_bits=(b0_nonfin.astype(jp.int32)
                |(b1_unk.astype(jp.int32)<<1)
                |(b2_ext.astype(jp.int32)<<2)
                |(b3_frc.astype(jp.int32)<<3)
                |(b4_cmd.astype(jp.int32)<<4))
            pen_fault=jp.min(gap)<-gates['contact_penetration_m']
            severe_joint_fault=jp.any(joint_vec>j_emergency)
            severe_root_fault=((root_speed>HUMANUP_M1_STAGE1_SEVERE_ROOT_SPEED)
                |(d.qpos[2]<HUMANUP_M1_STAGE1_SEVERE_ROOT_Z_LO)|(d.qpos[2]>HUMANUP_M1_STAGE1_SEVERE_ROOT_Z_HI))
            if stage1_hf_map:
                # Same-state contact relative normal velocity (geom2 - geom1) . n_hat (positive = separating)
                c_gb=geom_bodies[jp.clip(geom,0,model.ngeom-1)]
                c_tw0=d.cvel[c_gb[:,0]];c_tw1=d.cvel[c_gb[:,1]]
                c_pos=c.pos if hasattr(c,'pos') else jp.zeros((geom.shape[0],3),d.qpos.dtype)
                c_v0=c_tw0[:,3:]+jp.cross(c_tw0[:,:3],c_pos-d.subtree_com[root_ids[c_gb[:,0]]])
                c_v1=c_tw1[:,3:]+jp.cross(c_tw1[:,:3],c_pos-d.subtree_com[root_ids[c_gb[:,1]]])
                c_nhat=c.frame.reshape(-1,3,3)[:,0,:]
                rel_vn=jp.sum((c_v1-c_v0)*c_nhat,axis=-1)
                # Same-state shadow old heuristic classifier (diagnostic comparison ONLY; NOT active gate)
                old_lf0=tr.humanup_m1_classify_contact_lf0(jp,c.dist,z['normal'],rel_vn,z['valid'],z['unknown_active'])
                # Exact LF0-R8 / LF0-R11 same-state constraint-row proof (active gate; fail-closed if fields missing)
                has_efc_ops=hasattr(d,'efc_J') and hasattr(d,'efc_aref') and hasattr(d,'efc_type')
                if has_efc_ops:
                    lf0_proof=tr.humanup_m1_lf0_contact_proof(
                        jp,c.dist,c.includemargin,geom,jp.asarray(c.dim),jp.asarray(c.efc_address),
                        d.efc_force,jp.asarray(d.efc_type),d.efc_J,d.efc_aref,d.qvel,d.qacc,
                        rel_vn,z['valid'],z['unknown_active'],model.ngeom,cone=cone_type)
                    row_ops=(_humanup_m1_contact_row_operands(
                        jp,jp.asarray(c.dim),jp.asarray(c.efc_address),d.efc_force,
                        jp.asarray(d.efc_type),d.efc_J,d.efc_aref,d.qacc,cone=cone_type)
                        if (hf5_floor_residual_allowance or hf5_self_shadow_only) else None)
                else:
                    act_fb=jp.all((geom>=0)&(geom<model.ngeom),axis=1)&(c.dist<c.includemargin)
                    inv_fb=z['unknown_active']|act_fb
                    zf=jp.zeros_like(c.dist);zb=jp.zeros_like(act_fb)
                    lf0_proof=dict(
                        cls=jp.where(inv_fb,3,0).astype(jp.int32),active=act_fb,boundary_eq=zb,
                        row_ok=zb,overlap=zb,loaded=zb,certified_sep=zb,certified_app=zb,invalid=inv_fb,
                        total_normal=zf,row_mean_vn=zf,res_min=jp.full_like(c.dist,1e9),res_max_abs=zf)
                    row_ops=None
                fl_mask=jp.any(geom==floor,axis=1)&jp.all(geom>=0,axis=1)
                g_sorted=jp.sort(geom,axis=1)
                ms_mat=jp.all(g_sorted[:,None,:]==mapped_self[None,:,:],axis=2)&jp.all(geom>=0,axis=1)[:,None]
                ms_mask=jp.any(ms_mat,axis=1)
                fl_known_mask=fl_mask&jp.any(other[:,None]==ground[None,:],axis=1)
                if int(_other_self_jp.shape[0])>0:
                    os_mask=jp.any(jp.all(g_sorted[:,None,:]==_other_self_jp[None,:,:],axis=2),axis=1)&jp.all(geom>=0,axis=1)
                else:
                    os_mask=jp.zeros_like(fl_mask,dtype=bool)
                if hf5_floor_residual_allowance and row_ops is not None:
                    fl_g_match=(other[:,None]==ground[None,:])
                    fl_agap=jp.where(fl_known_mask,jp.sum(jp.where(fl_g_match,gap[None,:],jp.asarray(0.,gap.dtype)),axis=1),jp.asarray(0.,gap.dtype))
                    prov_res=humanup_m1_hf5_provisional_residual_candidates(
                        jp,lf0_proof,fl_known_mask,ms_mask,os_mask,c.dist,c.includemargin,rel_vn,
                        z['valid'],z['unknown_active'],expected_ms_im=_expected_ms_im,
                        floor_max_depth_m=hf5_g_gross,floor_analytic_gap=fl_agap,row_ops=row_ops,nv=nv_dim)
                    prov_cand=prov_res['eligible'];prov_cat=prov_res['cat']
                    fl_res=prov_res
                    fl_tol=prov_res['elig_fl'];fl_sep=prov_res['fl_sep'];fl_app=prov_res['fl_app']
                    fl_tol_sep_n=jp.sum(fl_sep.astype(jp.int32)).astype(jp.int32)
                    fl_tol_app_n=jp.sum(fl_app.astype(jp.int32)).astype(jp.int32)
                    fl_tol_n=(fl_tol_sep_n+fl_tol_app_n).astype(jp.int32)
                    fl_tol_neg_max=(jp.max(jp.where(fl_tol,prov_res['neg_max'],jp.asarray(0.,jp.float32))).astype(jp.float32) if int(fl_tol.shape[0])>0 else jp.asarray(0.,jp.float32))
                    fl_tol_tau_max=(jp.max(jp.where(fl_tol,prov_res['tau_max'],jp.asarray(0.,jp.float32))).astype(jp.float32) if int(fl_tol.shape[0])>0 else jp.asarray(0.,jp.float32))
                    fl_tol_ratio_max=(jp.max(jp.where(fl_tol,prov_res['ratio_max'],jp.asarray(0.,jp.float32))).astype(jp.float32) if int(fl_tol.shape[0])>0 else jp.asarray(0.,jp.float32))
                else:
                    prov_res=None;fl_res=None
                    prov_cand=jp.zeros_like(fl_mask,dtype=bool);prov_cat=jp.zeros_like(fl_mask,dtype=jp.int32)
                    fl_tol=prov_cand;fl_sep=prov_cand;fl_app=prov_cand
                    fl_tol_sep_n=jp.asarray(0,jp.int32);fl_tol_app_n=jp.asarray(0,jp.int32);fl_tol_n=jp.asarray(0,jp.int32)
                    fl_tol_neg_max=jp.asarray(0.,jp.float32);fl_tol_tau_max=jp.asarray(0.,jp.float32);fl_tol_ratio_max=jp.asarray(0.,jp.float32)
                fl_loaded_any=jp.any(fl_mask&lf0_proof['loaded'])
                fl_cert_sep_any=jp.any(fl_mask&lf0_proof['certified_sep'])
                fl_cert_app_any=jp.any(fl_mask&lf0_proof['certified_app'])
                fl_unloaded_any=fl_cert_sep_any|fl_cert_app_any
                fl_invalid_any=jp.any(fl_mask&lf0_proof['invalid']&(~prov_cand))
                shadow_old_fl_inv=jp.any(fl_mask&old_lf0['invalid'])
                mapped_self_gap=jp.min(jp.where(ms_mask,c.dist,jp.asarray(1.,c.dist.dtype)))
                mapped_self_normal_max=jp.max(jp.where(ms_mask,z['normal'],jp.asarray(0.,z['normal'].dtype)))
                mapped_self_active=jp.any(ms_mask&lf0_proof['active'])
                mapped_self_loaded=jp.any(ms_mask&lf0_proof['loaded'])
                ms_cert_sep_any=jp.any(ms_mask&lf0_proof['certified_sep'])
                ms_cert_app_any=jp.any(ms_mask&lf0_proof['certified_app'])
                ms_invalid=jp.any(ms_mask&lf0_proof['invalid']&(~prov_cand))
                shadow_old_ms_inv=jp.any(ms_mask&old_lf0['invalid'])
                other_lf0_invalid=jp.any((~fl_mask)&(~ms_mask)&lf0_proof['invalid']&(~prov_cand))
                boundary_eq_any=jp.any(lf0_proof['boundary_eq'])
                # Exact analytic 8-pair capsule-capsule signed clearance (reused LF0 reset_geometry.capsule_gap)
                mapped_self_analytic_gap,mapped_self_analytic_vec=tr.humanup_m1_analytic_capsule_capsule_gap(
                    jp,d.geom_xpos,d.geom_xmat,mm.geom_size,mapped_self)
                # Per-pair active & analytic-negative-without-contact check (pair A inactive negative NEVER masked by pair B active!)
                ms_pair_active=jp.any(ms_mat&lf0_proof['active'][:,None],axis=0)
                ms_pair_analytic_neg_no_contact=(mapped_self_analytic_vec<0.)&(~ms_pair_active)
                ms_analytic_neg_no_contact=jp.any(ms_pair_analytic_neg_no_contact)
                # Fail-closed technical stop on ANY LF0 proof invalid/unknown contact (no blanket ignore of floor invalid!)
                b0_extra=~jp.isfinite(mapped_self_gap)|~jp.isfinite(mapped_self_analytic_gap)
                tech_fault=tech_fault|b0_extra|ms_invalid|fl_invalid_any|other_lf0_invalid
                tech_bits=(tech_bits
                    |b0_extra.astype(jp.int32)
                    |(ms_invalid.astype(jp.int32)<<5)
                    |(fl_invalid_any.astype(jp.int32)<<6)
                    |(other_lf0_invalid.astype(jp.int32)<<7))
                # Hard 3mm mapped self overlap cap unchanged in HF1-HF4; shadow in HF5 (gross 6mm).
                self_pen_fault=mapped_self_gap<-gates['contact_penetration_m']
                floor_prim_active_15=jp.any(fl_mask[:,None]&(other[:,None]==ground[None,:])&lf0_proof['active'][:,None],axis=0)
                if stage1_hf5:
                    # HF5 Category A: unmapped/unsupported serious negative gap (>3mm without active valid constraint) fails closed.
                    unmapped_deep_gap=(jp.any((gap<-gates['contact_penetration_m'])&(~floor_prim_active_15))
                        |jp.any((mapped_self_analytic_vec<-gates['contact_penetration_m'])&(~ms_pair_active)))
                    tech_fault=tech_fault|unmapped_deep_gap
                    tech_bits=tech_bits|(unmapped_deep_gap.astype(jp.int32)<<9)
                    # HF5 Category B: simulation-only gross bounds (>8mm ground, >6mm mapped self) + severe joint/root.
                    # When hf5_self_shadow_only=True, valid mapped self >6mm is SHADOW TELEMETRY ONLY (no hard abort/-10/done).
                    gross_ground_fault=jp.min(gap)<-hf5_g_gross
                    gross_self_shadow_6mm=jp.minimum(mapped_self_gap,mapped_self_analytic_gap)<-hf5_s_gross
                    gross_self_fault=jp.asarray(False) if hf5_self_shadow_only else gross_self_shadow_6mm
                    gross_fault=severe_joint_fault|severe_root_fault|gross_ground_fault|gross_self_fault
                else:
                    unmapped_deep_gap=jp.asarray(False)
                    gross_ground_fault=jp.asarray(False)
                    gross_self_shadow_6mm=jp.asarray(False)
                    gross_self_fault=jp.asarray(False)
                    gross_fault=jp.asarray(False)
                guard_fault=jp.asarray(False)
                legacy_guard_shadow_gap,legacy_guard_shadow_vec=tr.humanup_m1_legacy_guard_geom_shadow(
                    jp,d.geom_xpos,d.geom_xmat,mm.geom_size,legacy_ord)
                jlim_efc_max=(jp.max(jp.where(jp.asarray(d.efc_type)==3,jp.abs(d.efc_force),jp.asarray(0.,d.efc_force.dtype)))
                    if hasattr(d,'efc_type') else jp.asarray(0.,d.efc_force.dtype))
                if hasattr(d,'efc_type') and hasattr(d,'efc_J'):
                    jl_m=(jp.asarray(d.efc_type)==3)
                    jlim_gen_force_23=jp.sum(jp.where(jl_m[:,None],d.efc_J[:,6:]*d.efc_force[:,None],0.),axis=0)
                else:
                    jlim_gen_force_23=jp.zeros((23,),d.qpos.dtype)
                other_constraint_force_23=(d.qfrc_constraint[6:]-jlim_gen_force_23
                    if hasattr(d,'qfrc_constraint') else jp.zeros((23,),d.qpos.dtype))
                # Explicit 4 foot-floor capsule telemetry (resolved by name; distinguishes contact detected vs constraint active)
                if _foot_prim_idx_jp is not None:
                    foot_ground_gaps_4=gap[_foot_prim_idx_jp]
                    foot_pair_mat=fl_mask[:,None]&(other[:,None]==_foot_geom_ids[None,:])
                    foot_contact_detected_4=jp.any(foot_pair_mat,axis=0)
                    foot_constraint_active_4=jp.any(foot_pair_mat&lf0_proof['active'][:,None],axis=0)
                    foot_contact_dist_4=jp.min(jp.where(foot_pair_mat,c.dist[:,None],jp.asarray(1.,c.dist.dtype)),axis=0)
                    foot_contact_normal_4=jp.sum(jp.where(foot_pair_mat&z['valid'][:,None],z['normal'][:,None],jp.asarray(0.,z['normal'].dtype)),axis=0)
                    _fp_cnt=jp.maximum(jp.sum(foot_pair_mat.astype(rel_vn.dtype),axis=0),jp.asarray(1.,rel_vn.dtype))
                    foot_contact_rel_vn_4=jp.sum(jp.where(foot_pair_mat,rel_vn[:,None],jp.asarray(0.,rel_vn.dtype)),axis=0)/_fp_cnt
                else:
                    foot_ground_gaps_4=jp.zeros((4,),gap.dtype)
                    foot_contact_detected_4=jp.zeros((4,),bool)
                    foot_constraint_active_4=jp.zeros((4,),bool)
                    foot_contact_dist_4=jp.ones((4,),c.dist.dtype)
                    foot_contact_normal_4=jp.zeros((4,),z['normal'].dtype)
                    foot_contact_rel_vn_4=jp.zeros((4,),rel_vn.dtype)
                # Explicit 3 upper-support floor pairs (torso + bilateral shoulder_yaw) reusing per-foot mask logic
                if _upper_prim_idx_jp is not None:
                    upper_ground_gaps_3=gap[_upper_prim_idx_jp]
                    upper_pair_mat=fl_mask[:,None]&(other[:,None]==_upper_geom_ids[None,:])
                    upper_contact_detected_3=jp.any(upper_pair_mat,axis=0)
                    upper_constraint_active_3=jp.any(upper_pair_mat&lf0_proof['active'][:,None],axis=0)
                    upper_contact_dist_3=jp.min(jp.where(upper_pair_mat,c.dist[:,None],jp.asarray(1.,c.dist.dtype)),axis=0)
                    upper_contact_normal_3=jp.sum(jp.where(upper_pair_mat&z['valid'][:,None],z['normal'][:,None],jp.asarray(0.,z['normal'].dtype)),axis=0)
                    _up_cnt=jp.maximum(jp.sum(upper_pair_mat.astype(rel_vn.dtype),axis=0),jp.asarray(1.,rel_vn.dtype))
                    upper_contact_rel_vn_3=jp.sum(jp.where(upper_pair_mat,rel_vn[:,None],jp.asarray(0.,rel_vn.dtype)),axis=0)/_up_cnt
                else:
                    upper_ground_gaps_3=jp.zeros((3,),gap.dtype)
                    upper_contact_detected_3=jp.zeros((3,),bool)
                    upper_constraint_active_3=jp.zeros((3,),bool)
                    upper_contact_dist_3=jp.ones((3,),c.dist.dtype)
                    upper_contact_normal_3=jp.zeros((3,),z['normal'].dtype)
                    upper_contact_rel_vn_3=jp.zeros((3,),rel_vn.dtype)
                fault=(tech_fault|gross_fault) if stage1_hf5 else (tech_fault|pen_fault|self_pen_fault|severe_joint_fault|severe_root_fault)
                ground_deepest_idx=jp.argmin(gap).astype(jp.int32)
            else:
                guard_fault=guard_gap<gates['forbidden_gap_m']
                fault=tech_fault|pen_fault|guard_fault|severe_joint_fault|severe_root_fault
            shadow_joint_strict=joint>gates['joint_rad']
            shadow_task_pred=(root_speed>2.5)|(d.qpos[2]<0.)|(d.qpos[2]>1.2)
        else:
            fault=(~valid)|(~no_external)|(jp.min(gap)<-gates['contact_penetration_m'])|(
                guard_gap<gates['forbidden_gap_m'])|(joint>gates['joint_rad'])|(
                excess>gates['force_nm'])|(command>gates['force_nm'])
            # Local substep stop preserves the earlier CPU physical envelope;
            # the source's separate control-boundary terminal is still exposed.
            fault=fault|(~jp.isfinite(root_speed))|(root_speed>2.5)|(d.qpos[2]<0.)|(d.qpos[2]>1.2)
        fpos=d.site_xpos[foot_sites];frot=d.site_xmat[foot_sites].reshape(2,3,3)
        ft=d.cvel[bodies]
        fvel=ft[:,3:]+jp.cross(ft[:,:3],fpos-d.subtree_com[root_ids[bodies]])
        res_w=dict(fault=fault,valid=valid,no_external=no_external,ground_gap=jp.min(gap),
            guard_gap=guard_gap,joint_excess=joint,force_excess=excess,command_excess=command,
            foot_force=z['body_net'][bodies],body_net=z['body_net'],foot_load=foot_load,
            other_load=other_load,ground_load=jp.sum(normal),head=d.site_xpos[head_sites,2],
            feet_xyz=fpos,feet_gravity=frot.transpose(0,2,1)@gravity,feet_velocity=fvel,
            base_linear=R.T@root_v,base_angular=R.T@twist[:3],gravity=R.T@gravity,
            root_linear=root_v,root_speed=root_speed,root_height=d.qpos[2],up=R[2,2],unknown=jp.sum(z['unknown_active']),
            # raw contact operands remain available from the same Data.
            bw=jp.asarray(bw,jp.float32))
        if bg_ids is not None:
            og=bg_ids[ob]
            res_w['ground_group_load']=jp.stack([jp.sum(jp.where(og==gi,normal,0.)) for gi in range(len(HUMANUP_M1_GROUND_LOAD_GROUPS))])
            res_w['com_z']=d.subtree_com[root_ids[pelvis],2]
        if stage1_env_mapping:
            res_w.update(
                joint_exc_vec=joint_vec,tech_fault=tech_fault,tech_bits=tech_bits,
                pen_fault=pen_fault,guard_fault=guard_fault,
                severe_joint_fault=severe_joint_fault,severe_root_fault=severe_root_fault,
                shadow_joint_strict=shadow_joint_strict,shadow_task_pred=shadow_task_pred)
            if stage1_hf_map:
                res_w.update(
                    self_pen_fault=self_pen_fault,mapped_self_gap=mapped_self_gap,
                    mapped_self_normal_max=mapped_self_normal_max,
                    mapped_self_active=mapped_self_active,mapped_self_loaded=mapped_self_loaded,
                    mapped_self_analytic_gap=mapped_self_analytic_gap,
                    ms_analytic_neg_no_contact=ms_analytic_neg_no_contact,
                    legacy_guard_shadow_gap=legacy_guard_shadow_gap,
                    ground_deepest_idx=ground_deepest_idx,
                    floor_loaded_any=fl_loaded_any,floor_unloaded_any=fl_unloaded_any,
                    floor_cert_sep_any=fl_cert_sep_any,floor_cert_app_any=fl_cert_app_any,
                    floor_invalid_any=fl_invalid_any,shadow_old_fl_inv=shadow_old_fl_inv,
                    ms_cert_sep_any=ms_cert_sep_any,ms_cert_app_any=ms_cert_app_any,
                    ms_invalid_any=ms_invalid,shadow_old_ms_inv=shadow_old_ms_inv,
                    other_lf0_invalid=other_lf0_invalid,boundary_eq_any=boundary_eq_any,
                    jlim_efc_max=jlim_efc_max,jlim_gen_force_23=jlim_gen_force_23,
                    **(dict(gross_ground_fault=gross_ground_fault,gross_self_fault=gross_self_fault,
                            gross_self_shadow_6mm=gross_self_shadow_6mm,
                            gross_fault=gross_fault,unmapped_deep_gap=unmapped_deep_gap) if stage1_hf5 else {}),
                    _diag_ground_gaps_15=gap,_diag_ms_analytic_8=mapped_self_analytic_vec,
                    _diag_lg_shadow_3=legacy_guard_shadow_vec,
                    _diag_contact_lf0_cls=lf0_proof['cls'],
                    _diag_contact_old_lf0_cls=old_lf0['cls'],
                    _diag_contact_rel_vn=rel_vn,
                    _diag_contact_row_mean_vn=lf0_proof['row_mean_vn'],
                    _diag_contact_res_min=lf0_proof['res_min'],
                    _diag_contact_res_max_abs=lf0_proof['res_max_abs'],
                    _diag_contact_total_normal=lf0_proof['total_normal'],
                    _diag_contact_boundary_eq=lf0_proof['boundary_eq'],
                    _diag_contact_overlap=lf0_proof['overlap'],
                    _diag_ms_pair_aneg_noc_8=ms_pair_analytic_neg_no_contact,
                    _diag_other_constraint_force_23=other_constraint_force_23,
                    _diag_foot_ground_gaps_4=foot_ground_gaps_4,
                    _diag_foot_contact_detected_4=foot_contact_detected_4,
                    _diag_foot_constraint_active_4=foot_constraint_active_4,
                    _diag_foot_contact_dist_4=foot_contact_dist_4,
                    _diag_foot_contact_normal_4=foot_contact_normal_4,
                    _diag_foot_contact_rel_vn_4=foot_contact_rel_vn_4,
                    _diag_foot_world_vz_2=fvel[:,2],
                    _diag_upper_ground_gaps_3=upper_ground_gaps_3,
                    _diag_upper_contact_detected_3=upper_contact_detected_3,
                    _diag_upper_constraint_active_3=upper_constraint_active_3,
                    _diag_upper_contact_dist_3=upper_contact_dist_3,
                    _diag_upper_contact_normal_3=upper_contact_normal_3,
                    _diag_upper_contact_rel_vn_3=upper_contact_rel_vn_3)
                if hf5_self_shadow_only:
                    # Passive same-state per-pair (8,) self-contact & per-joint (23,) telemetry (zero physics/RNG change)
                    ms_p_has=jp.any(ms_mat,axis=0)
                    ms_p_dist=jp.min(jp.where(ms_mat,c.dist[:,None],jp.asarray(1.,c.dist.dtype)),axis=0)
                    ms_p_im=jp.max(jp.where(ms_mat,c.includemargin[:,None],jp.asarray(0.,c.includemargin.dtype)),axis=0)
                    ms_p_loaded=jp.any(ms_mat&lf0_proof['loaded'][:,None],axis=0)
                    ms_p_csep=jp.any(ms_mat&lf0_proof['certified_sep'][:,None],axis=0)
                    ms_p_capp=jp.any(ms_mat&lf0_proof['certified_app'][:,None],axis=0)
                    ms_p_norm=jp.sum(jp.where(ms_mat&z['valid'][:,None],z['normal'][:,None],jp.asarray(0.,z['normal'].dtype)),axis=0)
                    _ms_vn_m=ms_mat&(lf0_proof['active'][:,None]|(~ms_pair_active[None,:]))
                    _ms_vn_c=jp.maximum(jp.sum(_ms_vn_m.astype(rel_vn.dtype),axis=0),jp.asarray(1.,rel_vn.dtype))
                    ms_p_vn=jp.sum(jp.where(_ms_vn_m,rel_vn[:,None],jp.asarray(0.,rel_vn.dtype)),axis=0)/_ms_vn_c
                    ms_p_min_gap=jp.minimum(ms_p_dist,mapped_self_analytic_vec)
                    ms_p_depth=jp.maximum(-ms_p_min_gap,jp.asarray(0.,c.dist.dtype))
                    ms_p_rsum_ratio=(ms_p_depth.astype(jp.float32)/ms_rsum_8).astype(jp.float32)
                    ms_p_gt3=ms_p_min_gap<-gates['contact_penetration_m']
                    ms_p_gt6=ms_p_min_gap<-hf5_s_gross
                    ms_p_le3=(ms_p_dist>=-gates['contact_penetration_m'])&(mapped_self_analytic_vec>=-gates['contact_penetration_m'])
                    ms_p_le6=(ms_p_dist>=-hf5_s_gross)&(mapped_self_analytic_vec>=-hf5_s_gross)
                    ms_p_pos_act=ms_pair_active&(ms_p_dist>0.)&(mapped_self_analytic_vec>0.)
                    ms_p_pos_brk=ms_p_pos_act&ms_p_loaded&(ms_p_vn<0.)
                    ms_p_derr=jp.where(ms_p_has&(ms_pair_active|(mapped_self_analytic_vec<.01)),
                                       jp.abs(ms_p_dist-mapped_self_analytic_vec),jp.asarray(0.,c.dist.dtype))
                    ms_p_sep6=ms_p_gt6&(ms_p_vn>0.)
                    ms_p_app6=ms_p_gt6&(ms_p_vn<0.)
                    j_exc_lo=jp.maximum(lim[:,0]-q,jp.asarray(0.,q.dtype))
                    j_exc_hi=jp.maximum(q-lim[:,1],jp.asarray(0.,q.dtype))
                    j_soft_hit=(q<soft_lo)|(q>soft_hi)
                    j_strict_hit=joint_vec>gates['joint_rad']
                    # Historical threshold hit is passive even when the U33 joint gate is relaxed.
                    j_hard_hit=joint_vec>j_abort
                    j_restoring=((j_exc_hi>0.)&(jlim_gen_force_23<-1e-6))|((j_exc_lo>0.)&(jlim_gen_force_23>1e-6))
                    j_wrong_sign=((j_exc_hi>0.)&(jlim_gen_force_23>1e-6))|((j_exc_lo>0.)&(jlim_gen_force_23<-1e-6))
                    j_outward=((j_exc_hi>0.)&(d.qvel[6:]>1e-6))|((j_exc_lo>0.)&(d.qvel[6:]<-1e-6))
                    j_inward=((j_exc_hi>0.)&(d.qvel[6:]<-1e-6))|((j_exc_lo>0.)&(d.qvel[6:]>1e-6))
                    j_act_row=(jp.any((jp.asarray(d.efc_type)==3)[:,None]&(jp.abs(d.efc_J[:,6:])>1e-9),axis=0)
                        if (hasattr(d,'efc_type') and hasattr(d,'efc_J')) else jp.zeros((23,),bool))
                    j_qfrc_c=(d.qfrc_constraint[6:] if hasattr(d,'qfrc_constraint') else jp.zeros((23,),q.dtype))
                    j_qacc=(d.qacc[6:] if hasattr(d,'qacc') else jp.zeros((23,),q.dtype))
                    # Compact same-state Cat A technical witness (~30 scalars, ZERO full efc_J dump)
                    bad_c=(lf0_proof['invalid']&(~prov_cand))|z['unknown_active']
                    has_bad_c=jp.any(bad_c)
                    ci_raw=jp.where(has_bad_c,jp.argmax(bad_c).astype(jp.int32),jp.asarray(-1,jp.int32))
                    ci0=jp.maximum(ci_raw,jp.asarray(0,jp.int32))
                    c_g0=jp.where(has_bad_c,geom[ci0,0].astype(jp.int32),jp.asarray(-1,jp.int32))
                    c_g1=jp.where(has_bad_c,geom[ci0,1].astype(jp.int32),jp.asarray(-1,jp.int32))
                    c_cat=jp.where(~has_bad_c,0,jp.where(fl_mask[ci0],1,jp.where(ms_mask[ci0],2,3))).astype(jp.int32)
                    c_addr_i=jp.where(has_bad_c,jp.asarray(c.efc_address)[ci0].astype(jp.int32),jp.asarray(-1,jp.int32))
                    c_dim_i=jp.where(has_bad_c,jp.asarray(c.dim)[ci0].astype(jp.int32),jp.asarray(-1,jp.int32))
                    if hasattr(d,'efc_type') and int(jp.asarray(d.efc_type).shape[0])>0:
                        _et_arr=jp.asarray(d.efc_type)
                        c_etype_i=jp.where(has_bad_c&(c_addr_i>=0),_et_arr[jp.clip(c_addr_i,0,_et_arr.shape[0]-1)].astype(jp.int32),jp.asarray(-1,jp.int32))
                    else:
                        c_etype_i=jp.asarray(-1,jp.int32)
                    fl_udg_m=(gap<-gates['contact_penetration_m'])&(~floor_prim_active_15)
                    ms_udg_m=(mapped_self_analytic_vec<-gates['contact_penetration_m'])&(~ms_pair_active)
                    fl_udg_a=jp.any(fl_udg_m);ms_udg_a=jp.any(ms_udg_m)
                    udg_kind=jp.where(fl_udg_a,1,jp.where(ms_udg_a,2,0)).astype(jp.int32)
                    udg_idx=jp.where(fl_udg_a,jp.argmin(jp.where(fl_udg_m,gap,jp.asarray(1.,gap.dtype))).astype(jp.int32),
                        jp.where(ms_udg_a,jp.argmin(jp.where(ms_udg_m,mapped_self_analytic_vec,jp.asarray(1.,mapped_self_analytic_vec.dtype))).astype(jp.int32),
                            jp.asarray(-1,jp.int32)))
                    udg_gap=jp.where(fl_udg_a,jp.min(jp.where(fl_udg_m,gap,jp.asarray(1.,gap.dtype))).astype(jp.float32),
                        jp.where(ms_udg_a,jp.min(jp.where(ms_udg_m,mapped_self_analytic_vec,jp.asarray(1.,mapped_self_analytic_vec.dtype))).astype(jp.float32),
                            jp.asarray(0.,jp.float32)))
                    frc_j=jp.where(b3_frc,jp.argmax(jp.maximum(jp.abs(force)-cap,0.)).astype(jp.int32),jp.asarray(-1,jp.int32))
                    cmd_j=jp.where(b4_cmd,jp.argmax(jp.maximum(jp.abs(d.ctrl)-cap,0.)).astype(jp.int32),jp.asarray(-1,jp.int32))
                    nf_m=(
                        ((~jp.all(jp.isfinite(d.qpos))).astype(jp.int32))
                        |((~jp.all(jp.isfinite(d.qvel))).astype(jp.int32)<<1)
                        |((~jp.all(jp.isfinite(d.qacc))).astype(jp.int32)<<2)
                        |((~jp.all(jp.isfinite(d.efc_force))).astype(jp.int32)<<3)
                        |((~jp.all(jp.isfinite(c.dist))).astype(jp.int32)<<4)
                        |((~jp.isfinite(root_speed)).astype(jp.int32)<<5)
                        |(((~jp.isfinite(mapped_self_gap))|(~jp.isfinite(mapped_self_analytic_gap))).astype(jp.int32)<<6)
                        |(((~jp.all(jp.isfinite(force)))|(~jp.all(jp.isfinite(d.ctrl)))).astype(jp.int32)<<7)
                        |(((~jp.all(jp.isfinite(gap)))|(~jp.all(jp.isfinite(z['body_net'])))).astype(jp.int32)<<8)
                        |(((~jp.all(jp.isfinite(d.qfrc_bias)))|(~jp.all(jp.isfinite(d.qfrc_passive)))
                           |(~jp.all(jp.isfinite(d.qfrc_constraint)))|(~jp.all(jp.isfinite(d.qfrc_smooth)))
                           |(~jp.all(jp.isfinite(d.subtree_com)))).astype(jp.int32)<<9))
                    if row_ops is not None and int(geom.shape[0])>0:
                        c_row_idx=jp.where(has_bad_c,row_ops['worst_efc_idx'][ci0].astype(jp.int32),jp.asarray(-1,jp.int32))
                        c_row_type=jp.where(has_bad_c,row_ops['worst_type'][ci0].astype(jp.int32),jp.asarray(-1,jp.int32))
                        c_row_force=jp.where(has_bad_c,row_ops['worst_f'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32))
                        c_row_aref=jp.where(has_bad_c,row_ops['worst_aref'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32))
                        c_row_r=jp.where(has_bad_c,row_ops['worst_r'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32))
                        c_row_s=jp.where(has_bad_c,row_ops['worst_s'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32))
                        c_row_tau=jp.where(has_bad_c,row_ops['worst_tau'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32))
                        c_row_J=jp.where(has_bad_c,row_ops['worst_J'][ci0].astype(jp.float32),jp.zeros((nv_dim,),jp.float32))
                        c_qacc_w=jp.where(has_bad_c,d.qacc.astype(jp.float32),jp.zeros((nv_dim,),jp.float32))
                    else:
                        c_row_idx=jp.asarray(-1,jp.int32);c_row_type=jp.asarray(-1,jp.int32)
                        c_row_force=jp.asarray(0.,jp.float32);c_row_aref=jp.asarray(0.,jp.float32)
                        c_row_r=jp.asarray(0.,jp.float32);c_row_s=jp.asarray(0.,jp.float32);c_row_tau=jp.asarray(0.,jp.float32)
                        c_row_J=jp.zeros((nv_dim,),jp.float32);c_qacc_w=jp.zeros((nv_dim,),jp.float32)
                    hf5_tech_wit=dict(
                        c_idx=ci_raw,c_geom0=c_g0,c_geom1=c_g1,c_cat=c_cat,
                        c_lf0_cls=jp.where(has_bad_c,lf0_proof['cls'][ci0].astype(jp.int32),jp.asarray(-1,jp.int32)),
                        c_dist=jp.where(has_bad_c,c.dist[ci0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                        c_im=jp.where(has_bad_c,c.includemargin[ci0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                        c_normal=jp.where(has_bad_c,z['normal'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                        c_rel_vn=jp.where(has_bad_c,rel_vn[ci0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                        c_row_mean_vn=jp.where(has_bad_c,lf0_proof['row_mean_vn'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                        c_res_min=jp.where(has_bad_c,lf0_proof['res_min'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                        c_res_max_abs=jp.where(has_bad_c,lf0_proof['res_max_abs'][ci0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                        c_efc_addr=c_addr_i,c_efc_dim=c_dim_i,c_efc_type=c_etype_i,
                        c_active=has_bad_c&lf0_proof['active'][ci0],
                        c_loaded=has_bad_c&lf0_proof['loaded'][ci0],
                        c_cert_sep=has_bad_c&lf0_proof['certified_sep'][ci0],
                        c_cert_app=has_bad_c&lf0_proof['certified_app'][ci0],
                        c_row_ok=has_bad_c&lf0_proof['row_ok'][ci0],
                        c_overlap=has_bad_c&lf0_proof['overlap'][ci0],
                        c_invalid=has_bad_c&lf0_proof['invalid'][ci0],
                        c_unknown=has_bad_c&z['unknown_active'][ci0],
                        c_row_idx=c_row_idx,c_row_type=c_row_type,c_row_force=c_row_force,
                        c_row_aref=c_row_aref,c_row_r=c_row_r,c_row_s=c_row_s,c_row_tau=c_row_tau,
                        c_row_J=c_row_J,c_qacc=c_qacc_w,
                        udg_kind=udg_kind,udg_idx=udg_idx,udg_gap=udg_gap,
                        frc_joint=frc_j,frc_excess=excess.astype(jp.float32),
                        cmd_joint=cmd_j,cmd_excess=command.astype(jp.float32),
                        nf_mask=nf_m)
                    if hf5_floor_residual_allowance and fl_res is not None and int(geom.shape[0])>0:
                        def _pick_fl_dir(dm):
                            hd=jp.any(dm)
                            id_r=jp.where(hd,jp.argmax(dm).astype(jp.int32),jp.asarray(-1,jp.int32))
                            id0=jp.maximum(id_r,jp.asarray(0,jp.int32))
                            return dict(
                                valid=hd,substep=jp.asarray(0,jp.int32),c_idx=id_r,
                                geom0=jp.where(hd,geom[id0,0].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                geom1=jp.where(hd,geom[id0,1].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                efc_addr=jp.where(hd,jp.asarray(c.efc_address)[id0].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                efc_dim=jp.where(hd,jp.asarray(c.dim)[id0].astype(jp.int32),jp.asarray(0,jp.int32)),
                                row_idx=jp.where(hd,fl_res['worst_efc_idx'][id0].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                row_type=jp.where(hd,fl_res['worst_type'][id0].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                dist=jp.where(hd,c.dist[id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                margin=jp.where(hd,c.includemargin[id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                rel_vn=jp.where(hd,rel_vn[id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_mean_vn=jp.where(hd,lf0_proof['row_mean_vn'][id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_force=jp.where(hd,fl_res['worst_f'][id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_aref=jp.where(hd,fl_res['worst_aref'][id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_r=jp.where(hd,fl_res['worst_r'][id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_s=jp.where(hd,fl_res['worst_s'][id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_tau=jp.where(hd,fl_res['worst_tau'][id0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_J=jp.where(hd,fl_res['worst_J'][id0].astype(jp.float32),jp.zeros((nv_dim,),jp.float32)),
                                qacc=jp.where(hd,d.qacc.astype(jp.float32),jp.zeros((nv_dim,),jp.float32)))
                        fl_wit_sep=_pick_fl_dir(fl_sep);fl_wit_app=_pick_fl_dir(fl_app)
                        fl_wit_2=jax.tree_util.tree_map(lambda a,b_:jp.stack([a,b_],axis=0),fl_wit_sep,fl_wit_app)
                        # Same-state capture of up to HUMANUP_M1_HF5_PROV_LOCAL_CAP provisional contacts with ALL 4 rows!
                        _Kloc=HUMANUP_M1_HF5_PROV_LOCAL_CAP
                        _prov_n_sub=jp.sum(prov_cand.astype(jp.int32)).astype(jp.int32)
                        _rem_p=prov_cand
                        _c_ids_p=jp.arange(int(geom.shape[0]),dtype=jp.int32)
                        _p_list=[]
                        for _ in range(_Kloc):
                            _hp=jp.any(_rem_p)
                            _cip=jp.where(_hp,jp.argmax(_rem_p).astype(jp.int32),jp.asarray(-1,jp.int32))
                            _cip0=jp.maximum(_cip,jp.asarray(0,jp.int32))
                            _p_list.append(dict(
                                valid=_hp,substep=jp.asarray(0,jp.int32),c_idx=_cip,
                                cat=jp.where(_hp,prov_cat[_cip0].astype(jp.int32),jp.asarray(0,jp.int32)),
                                geom0=jp.where(_hp,geom[_cip0,0].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                geom1=jp.where(_hp,geom[_cip0,1].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                efc_addr=jp.where(_hp,jp.asarray(c.efc_address)[_cip0].astype(jp.int32),jp.asarray(-1,jp.int32)),
                                efc_dim=jp.where(_hp,jp.asarray(c.dim)[_cip0].astype(jp.int32),jp.asarray(0,jp.int32)),
                                dist=jp.where(_hp,c.dist[_cip0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                margin=jp.where(_hp,c.includemargin[_cip0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                rel_vn=jp.where(_hp,rel_vn[_cip0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_mean_vn=jp.where(_hp,lf0_proof['row_mean_vn'][_cip0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                normal=jp.where(_hp,lf0_proof['total_normal'][_cip0].astype(jp.float32),jp.asarray(0.,jp.float32)),
                                row_mask=jp.where(_hp,row_ops['m_row'][_cip0],jp.zeros((4,),bool)),
                                row_idx=jp.where(_hp,row_ops['idx'][_cip0].astype(jp.int32),jp.full((4,),-1,jp.int32)),
                                row_type=jp.where(_hp,row_ops['t_sub'][_cip0].astype(jp.int32),jp.full((4,),-1,jp.int32)),
                                row_force=jp.where(_hp,row_ops['f_sub'][_cip0].astype(jp.float32),jp.zeros((4,),jp.float32)),
                                row_aref=jp.where(_hp,row_ops['a_sub'][_cip0].astype(jp.float32),jp.zeros((4,),jp.float32)),
                                row_r=jp.where(_hp,row_ops['r_sub'][_cip0].astype(jp.float32),jp.zeros((4,),jp.float32)),
                                row_s=jp.where(_hp,row_ops['s_sub'][_cip0].astype(jp.float32),jp.zeros((4,),jp.float32)),
                                row_tau=jp.where(_hp,row_ops['tau_sub'][_cip0].astype(jp.float32),jp.zeros((4,),jp.float32)),
                                row_J=jp.where(_hp,row_ops['J_sub'][_cip0].astype(jp.float32),jp.zeros((4,nv_dim),jp.float32)),
                                qacc=jp.where(_hp,d.qacc.astype(jp.float32),jp.zeros((nv_dim,),jp.float32))))
                            _rem_p=_rem_p&(_c_ids_p!=_cip)
                        prov_sub_slots=jax.tree_util.tree_map(lambda *xs:jp.stack(xs,axis=0),*_p_list)
                    else:
                        fl_wit_2=dict(
                            valid=jp.zeros((2,),bool),substep=jp.zeros((2,),jp.int32),
                            c_idx=jp.full((2,),-1,jp.int32),geom0=jp.full((2,),-1,jp.int32),
                            geom1=jp.full((2,),-1,jp.int32),efc_addr=jp.full((2,),-1,jp.int32),
                            efc_dim=jp.zeros((2,),jp.int32),row_idx=jp.full((2,),-1,jp.int32),
                            row_type=jp.full((2,),-1,jp.int32),dist=jp.zeros((2,),jp.float32),
                            margin=jp.zeros((2,),jp.float32),rel_vn=jp.zeros((2,),jp.float32),
                            row_mean_vn=jp.zeros((2,),jp.float32),row_force=jp.zeros((2,),jp.float32),
                            row_aref=jp.zeros((2,),jp.float32),row_r=jp.zeros((2,),jp.float32),
                            row_s=jp.zeros((2,),jp.float32),row_tau=jp.zeros((2,),jp.float32),
                            row_J=jp.zeros((2,nv_dim),jp.float32),qacc=jp.zeros((2,nv_dim),jp.float32))
                        _Kloc=HUMANUP_M1_HF5_PROV_LOCAL_CAP
                        _prov_n_sub=jp.asarray(0,jp.int32)
                        prov_sub_slots=dict(
                            valid=jp.zeros((_Kloc,),bool),substep=jp.zeros((_Kloc,),jp.int32),
                            c_idx=jp.full((_Kloc,),-1,jp.int32),cat=jp.zeros((_Kloc,),jp.int32),
                            geom0=jp.full((_Kloc,),-1,jp.int32),geom1=jp.full((_Kloc,),-1,jp.int32),
                            efc_addr=jp.full((_Kloc,),-1,jp.int32),efc_dim=jp.zeros((_Kloc,),jp.int32),
                            dist=jp.zeros((_Kloc,),jp.float32),margin=jp.zeros((_Kloc,),jp.float32),
                            rel_vn=jp.zeros((_Kloc,),jp.float32),row_mean_vn=jp.zeros((_Kloc,),jp.float32),
                            normal=jp.zeros((_Kloc,),jp.float32),row_mask=jp.zeros((_Kloc,4),bool),
                            row_idx=jp.full((_Kloc,4),-1,jp.int32),row_type=jp.full((_Kloc,4),-1,jp.int32),
                            row_force=jp.zeros((_Kloc,4),jp.float32),row_aref=jp.zeros((_Kloc,4),jp.float32),
                            row_r=jp.zeros((_Kloc,4),jp.float32),row_s=jp.zeros((_Kloc,4),jp.float32),
                            row_tau=jp.zeros((_Kloc,4),jp.float32),
                            row_J=jp.zeros((_Kloc,4,nv_dim),jp.float32),qacc=jp.zeros((_Kloc,nv_dim),jp.float32))
                    res_w.update(
                        _diag_hf5_tech=hf5_tech_wit,
                        _diag_floor_res_tol_sep_n=fl_tol_sep_n,
                        _diag_floor_res_tol_app_n=fl_tol_app_n,
                        _diag_floor_res_tol_n=fl_tol_n,
                        _diag_floor_res_tol_neg_max=fl_tol_neg_max,
                        _diag_floor_res_tol_tau_max=fl_tol_tau_max,
                        _diag_floor_res_tol_ratio_max=fl_tol_ratio_max,
                        _diag_floor_res_tol_wit=fl_wit_2,
                        _diag_prov_n=_prov_n_sub,
                        _diag_prov_slots=prov_sub_slots,
                        _diag_hf5_ms_dist=ms_p_dist.astype(jp.float32),
                        _diag_hf5_ms_analytic=mapped_self_analytic_vec.astype(jp.float32),
                        _diag_hf5_ms_im=ms_p_im.astype(jp.float32),
                        _diag_hf5_ms_active=ms_pair_active,
                        _diag_hf5_ms_loaded=ms_p_loaded,
                        _diag_hf5_ms_csep=ms_p_csep,
                        _diag_hf5_ms_capp=ms_p_capp,
                        _diag_hf5_ms_norm=ms_p_norm.astype(jp.float32),
                        _diag_hf5_ms_vn=ms_p_vn.astype(jp.float32),
                        _diag_hf5_ms_depth=ms_p_depth.astype(jp.float32),
                        _diag_hf5_ms_rsum_ratio=ms_p_rsum_ratio,
                        _diag_hf5_ms_gt3=ms_p_gt3,_diag_hf5_ms_gt6=ms_p_gt6,
                        _diag_hf5_ms_le3=ms_p_le3,_diag_hf5_ms_le6=ms_p_le6,
                        _diag_hf5_ms_pos_act=ms_p_pos_act,_diag_hf5_ms_pos_brk=ms_p_pos_brk,
                        _diag_hf5_ms_derr=ms_p_derr.astype(jp.float32),
                        _diag_hf5_ms_sep6=ms_p_sep6,_diag_hf5_ms_app6=ms_p_app6,
                        _diag_hf5_j_exc_lo=j_exc_lo.astype(jp.float32),
                        _diag_hf5_j_exc_hi=j_exc_hi.astype(jp.float32),
                        _diag_hf5_j_soft=j_soft_hit,_diag_hf5_j_strict=j_strict_hit,_diag_hf5_j_hard=j_hard_hit,
                        _diag_hf5_j_restoring=j_restoring,_diag_hf5_j_wrong_sign=j_wrong_sign,
                        _diag_hf5_j_outward=j_outward,_diag_hf5_j_inward=j_inward,
                        _diag_hf5_j_act_row=j_act_row,
                        _diag_hf5_j_jlim_f=jlim_gen_force_23.astype(jp.float32),
                        _diag_hf5_j_other_cf=other_constraint_force_23.astype(jp.float32),
                        _diag_hf5_j_qfrc_c=j_qfrc_c.astype(jp.float32),
                        _diag_hf5_j_qacc=j_qacc.astype(jp.float32))
        return res_w
    def observation(d,action,hist,tick,w):
        return tr.humanup_m1_observation(jp,gyro=w['base_angular'],quaternion_wxyz=d.qpos[3:7],
            q=pad(d.qpos[7:]),qd=pad(d.qvel[6:]),default=qdefault,ids=ids,raw_action=action,history=hist,tick=tick)
    def compute_proprio_only(d,action,w):
        qw,qx,qy,qz=d.qpos[3:7]
        roll=jp.arctan2(2.*(qw*qx+qy*qz),1.-2.*(qx*qx+qy*qy))
        pitch=jp.arcsin(jp.clip(2.*(qw*qy-qz*qx),-1.,1.))
        qp=pad(d.qpos[7:]);qdp=pad(d.qvel[6:])
        return jp.concatenate((.25*w['base_angular'],jp.stack((roll,pitch)),(qp-qdefault)[ids],.05*qdp[ids],action))
    def diagnostic_sample(d,valid,predicted,bad,chatter,peak,*,pre_tau=None):
        # Fixed-size scan telemetry; only valid=True entries are actual integration.
        # Post-forward endpoint forces (qfrc_actuator, efc_force, contact_*) are strictly SAME-STATE;
        # pre_step_applied_tau records the pre-integration PD torque applied into mjx.step.
        c=d.contact
        mw=measure(d)
        if hf5_root_cause:
            # Compact full-substep telemetry. Keep all floor contacts up to an explicit
            # fail-closed cap (15 capsule-floor pairs, up to 2 points per capsule).
            geom=jp.asarray(c.geom)
            z=contact_decode(jp,d.efc_force,geom,jp.asarray(c.dim),jp.asarray(c.efc_address),
                c.dist,c.includemargin,c.frame.reshape(-1,3,3),c.friction,geom_bodies,model.nbody)
            floor_mask=jp.any(geom==floor,axis=1)&jp.all(geom>=0,axis=1)
            idx=jp.nonzero(floor_mask,size=32,fill_value=-1)[0]
            take=jp.maximum(idx,0)
            mask=idx>=0
            force_sign=jp.where(geom[:,0]==floor,1.,-1.)
            world_force=z['contact_world']*force_sign[:,None]
            other_geom=jp.where(geom[:,0]==floor,geom[:,1],geom[:,0])
            mass=jp.asarray(model.body_mass,jp.float32)
            lin=d.cvel[:,3:]+jp.cross(d.cvel[:,:3],d.xipos-d.subtree_com[root_ids])
            com_velocity=jp.sum(mass[:,None]*lin,axis=0)/jp.sum(mass)
            return dict(valid_step=valid,physical_stop=bad,time=d.time,qpos=d.qpos,qvel=d.qvel,
                pre_step_applied_tau=(d.ctrl if pre_tau is None else pre_tau),
                predicted_unclipped_tau=predicted,qfrc_actuator=d.qfrc_actuator,
                qfrc_constraint=d.qfrc_constraint,qfrc_bias=d.qfrc_bias,qfrc_passive=d.qfrc_passive,
                robot_com=d.subtree_com[root_ids[pelvis]],com_velocity=com_velocity,
                contact_present=mask,contact_valid=mask&z['valid'][take],
                contact_unknown=mask&z['unknown_active'][take],
                contact_other_geom=jp.where(mask,other_geom[take],-1),
                contact_pos=jp.where(mask[:,None],c.pos[take],0.),
                contact_world_force=jp.where(mask[:,None],world_force[take],0.),
                contact_normal=jp.where(mask,z['normal'][take],0.),
                contact_overflow=jp.sum(floor_mask.astype(jp.int32))>32,
                jlim_gen_force_23=mw['jlim_gen_force_23'],tech_bits=mw['tech_bits'])
        if stage1_hf_map:
            has_efc=hasattr(d,'efc_J') and hasattr(d,'efc_aref') and hasattr(d,'efc_type')
            efc_jqacc=(d.efc_J@d.qacc) if has_efc else jp.zeros_like(d.efc_force)
            efc_jqvel=(d.efc_J@d.qvel) if has_efc else jp.zeros_like(d.efc_force)
            efc_aref=d.efc_aref if has_efc else jp.zeros_like(d.efc_force)
            efc_type=jp.asarray(d.efc_type) if hasattr(d,'efc_type') else jp.zeros_like(d.efc_force,dtype=jp.int32)
            extra=dict(
                pre_step_applied_tau=(d.ctrl if pre_tau is None else pre_tau),
                qacc=d.qacc,qfrc_bias=d.qfrc_bias,qfrc_passive=d.qfrc_passive,
                qfrc_constraint=d.qfrc_constraint,qfrc_smooth=d.qfrc_smooth,qacc_smooth=d.qacc_smooth,
                efc_type=efc_type,efc_aref=efc_aref,efc_J_qacc=efc_jqacc,efc_J_qvel=efc_jqvel,
                contact_pos=(c.pos if hasattr(c,'pos') else jp.zeros((c.geom.shape[0],3),d.qpos.dtype)),
                robot_com=d.subtree_com[root_ids[pelvis]],
                ground_gaps_15=mw['_diag_ground_gaps_15'],
                mapped_self_analytic_8=mw['_diag_ms_analytic_8'],
                legacy_guard_shadow_3=mw['_diag_lg_shadow_3'],
                contact_lf0_cls=mw['_diag_contact_lf0_cls'],
                contact_old_lf0_cls=mw['_diag_contact_old_lf0_cls'],
                contact_rel_vn=mw['_diag_contact_rel_vn'],
                contact_row_mean_vn=mw['_diag_contact_row_mean_vn'],
                contact_res_min=mw['_diag_contact_res_min'],
                contact_res_max_abs=mw['_diag_contact_res_max_abs'],
                contact_total_normal=mw['_diag_contact_total_normal'],
                contact_boundary_eq=mw['_diag_contact_boundary_eq'],
                contact_overlap=mw['_diag_contact_overlap'],
                ms_pair_analytic_neg_no_contact_8=mw['_diag_ms_pair_aneg_noc_8'],
                other_constraint_force_23=mw['_diag_other_constraint_force_23'],
                foot_ground_gaps_4=mw['_diag_foot_ground_gaps_4'],
                foot_contact_detected_4=mw['_diag_foot_contact_detected_4'],
                foot_constraint_active_4=mw['_diag_foot_constraint_active_4'],
                foot_contact_dist_4=mw['_diag_foot_contact_dist_4'],
                foot_contact_normal_4=mw['_diag_foot_contact_normal_4'],
                foot_contact_rel_vn_4=mw['_diag_foot_contact_rel_vn_4'],
                foot_world_vz_2=mw['_diag_foot_world_vz_2'],
                upper_ground_gaps_3=mw['_diag_upper_ground_gaps_3'],
                upper_contact_detected_3=mw['_diag_upper_contact_detected_3'],
                upper_constraint_active_3=mw['_diag_upper_constraint_active_3'],
                upper_contact_dist_3=mw['_diag_upper_contact_dist_3'],
                upper_contact_normal_3=mw['_diag_upper_contact_normal_3'],
                upper_contact_rel_vn_3=mw['_diag_upper_contact_rel_vn_3'],
                jlim_gen_force_23=mw['jlim_gen_force_23'],
                tech_bits=mw['tech_bits'])
        else:
            extra=dict(qacc=d.qacc,qfrc_bias=d.qfrc_bias,qfrc_passive=d.qfrc_passive,
                qfrc_constraint=d.qfrc_constraint,qfrc_smooth=d.qfrc_smooth,qM=d.qM,qacc_smooth=d.qacc_smooth,
                efc_type=jp.asarray(d.efc_type),efc_J=d.efc_J,contact_pos=c.pos,
                subtree_com=d.subtree_com,robot_com=d.subtree_com[root_ids[pelvis]]) if r5 else {}
        mw_pub={k:v for k,v in mw.items() if not k.startswith('_diag_')}
        return dict(valid_step=valid,physical_stop=bad,time=d.time,qpos=d.qpos,qvel=d.qvel,
            ctrl=d.ctrl,predicted_unclipped_tau=predicted,qfrc_actuator=d.qfrc_actuator,**extra,
            contact_geom=c.geom,contact_dim=c.dim,contact_address=c.efc_address,
            contact_dist=c.dist,contact_margin=c.includemargin,contact_frame=c.frame,
            contact_friction=c.friction,efc_force=d.efc_force,chatter_run=chatter,chatter_peak=peak,
            **{'w_'+k:v for k,v in mw_pub.items()})
    def _pub_w(w):
        return {k:v for k,v in w.items() if not k.startswith('_diag_')} if stage1_hf_map else w
    class Teacher(mjx_env.MjxEnv):
        def __init__(self):super().__init__(config_dict.ConfigDict(dict(ctrl_dt=ctrl_dt_f,sim_dt=sim_dt_f)))
        @property
        def xml_path(self):return 'isolated_in_memory_humanup_m1'
        @property
        def action_size(self):return 23
        @property
        def mj_model(self):return model
        @property
        def mjx_model(self):return mm
        @property
        def observation_size(self):return 868
        @property
        def unwrapped(self):return self
        def m1_reconstruct_data(self,qpos,qvel,ctrl,time):
            d=mjx_env.init(mm,qpos=qpos,qvel=qvel,ctrl=ctrl).replace(time=time)
            return mjx.forward(mm,d)
        def m1_pub_witness(self,d):return _pub_w(measure(d))
        def m1_proprio(self,d,raw_action,w=None):
            ww=(measure(d) if w is None else w)
            return compute_proprio_only(d,raw_action,ww)
        def reset(self,rng):
            index=jax.random.randint(rng,(),0,qbank.shape[0])
            d=mjx_env.init(mm,qpos=qbank[index],qvel=vbank[index],ctrl=ubank[index])
            w=measure(d);action=jp.zeros(23,jp.float32)
            tick=jp.asarray(0,jp.int32)
            obs,hist=observation(d,action,jp.zeros((10,74),jp.float32),tick,w)
            zero=jp.asarray(0.,jp.float32)
            info=dict(m1_tick=tick,m1_index=index,m1_history=hist,m1_raw=action,m1_clipped=action,
                # Source reset explicitly zeros last velocities/forces/height.
                m1_last_qd=jp.zeros(23,jp.float32),m1_last_force=jp.zeros((2,3),jp.float32),
                m1_last_height=zero,m1_regularization=jp.asarray(1.,jp.float32),m1_substeps=tick,
                m1_chatter_run=jp.zeros(23,jp.int32),m1_chatter_peak=tick,
                m1_physical_fault=w['fault'],m1_source_fault=jp.asarray(False),m1_timeout=jp.asarray(False),
                m1_witness=_pub_w(w),m1_last_torque=jp.zeros(23,jp.float32),m1_target=default,m1_source_target=default,m1_target_clamp=action,
                m1_raw_reward={k:zero for k in tr.HUMANUP_M1_WEIGHTS},
                m1_weighted_reward={k:zero for k in tuple(tr.HUMANUP_M1_WEIGHTS)+extra_reward_terms})
            if stage1_env_mapping:
                z23=jp.zeros(23,jp.float32);f0=jp.asarray(False);i0=jp.asarray(0,jp.int32)
                info.update(
                    m1_work_signed=z23,m1_work_pos=z23,m1_work_abs=z23,
                    m1_tech_fault=w['tech_fault'],m1_tech_cause_bits=w['tech_bits'],
                    m1_first_tech_substep=i0,
                    m1_hard_joint_fault=w['severe_joint_fault'],
                    m1_hard_pen_fault=w['pen_fault'],m1_hard_guard_fault=w['guard_fault'],
                    m1_hard_chatter_fault=f0,m1_hard_severe_root_fault=w['severe_root_fault'],
                    m1_shadow_first_substep=i0,m1_shadow_first_reason=i0,
                    m1_shadow_first_joint=jp.asarray(-1,jp.int32),
                    m1_shadow_joint_substeps=i0,m1_shadow_task_substeps=i0,
                    m1_shadow_joint_max_vec=w['joint_exc_vec'])
                if stage1_hf_map:
                    info.update(
                        m1_hard_self_fault=w['self_pen_fault'],
                        m1_mapped_self_gap=w['mapped_self_gap'],
                        m1_mapped_self_analytic_gap=w['mapped_self_analytic_gap'],
                        m1_ms_analytic_neg_no_contact=w['ms_analytic_neg_no_contact'],
                        m1_mapped_self_normal_max=w['mapped_self_normal_max'],
                        m1_mapped_self_active=w['mapped_self_active'],
                        m1_mapped_self_loaded=w['mapped_self_loaded'],
                        m1_legacy_guard_shadow_gap=w['legacy_guard_shadow_gap'],
                        m1_ground_deepest_idx=w['ground_deepest_idx'],
                        m1_floor_loaded_any=w['floor_loaded_any'],
                        m1_floor_unloaded_any=w['floor_unloaded_any'],
                        m1_floor_cert_sep_any=w['floor_cert_sep_any'],
                        m1_floor_cert_app_any=w['floor_cert_app_any'],
                        m1_floor_invalid_any=w['floor_invalid_any'],
                        m1_shadow_old_fl_inv=w['shadow_old_fl_inv'],
                        m1_ms_cert_sep_any=w['ms_cert_sep_any'],
                        m1_ms_cert_app_any=w['ms_cert_app_any'],
                        m1_ms_invalid_any=w['ms_invalid_any'],
                        m1_shadow_old_ms_inv=w['shadow_old_ms_inv'],
                        m1_other_lf0_invalid=w['other_lf0_invalid'],
                        m1_boundary_eq_any=w['boundary_eq_any'],
                        m1_jlim_efc_max=w['jlim_efc_max'],
                        m1_jlim_gen_force_abs_max=jp.abs(w['jlim_gen_force_23']))
                    if stage1_hf5:
                        info.update(
                            m1_gross_fault=w['gross_fault'],
                            m1_gross_ground_fault=w['gross_ground_fault'],
                            m1_gross_self_fault=w['gross_self_fault'],
                            m1_shadow_pen_3mm=w['pen_fault'],
                            m1_shadow_self_3mm=w['self_pen_fault'],
                            m1_shadow_chatter=f0,
                            m1_ordinary_reward_called=f0,
                            m1_ordinary_reward_delivered=f0,
                            m1_emergency_penalty_applied=f0,
                            m1_hard_pen_fault=w['gross_ground_fault'],
                            m1_hard_self_fault=w['gross_self_fault'])
                        if hf5_self_shadow_only:
                            z8f=jp.zeros(8,jp.float32);z8i=jp.zeros(8,jp.int32);z8b=jp.zeros(8,bool)
                            z23f=jp.zeros(23,jp.float32);z23i=jp.zeros(23,jp.int32);z23b=jp.zeros(23,bool)
                            info.update(
                                m1_shadow_self_6mm=w['gross_self_shadow_6mm'],
                                m1_hf5_ms=dict(
                                    ep_seen_gt6=w['_diag_hf5_ms_gt6'],ep_res3_consec=z8i,
                                    ep_resolved_3mm=z8b,ep_returned_6mm=z8b,
                                    ep_gt6_consec=w['_diag_hf5_ms_gt6'].astype(jp.int32),
                                    ep_gt6_max_consec=w['_diag_hf5_ms_gt6'].astype(jp.int32),
                                    ev_open=w['_diag_hf5_ms_gt6'],ev_res3_consec=z8i,
                                    ev_cur_peak=jp.where(w['_diag_hf5_ms_gt6'],w['_diag_hf5_ms_depth'],z8f),
                                    ev_cur_dur=w['_diag_hf5_ms_gt6'].astype(jp.int32),
                                    ev_opened_c=z8i,ev_closed_c=z8i,ev_sev25_opened_c=z8i,ev_sev25_closed_c=z8i,
                                    ev_open_sev25=(w['_diag_hf5_ms_gt6']&(w['_diag_hf5_ms_depth']>.025)),
                                    ev_near_rsum_open=(w['_diag_hf5_ms_gt6']&(w['_diag_hf5_ms_depth']>=.85*ms_rsum_8)),
                                    ep_any_sev25=(w['_diag_hf5_ms_depth']>.025),
                                    c_rsum_ratio_max=w['_diag_hf5_ms_rsum_ratio'],
                                    c_gt3_subs=z8i,c_gt6_subs=z8i,c_pos_act_subs=z8i,c_pos_brk_subs=z8i,
                                    c_sep_gt6_subs=z8i,c_app_gt6_subs=z8i,
                                    c_peak_depth=w['_diag_hf5_ms_depth'],c_norm_max=w['_diag_hf5_ms_norm'],
                                    c_dist_err_max=w['_diag_hf5_ms_derr'],
                                    c_active_any=w['_diag_hf5_ms_active'],c_loaded_any=w['_diag_hf5_ms_loaded'],
                                    c_cert_sep_any=w['_diag_hf5_ms_csep'],c_cert_app_any=w['_diag_hf5_ms_capp'],
                                    ep_dist=w['_diag_hf5_ms_dist'],ep_analytic=w['_diag_hf5_ms_analytic'],
                                    ep_im=w['_diag_hf5_ms_im'],ep_normal=w['_diag_hf5_ms_norm'],
                                    ep_rel_vn=w['_diag_hf5_ms_vn']),
                                m1_hf5_jnt=dict(
                                    ep_seen_strict=w['_diag_hf5_j_strict'],ep_returned_env=z23b,
                                    c_exc_lo_max=w['_diag_hf5_j_exc_lo'],c_exc_hi_max=w['_diag_hf5_j_exc_hi'],
                                    c_soft_hit=w['_diag_hf5_j_soft'],c_strict_hit=w['_diag_hf5_j_strict'],
                                    c_hard_hit=w['_diag_hf5_j_hard'],c_strict_subs=z23i,
                                    c_restoring=w['_diag_hf5_j_restoring'],c_wrong_sign=w['_diag_hf5_j_wrong_sign'],
                                    c_outward=w['_diag_hf5_j_outward'],c_inward=w['_diag_hf5_j_inward'],
                                    c_active_row=w['_diag_hf5_j_act_row'],
                                    ep_jlim_f=w['_diag_hf5_j_jlim_f'],ep_other_cf=w['_diag_hf5_j_other_cf'],
                                    ep_qfrc_c=w['_diag_hf5_j_qfrc_c'],ep_qacc=w['_diag_hf5_j_qacc']),
                                m1_hf5_tech=dict(
                                    first_tech_bits=w['tech_bits'],boundary_code=i0,**w['_diag_hf5_tech']))
                            if hf5_floor_residual_allowance:
                                z_fw=dict(
                                    valid=jp.zeros((2,),bool),substep=jp.zeros((2,),jp.int32),
                                    c_idx=jp.full((2,),-1,jp.int32),geom0=jp.full((2,),-1,jp.int32),
                                    geom1=jp.full((2,),-1,jp.int32),efc_addr=jp.full((2,),-1,jp.int32),
                                    efc_dim=jp.zeros((2,),jp.int32),row_idx=jp.full((2,),-1,jp.int32),
                                    row_type=jp.full((2,),-1,jp.int32),dist=jp.zeros((2,),jp.float32),
                                    margin=jp.zeros((2,),jp.float32),rel_vn=jp.zeros((2,),jp.float32),
                                    row_mean_vn=jp.zeros((2,),jp.float32),row_force=jp.zeros((2,),jp.float32),
                                    row_aref=jp.zeros((2,),jp.float32),row_r=jp.zeros((2,),jp.float32),
                                    row_s=jp.zeros((2,),jp.float32),row_tau=jp.zeros((2,),jp.float32),
                                    row_J=jp.zeros((2,nv_dim),jp.float32),qacc=jp.zeros((2,nv_dim),jp.float32))
                                _Kloc=HUMANUP_M1_HF5_PROV_LOCAL_CAP
                                z_pv=dict(
                                    valid=jp.zeros((_Kloc,),bool),substep=jp.zeros((_Kloc,),jp.int32),
                                    c_idx=jp.full((_Kloc,),-1,jp.int32),cat=jp.zeros((_Kloc,),jp.int32),
                                    geom0=jp.full((_Kloc,),-1,jp.int32),geom1=jp.full((_Kloc,),-1,jp.int32),
                                    efc_addr=jp.full((_Kloc,),-1,jp.int32),efc_dim=jp.zeros((_Kloc,),jp.int32),
                                    dist=jp.zeros((_Kloc,),jp.float32),margin=jp.zeros((_Kloc,),jp.float32),
                                    rel_vn=jp.zeros((_Kloc,),jp.float32),row_mean_vn=jp.zeros((_Kloc,),jp.float32),
                                    normal=jp.zeros((_Kloc,),jp.float32),row_mask=jp.zeros((_Kloc,4),bool),
                                    row_idx=jp.full((_Kloc,4),-1,jp.int32),row_type=jp.full((_Kloc,4),-1,jp.int32),
                                    row_force=jp.zeros((_Kloc,4),jp.float32),row_aref=jp.zeros((_Kloc,4),jp.float32),
                                    row_r=jp.zeros((_Kloc,4),jp.float32),row_s=jp.zeros((_Kloc,4),jp.float32),
                                    row_tau=jp.zeros((_Kloc,4),jp.float32),
                                    row_J=jp.zeros((_Kloc,4,nv_dim),jp.float32),qacc=jp.zeros((_Kloc,nv_dim),jp.float32))
                                info.update(
                                    m1_floor_res_tol_n=i0,m1_floor_res_tol_sep_n=i0,m1_floor_res_tol_app_n=i0,
                                    m1_floor_res_tol_neg_max=zero,m1_floor_res_tol_tau_max=zero,
                                    m1_floor_res_tol_ratio_max=zero,m1_floor_res_tol_wit=z_fw,
                                    m1_prov_count=i0,m1_prov_overflow=jp.asarray(False),m1_prov_slots=z_pv)
            if diagnostic:
                sample=diagnostic_sample(d,jp.asarray(False),jp.zeros(23,jp.float32),
                    w['fault'],info['m1_chatter_run'],tick,pre_tau=jp.zeros(23,jp.float32))
                info['m1_diagnostic']=jax.tree_util.tree_map(
                    lambda x:jp.broadcast_to(x,(decim_i,)+x.shape),sample)
            return mjx_env.State(d,obs,zero,w['fault'].astype(jp.float32),{},info)
        def step(self,state,action):
            def active(s):
                prior=s.info;mapping=tr.humanup_m1_action(jp,action,qdefault,ids,lo,hi)
                # HF5 U33+: HumanUP clips raw action and PD torque, not the PD position reference.
                # Keep the historical oracle and model bounds immutable; actual clamp telemetry must be zero
                # in the source-target mode (source_target remains available for offline shadow comparison).
                target=mapping['source_target' if hf5_source_target else 'target'][:23]
                target_clamp=(jp.zeros_like(target) if hf5_source_target else mapping['clamp_excess'][:23])
                action_finite=jp.all(jp.isfinite(action))&jp.all(jp.isfinite(target))
                if stage1_env_mapping:
                    dt_sim=jp.asarray(sim_dt_f,jp.float32)
                    def sub_s1(carry,_):
                        (d,bad,count,tau,minimum,maximum,chatter,peak,
                         w_sig,w_pos,w_abs,sh_sub,sh_rsn,sh_jnt,sh_jsubs,sh_tsubs,sh_jmax,
                         h_tech,t_bits,t_fsub,h_jnt,h_pen,h_grd,h_cht,h_sroot,
                         h_self,ms_gap_min,ms_agap_min,ms_aneg_noc,ms_nmax,ms_act,ms_load,lg_sh_min,
                         g_deep_idx,fl_load,fl_unload,fl_csep,fl_capp,fl_inv,sh_fl_inv,
                         ms_csep,ms_capp,ms_inv,sh_ms_inv,oth_inv,bnd_eq,jlim_fmax,jlim_g23,
                         h_ggross,h_sgross,h_sgsh6,hf5_extra)=carry
                        def advance(_):
                            torque,_=tr.humanup_m1_pd_torque(jp,target,d.qpos[7:],d.qvel[6:],kp,kd,cap)
                            nd=mjx.forward(mm,mjx.step(mm,d.replace(ctrl=torque)))
                            w=measure(nd)
                            new_gg_min=w['ground_gap']<minimum[0]
                            low=jp.minimum(minimum,jp.stack([w['ground_gap'],w['guard_gap']]))
                            high=jp.maximum(maximum,jp.stack([w['joint_excess'],w['force_excess'],w['command_excess']]))
                            run=tr.humanup_m1_chatter_update(jp,tau,torque,d.qvel[6:],nd.qvel[6:],cap,chatter)
                            top=jp.maximum(peak,jp.max(run))
                            cht_now=top>=tr.HUMANUP_M1_CHATTER_EDGES
                            hard_now=w['fault'] if stage1_hf5 else (w['fault']|cht_now)
                            # True 1ms integrated mechanical work over actual substep
                            p_sub=torque*nd.qvel[6:]
                            w_sig2=w_sig+p_sub*dt_sim
                            w_pos2=w_pos+jp.maximum(p_sub,0.)*dt_sim
                            w_abs2=w_abs+jp.abs(p_sub)*dt_sim
                            # Shadow old-strict tracking: 0=none, 1=joint_only, 2=task_only, 3=joint+task, 4=hard_abort
                            js=w['shadow_joint_strict'];ts=w['shadow_task_pred']
                            old_hit=hard_now|js|ts|((w['pen_fault']|w['self_pen_fault']|cht_now) if stage1_hf5 else jp.asarray(False))
                            rsn_now=jp.where(hard_now,4,jp.where(js&ts,3,jp.where(ts,2,jp.where(js,1,0)))).astype(jp.int32)
                            first_new=(sh_sub==0)&old_hit
                            sub_idx=count+jp.asarray(1,jp.int32)
                            sh_sub2=jp.where(first_new,sub_idx,sh_sub)
                            sh_rsn2=jp.where(first_new,rsn_now,sh_rsn)
                            j_arg=jp.argmax(w['joint_exc_vec']).astype(jp.int32)
                            sh_jnt2=jp.where(first_new,jp.where(js|w['severe_joint_fault'],j_arg,jp.asarray(-1,jp.int32)),sh_jnt)
                            t_bits2=t_bits|w['tech_bits']
                            t_fsub2=jp.where((t_fsub==0)&w['tech_fault'],sub_idx,t_fsub)
                            if stage1_hf_map:
                                h_self2=h_self|w['self_pen_fault']
                                ms_gap2=jp.minimum(ms_gap_min,w['mapped_self_gap'])
                                ms_agap2=jp.minimum(ms_agap_min,w['mapped_self_analytic_gap'])
                                ms_aneg2=ms_aneg_noc|w['ms_analytic_neg_no_contact']
                                ms_nmax2=jp.maximum(ms_nmax,w['mapped_self_normal_max'])
                                ms_act2=ms_act|w['mapped_self_active']
                                ms_load2=ms_load|w['mapped_self_loaded']
                                lg_sh2=jp.minimum(lg_sh_min,w['legacy_guard_shadow_gap'])
                                g_deep2=jp.where(new_gg_min,w['ground_deepest_idx'],g_deep_idx)
                                fl_load2=fl_load|w['floor_loaded_any']
                                fl_unload2=fl_unload|w['floor_unloaded_any']
                                fl_csep2=fl_csep|w['floor_cert_sep_any']
                                fl_capp2=fl_capp|w['floor_cert_app_any']
                                fl_inv2=fl_inv|w['floor_invalid_any']
                                sh_fl_inv2=sh_fl_inv|w['shadow_old_fl_inv']
                                ms_csep2=ms_csep|w['ms_cert_sep_any']
                                ms_capp2=ms_capp|w['ms_cert_app_any']
                                ms_inv2=ms_inv|w['ms_invalid_any']
                                sh_ms_inv2=sh_ms_inv|w['shadow_old_ms_inv']
                                oth_inv2=oth_inv|w['other_lf0_invalid']
                                bnd_eq2=bnd_eq|w['boundary_eq_any']
                                jlim2=jp.maximum(jlim_fmax,w['jlim_efc_max'])
                                jlim_g2=jp.maximum(jlim_g23,jp.abs(w['jlim_gen_force_23']))
                                h_gg2=(h_ggross|w['gross_ground_fault']) if stage1_hf5 else h_ggross
                                h_sg2=(h_sgross|w['gross_self_fault']) if stage1_hf5 else h_sgross
                                h_sgsh6_2=(h_sgsh6|w['gross_self_shadow_6mm']) if stage1_hf5 else h_sgsh6
                            else:
                                h_self2=h_self;ms_gap2=ms_gap_min;ms_agap2=ms_agap_min;ms_aneg2=ms_aneg_noc
                                ms_nmax2=ms_nmax;ms_act2=ms_act;ms_load2=ms_load;lg_sh2=lg_sh_min
                                g_deep2=g_deep_idx;fl_load2=fl_load;fl_unload2=fl_unload
                                fl_csep2=fl_csep;fl_capp2=fl_capp;fl_inv2=fl_inv;sh_fl_inv2=sh_fl_inv
                                ms_csep2=ms_csep;ms_capp2=ms_capp;ms_inv2=ms_inv;sh_ms_inv2=sh_ms_inv
                                oth_inv2=oth_inv;bnd_eq2=bnd_eq;jlim2=jlim_fmax;jlim_g2=jlim_g23
                                h_gg2=h_ggross;h_sg2=h_sgross;h_sgsh6_2=h_sgsh6
                            if hf5_self_shadow_only:
                                (ep_sgt6,ep_r3c,ep_res3,ep_ret6,ep_g6c,ep_g6mc,
                                 ev_opn,ev_r3c,ev_cpk,ev_cdur,ev_opnc,ev_clsc,ev_s25o,ev_s25c,ep_as25,c_rrmx,
                                 c_g3s,c_g6s,c_pas,c_pbs,c_s6s,c_a6s,
                                 c_pkd,c_nmx,c_dem,c_acta,c_loda,c_csa,c_caa,
                                 jc_elo,jc_ehi,jc_soft,jc_str,jc_hrd,jc_strs,
                                 jc_rst,jc_wsg,jc_out,jc_inw,jc_arw,
                                 tf_bits_c,tw_c,fl_sep_c,fl_app_c,fl_neg_c,fl_tau_c,fl_rat_c,fl_wit_c,
                                 pv_tot_c,pv_ovf_c,pv_slt_c)=hf5_extra
                                _val_sub=~w['tech_fault']
                                _first_tech_now=(tf_bits_c==0)&w['tech_fault']
                                tf_bits_2=jp.where(_first_tech_now,w['tech_bits'],tf_bits_c)
                                tw_2=jax.tree_util.tree_map(lambda a,b_:jp.where(_first_tech_now,a,b_),w['_diag_hf5_tech'],tw_c)
                                _sgt6=w['_diag_hf5_ms_gt6'];_sle3=w['_diag_hf5_ms_le3'];_sle6=w['_diag_hf5_ms_le6']
                                _msd=w['_diag_hf5_ms_depth']
                                ep_sgt6_2=ep_sgt6|_sgt6
                                ep_g6c_2=jp.where(_sgt6,ep_g6c+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
                                ep_g6mc_2=jp.maximum(ep_g6mc,ep_g6c_2)
                                ep_r3c_2=jp.where(ep_sgt6_2&_sle3&_val_sub,ep_r3c+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
                                ep_res3_2=ep_res3|(ep_sgt6_2&_val_sub&(ep_r3c_2>=3))
                                ep_ret6_2=ep_ret6|(ep_sgt6&_sle6&_val_sub)
                                # True per-event lifecycle: opens on >6mm, closes only after >=3 consecutive valid <=3mm substeps, reopens on later >6mm!
                                _ev_new=(~ev_opn)&_sgt6&_val_sub
                                _ev_act=ev_opn|_ev_new
                                _ev_r3n=jp.where(_ev_act&_sle3&_val_sub,ev_r3c+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
                                _ev_cls=_ev_act&_val_sub&(_ev_r3n>=3)
                                _ev_opn2=_ev_act&(~_ev_cls)
                                _ev_pk_pre=jp.where(_ev_new,_msd,jp.where(_ev_act,jp.maximum(ev_cpk,_msd),jp.asarray(0.,jp.float32)))
                                _ev_s25_hit=_ev_act&_val_sub&(_ev_pk_pre>.025)&(_ev_new|(ev_cpk<=.025))
                                _ev_s25_cls=_ev_cls&(_ev_pk_pre>.025)
                                _ev_cpk2=jp.where(_ev_opn2,_ev_pk_pre,jp.asarray(0.,jp.float32))
                                _ev_cdur2=jp.where(_ev_opn2,jp.where(_ev_new,jp.asarray(1,jp.int32),ev_cdur+jp.asarray(1,jp.int32)),jp.asarray(0,jp.int32))
                                _ev_r3out=jp.where(_ev_opn2,_ev_r3n,jp.asarray(0,jp.int32))
                                _fl_w_in=w['_diag_floor_res_tol_wit']
                                _fl_first=(~fl_wit_c['valid'])&_fl_w_in['valid']
                                _fl_w_in_s={**_fl_w_in,'substep':jp.where(_fl_w_in['valid'],sub_idx,jp.asarray(0,jp.int32))}
                                fl_wit_2=jax.tree_util.tree_map(
                                    lambda a,b_:jp.where(_fl_first.reshape((2,)+(1,)*(a.ndim-1)),a,b_),_fl_w_in_s,fl_wit_c)
                                # Accumulate ALL provisional events in this control (up to HUMANUP_M1_HF5_PROV_LOCAL_CAP slots; overflow -> fail-closed!)
                                _Kloc=HUMANUP_M1_HF5_PROV_LOCAL_CAP
                                _kl_ids=jp.arange(_Kloc,dtype=jp.int32)
                                _pv_in=w['_diag_prov_slots']
                                _pv_in_s={**_pv_in,'substep':jp.where(_pv_in['valid'],sub_idx,jp.asarray(0,jp.int32))}
                                _pv_cur=pv_slt_c;_pv_cnt=pv_tot_c
                                for _pi in range(_Kloc):
                                    _h_pi=_pv_in_s['valid'][_pi]&(_pv_cnt<_Kloc)
                                    _sm_pi=(_kl_ids==_pv_cnt)&_h_pi
                                    _pv_cur=jax.tree_util.tree_map(
                                        lambda dst,src:jp.where(_sm_pi.reshape((_Kloc,)+(1,)*(dst.ndim-1)),src[_pi][None],dst),
                                        _pv_cur,_pv_in_s)
                                    _pv_cnt=(_pv_cnt+_h_pi.astype(jp.int32)).astype(jp.int32)
                                pv_tot_2=(pv_tot_c+w['_diag_prov_n']).astype(jp.int32)
                                pv_ovf_2=pv_ovf_c|(pv_tot_2>jp.asarray(_Kloc,jp.int32))
                                pv_slt_2=_pv_cur
                                hf5_extra2=(
                                    ep_sgt6_2,ep_r3c_2,ep_res3_2,ep_ret6_2,ep_g6c_2,ep_g6mc_2,
                                    _ev_opn2,_ev_r3out,_ev_cpk2,_ev_cdur2,
                                    ev_opnc+_ev_new.astype(jp.int32),ev_clsc+_ev_cls.astype(jp.int32),
                                    ev_s25o+_ev_s25_hit.astype(jp.int32),ev_s25c+_ev_s25_cls.astype(jp.int32),
                                    ep_as25|(_msd>.025),jp.maximum(c_rrmx,w['_diag_hf5_ms_rsum_ratio']),
                                    c_g3s+w['_diag_hf5_ms_gt3'].astype(jp.int32),
                                    c_g6s+_sgt6.astype(jp.int32),
                                    c_pas+w['_diag_hf5_ms_pos_act'].astype(jp.int32),
                                    c_pbs+w['_diag_hf5_ms_pos_brk'].astype(jp.int32),
                                    c_s6s+w['_diag_hf5_ms_sep6'].astype(jp.int32),
                                    c_a6s+w['_diag_hf5_ms_app6'].astype(jp.int32),
                                    jp.maximum(c_pkd,_msd),
                                    jp.maximum(c_nmx,w['_diag_hf5_ms_norm']),
                                    jp.maximum(c_dem,w['_diag_hf5_ms_derr']),
                                    c_acta|w['_diag_hf5_ms_active'],
                                    c_loda|w['_diag_hf5_ms_loaded'],
                                    c_csa|w['_diag_hf5_ms_csep'],
                                    c_caa|w['_diag_hf5_ms_capp'],
                                    jp.maximum(jc_elo,w['_diag_hf5_j_exc_lo']),
                                    jp.maximum(jc_ehi,w['_diag_hf5_j_exc_hi']),
                                    jc_soft|w['_diag_hf5_j_soft'],
                                    jc_str|w['_diag_hf5_j_strict'],
                                    jc_hrd|w['_diag_hf5_j_hard'],
                                    jc_strs+w['_diag_hf5_j_strict'].astype(jp.int32),
                                    jc_rst|w['_diag_hf5_j_restoring'],
                                    jc_wsg|w['_diag_hf5_j_wrong_sign'],
                                    jc_out|w['_diag_hf5_j_outward'],
                                    jc_inw|w['_diag_hf5_j_inward'],
                                    jc_arw|w['_diag_hf5_j_act_row'],
                                    tf_bits_2,tw_2,
                                    fl_sep_c+w['_diag_floor_res_tol_sep_n'],
                                    fl_app_c+w['_diag_floor_res_tol_app_n'],
                                    jp.maximum(fl_neg_c,w['_diag_floor_res_tol_neg_max']),
                                    jp.maximum(fl_tau_c,w['_diag_floor_res_tol_tau_max']),
                                    jp.maximum(fl_rat_c,w['_diag_floor_res_tol_ratio_max']),
                                    fl_wit_2,
                                    pv_tot_2,pv_ovf_2,pv_slt_2)
                            else:
                                hf5_extra2=hf5_extra
                            return (nd,hard_now,sub_idx,torque,low,high,run,top,
                                w_sig2,w_pos2,w_abs2,sh_sub2,sh_rsn2,sh_jnt2,
                                sh_jsubs+js.astype(jp.int32),sh_tsubs+ts.astype(jp.int32),
                                jp.maximum(sh_jmax,w['joint_exc_vec']),
                                h_tech|w['tech_fault'],t_bits2,t_fsub2,h_jnt|w['severe_joint_fault'],
                                h_pen|w['pen_fault'],h_grd|w['guard_fault'],
                                h_cht|cht_now,h_sroot|w['severe_root_fault'],
                                h_self2,ms_gap2,ms_agap2,ms_aneg2,ms_nmax2,ms_act2,ms_load2,lg_sh2,
                                g_deep2,fl_load2,fl_unload2,fl_csep2,fl_capp2,fl_inv2,sh_fl_inv2,
                                ms_csep2,ms_capp2,ms_inv2,sh_ms_inv2,oth_inv2,bnd_eq2,jlim2,jlim_g2,
                                h_gg2,h_sg2,h_sgsh6_2,hf5_extra2)
                        nxt=jax.lax.cond(bad,lambda _:carry,advance,operand=None)
                        if diagnostic:
                            _,predicted=tr.humanup_m1_pd_torque(jp,target,d.qpos[7:],d.qvel[6:],kp,kd,cap)
                            return nxt,diagnostic_sample(nxt[0],nxt[2]>count,predicted,nxt[1],nxt[6],nxt[7],pre_tau=nxt[3])
                        return nxt,None
                    dtype=s.data.qpos.dtype
                    z23=jp.zeros(23,jp.float32);i0=jp.asarray(0,jp.int32);f0=jp.asarray(False)
                    one_d=jp.asarray(1.,dtype);zero_d=jp.asarray(0.,dtype)
                    init_tbits=((~action_finite).astype(jp.int32)<<8)
                    if hf5_self_shadow_only:
                        p_ms=prior['m1_hf5_ms']
                        z8f=jp.zeros(8,jp.float32);z8i=jp.zeros(8,jp.int32);z8b=jp.zeros(8,bool)
                        z23i=jp.zeros(23,jp.int32);z23b=jp.zeros(23,bool)
                        p_tw0={k:v for k,v in prior['m1_hf5_tech'].items() if k not in ('first_tech_bits','boundary_code')}
                        z_tw0=jax.tree_util.tree_map(
                            lambda v:(jp.full(v.shape,-1,jp.int32) if v.dtype==jp.int32 else (jp.zeros(v.shape,bool) if v.dtype==bool else jp.zeros(v.shape,v.dtype))),
                            p_tw0)
                        z_tw0['c_cat']=i0;z_tw0['udg_kind']=i0;z_tw0['nf_mask']=i0
                        z_fw0=dict(
                            valid=jp.zeros((2,),bool),substep=jp.zeros((2,),jp.int32),
                            c_idx=jp.full((2,),-1,jp.int32),geom0=jp.full((2,),-1,jp.int32),
                            geom1=jp.full((2,),-1,jp.int32),efc_addr=jp.full((2,),-1,jp.int32),
                            efc_dim=jp.zeros((2,),jp.int32),row_idx=jp.full((2,),-1,jp.int32),
                            row_type=jp.full((2,),-1,jp.int32),dist=jp.zeros((2,),jp.float32),
                            margin=jp.zeros((2,),jp.float32),rel_vn=jp.zeros((2,),jp.float32),
                            row_mean_vn=jp.zeros((2,),jp.float32),row_force=jp.zeros((2,),jp.float32),
                            row_aref=jp.zeros((2,),jp.float32),row_r=jp.zeros((2,),jp.float32),
                            row_s=jp.zeros((2,),jp.float32),row_tau=jp.zeros((2,),jp.float32),
                            row_J=jp.zeros((2,nv_dim),jp.float32),qacc=jp.zeros((2,nv_dim),jp.float32))
                        _Kloc=HUMANUP_M1_HF5_PROV_LOCAL_CAP
                        z_pv0=dict(
                            valid=jp.zeros((_Kloc,),bool),substep=jp.zeros((_Kloc,),jp.int32),
                            c_idx=jp.full((_Kloc,),-1,jp.int32),cat=jp.zeros((_Kloc,),jp.int32),
                            geom0=jp.full((_Kloc,),-1,jp.int32),geom1=jp.full((_Kloc,),-1,jp.int32),
                            efc_addr=jp.full((_Kloc,),-1,jp.int32),efc_dim=jp.zeros((_Kloc,),jp.int32),
                            dist=jp.zeros((_Kloc,),jp.float32),margin=jp.zeros((_Kloc,),jp.float32),
                            rel_vn=jp.zeros((_Kloc,),jp.float32),row_mean_vn=jp.zeros((_Kloc,),jp.float32),
                            normal=jp.zeros((_Kloc,),jp.float32),row_mask=jp.zeros((_Kloc,4),bool),
                            row_idx=jp.full((_Kloc,4),-1,jp.int32),row_type=jp.full((_Kloc,4),-1,jp.int32),
                            row_force=jp.zeros((_Kloc,4),jp.float32),row_aref=jp.zeros((_Kloc,4),jp.float32),
                            row_r=jp.zeros((_Kloc,4),jp.float32),row_s=jp.zeros((_Kloc,4),jp.float32),
                            row_tau=jp.zeros((_Kloc,4),jp.float32),
                            row_J=jp.zeros((_Kloc,4,nv_dim),jp.float32),qacc=jp.zeros((_Kloc,nv_dim),jp.float32))
                        z0_f32=jp.asarray(0.,jp.float32)
                        init_hf5_extra=(
                            p_ms['ep_seen_gt6'],p_ms['ep_res3_consec'],p_ms['ep_resolved_3mm'],
                            p_ms['ep_returned_6mm'],p_ms['ep_gt6_consec'],p_ms['ep_gt6_max_consec'],
                            p_ms['ev_open'],p_ms['ev_res3_consec'],p_ms['ev_cur_peak'],p_ms['ev_cur_dur'],
                            z8i,z8i,z8i,z8i,p_ms['ep_any_sev25'],z8f,
                            z8i,z8i,z8i,z8i,z8i,z8i,z8f,z8f,z8f,z8b,z8b,z8b,z8b,
                            z23,z23,z23b,z23b,z23b,z23i,z23b,z23b,z23b,z23b,z23b,
                            init_tbits,z_tw0,i0,i0,z0_f32,z0_f32,z0_f32,z_fw0,
                            i0,f0,z_pv0)
                    else:
                        init_hf5_extra=i0
                    init_s1=(s.data,~action_finite|prior['m1_physical_fault'],i0,
                        prior['m1_last_torque'],jp.full((2,),1.,dtype),jp.zeros((3,),dtype),
                        prior['m1_chatter_run'],i0,
                        z23,z23,z23,i0,i0,jp.asarray(-1,jp.int32),i0,i0,z23,
                        ~action_finite|prior['m1_physical_fault'],init_tbits,i0,f0,f0,f0,f0,f0,
                        f0,one_d,one_d,f0,zero_d,f0,f0,one_d,
                        i0,f0,f0,f0,f0,f0,f0,
                        f0,f0,f0,f0,f0,f0,zero_d,jp.zeros(23,dtype),
                        f0,f0,f0,init_hf5_extra)
                    (d,bad,substeps,tau,minimum,maximum,chatter,peak,
                     w_sig,w_pos,w_abs,sh_sub,sh_rsn,sh_jnt,sh_jsubs,sh_tsubs,sh_jmax,
                     h_tech,t_bits,t_fsub,h_jnt,h_pen,h_grd,h_cht,h_sroot,
                     h_self,ms_gap_min,ms_agap_min,ms_aneg_noc,ms_nmax,ms_act,ms_load,lg_sh_min,
                     g_deep_idx,fl_load,fl_unload,fl_csep,fl_capp,fl_inv,sh_fl_inv,
                     ms_csep,ms_capp,ms_inv,sh_ms_inv,oth_inv,bnd_eq,jlim_fmax,jlim_g23,
                     h_ggross,h_sgross,h_sgsh6,hf5_extra),diagnostics=jax.lax.scan(
                        sub_s1,init_s1,None,length=decim_i)
                    w=measure(d)
                    w_end_jvec=w['joint_exc_vec']
                    w={**w,'ground_gap':jp.minimum(w['ground_gap'],minimum[0]),
                        'guard_gap':jp.minimum(w['guard_gap'],minimum[1]),
                        'joint_excess':jp.maximum(w['joint_excess'],maximum[0]),
                        'force_excess':jp.maximum(w['force_excess'],maximum[1]),
                        'command_excess':jp.maximum(w['command_excess'],maximum[2]),
                        'joint_exc_vec':jp.maximum(w['joint_exc_vec'],sh_jmax)}
                    tick=prior['m1_tick']+1
                    if stage1_hf5:
                        # HF5 explicit A/B/C/D semantics (ZERO reward weight changes):
                        # A (is_tech): technical invalid -> reward 0.0, all 24 ordinary terms 0.0, fail-closed STOP, 0 optimizer.
                        # B (is_gross): genuine finite severe physics emergency -> stop at actual substep;
                        #   ordinary 24-term reward is NOT evaluated/delivered on truncated physics (gated via jax.lax.cond
                        #   on is_full0; under vmap XLA selects the zero branch); separate terminal -10.0 delivered at
                        #   logical control boundary with done=1, timeout=0 (zero bootstrap).
                        # C (src_fault / timeout): evaluated ONCE at full 20-substep boundary; ordinary 24-term HumanUP
                        #   Stage I reward computed ONCE from actual substep-20 endpoint and delivered iff is_full.
                        # D (shadow 3mm ground/self, 0.25mrad joint, chatter>=8, U33 old gross joint): logged, NOT hard stop.
                        is_tech0=h_tech|w['tech_fault']|(~action_finite)
                        h_gg_all=h_ggross|w['gross_ground_fault']
                        h_sg_all=h_sgross|w['gross_self_fault']
                        h_jnt_all=h_jnt|w['severe_joint_fault']
                        h_sroot_all=h_sroot|w['severe_root_fault']
                        is_gross_raw=h_gg_all|h_sg_all|h_jnt_all|h_sroot_all|(substeps!=decim_i)
                        is_gross0=(~is_tech0)&is_gross_raw
                        is_full0=(~is_tech0)&(~is_gross0)&(substeps==decim_i)
                        term=tr.humanup_m1_terminal(jp,root_height=d.qpos[2],root_linear=w['root_linear'],
                            tick=tick,physical_fault=is_tech0|is_gross0)
                        r_dtype=d.qpos.dtype
                        z0=jp.asarray(0.,r_dtype)
                        def _eval_ord_reward(_):
                            r_tot,r_raw,r_wgt=tr.humanup_m1_reward(jp,q=d.qpos[7:],qd=d.qvel[6:],
                                last_qd=prior['m1_last_qd'],tau=tau,limits=source_lim,torque_limits=cap,default=default,
                                action=mapping['clipped'],last_action=prior['m1_clipped'],base_z=d.qpos[2],
                                last_base_z=prior['m1_last_height'],head_z=w['head'][1],gravity=w['gravity'],
                                base_linear=w['base_linear'],base_angular=w['base_angular'],feet_xyz=w['feet_xyz'],
                                feet_gravity=w['feet_gravity'],feet_velocity=w['feet_velocity'],feet_force=w['foot_force'],
                                last_feet_force=prior['m1_last_force'],regularization=prior['m1_regularization'],
                                fatal=term['source_fault'])
                            if hf5_low_head_penalty:
                                r_tot,r_wgt=humanup_m1_hf5_low_head_reward(jp,r_wgt,w['head'][1])
                            if hf5_whole_body_reward:
                                r_tot,r_wgt=humanup_m1_hf5_whole_body_reward(jp,r_tot,r_wgt,d.qpos[2],
                                    w['head'][1],-w['gravity'][2],term['source_fault'])
                            if hf5_support_transfer:
                                r_tot,r_wgt,_=humanup_m1_hf5_support_transfer_reward(
                                    jp,r_tot,r_wgt,d.qpos[2],w['head'][1],-w['gravity'][2],
                                    w['foot_load'],w['other_load'],w['bw'],prior['m1_regularization'],
                                    ~term['source_fault'],protect_bilateral=True,com_z=w['com_z'] if hf5_coord_height else None)
                            if hf5_loaded_lift_potential:
                                pw=prior['m1_witness']
                                d_llp=humanup_m1_hf5_loaded_lift_potential_delta(
                                    jp,r_wgt,pw['root_height'],pw['com_z'],pw['up'],pw['foot_load'],pw['other_load'],
                                    d.qpos[2],w['com_z'],-w['gravity'][2],w['foot_load'],w['other_load'],~term['source_fault'])
                                r_tot=r_tot+d_llp
                                r_wgt={**r_wgt,HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS[0]:d_llp}
                            if hf5_stage1_nosym:
                                d_ns=humanup_m1_hf5_stage1_nosym_delta(jp,r_wgt,~term['source_fault'])
                                r_tot=r_tot+d_ns
                                r_wgt={**r_wgt,HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0]:d_ns}
                            if hf5_stage1_liftoff:
                                pw=prior['m1_witness']
                                if hf5_prone_stage1:
                                    d_lg=humanup_m1_hf5_prone_stage1_liftoff_gate_delta(
                                        jp,r_wgt,d.qpos[2],w['com_z'],w['head'][1],-w['gravity'][2],
                                        w['foot_load'],w['other_load'],prior['m1_regularization'],~term['source_fault'],
                                        grav_x=w['gravity'][0],root_speed=w['root_speed'],base_angular=w['base_angular'])
                                    d_cp=humanup_m1_hf5_prone_stage1_clean_pbrs_delta(
                                        jp,r_wgt,pw['root_height'],pw['com_z'],pw['head'][1],pw['up'],
                                        d.qpos[2],w['com_z'],w['head'][1],-w['gravity'][2],~term['source_fault'],
                                        prev_grav_x=pw['gravity'][0],grav_x=w['gravity'][0])
                                else:
                                    d_lg=humanup_m1_hf5_stage1_liftoff_gate_delta(
                                        jp,r_wgt,d.qpos[2],w['com_z'],w['head'][1],-w['gravity'][2],
                                        w['foot_load'],w['other_load'],prior['m1_regularization'],~term['source_fault'])
                                    d_cp=humanup_m1_hf5_stage1_clean_pbrs_delta(
                                        jp,r_wgt,pw['root_height'],pw['com_z'],pw['head'][1],pw['up'],
                                        d.qpos[2],w['com_z'],w['head'][1],-w['gravity'][2],~term['source_fault'])
                                r_tot=r_tot+d_lg+d_cp
                                r_wgt={**r_wgt,
                                       HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0]:d_lg,
                                       HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[1]:d_cp}
                            if hf5_stage2_track:
                                _,d_s2,_=humanup_m1_hf5_stage2_track_reward_and_delta(
                                    jp,weighted=r_wgt,q=d.qpos[7:],qd=d.qvel[6:],tau=tau,
                                    limits=source_lim,torque_limits=cap,
                                    action=mapping['clipped'],last_action=prior['m1_clipped'],
                                    base_linear=w['base_linear'],base_angular=w['base_angular'],
                                    feet_xyz=w['feet_xyz'],feet_gravity=w['feet_gravity'],
                                    root_z=d.qpos[2],head_z=w['head'][1],up=-w['gravity'][2],
                                    foot_load=w['foot_load'],other_load=w['other_load'],
                                    q_ref_table=_s2_q_jp,rz_ref_table=_s2_rz_jp,hz_ref_table=_s2_hz_jp,
                                    q_stand=_s2_qs_jp,tick=tick,is_standing_lane=(prior['m1_index']==4),
                                    ordinary=~term['source_fault'])
                                r_tot=r_tot+d_s2
                                r_wgt={**r_wgt,HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0]:d_s2}
                            return (jp.asarray(r_tot,r_dtype),
                                    {k:jp.asarray(r_raw[k],r_dtype) for k in tr.HUMANUP_M1_WEIGHTS},
                                    {k:jp.asarray(v,r_dtype) for k,v in r_wgt.items()})
                        def _zero_ord_reward(_):
                            z_terms={k:z0 for k in tr.HUMANUP_M1_WEIGHTS}
                            z_wgt={**z_terms,**{k:z0 for k in extra_reward_terms}}
                            return z0,z_terms,z_wgt
                        ord_rew,ord_raw,ord_wgt=jax.lax.cond(is_full0,_eval_ord_reward,_zero_ord_reward,operand=None)
                        obs,hist=observation(d,action,prior['m1_history'],tick,w)
                        obs_bad=~jp.all(jp.isfinite(obs))
                        rew_bad=jp.where(is_full0,~jp.isfinite(ord_rew),jp.asarray(False))
                        is_tech=is_tech0|obs_bad|rew_bad
                        is_gross=(~is_tech)&is_gross_raw
                        is_full=(~is_tech)&(~is_gross)&(substeps==decim_i)
                        hard_phys=is_tech|is_gross
                        src_fault=is_full&term['source_fault']
                        timeout_out=is_full&term['timeout']
                        h_tech=is_tech
                        t_bits=t_bits|w['tech_bits']|((obs_bad|rew_bad).astype(jp.int32)<<8)
                        # Delivery: full20 -> 24 source/low-head terms + optional two explicit deltas; emergency -> -10.0; Cat A -> 0.0
                        reward=jp.where(is_full,ord_rew,jp.where(is_gross,jp.asarray(HUMANUP_M1_S1_HF5_EMERGENCY_PENALTY,r_dtype),z0))
                        raw={k:jp.where(is_full,v,z0) for k,v in ord_raw.items()}
                        weighted={k:jp.where(is_full,v,z0) for k,v in ord_wgt.items()}
                        done_out=(hard_phys|src_fault).astype(jp.float32)
                    else:
                        # Hard physical/technical abort only; source task boundary checked ONCE at control boundary!
                        hard_phys=bad|w['fault']|(substeps!=decim_i)
                        term=tr.humanup_m1_terminal(jp,root_height=d.qpos[2],root_linear=w['root_linear'],
                            tick=tick,physical_fault=hard_phys)
                        reward,raw,weighted=tr.humanup_m1_reward(jp,q=d.qpos[7:],qd=d.qvel[6:],
                            last_qd=prior['m1_last_qd'],tau=tau,limits=source_lim,torque_limits=cap,default=default,
                            action=mapping['clipped'],last_action=prior['m1_clipped'],base_z=d.qpos[2],
                            last_base_z=prior['m1_last_height'],head_z=w['head'][1],gravity=w['gravity'],
                            base_linear=w['base_linear'],base_angular=w['base_angular'],feet_xyz=w['feet_xyz'],
                            feet_gravity=w['feet_gravity'],feet_velocity=w['feet_velocity'],feet_force=w['foot_force'],
                            last_feet_force=prior['m1_last_force'],regularization=prior['m1_regularization'],fatal=term['fatal'])
                        obs,hist=observation(d,action,prior['m1_history'],tick,w)
                        obs_rew_bad=~jp.isfinite(reward)|~jp.all(jp.isfinite(obs))
                        hard_phys=term['physical_fault']|obs_rew_bad
                        h_tech=h_tech|w['tech_fault']|obs_rew_bad
                        t_bits=t_bits|w['tech_bits']|(obs_rew_bad.astype(jp.int32)<<8)
                        src_fault=term['source_fault']&~hard_phys
                        timeout_out=term['timeout']&~hard_phys
                        done_out=(term['fatal']|hard_phys).astype(jp.float32)
                    info={**prior,'m1_tick':tick,'m1_history':hist,'m1_raw':action,'m1_clipped':mapping['clipped'],
                        'm1_last_qd':d.qvel[6:],'m1_last_force':w['foot_force'],'m1_last_height':d.qpos[2],
                        'm1_substeps':substeps,'m1_chatter_run':chatter,'m1_chatter_peak':peak,
                        'm1_physical_fault':hard_phys,'m1_source_fault':src_fault,
                        'm1_timeout':timeout_out,'m1_witness':_pub_w(w),'m1_last_torque':tau,
                        'm1_target':target,'m1_source_target':mapping['source_target'][:23],
                        'm1_target_clamp':target_clamp,
                        'm1_raw_reward':raw,'m1_weighted_reward':weighted,
                        'm1_work_signed':w_sig,'m1_work_pos':w_pos,'m1_work_abs':w_abs,
                        'm1_tech_fault':h_tech,'m1_tech_cause_bits':t_bits,'m1_first_tech_substep':t_fsub,
                        'm1_hard_joint_fault':h_jnt|w['severe_joint_fault'],
                        'm1_hard_pen_fault':(h_gg_all if stage1_hf5 else (h_pen|w['pen_fault'])),
                        'm1_hard_guard_fault':h_grd|w['guard_fault'],
                        'm1_hard_chatter_fault':(jp.asarray(False) if stage1_hf5 else h_cht),
                        'm1_hard_severe_root_fault':h_sroot|w['severe_root_fault'],
                        'm1_shadow_first_substep':sh_sub,'m1_shadow_first_reason':sh_rsn,
                        'm1_shadow_first_joint':sh_jnt,'m1_shadow_joint_substeps':sh_jsubs,
                        'm1_shadow_task_substeps':sh_tsubs,'m1_shadow_joint_max_vec':w['joint_exc_vec']}
                    if stage1_hf_map:
                        info.update(
                            m1_hard_self_fault=(h_sg_all if stage1_hf5 else (h_self|w['self_pen_fault'])),
                            m1_mapped_self_gap=jp.minimum(ms_gap_min,w['mapped_self_gap']),
                            m1_mapped_self_analytic_gap=jp.minimum(ms_agap_min,w['mapped_self_analytic_gap']),
                            m1_ms_analytic_neg_no_contact=ms_aneg_noc|w['ms_analytic_neg_no_contact'],
                            m1_mapped_self_normal_max=jp.maximum(ms_nmax,w['mapped_self_normal_max']),
                            m1_mapped_self_active=ms_act|w['mapped_self_active'],
                            m1_mapped_self_loaded=ms_load|w['mapped_self_loaded'],
                            m1_legacy_guard_shadow_gap=jp.minimum(lg_sh_min,w['legacy_guard_shadow_gap']),
                            m1_ground_deepest_idx=g_deep_idx,
                            m1_floor_loaded_any=fl_load|w['floor_loaded_any'],
                            m1_floor_unloaded_any=fl_unload|w['floor_unloaded_any'],
                            m1_floor_cert_sep_any=fl_csep|w['floor_cert_sep_any'],
                            m1_floor_cert_app_any=fl_capp|w['floor_cert_app_any'],
                            m1_floor_invalid_any=fl_inv|w['floor_invalid_any'],
                            m1_shadow_old_fl_inv=sh_fl_inv|w['shadow_old_fl_inv'],
                            m1_ms_cert_sep_any=ms_csep|w['ms_cert_sep_any'],
                            m1_ms_cert_app_any=ms_capp|w['ms_cert_app_any'],
                            m1_ms_invalid_any=ms_inv|w['ms_invalid_any'],
                            m1_shadow_old_ms_inv=sh_ms_inv|w['shadow_old_ms_inv'],
                            m1_other_lf0_invalid=oth_inv|w['other_lf0_invalid'],
                            m1_boundary_eq_any=bnd_eq|w['boundary_eq_any'],
                            m1_jlim_efc_max=jp.maximum(jlim_fmax,w['jlim_efc_max']),
                            m1_jlim_gen_force_abs_max=jp.maximum(jlim_g23,jp.abs(w['jlim_gen_force_23'])))
                        if stage1_hf5:
                            info.update(
                                m1_gross_fault=is_gross,
                                m1_gross_ground_fault=h_gg_all,
                                m1_gross_self_fault=h_sg_all,
                                m1_shadow_pen_3mm=h_pen|w['pen_fault'],
                                m1_shadow_self_3mm=h_self|w['self_pen_fault'],
                                m1_shadow_chatter=h_cht,
                                m1_ordinary_reward_called=is_full,
                                m1_ordinary_reward_delivered=is_full,
                                m1_emergency_penalty_applied=is_gross)
                            if hf5_self_shadow_only:
                                (ep_sgt6,ep_r3c,ep_res3,ep_ret6,ep_g6c,ep_g6mc,
                                 ev_opn,ev_r3c,ev_cpk,ev_cdur,ev_opnc,ev_clsc,ev_s25o,ev_s25c,ep_as25,c_rrmx,
                                 c_g3s,c_g6s,c_pas,c_pbs,c_s6s,c_a6s,
                                 c_pkd,c_nmx,c_dem,c_acta,c_loda,c_csa,c_caa,
                                 jc_elo,jc_ehi,jc_soft,jc_str,jc_hrd,jc_strs,
                                 jc_rst,jc_wsg,jc_out,jc_inw,jc_arw,
                                 tf_bits_out,tw_out,fl_sep_out,fl_app_out,fl_neg_out,fl_tau_out,fl_rat_out,fl_wit_out,
                                 pv_tot_out,pv_ovf_out,pv_slt_out)=hf5_extra
                                # If tech fault occurred only at control boundary (action/obs/rew/endpoint), latch witness & boundary_code!
                                bnd_code=jp.where(~action_finite,1,jp.where(prior['m1_physical_fault'],5,
                                    jp.where(obs_bad&rew_bad,4,jp.where(obs_bad,2,jp.where(rew_bad,3,0))))).astype(jp.int32)
                                tf_bits_fin=jp.where(tf_bits_out!=0,tf_bits_out,t_bits)
                                _use_end_tw=(tf_bits_out==0)&w['tech_fault']
                                tw_fin=jax.tree_util.tree_map(lambda a,b_:jp.where(_use_end_tw,a,b_),w['_diag_hf5_tech'],tw_out)
                                tw_fin={**tw_fin,'nf_mask':(tw_fin['nf_mask']
                                    |((~action_finite).astype(jp.int32)<<10)
                                    |(obs_bad.astype(jp.int32)<<11)
                                    |(rew_bad.astype(jp.int32)<<12))}
                                p_jnt=prior['m1_hf5_jnt']
                                j_seen_str2=p_jnt['ep_seen_strict']|jc_str|w['_diag_hf5_j_strict']
                                j_ret_env2=p_jnt['ep_returned_env']|(is_full&j_seen_str2&(w_end_jvec<=0.))
                                info.update(
                                    m1_shadow_self_6mm=h_sgsh6|w['gross_self_shadow_6mm'],
                                    m1_hf5_ms=dict(
                                        ep_seen_gt6=ep_sgt6,ep_res3_consec=ep_r3c,
                                        ep_resolved_3mm=ep_res3,ep_returned_6mm=ep_ret6,
                                        ep_gt6_consec=ep_g6c,ep_gt6_max_consec=ep_g6mc,
                                        ev_open=ev_opn,ev_res3_consec=ev_r3c,
                                        ev_cur_peak=ev_cpk,ev_cur_dur=ev_cdur,
                                        ev_opened_c=ev_opnc,ev_closed_c=ev_clsc,
                                        ev_sev25_opened_c=ev_s25o,ev_sev25_closed_c=ev_s25c,
                                        ev_open_sev25=(ev_opn&(ev_cpk>.025)),
                                        ev_near_rsum_open=(ev_opn&(ev_cpk>=.85*ms_rsum_8)),
                                        ep_any_sev25=ep_as25,
                                        c_rsum_ratio_max=jp.maximum(c_rrmx,w['_diag_hf5_ms_rsum_ratio']),
                                        c_gt3_subs=c_g3s,c_gt6_subs=c_g6s,
                                        c_pos_act_subs=c_pas,c_pos_brk_subs=c_pbs,
                                        c_sep_gt6_subs=c_s6s,c_app_gt6_subs=c_a6s,
                                        c_peak_depth=jp.maximum(c_pkd,w['_diag_hf5_ms_depth']),
                                        c_norm_max=jp.maximum(c_nmx,w['_diag_hf5_ms_norm']),
                                        c_dist_err_max=jp.maximum(c_dem,w['_diag_hf5_ms_derr']),
                                        c_active_any=c_acta|w['_diag_hf5_ms_active'],
                                        c_loaded_any=c_loda|w['_diag_hf5_ms_loaded'],
                                        c_cert_sep_any=c_csa|w['_diag_hf5_ms_csep'],
                                        c_cert_app_any=c_caa|w['_diag_hf5_ms_capp'],
                                        ep_dist=w['_diag_hf5_ms_dist'],ep_analytic=w['_diag_hf5_ms_analytic'],
                                        ep_im=w['_diag_hf5_ms_im'],ep_normal=w['_diag_hf5_ms_norm'],
                                        ep_rel_vn=w['_diag_hf5_ms_vn']),
                                    m1_hf5_jnt=dict(
                                        ep_seen_strict=j_seen_str2,ep_returned_env=j_ret_env2,
                                        c_exc_lo_max=jp.maximum(jc_elo,w['_diag_hf5_j_exc_lo']),
                                        c_exc_hi_max=jp.maximum(jc_ehi,w['_diag_hf5_j_exc_hi']),
                                        c_soft_hit=jc_soft|w['_diag_hf5_j_soft'],
                                        c_strict_hit=jc_str|w['_diag_hf5_j_strict'],
                                        c_hard_hit=jc_hrd|w['_diag_hf5_j_hard'],
                                        c_strict_subs=jc_strs,
                                        c_restoring=jc_rst|w['_diag_hf5_j_restoring'],
                                        c_wrong_sign=jc_wsg|w['_diag_hf5_j_wrong_sign'],
                                        c_outward=jc_out|w['_diag_hf5_j_outward'],
                                        c_inward=jc_inw|w['_diag_hf5_j_inward'],
                                        c_active_row=jc_arw|w['_diag_hf5_j_act_row'],
                                        ep_jlim_f=w['_diag_hf5_j_jlim_f'],
                                        ep_other_cf=w['_diag_hf5_j_other_cf'],
                                        ep_qfrc_c=w['_diag_hf5_j_qfrc_c'],
                                        ep_qacc=w['_diag_hf5_j_qacc']),
                                    m1_hf5_tech=dict(
                                        first_tech_bits=tf_bits_fin,boundary_code=bnd_code,**tw_fin))
                                if hf5_floor_residual_allowance:
                                    info.update(
                                        m1_floor_res_tol_n=fl_sep_out+fl_app_out,
                                        m1_floor_res_tol_sep_n=fl_sep_out,
                                        m1_floor_res_tol_app_n=fl_app_out,
                                        m1_floor_res_tol_neg_max=fl_neg_out,
                                        m1_floor_res_tol_tau_max=fl_tau_out,
                                        m1_floor_res_tol_ratio_max=fl_rat_out,
                                        m1_floor_res_tol_wit=fl_wit_out,
                                        m1_prov_count=pv_tot_out,
                                        m1_prov_overflow=pv_ovf_out,
                                        m1_prov_slots=pv_slt_out)
                    if diagnostic:info['m1_diagnostic']=diagnostics
                    return s.replace(data=d,obs=obs,reward=reward,done=done_out,info=info)
                def sub(carry,_):
                    d,bad,count,tau,minimum,maximum,chatter,peak=carry
                    def advance(_):
                        torque,_=tr.humanup_m1_pd_torque(jp,target,d.qpos[7:],d.qvel[6:],kp,kd,cap)
                        nd=mjx.forward(mm,mjx.step(mm,d.replace(ctrl=torque)))
                        w=measure(nd)
                        # Keep measured extrema across all actual substeps.
                        low=jp.minimum(minimum,jp.stack([w['ground_gap'],w['guard_gap']]))
                        high=jp.maximum(maximum,jp.stack([w['joint_excess'],w['force_excess'],w['command_excess']]))
                        run=tr.humanup_m1_chatter_update(jp,tau,torque,d.qvel[6:],nd.qvel[6:],cap,chatter)
                        top=jp.maximum(peak,jp.max(run))
                        return nd,w['fault']|(top>=tr.HUMANUP_M1_CHATTER_EDGES),count+1,torque,low,high,run,top
                    nxt=jax.lax.cond(bad,lambda _:carry,advance,operand=None)
                    if diagnostic:
                        _,predicted=tr.humanup_m1_pd_torque(jp,target,d.qpos[7:],d.qvel[6:],kp,kd,cap)
                        return nxt,diagnostic_sample(nxt[0],nxt[2]>count,predicted,nxt[1],nxt[6],nxt[7])
                    return nxt,None
                dtype=s.data.qpos.dtype
                init=(s.data,~action_finite|prior['m1_physical_fault'],jp.asarray(0,jp.int32),
                      prior['m1_last_torque'],jp.full((2,),1.,dtype),jp.zeros((3,),dtype),
                      prior['m1_chatter_run'],jp.asarray(0,jp.int32))
                (d,bad,substeps,tau,minimum,maximum,chatter,peak),diagnostics=jax.lax.scan(sub,init,None,length=tr.HUMANUP_M1_DECIMATION)
                w=measure(d);w={**w,'ground_gap':jp.minimum(w['ground_gap'],minimum[0]),
                    'guard_gap':jp.minimum(w['guard_gap'],minimum[1]),
                    'joint_excess':jp.maximum(w['joint_excess'],maximum[0]),
                    'force_excess':jp.maximum(w['force_excess'],maximum[1]),
                    'command_excess':jp.maximum(w['command_excess'],maximum[2])}
                tick=prior['m1_tick']+1
                term=tr.humanup_m1_terminal(jp,root_height=d.qpos[2],root_linear=w['root_linear'],
                    tick=tick,physical_fault=bad|w['fault']|(substeps!=tr.HUMANUP_M1_DECIMATION))
                reward,raw,weighted=tr.humanup_m1_reward(jp,q=d.qpos[7:],qd=d.qvel[6:],
                    last_qd=prior['m1_last_qd'],tau=tau,limits=source_lim,torque_limits=cap,default=default,
                    action=mapping['clipped'],last_action=prior['m1_clipped'],base_z=d.qpos[2],
                    last_base_z=prior['m1_last_height'],head_z=w['head'][1],gravity=w['gravity'],
                    base_linear=w['base_linear'],base_angular=w['base_angular'],feet_xyz=w['feet_xyz'],
                    feet_gravity=w['feet_gravity'],feet_velocity=w['feet_velocity'],feet_force=w['foot_force'],
                    last_feet_force=prior['m1_last_force'],regularization=prior['m1_regularization'],fatal=term['fatal'])
                obs,hist=observation(d,action,prior['m1_history'],tick,w)
                bad=term['physical_fault']|~jp.isfinite(reward)|~jp.all(jp.isfinite(obs))
                # Timeout remains wrapper truncation; physical fault has priority.
                info={**prior,'m1_tick':tick,'m1_history':hist,'m1_raw':action,'m1_clipped':mapping['clipped'],
                    'm1_last_qd':d.qvel[6:],'m1_last_force':w['foot_force'],'m1_last_height':d.qpos[2],
                    'm1_substeps':substeps,'m1_chatter_run':chatter,'m1_chatter_peak':peak,'m1_physical_fault':bad,'m1_source_fault':term['source_fault'],
                    'm1_timeout':term['timeout']&~bad,'m1_witness':w,'m1_last_torque':tau,'m1_target':target,'m1_source_target':mapping['source_target'][:23],
                    'm1_target_clamp':target_clamp,
                    'm1_raw_reward':raw,'m1_weighted_reward':weighted}
                if diagnostic:info['m1_diagnostic']=diagnostics
                return s.replace(data=d,obs=obs,reward=reward,done=(term['fatal']|bad).astype(jp.float32),info=info)
            return jax.lax.cond(state.done!=0,lambda s:s,active,state)
    return Teacher(),measure


def humanup_m1_rma_apply_flag(jax,jp,params,obs,use_history):
    """Same exact RMA forward pass as humanup_m1_rma_apply, with traced bool
    selector so one compiled 8192-env scan serves both DAgger and PPO iterations.
    """
    if obs.ndim!=2 or obs.shape[1]!=868:raise ValueError('M1_RMA_OBS')
    def linear(x,l):return x@l['w']+l['b']
    def mlp(x,ls,final_elu=False):
        for i,l in enumerate(ls):
            x=linear(x,l)
            if i<len(ls)-1 or final_elu:x=jax.nn.elu(x)
        return x
    priv=mlp(obs[:,74:128],params['priv'],True)
    hs=params['history'];hist=jax.nn.elu(linear(obs[:,128:].reshape(-1,10,74),hs[0]))
    for l,stride in zip(hs[1:3],(2,1)):
        hist=jax.nn.elu(jax.lax.conv_general_dilated(hist,l['w'],(stride,),'VALID',
            dimension_numbers=('NWC','WIO','NWC'))+l['b'])
    hist=jax.nn.elu(linear(hist.transpose(0,2,1).reshape(-1,30),hs[3]))
    latent=jp.where(use_history,hist,priv)
    mean=mlp(jp.concatenate((obs[:,:74],latent),axis=1),params['actor'])
    value=mlp(obs,params['critic'])[:,0]
    return mean,value,priv,hist


def humanup_m1_rma_apply_prior(jax,jp,params,obs,use_history,old_head):
    """Single-pass RMA actor sharing 128D trunk activation h(obs, actor_mode) between
    trainable residual head params['actor'][3] and frozen CP4 readout old_head.
    Gradients flow cleanly through trainable trunk h and residual head; old_head is constant.
    """
    if obs.ndim!=2 or obs.shape[1]!=868:raise ValueError('M1_RMA_OBS')
    def linear(x,l):return x@l['w']+l['b']
    def mlp(x,ls,final_elu=False):
        for i,l in enumerate(ls):
            x=linear(x,l)
            if i<len(ls)-1 or final_elu:x=jax.nn.elu(x)
        return x
    priv=mlp(obs[:,74:128],params['priv'],True)
    hs=params['history'];hist=jax.nn.elu(linear(obs[:,128:].reshape(-1,10,74),hs[0]))
    for l,stride in zip(hs[1:3],(2,1)):
        hist=jax.nn.elu(jax.lax.conv_general_dilated(hist,l['w'],(stride,),'VALID',
            dimension_numbers=('NWC','WIO','NWC'))+l['b'])
    hist=jax.nn.elu(linear(hist.transpose(0,2,1).reshape(-1,30),hs[3]))
    latent=jp.where(use_history,hist,priv)
    h=mlp(jp.concatenate((obs[:,:74],latent),axis=1),params['actor'][:3],True)
    residual=linear(h,params['actor'][3])
    old_out=linear(h,old_head)
    value=mlp(obs,params['critic'])[:,0]
    return residual,old_out,value,priv,hist


def humanup_m1_adam_init(jax,jp,params,groups,lr):
    """Pure-JAX Adam state owning strictly the declared parameter groups."""
    zero=lambda tree:jax.tree_util.tree_map(lambda x:jp.zeros_like(x),tree)
    sub={g:params[g] for g in groups}
    return dict(step=jp.asarray(0,jp.int32),lr=jp.asarray(lr,jp.float32),m=zero(sub),v=zero(sub))


def humanup_m1_clip_grad_norm(jax,jp,grads,max_norm):
    """Global L2 gradient clipping matching torch.nn.utils.clip_grad_norm_."""
    sq=sum(jp.sum(x*x) for x in jax.tree_util.tree_leaves(grads))
    norm=jp.sqrt(jp.maximum(sq,jp.asarray(0.,jp.float32)))
    scale=jp.minimum(jp.asarray(1.,jp.float32),jp.asarray(max_norm,jp.float32)/(norm+jp.asarray(1e-6,jp.float32)))
    return jax.tree_util.tree_map(lambda x:x*scale,grads),norm


def humanup_m1_adam_step(jax,jp,params,grads,opt_state,groups,*,max_grad_norm=HUMANUP_M1_PPO_MAX_GRAD_NORM,
        lr=None,beta1=.9,beta2=.999,eps=1e-8):
    """Apply one Adam update exclusively to `groups`; other parameter groups remain bit-exact."""
    sub_g={g:grads[g] for g in groups}
    clipped,raw_norm=humanup_m1_clip_grad_norm(jax,jp,sub_g,max_grad_norm)
    step=opt_state['step']+jp.asarray(1,jp.int32)
    step_f=step.astype(jp.float32)
    rate=opt_state['lr'] if lr is None else jp.asarray(lr,jp.float32)
    b1=jp.asarray(beta1,jp.float32);b2=jp.asarray(beta2,jp.float32);ep=jp.asarray(eps,jp.float32)
    m=jax.tree_util.tree_map(lambda m0,g:b1*m0+(1.-b1)*g,opt_state['m'],clipped)
    v=jax.tree_util.tree_map(lambda v0,g:b2*v0+(1.-b2)*(g*g),opt_state['v'],clipped)
    bc1=1.-b1**step_f;bc2=1.-b2**step_f
    new_params=dict(params)
    for g in groups:
        new_params[g]=jax.tree_util.tree_map(
            lambda p,mi,vi:p-rate*(mi/bc1)/(jp.sqrt(vi/bc2)+ep),params[g],m[g],v[g])
    return new_params,dict(step=step,lr=rate,m=m,v=v),raw_norm


def humanup_m1_adaptive_lr(xp,lr,kl_mean,desired_kl=HUMANUP_M1_PPO_KL_TARGET):
    """Upstream PPORMA adaptive KL schedule (ppo_rma.py:277-280)."""
    hi=kl_mean>(desired_kl*2.)
    lo=(kl_mean<(desired_kl*.5))&(kl_mean>0.)
    return xp.where(hi,xp.maximum(1e-5,lr/1.5),xp.where(lo,xp.minimum(1e-2,lr*1.5),lr))


def humanup_m1_kl_stratum_weighted_mean(xp,weighted_sum,count):
    # Empty strata do not invent KL or change the controller's nonempty stratum.
    return weighted_sum/xp.maximum(count,1.)


def humanup_m1_kl_control(xp,kl_global,kl_fallen,kl_standing,*,stratum_kl_control=False):
    """U240-B adapts LR only; source PPORMA remains the default."""
    return xp.maximum(kl_fallen,kl_standing) if stratum_kl_control else kl_global


def humanup_m1_rma_minibatch_grad(jax,jp,params,flat_batch,indices,counter,*,mode='ppo',
        microbatches=HUMANUP_M1_PPO_MICROBATCHES,prior_head=None,stratum_kl_control=False,
        entropy_coef=.01):
    """Exact minibatch loss/parts/grad via microbatch gradient accumulation (zero approximation).
    Cuts peak activation VRAM by `microbatches` while matching full-minibatch mean/KL/grad.
    """
    if mode not in ('ppo','history'):raise ValueError('M1_MB_MODE')
    if indices.ndim!=1 or indices.shape[0]%microbatches!=0:raise ValueError('M1_MB_SHAPE')
    chunks=indices.reshape(microbatches,-1)
    def one_micro(p,idx):
        sub={k:v[idx] for k,v in flat_batch.items()}
        lkw={}
        if prior_head is not None:lkw['prior_head']=prior_head
        if entropy_coef!=.01:lkw['entropy_coef']=entropy_coef
        loss,hist_loss,parts=humanup_m1_rma_losses(jax,jp,p,sub,counter,**lkw)
        return (loss if mode=='ppo' else hist_loss),parts
    val_and_grad=jax.value_and_grad(one_micro,has_aux=True)
    zero_g=jax.tree_util.tree_map(lambda x:jp.zeros_like(x),params)
    p_keys=('surrogate','value','entropy','priv','hist','kl','priv_coef')
    if 'fallen_mask' in flat_batch:
        p_keys=p_keys+('clip_frac','kl_fallen','kl_standing','clip_frac_fallen','clip_frac_standing')
    if stratum_kl_control and (mode!='ppo' or 'fallen_mask' not in flat_batch):
        raise ValueError('M1_STRATUM_KL_SCOPE')
    if stratum_kl_control:
        p_keys=p_keys+('kl_fallen_count','kl_standing_count')
    zero_p={k:jp.asarray(0.,jp.float32) for k in p_keys}
    def body(carry,idx):
        l_acc,g_acc,p_acc=carry
        (l,parts),g=val_and_grad(params,idx)
        g_acc=jax.tree_util.tree_map(lambda a,b:a+b,g_acc,g)
        if stratum_kl_control:
            # Aggregate per-stratum means by actual valid counts across microbatches.
            # The loss and gradient use exactly the original reduction.
            valid=flat_batch['valid'][idx]; fallen=flat_batch['fallen_mask'][idx]
            parts=dict(parts)
            for name,mask in (('fallen',valid&fallen),('standing',valid&~fallen)):
                count=jp.sum(mask).astype(jp.float32)
                parts['kl_'+name]=parts['kl_'+name]*count
                parts['clip_frac_'+name]=parts['clip_frac_'+name]*count
                parts['kl_'+name+'_count']=count
        p_acc={k:p_acc[k]+parts.get(k,jp.asarray(0.,jp.float32)) for k in p_acc}
        return (l_acc+l,g_acc,p_acc),None
    (l_sum,g_sum,p_sum),_=jax.lax.scan(body,(jp.asarray(0.,jp.float32),zero_g,zero_p),chunks)
    inv=jp.asarray(1./microbatches,jp.float32)
    parts_mean={k:v*inv for k,v in p_sum.items()}
    if stratum_kl_control:
        for name in ('fallen','standing'):
            count=p_sum['kl_'+name+'_count']
            parts_mean['kl_'+name+'_count']=count
            for key in ('kl_'+name,'clip_frac_'+name):
                parts_mean[key]=humanup_m1_kl_stratum_weighted_mean(jp,p_sum[key],count)
    return l_sum*inv,parts_mean,jax.tree_util.tree_map(lambda x:x*inv,g_sum)


def humanup_m1_ppo_update(jax,jp,params,ppo_opt,flat_batch,key,counter,*,
        epochs=HUMANUP_M1_PPO_EPOCHS,minibatches=HUMANUP_M1_PPO_MINIBATCHES,
        microbatches=HUMANUP_M1_PPO_MICROBATCHES,desired_kl=HUMANUP_M1_PPO_KL_TARGET,
        max_grad_norm=HUMANUP_M1_PPO_MAX_GRAD_NORM,prior_head=None,stratum_kl_control=False,
        critic_only=False,std_bounds=None,entropy_coef=.01):
    """Default upstream PPORMA.update(): 5 epochs x 4 minibatches, adaptive KL LR,
    privileged actor/critic/priv/std Adam, counter += 1 once per iteration.
    When critic_only=True, updates strictly `critic` weights & Adam moments at fixed `opt['lr']`
    while preserving `actor`, `priv`, `std` weights & Adam moments bit-exact.
    When std_bounds=(lo, hi) is set (and not critic_only), projects `std` into [lo, hi]
    (supporting both scalar bounds and per-joint 23-element vectors).
    """
    n=flat_batch['obs'].shape[0]
    if n%(minibatches*microbatches)!=0:raise ValueError('M1_PPO_BATCH_DIV')
    lo_s=hi_s=None
    if std_bounds is not None:
        import numpy as _np
        lo_s=_np.asarray(std_bounds[0],dtype=_np.float32)
        hi_s=_np.asarray(std_bounds[1],dtype=_np.float32)
        if not (bool(_np.isfinite(lo_s).all()) and bool(_np.isfinite(hi_s).all())
                and bool(_np.all(lo_s>0.)) and bool(_np.all(lo_s<=hi_s))):
            raise ValueError('M1_PPO_STD_BOUNDS')
    perm=jax.random.permutation(key,n).reshape(minibatches,-1)
    lr_before=ppo_opt['lr']
    has_strata='fallen_mask' in flat_batch
    if stratum_kl_control and not has_strata:
        raise ValueError('M1_STRATUM_KL_SCOPE')
    z0=jp.asarray(0.,jp.float32)
    def mb_step(carry,idx):
        p,opt=carry
        kw=dict(mode='ppo',microbatches=microbatches)
        if prior_head is not None:kw['prior_head']=prior_head
        if stratum_kl_control:kw['stratum_kl_control']=True
        if entropy_coef!=.01:kw['entropy_coef']=entropy_coef
        loss,parts,grads=humanup_m1_rma_minibatch_grad(jax,jp,p,flat_batch,idx,counter,**kw)
        kl_control=humanup_m1_kl_control(jp,parts['kl'],parts.get('kl_fallen',z0),
            parts.get('kl_standing',z0),stratum_kl_control=stratum_kl_control)
        if critic_only:
            new_lr=opt['lr']
            g_use={**grads,**{fg:jax.tree_util.tree_map(jp.zeros_like,grads[fg]) for fg in ('actor','priv','std')}}
            p2,opt2,gnorm=humanup_m1_adam_step(
                jax,jp,p,g_use,opt,HUMANUP_M1_PPO_GROUPS,max_grad_norm=max_grad_norm,lr=new_lr)
            p2={**p2,'actor':p['actor'],'priv':p['priv'],'std':p['std']}
            opt2={**opt2,
                  'm':{**opt2['m'],'actor':opt['m']['actor'],'priv':opt['m']['priv'],'std':opt['m']['std']},
                  'v':{**opt2['v'],'actor':opt['v']['actor'],'priv':opt['v']['priv'],'std':opt['v']['std']}}
        else:
            new_lr=humanup_m1_adaptive_lr(jp,opt['lr'],kl_control,desired_kl)
            p2,opt2,gnorm=humanup_m1_adam_step(
                jax,jp,p,grads,opt,HUMANUP_M1_PPO_GROUPS,max_grad_norm=max_grad_norm,lr=new_lr)
            if std_bounds is not None:
                p2={**p2,'std':jp.clip(p2['std'],jp.asarray(lo_s,p2['std'].dtype),jp.asarray(hi_s,p2['std'].dtype))}
        return (p2,opt2),(loss,parts['surrogate'],parts['value'],parts['entropy'],
            parts['priv'],parts['kl'],parts['priv_coef'],gnorm,new_lr,
            parts.get('clip_frac',z0),parts.get('kl_fallen',z0),parts.get('kl_standing',z0),
            parts.get('clip_frac_fallen',z0),parts.get('clip_frac_standing',z0),kl_control)
    def epoch_step(carry,_):
        return jax.lax.scan(mb_step,carry,perm)
    (params,ppo_opt),hist=jax.lax.scan(epoch_step,(params,ppo_opt),None,length=epochs)
    loss,surr,val,ent,priv,kl,pcoef,gnorm,lrs,cfrac,kl_f,kl_s,cf_f,cf_s,kl_ctrl=hist
    metrics=dict(
        loss=jp.mean(loss),surrogate=jp.mean(surr),value=jp.mean(val),entropy=jp.mean(ent),
        priv=jp.mean(priv),priv_coef=jp.mean(pcoef),kl_mean=jp.mean(kl),kl_max=jp.max(kl),
        grad_norm_mean=jp.mean(gnorm),grad_norm_max=jp.max(gnorm),
        lr_before=lr_before,lr_after=ppo_opt['lr'],updates=jp.asarray(epochs*minibatches,jp.int32))
    if has_strata:
        metrics.update(clip_frac=jp.mean(cfrac),kl_fallen=jp.mean(kl_f),kl_standing=jp.mean(kl_s),
            clip_frac_fallen=jp.mean(cf_f),clip_frac_standing=jp.mean(cf_s))
    if stratum_kl_control:
        metrics.update(kl_control_mean=jp.mean(kl_ctrl),kl_control_max=jp.max(kl_ctrl),
            kl_fallen_max=jp.max(kl_f),kl_standing_max=jp.max(kl_s),
            kl_control_above_2target_frac=jp.mean((kl_ctrl>2.*desired_kl).astype(jp.float32)),
            lr_min_observed=jp.min(lrs),lr_max_observed=jp.max(lrs))
    return params,ppo_opt,counter+jp.asarray(1,jp.int32),metrics


def humanup_m1_dagger_update(jax,jp,params,hist_opt,flat_batch,key,counter,*,
        epochs=HUMANUP_M1_PPO_EPOCHS,minibatches=HUMANUP_M1_PPO_MINIBATCHES,
        microbatches=HUMANUP_M1_PPO_MICROBATCHES,max_grad_norm=HUMANUP_M1_PPO_MAX_GRAD_NORM,
        prior_head=None):
    """Exact upstream PPORMA.update_dagger(): 5 epochs x 4 minibatches, history encoder only,
    fixed initial LR, counter += 1 once per DAgger iteration.
    """
    n=flat_batch['obs'].shape[0]
    if n%(minibatches*microbatches)!=0:raise ValueError('M1_DAGGER_BATCH_DIV')
    perm=jax.random.permutation(key,n).reshape(minibatches,-1)
    def mb_step(carry,idx):
        p,opt=carry
        kw=dict(mode='history',microbatches=microbatches)
        if prior_head is not None:kw['prior_head']=prior_head
        loss,parts,grads=humanup_m1_rma_minibatch_grad(jax,jp,p,flat_batch,idx,counter,**kw)
        p2,opt2,gnorm=humanup_m1_adam_step(
            jax,jp,p,grads,opt,HUMANUP_M1_HIST_GROUPS,max_grad_norm=max_grad_norm)
        return (p2,opt2),(loss,gnorm)
    def epoch_step(carry,_):
        return jax.lax.scan(mb_step,carry,perm)
    (params,hist_opt),hist=jax.lax.scan(epoch_step,(params,hist_opt),None,length=epochs)
    loss,gnorm=hist
    metrics=dict(hist_loss=jp.mean(loss),hist_grad_norm_mean=jp.mean(gnorm),
        hist_grad_norm_max=jp.max(gnorm),lr=hist_opt['lr'],
        updates=jp.asarray(epochs*minibatches,jp.int32))
    return params,hist_opt,counter+jp.asarray(1,jp.int32),metrics


def humanup_m1_merge_two_templates(jax,jp,fallen_tpl,standing_tpl,delivered,done_mask,stand_mask):
    """Lane-local reset merging two canonical single-lane templates (fallen/standing)
    into `delivered` strictly on `done_mask` lanes. Survivors remain bit-exact.
    """
    n=done_mask.shape[0]
    def merge(f,s,d):
        if d.ndim and d.shape[0]==n:
            sh=(n,)+(1,)*(d.ndim-1)
            tpl=jp.where(stand_mask.reshape(sh),jp.broadcast_to(s[None],d.shape),
                         jp.broadcast_to(f[None],d.shape))
            return jp.where(done_mask.reshape(sh),tpl,d)
        return d
    return jax.tree_util.tree_map(merge,fallen_tpl,standing_tpl,delivered)


def humanup_m1_reconstruct_obs_from_saved_history(saved_new_history,ticks,m1_index,
        fallen_reset_proprio,standing_reset_proprio,*,saved_oldest_old_history=None):
    """Reconstruct post-step 868D source observation from saved post-update FIFO (`m1_history`)
    according to exact `terrain_recovery.humanup_m1_observation` (L2373-2392):
      obs = clip([proprio(t), zeros(54), old_history(t).reshape(-1)], -100, 100)
      saved_new(t) = broadcast(proprio(t), (10,74)) if t <= 1 else concat(old_history(t)[1:], proprio(t))
    Exactness by tick:
      - tick == 0 (reset): old_history == zeros(10, 74) -> 100% BIT-EXACT.
      - tick == 1: old_history == broadcast(reset_proprio[m1_index], (10, 74)) -> 100% BIT-EXACT.
      - tick in 2..10: saved_new[0] is still p_1 (duplicated at tick 1), so
        old_history == [saved_new[0], saved_new[0], saved_new[1], ..., saved_new[8]] -> 100% BIT-EXACT.
      - tick >= 11: old_history[1:] == saved_new[:-1] (666D exact). For oldest 74D frame old_history[0]:
        * If `saved_oldest_old_history` (N, 74) is provided (lossless future CPs), 100% BIT-EXACT.
        * Otherwise (old U4 snapshot without obs_oldest_old_history), approximates oldest 74D frame by
          saved_new[:, 0, :] and explicitly reports `n_approx_oldest_74d_lanes > 0` and
          `old_history_frame_reconstructed = True`.
    """
    import numpy as np
    hist=np.asarray(saved_new_history,dtype=np.float32)
    t_arr=np.asarray(ticks,dtype=np.int32)
    idx_arr=np.asarray(m1_index,dtype=np.int32)
    fp=np.asarray(fallen_reset_proprio,dtype=np.float32)
    sp=np.asarray(standing_reset_proprio,dtype=np.float32)
    if hist.ndim!=3 or hist.shape[1:]!=(10,74) or t_arr.shape!=(hist.shape[0],) or idx_arr.shape!=(hist.shape[0],):
        raise ValueError('M1_OBS_RECONSTRUCT_ABI')
    if fp.shape!=(74,) or sp.shape!=(74,):raise ValueError('M1_OBS_RECONSTRUCT_PROPRIO_ABI')
    n=hist.shape[0]
    cur_proprio=hist[:,9,:]
    m_t0=(t_arr==0);m_t1=(t_arr==1);m_t2_10=(t_arr>=2)&(t_arr<=10);m_t11=(t_arr>=11)
    old_hist=np.zeros((n,10,74),dtype=np.float32)
    # tick == 1: 10 copies of canonical reset proprio matching m1_index (<4 fallen, 4 standing)
    rst_p=np.where((idx_arr==4)[:,None],sp[None,:],fp[None,:])
    old_hist=np.where(m_t1[:,None,None],np.broadcast_to(rst_p[:,None,:],(n,10,74)),old_hist)
    # tick >= 2: frames 1..9 are ALWAYS saved_new[:, 0..8, :]!
    shift_hist=np.concatenate([hist[:,0:1,:],hist[:,:-1,:]],axis=1)
    used_saved_oldest=saved_oldest_old_history is not None
    if used_saved_oldest:
        old0=np.asarray(saved_oldest_old_history,dtype=np.float32)
        if old0.shape!=(n,74):raise ValueError('M1_OBS_RECONSTRUCT_OLDEST_ABI')
        old_hist=np.where(m_t1[:,None,None],np.broadcast_to(old0[:,None,:],(n,10,74)),old_hist)
        exact_t11_hist=np.concatenate([old0[:,None,:],hist[:,:-1,:]],axis=1)
        old_hist=np.where(m_t2_10[:,None,None],shift_hist,old_hist)
        old_hist=np.where(m_t11[:,None,None],exact_t11_hist,old_hist)
    else:
        old_hist=np.where((m_t2_10|m_t11)[:,None,None],shift_hist,old_hist)
    obs=np.concatenate([cur_proprio,np.zeros((n,54),dtype=np.float32),old_hist.reshape(n,740)],axis=-1)
    obs=np.clip(obs,-100.,100.).astype(np.float32)
    n_t0=int(np.sum(m_t0));n_t1=int(np.sum(m_t1));n_t2_10=int(np.sum(m_t2_10));n_t11=int(np.sum(m_t11))
    n_approx=(0 if used_saved_oldest else n_t11)
    audit=dict(
        n_total=int(n),n_tick0=n_t0,n_tick1=n_t1,n_tick2_10=n_t2_10,n_tick11p=n_t11,
        n_exact_lanes=int(n-n_approx),n_approx_oldest_74d_lanes=int(n_approx),
        used_saved_oldest_old_history=bool(used_saved_oldest),
        old_history_frame_reconstructed=bool(n_approx>0),
        first_control_only_missing_history_limitation=(
            'NONE_EXACT_OLDEST_FRAME_SAVED' if used_saved_oldest
            else 'OLDEST_74D_FRAME_APPROXIMATED_BY_NEWEST_RETAINED_FRAME_FOR_TICK_GE_11_FIRST_CONTROL_ONLY'))
    return obs,audit


def humanup_m1_hf5_row_conservation_check(jp,*,substeps,tech_b,gross_b,phys_b,src_b,fatal_b,
        done_b,timeout_b,ord_b,emg_b,gross_self_b,reward,raw_rew_dict=None,wgt_rew_dict=None,
        hf5_self_shadow_only=True,active_mask=None,transfer_witness=None,transfer_regularization=None,
        hf5_prone_stage1=False):
    """Shared per-row HF5 PPO control/reward conservation guard (collector & evaluator).
    Enforces exact native HF5 step semantics (terrain_runtime.py L5427-5470):
      - substeps in [1, 20]; Cat A tech_b fails closed.
      - On non-tech active rows:
        * ord_b iff (~gross_b) & (substeps == 20) (ordinary reward ONLY on full20 non-gross)
        * emg_b iff gross_b (INCLUDING legitimate gross emergency occurring at substep 20!)
        * ~(ord_b & emg_b) (mutually exclusive)
        * partial (substeps < 20) implies gross_b
        * gross_b implies phys_b & fatal_b & done_b; phys_b == (gross_b | tech_b)
        * src_b implies ord_b & (substeps == 20) & fatal_b & done_b
        * timeout_b implies ord_b & (substeps == 20) & (~fatal_b)
        * no stray gross_self_b when hf5_self_shadow_only=True
        * emg_b reward == -10.0 (1e-4) with zero raw/weighted 24-term ordinary rewards (1e-5)
        * ord_b reward == sum(weighted source terms and opt-in deltas) within (1e-4 + 1e-5*|sum|)
    Returns (row_ok: bool[N], violations: dict[name -> bool[N]]).
    """
    nt=~tech_b
    full20=(substeps==20)
    emg_val=jp.asarray(HUMANUP_M1_S1_HF5_EMERGENCY_PENALTY,jp.float32)
    rew_f=reward.astype(jp.float32)
    emg_rew_bad=nt&emg_b&(jp.abs(rew_f-emg_val)>1e-4)
    cat_a_sem_bad=tech_b&(ord_b|emg_b|(~phys_b)|(~fatal_b)|(~done_b)|timeout_b|(jp.abs(rew_f)>1e-5))
    if (raw_rew_dict is not None) and (wgt_rew_dict is not None) and len(wgt_rew_dict)>0:
        wgt_vals=[v.astype(jp.float32) for v in wgt_rew_dict.values()]
        raw_vals=[v.astype(jp.float32) for v in raw_rew_dict.values()]
        wgt_sum=sum(wgt_vals)
        wgt_abs=sum(jp.abs(v) for v in wgt_vals)
        raw_abs=sum(jp.abs(v) for v in raw_vals)
        emg_rew_bad=emg_rew_bad|(nt&emg_b&((raw_abs>1e-5)|(wgt_abs>1e-5)))
        cat_a_sem_bad=cat_a_sem_bad|(tech_b&((raw_abs>1e-5)|(wgt_abs>1e-5)))
        ord_rew_bad=nt&ord_b&(jp.abs(rew_f-wgt_sum)>(1e-4+1e-5*jp.abs(wgt_sum)))
        rew_val_bad=emg_rew_bad|ord_rew_bad
        if HUMANUP_M1_HF5_WHOLE_BODY_TERMS[0] in wgt_rew_dict:
            d0,d1=(wgt_rew_dict[k] for k in HUMANUP_M1_HF5_WHOLE_BODY_TERMS)
            rew_val_bad=rew_val_bad|(~jp.isfinite(d0))|(~jp.isfinite(d1))|(d0>0.)|(d1<0.)|((src_b|(~ord_b))&((d0!=0.)|(d1!=0.)))
        if HUMANUP_M1_HF5_TRANSFER_TERMS[0] in wgt_rew_dict:
            if transfer_witness is None or transfer_regularization is None:
                raise ValueError('M1_HF5_SUPPORT_TRANSFER_WITNESS_REQUIRED')
            tw=transfer_witness
            ordinary=ord_b&~src_b&~gross_b&~tech_b
            base={k:wgt_rew_dict[k] for k in tr.HUMANUP_M1_WEIGHTS}
            old,old_w=humanup_m1_hf5_whole_body_reward(
                jp,sum(base.values()),base,tw['root_height'],tw['head'][...,1],tw['up'],~ordinary)
            _,expected,_=humanup_m1_hf5_support_transfer_reward(
                jp,old,old_w,tw['root_height'],tw['head'][...,1],tw['up'],
                tw['foot_load'],tw['other_load'],tw['bw'],transfer_regularization,ordinary,
                protect_bilateral=True,com_z=tw['com_z'] if HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0] in wgt_rew_dict else None)
            for name in HUMANUP_M1_HF5_WHOLE_BODY_TERMS+HUMANUP_M1_HF5_TRANSFER_TERMS+(
                    HUMANUP_M1_HF5_COORD_HEIGHT_TERMS if HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0] in wgt_rew_dict else ()):
                v=wgt_rew_dict[name]
                rew_val_bad=rew_val_bad|~jp.isfinite(v)|(jp.abs(v-expected[name])>2e-5)
            if HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS[0] in wgt_rew_dict:
                v_llp=wgt_rew_dict[HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS[0]]
                rew_val_bad=(rew_val_bad|(~jp.isfinite(v_llp))
                             |((~ordinary)&(v_llp!=0.))
                             |(ordinary&((v_llp<-(HUMANUP_M1_HF5_LLP_CLIP+0.0201))|(v_llp>(HUMANUP_M1_HF5_LLP_CLIP+1e-4)))))
        ordinary_any=ord_b&~src_b&~gross_b&~tech_b
        if ((HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0] in wgt_rew_dict)
                or (HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0] in wgt_rew_dict)):
            base_any={k:wgt_rew_dict[k] for k in tr.HUMANUP_M1_WEIGHTS}
            if HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0] in wgt_rew_dict:
                v_ns=wgt_rew_dict[HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0]]
                exp_ns=humanup_m1_hf5_stage1_nosym_delta(jp,base_any,ordinary_any)
                rew_val_bad=(rew_val_bad|(~jp.isfinite(v_ns))
                             |((~ordinary_any)&(v_ns!=0.))
                             |(ordinary_any&(jp.abs(v_ns-exp_ns)>2e-5)))
            if HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0] in wgt_rew_dict:
                if transfer_witness is None or transfer_regularization is None:
                    raise ValueError('M1_HF5_STAGE1_LIFTOFF_WITNESS_REQUIRED')
                v_lg=wgt_rew_dict[HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0]]
                v_cp=wgt_rew_dict[HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[1]]
                if hf5_prone_stage1:
                    exp_lg=humanup_m1_hf5_prone_stage1_liftoff_gate_delta(
                        jp,base_any,transfer_witness['root_height'],transfer_witness['com_z'],
                        transfer_witness['head'][...,1],transfer_witness['up'],
                        transfer_witness['foot_load'],transfer_witness['other_load'],
                        transfer_regularization,ordinary_any,
                        grav_x=transfer_witness['gravity'][...,0],
                        root_speed=transfer_witness['root_speed'],
                        base_angular=transfer_witness['base_angular'])
                else:
                    exp_lg=humanup_m1_hf5_stage1_liftoff_gate_delta(
                        jp,base_any,transfer_witness['root_height'],transfer_witness['com_z'],
                        transfer_witness['head'][...,1],transfer_witness['up'],
                        transfer_witness['foot_load'],transfer_witness['other_load'],
                        transfer_regularization,ordinary_any)
                rew_val_bad=(rew_val_bad|(~jp.isfinite(v_lg))|(~jp.isfinite(v_cp))
                             |((~ordinary_any)&((v_lg!=0.)|(v_cp!=0.)))
                             |(ordinary_any&(jp.abs(v_lg-exp_lg)>2e-5))
                             |(ordinary_any&((v_cp<-(HUMANUP_M1_HF5_LLP_CLIP+0.0201))|(v_cp>(HUMANUP_M1_HF5_LLP_CLIP+1e-4)))))
        if HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0] in wgt_rew_dict:
            v_s2=wgt_rew_dict[HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0]]
            rew_val_bad=rew_val_bad|(~jp.isfinite(v_s2))|((~ordinary_any)&(v_s2!=0.))
    else:
        rew_val_bad=emg_rew_bad
    viol=dict(
        substep_range_bad=(substeps<1)|(substeps>20),
        cat_a_tech_fault=tech_b,
        cat_a_semantics_bad=cat_a_sem_bad,
        ord_iff_full20_nogross_bad=nt&(ord_b!=((~gross_b)&full20)),
        emg_iff_gross_bad=nt&(emg_b!=gross_b),
        ord_emg_mut_excl_bad=nt&(ord_b&emg_b),
        partial_without_gross_bad=nt&((substeps<20)&(~gross_b)),
        gross_without_phys_fatal_done_bad=nt&(gross_b&((~phys_b)|(~fatal_b)|(~done_b))),
        phys_mismatch_gross_or_tech_bad=(phys_b!=(gross_b|tech_b)),
        src_fault_semantics_bad=nt&(src_b&((~ord_b)|(~full20)|(~fatal_b)|(~done_b))),
        timeout_semantics_bad=nt&(timeout_b&((~ord_b)|(~full20)|fatal_b)),
        stray_gross_self_bad=(gross_self_b if hf5_self_shadow_only else jp.zeros_like(gross_b)),
        reward_value_conservation_bad=rew_val_bad)
    if active_mask is not None:
        viol={k:(active_mask&v) for k,v in viol.items()}
    any_bad=jp.zeros_like(tech_b)
    for v in viol.values():any_bad=any_bad|v
    return (~any_bad),viol


def humanup_m1_production_collector(jax,jp,task,fallen_tpl,standing_tpl,anchor,gates,*,
        num_envs=HUMANUP_M1_PPO_ENVS,rollout_len=HUMANUP_M1_PPO_ROLLOUT,decoupled=False,
        p3_arm=None,limits=None,prior_head=None,direct_gaussian=False,stage1_hf5=False,
        freeze_normalizer=False,return_hf5_lane_trace=False,hf5_self_shadow_only=False,
        continuous_hf5_monitor=False,hf5_prone_stage1=False):
    """Build one JIT-scanned continuous collector for 8192x32 PPORMA.
    No blanket unroll-boundary reset; per-lane reset on done only; no duplicate raw_obs storage;
    stratum-split streaming telemetry and fail-closed technical fault detection.
    Supports P1 (default), P2 (decoupled=True), legacy P3 (p3_arm in ('B','C')),
    corrected P3 B-direct (p3_arm=='B', prior_head!=None), and HF5 source-direct Gaussian
    (direct_gaussian=True, stage1_hf5=True; NO anchor/prior/residual/conditioning).
    """
    if direct_gaussian:
        if decoupled or (p3_arm is not None) or (prior_head is not None):
            raise ValueError('M1_HF5_DIRECT_GAUSSIAN_CONFLICTS_WITH_CONDITIONING')
    if stage1_hf5 and not direct_gaussian:
        raise ValueError('M1_HF5_COLLECTOR_REQUIRES_DIRECT_GAUSSIAN')
    if hf5_self_shadow_only and not (stage1_hf5 and direct_gaussian):
        raise ValueError('M1_HF5_SELF_SHADOW_COLLECTOR_REQUIRES_HF5')
    if continuous_hf5_monitor and not hf5_self_shadow_only:
        raise ValueError('M1_HF5_CONTINUOUS_MONITOR_REQUIRES_SELF_SHADOW')
    if p3_arm is not None and p3_arm not in ('B','C'):raise ValueError(f'M1_P3_ARM:{p3_arm}')
    if prior_head is not None and p3_arm!='B':raise ValueError('M1_P3_PRIOR_HEAD_REQUIRES_B')
    if p3_arm is not None and prior_head is None and limits is None:raise ValueError('M1_P3_LIMITS_REQUIRED')
    anchor_a=(jp.zeros((23,),jp.float32) if direct_gaussian else jp.asarray(anchor,jp.float32))
    lane_ids=jp.arange(num_envs,dtype=jp.int32)
    force_cap=jp.asarray(gates['force_nm'],jp.float32)
    joint_cap=jp.asarray(gates['joint_rad'],jp.float32)
    pen_cap=jp.asarray(-gates['contact_penetration_m'],jp.float32)
    guard_cap=jp.asarray(gates['forbidden_gap_m'],jp.float32)
    has_cap_vec='cap_vec' in gates
    cap_vec=jp.asarray(gates['cap_vec'],jp.float32) if has_cap_vec else None
    rich_telem=bool(decoupled or (p3_arm is not None) or direct_gaussian or stage1_hf5)
    if p3_arm is not None and prior_head is None:
        lo_b,hi_b,lo_in,hi_in,_=humanup_m1_p3_bounds(jp,limits)
    else:
        lo_b=hi_b=lo_in=hi_in=None
    def _collect(cstate,params,use_history,f_std_scale,s_std_scale):
        def step_fn(carry,_):
            env_s,obs_n,nm,nv,nc,reg_scale,term_h,ctrl_cnt,ep_ticks,bilat_run,key,ep1_tr,step_t,u_tr,tech_buf,frt_buf,prov_buf=carry
            raw_obs=env_s.obs
            pre_index=env_s.info['m1_index']
            pre_fallen=pre_index<4
            pre_stand=~pre_fallen
            if prior_head is not None:
                s_mean,old_out,value,_,_=humanup_m1_rma_apply_prior(jax,jp,params,obs_n,use_history,prior_head)
            else:
                s_mean,value,_,_=humanup_m1_rma_apply_flag(jax,jp,params,obs_n,use_history)
                old_out=None
            key,k_act,k_rst=jax.random.split(key,3)
            eps=jax.random.normal(k_act,s_mean.shape,dtype=jp.float32)
            if direct_gaussian:
                # HF5 source-direct Gaussian: raw_action = mean + std * eps, NO anchor/prior/conditioning;
                # logp scored strictly on sampled RAW action (simulator clips [-10,10] internally).
                b_cond=None
                alpha_m=jp.ones((num_envs,1),jp.float32)
                alpha_s=jp.ones((num_envs,1),jp.float32)
                mean=s_mean
                std=jp.broadcast_to(params['std'],mean.shape)
                z_sample=mean+std*eps
                logp,_=humanup_m1_gaussian(jp,mean,std,z_sample)
                a_env=z_sample
                act_spread_lane=jp.sqrt(jp.mean((a_env-mean)**2,axis=-1))
            elif prior_head is not None:
                b_cond,c_ctr,alpha_s=humanup_m1_p3_prior_condition(jp,raw_obs,anchor_a)
                alpha_m=jp.ones_like(alpha_s)
                mean=(1.-b_cond)*.1*old_out+s_mean
                std=alpha_s*jp.broadcast_to(params['std'],mean.shape)
                z_sample=mean+std*eps
                logp,_=humanup_m1_gaussian(jp,mean,std,z_sample)
                a_env=c_ctr+z_sample
                act_spread_lane=jp.sqrt(jp.mean((a_env-c_ctr)**2,axis=-1))
            elif p3_arm is not None:
                b_cond=None
                c_ctr,alpha_s=humanup_m1_p3_condition(jp,raw_obs,anchor_a,lo_in,hi_in)
                alpha_m=jp.ones_like(alpha_s)
                mean=s_mean
                std=alpha_s*jp.broadcast_to(params['std'],mean.shape)
                z_sample=mean+std*eps
                logp,_=humanup_m1_gaussian(jp,mean,std,z_sample)
                a_env=humanup_m1_p3_transform(jp,z_sample,c_ctr,lo_b,hi_b,arm=p3_arm)
                act_spread_lane=jp.sqrt(jp.mean((a_env-c_ctr)**2,axis=-1))
            else:
                b_cond=None
                if decoupled:
                    bias,alpha_m,alpha_s=humanup_m1_condition_decoupled(jp,raw_obs,anchor_a,f_std_scale,s_std_scale)
                else:
                    bias,alpha_m=humanup_m1_condition(jp,raw_obs,anchor_a)
                    alpha_s=alpha_m
                mean=bias+alpha_m*s_mean
                std=alpha_s*jp.broadcast_to(params['std'],mean.shape)
                z_sample=mean+std*eps
                logp,_=humanup_m1_gaussian(jp,mean,std,z_sample)
                a_env=z_sample
                act_spread_lane=jp.sqrt(jp.mean((a_env-mean)**2,axis=-1))
            env_in=env_s.replace(info={**env_s.info,'m1_regularization':jp.full((num_envs,),reg_scale,jp.float32)})
            delivered=task.step(env_in,a_env)
            w=delivered.info['m1_witness']
            substeps=delivered.info['m1_substeps']
            done_b=delivered.done!=0
            timeout_b=delivered.info['truncation']!=0
            phys_b=delivered.info['m1_physical_fault']
            src_b=delivered.info['m1_source_fault']
            fatal_b=phys_b|src_b
            chatter=delivered.info['m1_chatter_peak']
            next_ticks=ep_ticks+1
            geometric=(w['joint_excess']>joint_cap)|(w['ground_gap']<pen_cap)|(w['guard_gap']<guard_cap)
            envelope=(w['root_speed']>2.5)|(w['root_height']<0.)|(w['root_height']>1.2)
            witnessed=geometric|envelope
            finite=(jp.all(jp.isfinite(delivered.obs))&jp.all(jp.isfinite(delivered.reward))&
                jp.all(jp.isfinite(delivered.data.qpos))&jp.all(jp.isfinite(delivered.data.qvel))&
                jp.all(jp.isfinite(z_sample))&jp.all(jp.isfinite(a_env))&
                jp.all(jp.isfinite(logp))&jp.all(jp.isfinite(value)))
            clock_ok=(jp.all(delivered.info['steps']==next_ticks)&
                jp.all(delivered.info['m1_tick']==next_ticks)&
                jp.all(timeout_b==((next_ticks==HUMANUP_M1_TIMEOUT)&~fatal_b)))
            if stage1_hf5:
                # HF5 Category A technical guard ONLY: never treat Category D shadows (>3mm ground/self,
                # 0.25mrad joint, chatter>=8) or Category C full20 source termination as technical failure;
                # enforce strict full20 reward invariant, emergency mutual exclusion, and A/B/C accounting.
                tech_env_b=delivered.info['m1_tech_fault']
                gross_b=delivered.info['m1_gross_fault']
                ord_rew_b=delivered.info['m1_ordinary_reward_called']
                emg_pen_b=delivered.info['m1_emergency_penalty_applied']
                rew_terms_fin=(jp.all(jp.stack([jp.all(jp.isfinite(v)) for v in delivered.info['m1_weighted_reward'].values()]))
                    &jp.all(jp.stack([jp.all(jp.isfinite(v)) for v in delivered.info['m1_raw_reward'].values()])))
                technical=(~finite|~rew_terms_fin|~clock_ok|jp.any(tech_env_b)|
                    ~jp.all(w['valid'])|jp.any(w['unknown']>0)|~jp.all(w['no_external'])|
                    jp.any(w['force_excess']>force_cap)|jp.any(w['command_excess']>force_cap)|
                    jp.any((substeps<1)|(substeps>20))|jp.any((substeps<20)&~phys_b)|
                    jp.any(ord_rew_b&(substeps!=20))|jp.any(ord_rew_b&emg_pen_b)|
                    jp.any(src_b&(substeps!=20))|
                    jp.any(phys_b&(~gross_b)&(~tech_env_b))|jp.any((gross_b|tech_env_b)&~phys_b)|
                    jp.any(emg_pen_b&(~gross_b))|jp.any(gross_b&(~emg_pen_b))|
                    jp.any(fatal_b&~done_b)|jp.any(fatal_b&timeout_b))
                if continuous_hf5_monitor:
                    row_ok_hf5,row_viol_hf5=humanup_m1_hf5_row_conservation_check(
                        jp,substeps=substeps,tech_b=tech_env_b,gross_b=gross_b,phys_b=phys_b,
                        src_b=src_b,fatal_b=fatal_b,done_b=done_b,timeout_b=timeout_b,
                        ord_b=ord_rew_b,emg_b=emg_pen_b,
                        gross_self_b=delivered.info['m1_gross_self_fault'],
                        reward=delivered.reward,
                        raw_rew_dict=delivered.info['m1_raw_reward'],
                        wgt_rew_dict=delivered.info['m1_weighted_reward'],
                        transfer_witness=w,transfer_regularization=delivered.info.get('m1_regularization'),
                        hf5_self_shadow_only=bool(hf5_self_shadow_only),
                        hf5_prone_stage1=bool(hf5_prone_stage1))
                    technical=technical|(~jp.all(row_ok_hf5))
                    # Per-lane collector tech bits (captured BEFORE AutoReset!)
                    lane_rew_fin=(jp.all(jp.stack([jp.isfinite(v) for v in delivered.info['m1_weighted_reward'].values()],axis=0),axis=0)
                        &jp.all(jp.stack([jp.isfinite(v) for v in delivered.info['m1_raw_reward'].values()],axis=0),axis=0))
                    lane_fin=(jp.all(jp.isfinite(delivered.obs),axis=-1)&jp.isfinite(delivered.reward)&lane_rew_fin
                        &jp.all(jp.isfinite(delivered.data.qpos),axis=-1)&jp.all(jp.isfinite(delivered.data.qvel),axis=-1)
                        &jp.all(jp.isfinite(z_sample),axis=-1)&jp.all(jp.isfinite(a_env),axis=-1)
                        &jp.isfinite(logp)&jp.isfinite(value))
                    lane_clk=((delivered.info['steps']==next_ticks)&(delivered.info['m1_tick']==next_ticks)
                        &(timeout_b==((next_ticks==HUMANUP_M1_TIMEOUT)&~fatal_b)))
                    lane_wit_bad=((~w['valid'])|(w['unknown']>0)|(~w['no_external'])
                        |(w['force_excess']>force_cap)|(w['command_excess']>force_cap))
                    lane_row_non_a=jp.zeros((num_envs,),bool)
                    for rk,rv_l in row_viol_hf5.items():
                        if rk!='cat_a_tech_fault':lane_row_non_a=lane_row_non_a|rv_l
                    col_tech_bits_l=(
                        tech_env_b.astype(jp.int32)
                        |((~lane_fin).astype(jp.int32)<<1)
                        |((~lane_clk).astype(jp.int32)<<2)
                        |(lane_wit_bad.astype(jp.int32)<<3)
                        |(lane_row_non_a.astype(jp.int32)<<4))
                    # Every collector witness bit participates in the same pre-SGD fail-closed guard.
                    # In particular raw (even zero-weight) nonfinite reward terms must not be trained on.
                    technical=technical|jp.any(col_tech_bits_l!=0)
                    # Compact pre-reset witness capture (up to K=8 offending rows/unroll, up to 4/ctrl)
                    _K=8;_k_ids=jp.arange(_K,dtype=jp.int32)
                    _rem=(col_tech_bits_l!=0)
                    _tb_cur=dict(tech_buf)
                    _env_tbits=delivered.info.get('m1_tech_cause_bits',jp.zeros((num_envs,),jp.int32))
                    _env_fsub=delivered.info.get('m1_first_tech_substep',jp.zeros((num_envs,),jp.int32))
                    _tw_d=delivered.info.get('m1_hf5_tech')
                    _z_i=jp.zeros((num_envs,),jp.int32);_m1_i=jp.full((num_envs,),-1,jp.int32)
                    _z_f=jp.zeros((num_envs,),jp.float32);_z_b=jp.zeros((num_envs,),bool)
                    def _tw_get(k,default):return (_tw_d[k] if (_tw_d is not None and k in _tw_d) else default)
                    for _ in range(4):
                        _has=jp.any(_rem)&(_tb_cur['count']<_K)
                        _li=jp.argmax(_rem).astype(jp.int32)
                        _sm=(_k_ids==_tb_cur['count'])&_has
                        def _put(arr,val):
                            return jp.where(_sm.reshape((_K,)+(1,)*(arr.ndim-1)),val[None],arr)
                        _tb_cur['valid']=_put(_tb_cur['valid'],jp.asarray(True))
                        _tb_cur['global_ctrl']=_put(_tb_cur['global_ctrl'],ctrl_cnt.astype(jp.int32))
                        _tb_cur['local_ctrl']=_put(_tb_cur['local_ctrl'],step_t.astype(jp.int32))
                        _tb_cur['lane_id']=_put(_tb_cur['lane_id'],_li)
                        _tb_cur['m1_index']=_put(_tb_cur['m1_index'],pre_index[_li].astype(jp.int32))
                        _tb_cur['ep_tick']=_put(_tb_cur['ep_tick'],next_ticks[_li].astype(jp.int32))
                        _tb_cur['substeps']=_put(_tb_cur['substeps'],substeps[_li].astype(jp.int32))
                        _tb_cur['first_tech_substep']=_put(_tb_cur['first_tech_substep'],_env_fsub[_li].astype(jp.int32))
                        _tb_cur['env_accum_bits']=_put(_tb_cur['env_accum_bits'],_env_tbits[_li].astype(jp.int32))
                        _tb_cur['env_first_bits']=_put(_tb_cur['env_first_bits'],_tw_get('first_tech_bits',_env_tbits)[_li].astype(jp.int32))
                        _tb_cur['col_tech_bits']=_put(_tb_cur['col_tech_bits'],col_tech_bits_l[_li].astype(jp.int32))
                        _tb_cur['boundary_code']=_put(_tb_cur['boundary_code'],_tw_get('boundary_code',_z_i)[_li].astype(jp.int32))
                        _tb_cur['nf_mask']=_put(_tb_cur['nf_mask'],_tw_get('nf_mask',_z_i)[_li].astype(jp.int32))
                        _tb_cur['done']=_put(_tb_cur['done'],done_b[_li])
                        _tb_cur['fatal']=_put(_tb_cur['fatal'],fatal_b[_li])
                        _tb_cur['source_fault']=_put(_tb_cur['source_fault'],src_b[_li])
                        _tb_cur['timeout']=_put(_tb_cur['timeout'],timeout_b[_li])
                        _tb_cur['reward']=_put(_tb_cur['reward'],delivered.reward[_li].astype(jp.float32))
                        _tb_cur['pre_qpos']=_put(_tb_cur['pre_qpos'],env_s.data.qpos[_li].astype(jp.float32))
                        _tb_cur['pre_qvel']=_put(_tb_cur['pre_qvel'],env_s.data.qvel[_li].astype(jp.float32))
                        _tb_cur['pre_ctrl']=_put(_tb_cur['pre_ctrl'],env_s.data.ctrl[_li].astype(jp.float32))
                        _tb_cur['raw_action']=_put(_tb_cur['raw_action'],a_env[_li].astype(jp.float32))
                        _tb_cur['clipped_action']=_put(_tb_cur['clipped_action'],delivered.info['m1_clipped'][_li].astype(jp.float32))
                        _tb_cur['target']=_put(_tb_cur['target'],delivered.info['m1_target'][_li].astype(jp.float32))
                        _tb_cur['torque']=_put(_tb_cur['torque'],delivered.info['m1_last_torque'][_li].astype(jp.float32))
                        _tb_cur['end_qpos']=_put(_tb_cur['end_qpos'],delivered.data.qpos[_li].astype(jp.float32))
                        _tb_cur['end_qvel']=_put(_tb_cur['end_qvel'],delivered.data.qvel[_li].astype(jp.float32))
                        _tb_cur['end_time']=_put(_tb_cur['end_time'],delivered.data.time[_li].astype(jp.float32))
                        for k_i in ('c_idx','c_geom0','c_geom1','c_cat','c_lf0_cls','c_efc_addr','c_efc_dim','c_efc_type','c_row_idx','c_row_type','udg_kind','udg_idx','frc_joint','cmd_joint'):
                            _def_v=(_z_i if k_i in ('c_cat','udg_kind') else _m1_i)
                            _tb_cur[k_i]=_put(_tb_cur[k_i],_tw_get(k_i,_def_v)[_li].astype(jp.int32))
                        for k_f in ('c_dist','c_im','c_normal','c_rel_vn','c_row_mean_vn','c_res_min','c_res_max_abs','c_row_force','c_row_aref','c_row_r','c_row_s','c_row_tau','udg_gap','frc_excess','cmd_excess'):
                            _tb_cur[k_f]=_put(_tb_cur[k_f],_tw_get(k_f,_z_f)[_li].astype(jp.float32))
                        for k_v in ('c_row_J','c_qacc'):
                            _def_vec=jp.zeros((num_envs,int(env_s.data.qvel.shape[-1])),jp.float32)
                            _tb_cur[k_v]=_put(_tb_cur[k_v],_tw_get(k_v,_def_vec)[_li].astype(jp.float32))
                        for k_b in ('c_active','c_loaded','c_cert_sep','c_cert_app','c_row_ok','c_overlap','c_invalid','c_unknown'):
                            _tb_cur[k_b]=_put(_tb_cur[k_b],_tw_get(k_b,_z_b)[_li])
                        _tb_cur['count']=_tb_cur['count']+_has.astype(jp.int32)
                        _rem=_rem&(lane_ids!=_li)
                    tech_buf2=_tb_cur
                    if isinstance(frt_buf,dict) and 'm1_floor_res_tol_wit' in delivered.info:
                        _fw_d=delivered.info['m1_floor_res_tol_wit']
                        _Kf=4;_kf_ids=jp.arange(_Kf,dtype=jp.int32)
                        _fb_cur=dict(frt_buf)
                        for _di in range(2):
                            _rem_f=_fw_d['valid'][:,_di]
                            _cnt_d=_fb_cur['count'][_di]
                            for _ in range(2):
                                _hf=jp.any(_rem_f)&(_cnt_d<_Kf)
                                _lif=jp.argmax(_rem_f).astype(jp.int32)
                                _smf=(_kf_ids==_cnt_d)&_hf
                                def _putf(arr,val):
                                    cur_d=arr[_di]
                                    upd_d=jp.where(_smf.reshape((_Kf,)+(1,)*(cur_d.ndim-1)),val[None],cur_d)
                                    return jp.stack([upd_d,arr[1]] if _di==0 else [arr[0],upd_d],axis=0)
                                _fb_cur['valid']=_putf(_fb_cur['valid'],jp.asarray(True))
                                _fb_cur['global_ctrl']=_putf(_fb_cur['global_ctrl'],ctrl_cnt.astype(jp.int32))
                                _fb_cur['local_ctrl']=_putf(_fb_cur['local_ctrl'],step_t.astype(jp.int32))
                                _fb_cur['lane_id']=_putf(_fb_cur['lane_id'],_lif)
                                _fb_cur['m1_index']=_putf(_fb_cur['m1_index'],pre_index[_lif].astype(jp.int32))
                                for _kf_i in ('substep','c_idx','geom0','geom1','efc_addr','efc_dim','row_idx','row_type'):
                                    _fb_cur[_kf_i]=_putf(_fb_cur[_kf_i],_fw_d[_kf_i][_lif,_di].astype(jp.int32))
                                for _kf_f in ('dist','margin','rel_vn','row_mean_vn','row_force','row_aref','row_r','row_s','row_tau','row_J','qacc'):
                                    _fb_cur[_kf_f]=_putf(_fb_cur[_kf_f],_fw_d[_kf_f][_lif,_di].astype(jp.float32))
                                _cnt_d=_cnt_d+_hf.astype(jp.int32)
                                _rem_f=_rem_f&(lane_ids!=_lif)
                            _fb_cur['count']=jp.stack([_cnt_d,_fb_cur['count'][1]] if _di==0 else [_fb_cur['count'][0],_cnt_d],axis=0)
                        frt_buf2=_fb_cur
                    else:
                        frt_buf2=frt_buf
                    if isinstance(prov_buf,dict) and 'm1_prov_slots' in delivered.info:
                        _ps_d=delivered.info['m1_prov_slots']
                        _pv_cnt_l=delivered.info['m1_prov_count'].astype(jp.int32)
                        _pv_ovf_l=delivered.info['m1_prov_overflow'].astype(bool)
                        _Gcap=HUMANUP_M1_HF5_PROV_GLOBAL_CAP
                        _Mstp=HUMANUP_M1_HF5_PROV_STEP_CAP
                        _Kloc=int(_ps_d['valid'].shape[1])
                        _g_ids=jp.arange(_Gcap,dtype=jp.int32)
                        _pb_cur=dict(prov_buf)
                        _flat_v=_ps_d['valid'].reshape(-1)
                        _n_val_step=jp.sum(_flat_v.astype(jp.int32)).astype(jp.int32)
                        _n_tot_step=jp.sum(_pv_cnt_l).astype(jp.int32)
                        _pb_cur['total_count']=(_pb_cur['total_count']+_n_tot_step).astype(jp.int32)
                        _pb_cur['local_overflow']=_pb_cur['local_overflow']|jp.any(_pv_ovf_l)
                        _pb_cur['step_overflow']=_pb_cur['step_overflow']|(_n_val_step>jp.asarray(_Mstp,jp.int32))
                        _pb_cur['global_overflow']=_pb_cur['global_overflow']|((_pb_cur['captured']+_n_val_step)>jp.asarray(_Gcap,jp.int32))
                        _rem_pv=_flat_v
                        _flat_ids=jp.arange(num_envs*_Kloc,dtype=jp.int32)
                        for _ in range(_Mstp):
                            _hp=jp.any(_rem_pv)&(_pb_cur['captured']<jp.asarray(_Gcap,jp.int32))
                            _fi=jp.argmax(_rem_pv).astype(jp.int32)
                            _li=(_fi//_Kloc).astype(jp.int32);_si=(_fi%_Kloc).astype(jp.int32)
                            _sm=(_g_ids==_pb_cur['captured'])&_hp
                            def _putp(arr,val):
                                return jp.where(_sm.reshape((_Gcap,)+(1,)*(arr.ndim-1)),val[None],arr)
                            _pb_cur['valid']=_putp(_pb_cur['valid'],jp.asarray(True))
                            _pb_cur['global_ctrl']=_putp(_pb_cur['global_ctrl'],ctrl_cnt.astype(jp.int32))
                            _pb_cur['local_ctrl']=_putp(_pb_cur['local_ctrl'],step_t.astype(jp.int32))
                            _pb_cur['lane_id']=_putp(_pb_cur['lane_id'],_li)
                            _pb_cur['m1_index']=_putp(_pb_cur['m1_index'],pre_index[_li].astype(jp.int32))
                            for _kp_i in ('substep','c_idx','cat','geom0','geom1','efc_addr','efc_dim','row_idx','row_type'):
                                _pb_cur[_kp_i]=_putp(_pb_cur[_kp_i],_ps_d[_kp_i][_li,_si].astype(jp.int32))
                            _pb_cur['row_mask']=_putp(_pb_cur['row_mask'],_ps_d['row_mask'][_li,_si].astype(bool))
                            for _kp_f in ('dist','margin','rel_vn','row_mean_vn','normal','row_force','row_aref','row_r','row_s','row_tau','row_J','qacc'):
                                _pb_cur[_kp_f]=_putp(_pb_cur[_kp_f],_ps_d[_kp_f][_li,_si].astype(jp.float32))
                            _pb_cur['captured']=(_pb_cur['captured']+_hp.astype(jp.int32)).astype(jp.int32)
                            _rem_pv=_rem_pv&(_flat_ids!=_fi)
                        prov_buf2=_pb_cur
                    else:
                        prov_buf2=prov_buf
                else:
                    row_viol_hf5=None;col_tech_bits_l=None;tech_buf2=tech_buf;frt_buf2=frt_buf;prov_buf2=prov_buf
            else:
                row_viol_hf5=None;col_tech_bits_l=None;tech_buf2=tech_buf;frt_buf2=frt_buf;prov_buf2=prov_buf
                technical=(~finite|~clock_ok|~jp.all(w['valid'])|jp.any(w['unknown']>0)|
                    ~jp.all(w['no_external'])|jp.any(w['force_excess']>force_cap)|
                    jp.any(w['command_excess']>force_cap)|jp.any(chatter>=tr.HUMANUP_M1_CHATTER_EDGES)|
                    jp.any((substeps<1)|(substeps>20))|jp.any(phys_b&~witnessed)|jp.any(witnessed&~phys_b)|
                    jp.any((substeps<20)&~phys_b)|jp.any(fatal_b&~done_b)|jp.any(fatal_b&timeout_b))
            term_h2=jp.where(done_b,delivered.data.qpos[:,2],term_h)
            ctrl_cnt2=ctrl_cnt+jp.asarray(1,jp.int32)
            reg_scale2,stand_frac=tr.humanup_m1_curriculum(jp,reg_scale,term_h2,ctrl_cnt2)
            fallen_draws=jax.random.randint(k_rst,(num_envs,),0,4,dtype=jp.int32)
            reset_idx=humanup_m1_reset_indices(jp,lane_ids,stand_frac,num_envs,fallen_draws)
            stand_mask=reset_idx==4
            next_env=humanup_m1_merge_two_templates(jax,jp,fallen_tpl,standing_tpl,delivered,done_b,stand_mask)
            next_idx=jp.where(done_b,reset_idx,next_env.info['m1_index'])
            next_env=next_env.replace(info={**next_env.info,'m1_index':next_idx})
            if freeze_normalizer:
                nm2,nv2,nc2=nm,nv,nc
            else:
                nm2,nv2,nc2=tr.humanup_m1_moments(jp,nm,nv,nc,next_env.obs)
            next_obs_n=tr.humanup_m1_normalize(jp,next_env.obs,nm2,nv2)
            if prior_head is not None:
                _,_,next_val,_,_=humanup_m1_rma_apply_prior(jax,jp,params,next_obs_n,use_history,prior_head)
            else:
                _,next_val,_,_=humanup_m1_rma_apply_flag(jax,jp,params,next_obs_n,use_history)
            next_val=jp.where(done_b,jp.asarray(0.,jp.float32),next_val)
            ep_ticks2=jp.where(done_b,jp.asarray(0,jp.int32),next_ticks)
            # Stratum-split compact telemetry (computed on device, zero full-state dump).
            bw=w['bw']
            l_foot=w['foot_load'][:,0]>=.10*bw
            r_foot=w['foot_load'][:,1]>=.10*bw
            other_c=w['other_load']>.01*bw
            bilat=l_foot&r_foot&~other_c
            single_foot=(l_foot^r_foot)&~other_c
            any_foot=l_foot|r_foot
            nf_all=~fatal_b
            bilat_run_cur=jp.where(nf_all&bilat,bilat_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            bilat_run2=jp.where(done_b,jp.asarray(0,jp.int32),bilat_run_cur)
            raw_clip_lane=jp.mean((jp.abs(a_env)>=10.).astype(jp.float32),axis=-1)
            act_clip=jp.mean(raw_clip_lane)
            tau_sat_lane=(jp.mean((jp.abs(delivered.info['m1_last_torque'])>=.99*cap_vec).astype(jp.float32),axis=-1)
                if has_cap_vec else jp.zeros((num_envs,),jp.float32))
            tau_sat=jp.mean(tau_sat_lane)
            tclamp=delivered.info.get('m1_target_clamp',jp.zeros((num_envs,23),jp.float32))
            tclamp_hit=tclamp>0.
            tclamp_any=jp.any(tclamp_hit,axis=-1)
            eff_mean_rms=jp.sqrt(jp.mean(mean*mean,axis=-1))
            eff_std_mean=jp.mean(std,axis=-1)
            rz=w['root_height'];hz=w['head'][:,1];up_v=w['up']
            early_prog=(rz>=HUMANUP_M1_P2_EARLY_ROOT_Z)&(hz>=HUMANUP_M1_P2_EARLY_HEAD_Z)
            motion_ms=(rz>=.15)&(hz>=.25)
            def strata_stats(m):
                cnt=jp.sum(m.astype(jp.float32))
                nd=m&~done_b;dd=m&done_b;nf=m&nf_all
                dd_c=jp.sum(dd.astype(jp.float32));nf_c=jp.sum(nf.astype(jp.float32))
                m2=m[:,None]
                out=dict(
                    count=cnt,substeps=jp.sum(jp.where(m,substeps,0)),
                    done=dd_c,fatal=jp.sum((m&fatal_b).astype(jp.float32)),
                    timeout=jp.sum((m&timeout_b).astype(jp.float32)),
                    joint_fault=jp.sum((m&(w['joint_excess']>joint_cap)).astype(jp.float32)),
                    pen_fault=jp.sum((m&(w['ground_gap']<pen_cap)).astype(jp.float32)),
                    guard_fault=jp.sum((m&(w['guard_gap']<guard_cap)).astype(jp.float32)),
                    env_fault=jp.sum((m&envelope).astype(jp.float32)),
                    rew_nonterm_sum=jp.sum(jp.where(nd,delivered.reward,0.)),
                    rew_term_sum=jp.sum(jp.where(dd,delivered.reward,0.)),
                    root_z_sum=jp.sum(jp.where(m,rz,0.)),
                    root_z_max=jp.max(jp.where(m,rz,-1e9)),
                    head_z_sum=jp.sum(jp.where(m,hz,0.)),
                    head_z_max=jp.max(jp.where(m,hz,-1e9)),
                    up_sum=jp.sum(jp.where(m,up_v,0.)),
                    up_max=jp.max(jp.where(m,up_v,-1e9)),
                    bilat_sum=jp.sum((m&bilat).astype(jp.float32)),
                    other_c_sum=jp.sum((m&other_c).astype(jp.float32)),
                    alpha_sum=jp.sum(jp.where(m,alpha_m[:,0],0.)),
                    done_len_sum=jp.sum(jp.where(dd,next_ticks.astype(jp.float32),0.)),
                    max_tick=jp.max(jp.where(m,next_ticks,0)))
                if rich_telem:
                    out.update(
                        alpha_std_sum=jp.sum(jp.where(m,alpha_s[:,0],0.)),
                        eff_mean_rms_sum=jp.sum(jp.where(m,eff_mean_rms,0.)),
                        eff_std_mean_sum=jp.sum(jp.where(m,eff_std_mean,0.)),
                        action_spread_sum=jp.sum(jp.where(m,act_spread_lane,0.)),
                        raw_clip_sum=jp.sum(jp.where(m,raw_clip_lane,0.)),
                        tau_sat_sum=jp.sum(jp.where(m,tau_sat_lane,0.)),
                        target_clamp_any_sum=jp.sum((m&tclamp_any).astype(jp.float32)),
                        target_clamp_joint_hits=jp.sum(jp.where(m2,tclamp_hit.astype(jp.float32),0.),axis=0),
                        target_clamp_joint_max=jp.max(jp.where(m2,tclamp,0.),axis=0),
                        nf_count=nf_c,
                        nf_root_z_sum=jp.sum(jp.where(nf,rz,0.)),
                        nf_root_z_max=jp.max(jp.where(nf,rz,-1e9)),
                        nf_head_z_sum=jp.sum(jp.where(nf,hz,0.)),
                        nf_head_z_max=jp.max(jp.where(nf,hz,-1e9)),
                        nf_up_sum=jp.sum(jp.where(nf,up_v,0.)),
                        nf_up_max=jp.max(jp.where(nf,up_v,-1e9)),
                        nf_early_progress_sum=jp.sum((nf&early_prog).astype(jp.float32)),
                        nf_motion_milestone_sum=jp.sum((nf&motion_ms).astype(jp.float32)),
                        nf_up_065_sum=jp.sum((nf&(up_v>=.65)).astype(jp.float32)),
                        nf_up_090_sum=jp.sum((nf&(up_v>=.90)).astype(jp.float32)),
                        nf_bilat_sum=jp.sum((nf&bilat).astype(jp.float32)),
                        nf_single_foot_sum=jp.sum((nf&single_foot).astype(jp.float32)),
                        nf_any_foot_sum=jp.sum((nf&any_foot).astype(jp.float32)),
                        nf_other_c_sum=jp.sum((nf&other_c).astype(jp.float32)),
                        max_bilat_dwell=jp.max(jp.where(m,bilat_run_cur,0)))
                if stage1_hf5:
                    sh_pen=delivered.info['m1_shadow_pen_3mm']
                    sh_self=delivered.info['m1_shadow_self_3mm']
                    sh_cht=delivered.info['m1_shadow_chatter']
                    sh_jnt=w['joint_excess']>joint_cap
                    gg_b=delivered.info['m1_gross_ground_fault']
                    gs_b=delivered.info['m1_gross_self_fault']
                    gj_b=delivered.info['m1_hard_joint_fault']
                    gr_b=delivered.info['m1_hard_severe_root_fault']
                    ord_b=delivered.info['m1_ordinary_reward_called']
                    emg_b=delivered.info['m1_emergency_penalty_applied']
                    out.update(
                        full20_count=jp.sum((m&(substeps==20)).astype(jp.float32)),
                        partial_count=jp.sum((m&(substeps<20)).astype(jp.float32)),
                        ordinary_reward_calls=jp.sum((m&ord_b).astype(jp.float32)),
                        emergency_penalty_calls=jp.sum((m&emg_b).astype(jp.float32)),
                        source_fault=jp.sum((m&src_b).astype(jp.float32)),
                        gross_fault=jp.sum((m&delivered.info['m1_gross_fault']).astype(jp.float32)),
                        gross_ground=jp.sum((m&gg_b).astype(jp.float32)),
                        gross_self=jp.sum((m&gs_b).astype(jp.float32)),
                        gross_joint=jp.sum((m&gj_b).astype(jp.float32)),
                        gross_root=jp.sum((m&gr_b).astype(jp.float32)),
                        shadow_pen_3mm=jp.sum((m&sh_pen).astype(jp.float32)),
                        shadow_self_3mm=jp.sum((m&sh_self).astype(jp.float32)),
                        shadow_chatter=jp.sum((m&sh_cht).astype(jp.float32)),
                        shadow_cooccur_pen_self=jp.sum((m&sh_pen&sh_self).astype(jp.float32)),
                        shadow_cooccur_pen_joint=jp.sum((m&sh_pen&sh_jnt).astype(jp.float32)),
                        rew_emergency_sum=jp.sum(jp.where(m&emg_b,delivered.reward,0.)),
                        rew_source_fatal_sum=jp.sum(jp.where(m&src_b,delivered.reward,0.)),
                        raw_reward_terms={k:jp.sum(jp.where(m&ord_b,v,0.)) for k,v in delivered.info['m1_raw_reward'].items()},
                        weighted_reward_terms={k:jp.sum(jp.where(m&ord_b,v,0.)) for k,v in delivered.info['m1_weighted_reward'].items()},
                        work_signed_sum=jp.sum(jp.where(m2,delivered.info['m1_work_signed'],0.),axis=0),
                        work_pos_sum=jp.sum(jp.where(m2,delivered.info['m1_work_pos'],0.),axis=0),
                        work_abs_sum=jp.sum(jp.where(m2,delivered.info['m1_work_abs'],0.),axis=0),
                        tau_sat_joint_hits=(jp.sum(jp.where(m2,(jp.abs(delivered.info['m1_last_torque'])>=.99*cap_vec).astype(jp.float32),0.),axis=0)
                            if has_cap_vec else jp.zeros((23,),jp.float32)),
                        raw_clip_joint_hits=jp.sum(jp.where(m2,(jp.abs(a_env)>=10.).astype(jp.float32),0.),axis=0))
                    if (HUMANUP_M1_HF5_TRANSFER_TERMS[0] in delivered.info['m1_weighted_reward']) or (HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0] in delivered.info['m1_weighted_reward']) or (HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0] in delivered.info['m1_weighted_reward']):
                        lift=m&ord_b&~fatal_b&(w['root_height']>=.15)&(w['head'][...,1]>=.25)&(w['up']>=0.)
                        fl=jp.maximum(w['foot_load'],0.)/w['bw'][...,None]
                        total_fl=jp.sum(fl,axis=-1)
                        share=total_fl/(total_fl+jp.maximum(w['other_load'],0.)/w['bw']+1e-6)
                        transfer=lift&(total_fl>=.5)&(share>=.5)
                        out.update(transfer_coordinated_count=jp.sum(lift.astype(jp.int32)),
                                   transfer_support_count=jp.sum(transfer.astype(jp.int32)),
                                   transfer_bilateral_count=jp.sum((transfer&(jp.min(fl,axis=-1)>=.10)).astype(jp.int32)))
                    if hf5_self_shadow_only:
                        ms_i=delivered.info['m1_hf5_ms'];jn_i=delivered.info['m1_hf5_jnt']
                        out.update(
                            shadow_self_6mm=jp.sum((m&delivered.info['m1_shadow_self_6mm']).astype(jp.float32)),
                            ms_gt3_ctrl=jp.sum(jp.where(m2,(ms_i['c_gt3_subs']>0).astype(jp.float32),0.),axis=0),
                            ms_gt6_ctrl=jp.sum(jp.where(m2,(ms_i['c_gt6_subs']>0).astype(jp.float32),0.),axis=0),
                            ms_pos_act_ctrl=jp.sum(jp.where(m2,(ms_i['c_pos_act_subs']>0).astype(jp.float32),0.),axis=0),
                            ms_pos_brk_ctrl=jp.sum(jp.where(m2,(ms_i['c_pos_brk_subs']>0).astype(jp.float32),0.),axis=0),
                            ms_active_ctrl=jp.sum(jp.where(m2,ms_i['c_active_any'].astype(jp.float32),0.),axis=0),
                            ms_loaded_ctrl=jp.sum(jp.where(m2,ms_i['c_loaded_any'].astype(jp.float32),0.),axis=0),
                            ms_cert_sep_ctrl=jp.sum(jp.where(m2,ms_i['c_cert_sep_any'].astype(jp.float32),0.),axis=0),
                            ms_cert_app_ctrl=jp.sum(jp.where(m2,ms_i['c_cert_app_any'].astype(jp.float32),0.),axis=0),
                            ms_gt3_subs=jp.sum(jp.where(m2,ms_i['c_gt3_subs'].astype(jp.float32),0.),axis=0),
                            ms_gt6_subs=jp.sum(jp.where(m2,ms_i['c_gt6_subs'].astype(jp.float32),0.),axis=0),
                            ms_pos_act_subs=jp.sum(jp.where(m2,ms_i['c_pos_act_subs'].astype(jp.float32),0.),axis=0),
                            ms_pos_brk_subs=jp.sum(jp.where(m2,ms_i['c_pos_brk_subs'].astype(jp.float32),0.),axis=0),
                            ms_sep_gt6_subs=jp.sum(jp.where(m2,ms_i['c_sep_gt6_subs'].astype(jp.float32),0.),axis=0),
                            ms_app_gt6_subs=jp.sum(jp.where(m2,ms_i['c_app_gt6_subs'].astype(jp.float32),0.),axis=0),
                            ms_peak_depth_max=jp.max(jp.where(m2,ms_i['c_peak_depth'],0.),axis=0),
                            ms_norm_max=jp.max(jp.where(m2,ms_i['c_norm_max'],0.),axis=0),
                            ms_dist_err_max=jp.max(jp.where(m2,ms_i['c_dist_err_max'],0.),axis=0),
                            j_soft_ctrl=jp.sum(jp.where(m2,jn_i['c_soft_hit'].astype(jp.float32),0.),axis=0),
                            j_strict_ctrl=jp.sum(jp.where(m2,jn_i['c_strict_hit'].astype(jp.float32),0.),axis=0),
                            j_hard_ctrl=jp.sum(jp.where(m2,jn_i['c_hard_hit'].astype(jp.float32),0.),axis=0),
                            j_strict_subs=jp.sum(jp.where(m2,jn_i['c_strict_subs'].astype(jp.float32),0.),axis=0),
                            j_restoring_ctrl=jp.sum(jp.where(m2,jn_i['c_restoring'].astype(jp.float32),0.),axis=0),
                            j_wrong_sign_ctrl=jp.sum(jp.where(m2,jn_i['c_wrong_sign'].astype(jp.float32),0.),axis=0),
                            j_outward_ctrl=jp.sum(jp.where(m2,jn_i['c_outward'].astype(jp.float32),0.),axis=0),
                            j_inward_ctrl=jp.sum(jp.where(m2,jn_i['c_inward'].astype(jp.float32),0.),axis=0),
                            j_act_row_ctrl=jp.sum(jp.where(m2,jn_i['c_active_row'].astype(jp.float32),0.),axis=0),
                            j_exc_lo_max=jp.max(jp.where(m2,jn_i['c_exc_lo_max'],0.),axis=0),
                            j_exc_hi_max=jp.max(jp.where(m2,jn_i['c_exc_hi_max'],0.),axis=0))
                        if continuous_hf5_monitor:
                            db2=done_b[:,None]
                            t_env_i=delivered.info['m1_tech_fault']
                            out.update(
                                full20_ordinary=jp.sum((m&(~t_env_i)&(substeps==20)&ord_b&(~emg_b)).astype(jp.float32)),
                                partial_ordinary=jp.sum((m&(~t_env_i)&(substeps<20)&ord_b&(~emg_b)).astype(jp.float32)),
                                full20_emergency=jp.sum((m&(~t_env_i)&(substeps==20)&emg_b&(~ord_b)).astype(jp.float32)),
                                partial_emergency=jp.sum((m&(~t_env_i)&(substeps<20)&emg_b&(~ord_b)).astype(jp.float32)),
                                full20_tech=jp.sum((m&t_env_i&(substeps==20)).astype(jp.float32)),
                                partial_tech=jp.sum((m&t_env_i&(substeps<20)).astype(jp.float32)),
                                tech_invalid=jp.sum((m&t_env_i).astype(jp.float32)),
                                ev_opened_8=jp.sum(jp.where(m2,ms_i['ev_opened_c'].astype(jp.float32),0.),axis=0),
                                ev_closed_8=jp.sum(jp.where(m2,ms_i['ev_closed_c'].astype(jp.float32),0.),axis=0),
                                ev_sev25_opened_8=jp.sum(jp.where(m2,ms_i['ev_sev25_opened_c'].astype(jp.float32),0.),axis=0),
                                ev_sev25_closed_8=jp.sum(jp.where(m2,ms_i['ev_sev25_closed_c'].astype(jp.float32),0.),axis=0),
                                ev_censored_term_8=jp.sum(jp.where(m2,(ms_i['ev_open']&db2).astype(jp.float32),0.),axis=0),
                                ev_sev25_censored_term_8=jp.sum(jp.where(m2,(ms_i['ev_open_sev25']&db2).astype(jp.float32),0.),axis=0),
                                ev_open_sev25_ctrl_8=jp.sum(jp.where(m2,ms_i['ev_open_sev25'].astype(jp.float32),0.),axis=0),
                                ev_near_rsum_open_ctrl_8=jp.sum(jp.where(m2,ms_i['ev_near_rsum_open'].astype(jp.float32),0.),axis=0),
                                ms_rsum_ratio_max_8=jp.max(jp.where(m2,ms_i['c_rsum_ratio_max'],0.),axis=0))
                            if 'm1_floor_res_tol_n' in delivered.info:
                                frt_n=delivered.info['m1_floor_res_tol_n'].astype(jp.int32)
                                frt_sn=delivered.info.get('m1_floor_res_tol_sep_n',frt_n).astype(jp.int32)
                                frt_an=delivered.info.get('m1_floor_res_tol_app_n',jp.zeros_like(frt_n)).astype(jp.int32)
                                frt_mx=delivered.info['m1_floor_res_tol_neg_max'].astype(jp.float32)
                                frt_tmx=delivered.info.get('m1_floor_res_tol_tau_max',jp.zeros_like(frt_mx)).astype(jp.float32)
                                frt_rmx=delivered.info.get('m1_floor_res_tol_ratio_max',jp.zeros_like(frt_mx)).astype(jp.float32)
                                z_i0=jp.asarray(0,jp.int32);z_f0=jp.asarray(0.,jp.float32)
                                out.update(
                                    floor_res_tol_contacts=jp.sum(jp.where(m,frt_n,z_i0)),
                                    floor_res_tol_sep_contacts=jp.sum(jp.where(m,frt_sn,z_i0)),
                                    floor_res_tol_app_contacts=jp.sum(jp.where(m,frt_an,z_i0)),
                                    floor_res_tol_controls=jp.sum((m&(frt_n>0)).astype(jp.int32)),
                                    floor_res_tol_sep_controls=jp.sum((m&(frt_sn>0)).astype(jp.int32)),
                                    floor_res_tol_app_controls=jp.sum((m&(frt_an>0)).astype(jp.int32)),
                                    floor_res_tol_neg_max=jp.max(jp.where(m,frt_mx,z_f0)),
                                    floor_res_tol_tau_max=jp.max(jp.where(m,frt_tmx,z_f0)),
                                    floor_res_tol_ratio_max=jp.max(jp.where(m,frt_rmx,z_f0)))
                return out
            if direct_gaussian:
                # Unconditioned source-direct batch: feeds directly into unconditioned humanup_m1_rma_losses!
                step_out=dict(obs=obs_n,raw=a_env,mean=mean,std=std,logp=logp,
                    value=value,next_value=next_val,reward=delivered.reward,
                    done=delivered.done,timeout=delivered.info['truncation'],fallen_mask=pre_fallen)
            elif prior_head is not None:
                step_out=dict(obs=obs_n,latent_z=z_sample,condition_b=b_cond,condition_sigma_scale=alpha_s,
                    mean=mean,std=std,logp=logp,value=value,next_value=next_val,
                    reward=delivered.reward,done=delivered.done,timeout=delivered.info['truncation'],
                    fallen_mask=pre_fallen)
            elif p3_arm is not None:
                step_out=dict(obs=obs_n,latent_z=z_sample,condition_sigma_scale=alpha_s,
                    mean=mean,std=std,logp=logp,value=value,next_value=next_val,
                    reward=delivered.reward,done=delivered.done,timeout=delivered.info['truncation'],
                    fallen_mask=pre_fallen)
            elif decoupled:
                step_out=dict(obs=obs_n,condition_bias=bias,condition_alpha_mean=alpha_m,
                    condition_alpha_std=alpha_s,raw=a_env,mean=mean,std=std,
                    logp=logp,value=value,next_value=next_val,reward=delivered.reward,
                    done=delivered.done,timeout=delivered.info['truncation'],fallen_mask=pre_fallen)
            else:
                step_out=dict(obs=obs_n,condition_bias=bias,condition_alpha=alpha_m,raw=a_env,mean=mean,std=std,
                    logp=logp,value=value,next_value=next_val,reward=delivered.reward,
                    done=delivered.done,timeout=delivered.info['truncation'])
            telem=dict(technical=technical,act_clip=act_clip,tau_sat=tau_sat,
                fallen=strata_stats(pre_fallen),standing=strata_stats(pre_stand),
                fallen_mask=pre_fallen)
            if continuous_hf5_monitor and (row_viol_hf5 is not None):
                telem['hf5_row_violations']={k:jp.sum(v.astype(jp.int32)) for k,v in row_viol_hf5.items()}
            if stage1_hf5 and return_hf5_lane_trace:
                # Compact per-lane scalar trace (~15 MiB total for 32x8192) for exact ep1 quantiles,
                # depth/duration distributions, M/E dwell3, and lift-vs-stillness return analysis.
                telem['hf5_lane']=dict(
                    pre_fallen=pre_fallen,
                    substeps=substeps.astype(jp.int8),
                    done=done_b,fatal=fatal_b,timeout=timeout_b,
                    source_fault=src_b,
                    gross_fault=delivered.info['m1_gross_fault'],
                    gross_ground=delivered.info['m1_gross_ground_fault'],
                    gross_self=delivered.info['m1_gross_self_fault'],
                    gross_joint=delivered.info['m1_hard_joint_fault'],
                    gross_root=delivered.info['m1_hard_severe_root_fault'],
                    tech_fault=delivered.info['m1_tech_fault'],
                    ord_rew_called=delivered.info['m1_ordinary_reward_called'],
                    emg_pen_applied=delivered.info['m1_emergency_penalty_applied'],
                    shadow_pen_3mm=delivered.info['m1_shadow_pen_3mm'],
                    shadow_self_3mm=delivered.info['m1_shadow_self_3mm'],
                    shadow_chatter=delivered.info['m1_shadow_chatter'],
                    shadow_joint_strict=(w['joint_excess']>joint_cap),
                    ground_gap=w['ground_gap'].astype(jp.float32),
                    mapped_self_gap=delivered.info['m1_mapped_self_gap'].astype(jp.float32),
                    joint_excess=w['joint_excess'].astype(jp.float32),
                    root_z=rz.astype(jp.float32),head_z=hz.astype(jp.float32),up=up_v.astype(jp.float32),
                    com_z=(w['com_z'].astype(jp.float32) if 'com_z' in w else rz.astype(jp.float32)),
                    foot_load=w['foot_load'].astype(jp.float32),
                    other_load=w['other_load'].astype(jp.float32),
                    bilat=bilat,single_foot=single_foot,
                    reward=delivered.reward.astype(jp.float32),
                    obs_raw_sum=jp.sum(next_env.obs,axis=0),
                    obs_raw_sq_sum=jp.sum(next_env.obs*next_env.obs,axis=0))
                if hf5_self_shadow_only:
                    ms_i=delivered.info['m1_hf5_ms'];jn_i=delivered.info['m1_hf5_jnt']
                    _gather=lambda arr,idx:jp.take_along_axis(arr,idx[:,None],axis=1)[:,0]
                    ws_score=jp.where(ms_i['c_peak_depth']>0.,10.+ms_i['c_peak_depth'],-ms_i['ep_analytic'])
                    ws_idx=jp.argmax(ws_score,axis=-1).astype(jp.int8)
                    wj_score=jp.where(jn_i['c_hard_hit'],1e3+w['joint_exc_vec'],w['joint_exc_vec'])
                    wj_idx=jp.argmax(wj_score,axis=-1).astype(jp.int8)
                    telem['hf5_lane'].update(
                        shadow_self_6mm=delivered.info['m1_shadow_self_6mm'],
                        ws_idx=ws_idx,
                        ws_depth=_gather(ms_i['c_peak_depth'],ws_idx).astype(jp.float32),
                        ws_dist=_gather(ms_i['ep_dist'],ws_idx).astype(jp.float32),
                        ws_analytic=_gather(ms_i['ep_analytic'],ws_idx).astype(jp.float32),
                        ws_im=_gather(ms_i['ep_im'],ws_idx).astype(jp.float32),
                        ws_normal=_gather(ms_i['c_norm_max'],ws_idx).astype(jp.float32),
                        ws_rel_vn=_gather(ms_i['ep_rel_vn'],ws_idx).astype(jp.float32),
                        ws_dist_err=_gather(ms_i['c_dist_err_max'],ws_idx).astype(jp.float32),
                        ws_gt6_subs=_gather(ms_i['c_gt6_subs'],ws_idx).astype(jp.int8),
                        ws_pos_brk=_gather(ms_i['c_pos_brk_subs']>0,ws_idx),
                        **(dict(
                            ws_rsum_ratio=_gather(ms_i['c_rsum_ratio_max'],ws_idx).astype(jp.float32),
                            ws_ev_open=_gather(ms_i['ev_open'],ws_idx),
                            ws_ev_open_sev25=_gather(ms_i['ev_open_sev25'],ws_idx),
                            ws_ev_near_rsum=_gather(ms_i['ev_near_rsum_open'],ws_idx),
                            ws_ev_dur=_gather(ms_i['ev_cur_dur'],ws_idx).astype(jp.int16),
                            ep_any_sev25_lane=jp.any(ms_i['ep_any_sev25'],axis=-1),
                            tech_cause_bits=delivered.info.get('m1_tech_cause_bits',jp.zeros((num_envs,),jp.int32)).astype(jp.int32),
                            col_tech_bits=(col_tech_bits_l.astype(jp.int16) if col_tech_bits_l is not None else jp.zeros((num_envs,),jp.int16)),
                            first_tech_substep=delivered.info.get('m1_first_tech_substep',jp.zeros((num_envs,),jp.int32)).astype(jp.int8)) if continuous_hf5_monitor else {}),
                        wj_idx=wj_idx,
                        wj_q=_gather(delivered.data.qpos[:,7:],wj_idx).astype(jp.float32),
                        wj_qd=_gather(delivered.data.qvel[:,6:],wj_idx).astype(jp.float32),
                        wj_qacc=_gather(jn_i['ep_qacc'],wj_idx).astype(jp.float32),
                        wj_tgt_pre=_gather(delivered.info['m1_source_target'],wj_idx).astype(jp.float32),
                        wj_tgt_post=_gather(delivered.info['m1_target'],wj_idx).astype(jp.float32),
                        wj_pre_tau=_gather(delivered.info['m1_last_torque'],wj_idx).astype(jp.float32),
                        wj_jlim_f=_gather(jn_i['ep_jlim_f'],wj_idx).astype(jp.float32),
                        wj_other_cf=_gather(jn_i['ep_other_cf'],wj_idx).astype(jp.float32),
                        wj_qfrc_c=_gather(jn_i['ep_qfrc_c'],wj_idx).astype(jp.float32),
                        wj_exc_lo=_gather(jn_i['c_exc_lo_max'],wj_idx).astype(jp.float32),
                        wj_exc_hi=_gather(jn_i['c_exc_hi_max'],wj_idx).astype(jp.float32),
                        wj_active_row=_gather(jn_i['c_active_row'],wj_idx),
                        wj_restoring=_gather(jn_i['c_restoring'],wj_idx),
                        wj_outward=_gather(jn_i['c_outward'],wj_idx),
                        wj_inward=_gather(jn_i['c_inward'],wj_idx),
                        dof_pos_limits_raw=delivered.info['m1_raw_reward']['dof_pos_limits'].astype(jp.float32),
                        dof_pos_limits_wgt=delivered.info['m1_weighted_reward']['dof_pos_limits'].astype(jp.float32),
                        reg_scale_step=delivered.info['m1_regularization'].astype(jp.float32))
            if hf5_self_shadow_only:
                # Passive unique-lane ep1 tracker updated strictly BEFORE AutoReset (zero post-reset leakage!)
                ms_i=delivered.info['m1_hf5_ms'];jn_i=delivered.info['m1_hf5_jnt']
                a1=ep1_tr['alive'];a1_2=a1[:,None];t16=step_t.astype(jp.int16)
                ms_gt3_c=ms_i['c_gt3_subs']>0;ms_gt6_c=ms_i['c_gt6_subs']>0
                ms_new_pk=a1_2&(ms_i['c_peak_depth']>ep1_tr['ms_peak_depth'])
                ms_end1=(a1&done_b)[:,None]
                j_exc_now=jp.maximum(jn_i['c_exc_lo_max'],jn_i['c_exc_hi_max'])
                j_exc_old=jp.maximum(ep1_tr['j_exc_lo_max'],ep1_tr['j_exc_hi_max'])
                j_new_pk=a1_2&(j_exc_now>j_exc_old)
                gg2=delivered.info['m1_gross_ground_fault'][:,None]
                gr2=delivered.info['m1_hard_severe_root_fault'][:,None]
                shs6_2=delivered.info['m1_shadow_self_6mm'][:,None]
                shp3_2=delivered.info['m1_shadow_pen_3mm'][:,None]
                src2=src_b[:,None]
                j_hrd_a=a1_2&jn_i['c_hard_hit']
                ep1_tr2=dict(
                    alive=a1&(~done_b),
                    ms_seen_gt3=ep1_tr['ms_seen_gt3']|(a1_2&ms_gt3_c),
                    ms_seen_gt6=ep1_tr['ms_seen_gt6']|(a1_2&ms_i['ep_seen_gt6']),
                    ms_resolved_3mm=ep1_tr['ms_resolved_3mm']|(a1_2&ms_i['ep_resolved_3mm']),
                    ms_returned_6mm=ep1_tr['ms_returned_6mm']|(a1_2&ms_i['ep_returned_6mm']),
                    ms_first_gt3_ctrl=jp.where((ep1_tr['ms_first_gt3_ctrl']<0)&a1_2&ms_gt3_c,t16,ep1_tr['ms_first_gt3_ctrl']),
                    ms_first_gt6_ctrl=jp.where((ep1_tr['ms_first_gt6_ctrl']<0)&a1_2&ms_gt6_c,t16,ep1_tr['ms_first_gt6_ctrl']),
                    ms_peak_depth=jp.where(a1_2,jp.maximum(ep1_tr['ms_peak_depth'],ms_i['c_peak_depth']),ep1_tr['ms_peak_depth']),
                    ms_peak_ctrl=jp.where(ms_new_pk,t16,ep1_tr['ms_peak_ctrl']),
                    ms_gt3_subs=ep1_tr['ms_gt3_subs']+jp.where(a1_2,ms_i['c_gt3_subs'],0),
                    ms_gt6_subs=ep1_tr['ms_gt6_subs']+jp.where(a1_2,ms_i['c_gt6_subs'],0),
                    ms_gt6_max_consec=jp.where(a1_2,jp.maximum(ep1_tr['ms_gt6_max_consec'],ms_i['ep_gt6_max_consec']),ep1_tr['ms_gt6_max_consec']),
                    ms_pos_act_subs=ep1_tr['ms_pos_act_subs']+jp.where(a1_2,ms_i['c_pos_act_subs'],0),
                    ms_pos_brk_subs=ep1_tr['ms_pos_brk_subs']+jp.where(a1_2,ms_i['c_pos_brk_subs'],0),
                    ms_sep_gt6_subs=ep1_tr['ms_sep_gt6_subs']+jp.where(a1_2,ms_i['c_sep_gt6_subs'],0),
                    ms_app_gt6_subs=ep1_tr['ms_app_gt6_subs']+jp.where(a1_2,ms_i['c_app_gt6_subs'],0),
                    ms_norm_max=jp.where(a1_2,jp.maximum(ep1_tr['ms_norm_max'],ms_i['c_norm_max']),ep1_tr['ms_norm_max']),
                    ms_dist_err_max=jp.where(a1_2,jp.maximum(ep1_tr['ms_dist_err_max'],ms_i['c_dist_err_max']),ep1_tr['ms_dist_err_max']),
                    ms_active_any=ep1_tr['ms_active_any']|(a1_2&ms_i['c_active_any']),
                    ms_loaded_any=ep1_tr['ms_loaded_any']|(a1_2&ms_i['c_loaded_any']),
                    ms_cert_sep_any=ep1_tr['ms_cert_sep_any']|(a1_2&ms_i['c_cert_sep_any']),
                    ms_cert_app_any=ep1_tr['ms_cert_app_any']|(a1_2&ms_i['c_cert_app_any']),
                    ms_censored_term=ep1_tr['ms_censored_term']|(ms_end1&ms_i['ep_seen_gt6']&(~ms_i['ep_resolved_3mm'])),
                    j_soft_any=ep1_tr['j_soft_any']|(a1_2&jn_i['c_soft_hit']),
                    j_strict_any=ep1_tr['j_strict_any']|(a1_2&jn_i['c_strict_hit']),
                    j_hard_any=ep1_tr['j_hard_any']|j_hrd_a,
                    j_exc_lo_max=jp.where(a1_2,jp.maximum(ep1_tr['j_exc_lo_max'],jn_i['c_exc_lo_max']),ep1_tr['j_exc_lo_max']),
                    j_exc_hi_max=jp.where(a1_2,jp.maximum(ep1_tr['j_exc_hi_max'],jn_i['c_exc_hi_max']),ep1_tr['j_exc_hi_max']),
                    j_first_strict_ctrl=jp.where((ep1_tr['j_first_strict_ctrl']<0)&a1_2&jn_i['c_strict_hit'],t16,ep1_tr['j_first_strict_ctrl']),
                    j_first_hard_ctrl=jp.where((ep1_tr['j_first_hard_ctrl']<0)&j_hrd_a,t16,ep1_tr['j_first_hard_ctrl']),
                    j_peak_ctrl=jp.where(j_new_pk,t16,ep1_tr['j_peak_ctrl']),
                    j_strict_subs=ep1_tr['j_strict_subs']+jp.where(a1_2,jn_i['c_strict_subs'],0),
                    j_restoring_any=ep1_tr['j_restoring_any']|(a1_2&jn_i['c_restoring']),
                    j_wrong_sign_any=ep1_tr['j_wrong_sign_any']|(a1_2&jn_i['c_wrong_sign']),
                    j_outward_any=ep1_tr['j_outward_any']|(a1_2&jn_i['c_outward']),
                    j_inward_any=ep1_tr['j_inward_any']|(a1_2&jn_i['c_inward']),
                    j_returned_env=ep1_tr['j_returned_env']|(a1_2&jn_i['ep_returned_env']),
                    j_hard_cooccur_gg=ep1_tr['j_hard_cooccur_gg']|(j_hrd_a&gg2),
                    j_hard_cooccur_gr=ep1_tr['j_hard_cooccur_gr']|(j_hrd_a&gr2),
                    j_hard_cooccur_sh_self6=ep1_tr['j_hard_cooccur_sh_self6']|(j_hrd_a&shs6_2),
                    j_hard_cooccur_sh_pen3=ep1_tr['j_hard_cooccur_sh_pen3']|(j_hrd_a&shp3_2),
                    j_hard_cooccur_src=ep1_tr['j_hard_cooccur_src']|(j_hrd_a&src2))
            else:
                ep1_tr2=ep1_tr
            if continuous_hf5_monitor:
                # Per-unroll continuous monitor across ALL physical episodes touched in this unroll (incl. carry-in!)
                ms_i=delivered.info['m1_hf5_ms']
                db2=done_b[:,None];gr_all=delivered.info['m1_gross_fault']
                u_tr2=dict(
                    at_risk_fallen=u_tr['at_risk_fallen']|pre_fallen,
                    at_risk_standing=u_tr['at_risk_standing']|pre_stand,
                    gross_fallen=u_tr['gross_fallen']|(pre_fallen&gr_all),
                    gross_standing=u_tr['gross_standing']|(pre_stand&gr_all),
                    sev25_any_8=u_tr['sev25_any_8']|(ms_i['c_peak_depth']>.025),
                    sev25_censored_term_8=u_tr['sev25_censored_term_8']|(ms_i['ev_open_sev25']&db2),
                    near_rsum_censored_term_8=u_tr['near_rsum_censored_term_8']|(ms_i['ev_near_rsum_open']&db2),
                    ev_peak_depth_8=jp.maximum(u_tr['ev_peak_depth_8'],ms_i['c_peak_depth']),
                    ev_peak_rsum_ratio_8=jp.maximum(u_tr['ev_peak_rsum_ratio_8'],ms_i['c_rsum_ratio_max']),
                    ev_opened_8=u_tr['ev_opened_8']+ms_i['ev_opened_c'],
                    ev_closed_8=u_tr['ev_closed_8']+ms_i['ev_closed_c'],
                    ev_sev25_opened_8=u_tr['ev_sev25_opened_8']+ms_i['ev_sev25_opened_c'],
                    ev_sev25_closed_8=u_tr['ev_sev25_closed_8']+ms_i['ev_sev25_closed_c'])
            else:
                u_tr2=u_tr
            nxt=(next_env,next_obs_n,nm2,nv2,nc2,reg_scale2,term_h2,ctrl_cnt2,ep_ticks2,bilat_run2,key,ep1_tr2,step_t+jp.asarray(1,jp.int32),u_tr2,tech_buf2,frt_buf2,prov_buf2)
            return nxt,(step_out,telem)
        bilat0=cstate.get('bilat_dwell',jp.zeros((num_envs,),jp.int32))
        if hf5_self_shadow_only:
            b8=jp.zeros((num_envs,8),bool);i8=jp.zeros((num_envs,8),jp.int32)
            m8=jp.full((num_envs,8),-1,jp.int16);f8=jp.zeros((num_envs,8),jp.float32)
            b23=jp.zeros((num_envs,23),bool);i23=jp.zeros((num_envs,23),jp.int32)
            m23=jp.full((num_envs,23),-1,jp.int16);f23=jp.zeros((num_envs,23),jp.float32)
            ep1_tr0=dict(
                alive=jp.ones((num_envs,),bool),
                ms_seen_gt3=b8,ms_seen_gt6=b8,ms_resolved_3mm=b8,ms_returned_6mm=b8,
                ms_first_gt3_ctrl=m8,ms_first_gt6_ctrl=m8,ms_peak_depth=f8,ms_peak_ctrl=m8,
                ms_gt3_subs=i8,ms_gt6_subs=i8,ms_gt6_max_consec=i8,
                ms_pos_act_subs=i8,ms_pos_brk_subs=i8,ms_sep_gt6_subs=i8,ms_app_gt6_subs=i8,
                ms_norm_max=f8,ms_dist_err_max=f8,
                ms_active_any=b8,ms_loaded_any=b8,ms_cert_sep_any=b8,ms_cert_app_any=b8,
                ms_censored_term=b8,
                j_soft_any=b23,j_strict_any=b23,j_hard_any=b23,
                j_exc_lo_max=f23,j_exc_hi_max=f23,
                j_first_strict_ctrl=m23,j_first_hard_ctrl=m23,j_peak_ctrl=m23,
                j_strict_subs=i23,j_restoring_any=b23,j_wrong_sign_any=b23,
                j_outward_any=b23,j_inward_any=b23,j_returned_env=b23,
                j_hard_cooccur_gg=b23,j_hard_cooccur_gr=b23,
                j_hard_cooccur_sh_self6=b23,j_hard_cooccur_sh_pen3=b23,j_hard_cooccur_src=b23)
        else:
            ep1_tr0=jp.asarray(0,jp.int32)
        if continuous_hf5_monitor:
            bl=jp.zeros((num_envs,),bool);b8u=jp.zeros((num_envs,8),bool)
            f8u=jp.zeros((num_envs,8),jp.float32);i8u=jp.zeros((num_envs,8),jp.int32)
            u_tr0=dict(at_risk_fallen=bl,at_risk_standing=bl,gross_fallen=bl,gross_standing=bl,
                sev25_any_8=b8u,sev25_censored_term_8=b8u,near_rsum_censored_term_8=b8u,
                ev_peak_depth_8=f8u,ev_peak_rsum_ratio_8=f8u,
                ev_opened_8=i8u,ev_closed_8=i8u,ev_sev25_opened_8=i8u,ev_sev25_closed_8=i8u)
            _K=8;zi=jp.zeros((_K,),jp.int32);mi=jp.full((_K,),-1,jp.int32);zf=jp.zeros((_K,),jp.float32);zb=jp.zeros((_K,),bool)
            tech_buf0=dict(
                count=jp.asarray(0,jp.int32),valid=zb,global_ctrl=mi,local_ctrl=mi,lane_id=mi,
                m1_index=mi,ep_tick=zi,substeps=zi,first_tech_substep=zi,
                env_accum_bits=zi,env_first_bits=zi,col_tech_bits=zi,boundary_code=zi,nf_mask=zi,
                done=zb,fatal=zb,source_fault=zb,timeout=zb,reward=zf,
                pre_qpos=jp.zeros((_K,30),jp.float32),pre_qvel=jp.zeros((_K,29),jp.float32),
                pre_ctrl=jp.zeros((_K,23),jp.float32),raw_action=jp.zeros((_K,23),jp.float32),
                clipped_action=jp.zeros((_K,23),jp.float32),target=jp.zeros((_K,23),jp.float32),
                torque=jp.zeros((_K,23),jp.float32),
                end_qpos=jp.zeros((_K,30),jp.float32),end_qvel=jp.zeros((_K,29),jp.float32),
                end_time=zf,
                c_idx=mi,c_geom0=mi,c_geom1=mi,c_cat=zi,c_lf0_cls=mi,c_efc_addr=mi,c_efc_dim=mi,c_efc_type=mi,
                c_dist=zf,c_im=zf,c_normal=zf,c_rel_vn=zf,c_row_mean_vn=zf,c_res_min=zf,c_res_max_abs=zf,
                c_row_idx=mi,c_row_type=mi,c_row_force=zf,c_row_aref=zf,c_row_r=zf,c_row_s=zf,c_row_tau=zf,
                c_row_J=jp.zeros((_K,int(cstate['env_state'].data.qvel.shape[-1])),jp.float32),
                c_qacc=jp.zeros((_K,int(cstate['env_state'].data.qvel.shape[-1])),jp.float32),
                c_active=zb,c_loaded=zb,c_cert_sep=zb,c_cert_app=zb,c_row_ok=zb,c_overlap=zb,c_invalid=zb,c_unknown=zb,
                udg_kind=zi,udg_idx=mi,udg_gap=zf,frc_joint=mi,frc_excess=zf,cmd_joint=mi,cmd_excess=zf)
            if 'm1_floor_res_tol_wit' in cstate['env_state'].info:
                _Kf=4;_nv_c=int(cstate['env_state'].data.qvel.shape[-1])
                z2i=jp.zeros((2,_Kf),jp.int32);m2i=jp.full((2,_Kf),-1,jp.int32)
                z2f=jp.zeros((2,_Kf),jp.float32);z2b=jp.zeros((2,_Kf),bool)
                frt_buf0=dict(
                    count=jp.zeros((2,),jp.int32),valid=z2b,global_ctrl=m2i,local_ctrl=m2i,
                    lane_id=m2i,m1_index=m2i,substep=z2i,c_idx=m2i,geom0=m2i,geom1=m2i,
                    efc_addr=m2i,efc_dim=z2i,row_idx=m2i,row_type=m2i,
                    dist=z2f,margin=z2f,rel_vn=z2f,row_mean_vn=z2f,row_force=z2f,
                    row_aref=z2f,row_r=z2f,row_s=z2f,row_tau=z2f,
                    row_J=jp.zeros((2,_Kf,_nv_c),jp.float32),qacc=jp.zeros((2,_Kf,_nv_c),jp.float32))
            else:
                frt_buf0=jp.asarray(0,jp.int32)
            if 'm1_prov_slots' in cstate['env_state'].info:
                _Gp=HUMANUP_M1_HF5_PROV_GLOBAL_CAP;_nv_c=int(cstate['env_state'].data.qvel.shape[-1])
                zgi=jp.zeros((_Gp,),jp.int32);mgi=jp.full((_Gp,),-1,jp.int32)
                zgf=jp.zeros((_Gp,),jp.float32);zgb=jp.zeros((_Gp,),bool)
                prov_buf0=dict(
                    total_count=jp.asarray(0,jp.int32),captured=jp.asarray(0,jp.int32),
                    local_overflow=jp.asarray(False),step_overflow=jp.asarray(False),global_overflow=jp.asarray(False),
                    valid=zgb,global_ctrl=mgi,local_ctrl=mgi,lane_id=mgi,m1_index=mgi,
                    substep=zgi,c_idx=mgi,cat=zgi,geom0=mgi,geom1=mgi,efc_addr=mgi,efc_dim=zgi,
                    dist=zgf,margin=zgf,rel_vn=zgf,row_mean_vn=zgf,normal=zgf,
                    row_mask=jp.zeros((_Gp,4),bool),row_idx=jp.full((_Gp,4),-1,jp.int32),
                    row_type=jp.full((_Gp,4),-1,jp.int32),row_force=jp.zeros((_Gp,4),jp.float32),
                    row_aref=jp.zeros((_Gp,4),jp.float32),row_r=jp.zeros((_Gp,4),jp.float32),
                    row_s=jp.zeros((_Gp,4),jp.float32),row_tau=jp.zeros((_Gp,4),jp.float32),
                    row_J=jp.zeros((_Gp,4,_nv_c),jp.float32),qacc=jp.zeros((_Gp,_nv_c),jp.float32))
            else:
                prov_buf0=jp.asarray(0,jp.int32)
        else:
            u_tr0=jp.asarray(0,jp.int32);tech_buf0=jp.asarray(0,jp.int32);frt_buf0=jp.asarray(0,jp.int32);prov_buf0=jp.asarray(0,jp.int32)
        init=(cstate['env_state'],cstate['obs_norm'],cstate['norm_mean'],cstate['norm_var'],
              cstate['norm_count'],cstate['reg_scale'],cstate['term_heights'],
              cstate['control_counter'],cstate['episode_ticks'],bilat0,cstate['rng_key'],
              ep1_tr0,jp.asarray(0,jp.int32),u_tr0,tech_buf0,frt_buf0,prov_buf0)
        fin,(rollout,telem)=jax.lax.scan(step_fn,init,None,length=rollout_len)
        new_cstate=dict(env_state=fin[0],obs_norm=fin[1],norm_mean=fin[2],norm_var=fin[3],
            norm_count=fin[4],reg_scale=fin[5],term_heights=fin[6],control_counter=fin[7],
            episode_ticks=fin[8],rng_key=fin[10])
        if rich_telem or 'bilat_dwell' in cstate:new_cstate['bilat_dwell']=fin[9]
        if hf5_self_shadow_only:new_cstate['ep1_track']=fin[11]
        if continuous_hf5_monitor:
            new_cstate['u_track']=fin[13]
            telem=dict(telem,hf5_tech_buf=fin[14])
            if isinstance(frt_buf0,dict):telem['hf5_frt_buf']=fin[15]
            if isinstance(prov_buf0,dict):telem['hf5_prov_buf']=fin[16]
        return new_cstate,rollout,telem
    if decoupled:
        return jax.jit(_collect)
    return jax.jit(lambda cstate,params,use_history:_collect(
        cstate,params,use_history,jp.asarray(.15,jp.float32),jp.asarray(.25,jp.float32)))


def humanup_m1_evaluate_policy(jax,jp,task,fallen_tpl,standing_tpl,anchor,params,norm_mean,norm_var,
        gates,*,horizon=HUMANUP_M1_TIMEOUT,num_stochastic=16,seed=HUMANUP_M1_SEED+99,
        fallen_std_scale=None,standing_std_scale=None,p3_arm=None,limits=None,prior_head=None,
        capture_traces=False,direct_gaussian=False,stage1_hf5=False,hf5_self_shadow_only=False,
        known_pairs=None,expected_ms_im=0.001,cone=0,geom_names=None,allow_prior_floor_engineering=True,
        hf5_joint_continuation=False,hf5_transfer_probe=False,hf5_root_cause=False,hf5_prone_stage1=False):
    """Independent post-pilot evaluation: deterministic mean + stochastic K=16 on both
    fallen and standing resets, for BOTH privileged and history actors.
    Zero optimizer, zero hold-action, zero reset assistance, no AutoReset.
    Fail-closed on ANY technical lane fault. Optional capture_traces exports full
    physical trajectories for Stage II reproduction.
    """
    import numpy as np
    if direct_gaussian and (p3_arm is not None or prior_head is not None or fallen_std_scale is not None):
        raise ValueError('M1_HF5_EVAL_DIRECT_GAUSSIAN_CONFLICT')
    if hf5_self_shadow_only and not (direct_gaussian and stage1_hf5):
        raise ValueError('M1_HF5_EVAL_SELF_SHADOW_REQUIRES_DIRECT_HF5')
    if hf5_joint_continuation and not (hf5_self_shadow_only and stage1_hf5 and direct_gaussian and capture_traces):
        raise ValueError('M1_HF5_JOINT_EVAL_SCOPE')
    if hf5_transfer_probe and not (hf5_joint_continuation and capture_traces):
        raise ValueError('M1_HF5_TRANSFER_PROBE_SCOPE')
    if p3_arm is not None and p3_arm not in ('B','C'):raise ValueError(f'M1_P3_ARM:{p3_arm}')
    if prior_head is not None and p3_arm!='B':raise ValueError('M1_P3_PRIOR_HEAD_REQUIRES_B')
    if p3_arm is not None and prior_head is None and limits is None:raise ValueError('M1_P3_LIMITS_REQUIRED')
    anchor_a=(jp.zeros((23,),jp.float32) if direct_gaussian else jp.asarray(anchor,jp.float32))
    nm=jp.asarray(norm_mean,jp.float32);nv=jp.asarray(norm_var,jp.float32)
    force_cap=jp.asarray(gates['force_nm'],jp.float32)
    joint_cap=jp.asarray(gates['joint_rad'],jp.float32)
    pen_cap=jp.asarray(-gates['contact_penetration_m'],jp.float32)
    guard_cap=jp.asarray(gates['forbidden_gap_m'],jp.float32)
    use_decoupled=(fallen_std_scale is not None) and (p3_arm is None)
    f_s=jp.asarray(float(fallen_std_scale),jp.float32) if use_decoupled else jp.asarray(.10,jp.float32)
    s_s=jp.asarray(float(HUMANUP_M1_P2_STANDING_STD_SCALE if standing_std_scale is None else standing_std_scale),jp.float32)
    if p3_arm is not None and prior_head is None:
        lo_b,hi_b,lo_in,hi_in,_=humanup_m1_p3_bounds(jp,limits)
    else:
        lo_b=hi_b=lo_in=hi_in=None
    full_n_lanes=2*(1+num_stochastic)
    if hf5_root_cause and not (full_n_lanes==34 and horizon==500 and seed==2602022
                              and hf5_transfer_probe and hf5_joint_continuation and direct_gaussian):
        raise ValueError('M1_U176_EVAL_LAYOUT')
    n_lanes=2 if hf5_root_cause else full_n_lanes
    # Lane layout: [0]: fallen det, [1..K]: fallen stoch, [K+1]: stand det, [K+2..2K+1]: stand stoch
    def build_init(is_stand):
        return jax.tree_util.tree_map(
            lambda f,s:jp.where(is_stand.reshape((n_lanes,)+(1,)*f.ndim),
                jp.broadcast_to(s[None],(n_lanes,)+s.shape),
                jp.broadcast_to(f[None],(n_lanes,)+f.shape)),fallen_tpl,standing_tpl)
    def run_actor(use_history,key,lane_ids):
        is_stand=lane_ids>=1+num_stochastic
        is_det=(lane_ids==0)|(lane_ids==1+num_stochastic)
        init_s=build_init(is_stand)
        step_indices=jp.arange(1,horizon+1,dtype=jp.int32)
        has_prov=bool(hf5_self_shadow_only and 'm1_prov_slots' in init_s.info)
        if has_prov:
            _Gp=HUMANUP_M1_HF5_PROV_GLOBAL_CAP;_nv_e=int(init_s.data.qvel.shape[-1])
            zgi=jp.zeros((_Gp,),jp.int32);mgi=jp.full((_Gp,),-1,jp.int32)
            zgf=jp.zeros((_Gp,),jp.float32);zgb=jp.zeros((_Gp,),bool)
            prov_b0=dict(
                total_count=jp.asarray(0,jp.int32),captured=jp.asarray(0,jp.int32),
                local_overflow=jp.asarray(False),step_overflow=jp.asarray(False),global_overflow=jp.asarray(False),
                valid=zgb,global_ctrl=mgi,local_ctrl=mgi,lane_id=mgi,m1_index=mgi,
                substep=zgi,c_idx=mgi,cat=zgi,geom0=mgi,geom1=mgi,efc_addr=mgi,efc_dim=zgi,
                dist=zgf,margin=zgf,rel_vn=zgf,row_mean_vn=zgf,normal=zgf,
                row_mask=jp.zeros((_Gp,4),bool),row_idx=jp.full((_Gp,4),-1,jp.int32),
                row_type=jp.full((_Gp,4),-1,jp.int32),row_force=jp.zeros((_Gp,4),jp.float32),
                row_aref=jp.zeros((_Gp,4),jp.float32),row_r=jp.zeros((_Gp,4),jp.float32),
                row_s=jp.zeros((_Gp,4),jp.float32),row_tau=jp.zeros((_Gp,4),jp.float32),
                row_J=jp.zeros((_Gp,4,_nv_e),jp.float32),qacc=jp.zeros((_Gp,_nv_e),jp.float32))
        else:
            prov_b0=jp.asarray(0,jp.int32)
        def body(carry,step_idx):
            s,k,pbuf=carry
            obs_n=tr.humanup_m1_normalize(jp,s.obs,nm,nv)
            if prior_head is not None:
                s_mean,old_out,_,_,_=humanup_m1_rma_apply_prior(jax,jp,params,obs_n,use_history,prior_head)
            else:
                s_mean,critic_value,_,_=humanup_m1_rma_apply_flag(jax,jp,params,obs_n,use_history)
                old_out=None
            k,sk=jax.random.split(k)
            eps=jp.where(is_det[:,None],jp.asarray(0.,jp.float32),
                         jax.random.normal(sk,(full_n_lanes,s_mean.shape[-1]),dtype=jp.float32)[lane_ids]
                         if hf5_root_cause else jax.random.normal(sk,s_mean.shape,dtype=jp.float32))
            if direct_gaussian:
                std=jp.broadcast_to(params['std'],s_mean.shape)
                z_sample=s_mean+std*eps
                a_env=z_sample
            elif prior_head is not None:
                b_cond,c_ctr,alpha_s=humanup_m1_p3_prior_condition(jp,s.obs,anchor_a)
                mu_z=(1.-b_cond)*.1*old_out+s_mean
                std=alpha_s*jp.broadcast_to(params['std'],mu_z.shape)
                z_sample=mu_z+std*eps
                a_env=c_ctr+z_sample
            elif p3_arm is not None:
                c_ctr,alpha_s=humanup_m1_p3_condition(jp,s.obs,anchor_a,lo_in,hi_in)
                std=alpha_s*jp.broadcast_to(params['std'],s_mean.shape)
                z_sample=s_mean+std*eps
                a_env=humanup_m1_p3_transform(jp,z_sample,c_ctr,lo_b,hi_b,arm=p3_arm)
            else:
                if use_decoupled:
                    bias,alpha_m,alpha_s=humanup_m1_condition_decoupled(jp,s.obs,anchor_a,f_s,s_s)
                else:
                    bias,alpha_m=humanup_m1_condition(jp,s.obs,anchor_a)
                    alpha_s=alpha_m
                mean=bias+alpha_m*s_mean
                std=alpha_s*jp.broadcast_to(params['std'],mean.shape)
                z_sample=mean+std*eps
                a_env=z_sample
            was_done=s.done!=0
            ns=task.step(s,a_env)
            w=ns.info['m1_witness'];bw=w['bw']
            phys_b=ns.info['m1_physical_fault'];src_b=ns.info['m1_source_fault']
            fatal_b=phys_b|src_b
            done_b=ns.done!=0;timeout_b=ns.info['truncation']!=0
            # Complete technical witness (matching production collector fail-closed checks).
            tech_ok=(w['valid']&(w['unknown']==0)&w['no_external']&
                jp.isfinite(ns.reward)&jp.isfinite(w['root_height'])&
                jp.isfinite(w['head'][:,1])&jp.isfinite(w['up'])&
                jp.all(jp.isfinite(ns.obs),axis=-1)&
                jp.all(jp.isfinite(z_sample),axis=-1)&jp.all(jp.isfinite(a_env),axis=-1))
            if 'force_excess' in w and 'command_excess' in w:
                tech_ok=tech_ok&(w['force_excess']<=force_cap)&(w['command_excess']<=force_cap)
            if stage1_hf5:
                sub=ns.info['m1_substeps']
                gross_b=ns.info['m1_gross_fault']
                ord_b=ns.info['m1_ordinary_reward_called']
                emg_b=ns.info['m1_emergency_penalty_applied']
                if hf5_self_shadow_only:
                    row_ok_e,row_viol_e=humanup_m1_hf5_row_conservation_check(
                        jp,substeps=sub,tech_b=ns.info['m1_tech_fault'],gross_b=gross_b,phys_b=phys_b,
                        src_b=src_b,fatal_b=fatal_b,done_b=done_b,timeout_b=timeout_b,
                        ord_b=ord_b,emg_b=emg_b,
                        gross_self_b=ns.info.get('m1_gross_self_fault',jp.zeros_like(gross_b)),
                        reward=ns.reward,
                        raw_rew_dict=ns.info.get('m1_raw_reward'),
                        wgt_rew_dict=ns.info.get('m1_weighted_reward'),
                        transfer_witness=w,transfer_regularization=ns.info.get('m1_regularization'),
                        hf5_self_shadow_only=True,active_mask=(~was_done),
                        hf5_prone_stage1=bool(hf5_prone_stage1))
                    clk_ok_e=(timeout_b==((step_idx==horizon)&(~fatal_b)))
                    if 'm1_tick' in ns.info:clk_ok_e=clk_ok_e&(ns.info['m1_tick']==step_idx)
                    if 'steps' in ns.info:clk_ok_e=clk_ok_e&(ns.info['steps']==step_idx)
                    state_fin_e=(jp.all(jp.isfinite(ns.data.qpos),axis=-1)&jp.all(jp.isfinite(ns.data.qvel),axis=-1))
                    row_viol_e['eval_clock_bad']=(~was_done)&(~clk_ok_e)
                    row_viol_e['eval_state_nonfinite']=(~was_done)&(~state_fin_e)
                    tech_ok=jp.where(was_done,jp.asarray(True),tech_ok&row_ok_e&clk_ok_e&state_fin_e)
                else:
                    row_viol_e=None
                    tech_ok=tech_ok&(~ns.info['m1_tech_fault'])
                    tech_ok=(tech_ok&(sub>=1)&(sub<=20)&~((sub<20)&~phys_b)
                        &~(ord_b&(sub!=20))&~(ord_b&emg_b)&~(src_b&(sub!=20))
                        &~(phys_b&(~gross_b)&(~ns.info['m1_tech_fault']))
                        &~(fatal_b&~done_b)&~(fatal_b&timeout_b))
            else:
                row_viol_e=None
                if 'm1_chatter_peak' in ns.info:
                    tech_ok=tech_ok&(ns.info['m1_chatter_peak']<tr.HUMANUP_M1_CHATTER_EDGES)
                if 'm1_substeps' in ns.info:
                    sub=ns.info['m1_substeps']
                    tech_ok=tech_ok&(sub>=1)&(sub<=20)&~((sub<20)&~phys_b)
                if 'joint_excess' in w and 'ground_gap' in w and 'guard_gap' in w and 'root_speed' in w:
                    geom=(w['joint_excess']>joint_cap)|(w['ground_gap']<pen_cap)|(w['guard_gap']<guard_cap)
                    envp=(w['root_speed']>2.5)|(w['root_height']<0.)|(w['root_height']>1.2)
                    wit=geom|envp
                    tech_ok=tech_ok&~(phys_b&~wit)&~(wit&~phys_b)&~(fatal_b&~done_b)&~(fatal_b&timeout_b)
            valid_nf=(~was_done)&tech_ok&~fatal_b
            l_foot=w['foot_load'][:,0]>=.10*bw
            r_foot=w['foot_load'][:,1]>=.10*bw
            other_c=w['other_load']>.01*bw
            bilat=valid_nf&l_foot&r_foot&~other_c
            single_foot=valid_nf&(l_foot^r_foot)&~other_c
            upright_bilat=bilat&(w['root_height']>=.65)&(w['up']>=.90)
            motion_ms=valid_nf&(w['root_height']>=.15)&(w['head'][:,1]>=.25)
            early_prog=valid_nf&(w['root_height']>=HUMANUP_M1_P2_EARLY_ROOT_Z)&(w['head'][:,1]>=HUMANUP_M1_P2_EARLY_HEAD_Z)
            out=dict(active=~was_done,done=done_b,timeout=timeout_b,fatal=fatal_b,
                valid=tech_ok,valid_nf=valid_nf,
                root_z=w['root_height'],head_z=w['head'][:,1],up=w['up'],
                bilat=bilat,single_foot=single_foot,upright_bilat=upright_bilat,
                motion_ms=motion_ms,early_prog=early_prog,reward=ns.reward)
            if hf5_self_shadow_only:
                ms_e=ns.info['m1_hf5_ms']
                out.update(
                    substeps=ns.info['m1_substeps'].astype(jp.int8),
                    shadow_self_3mm=ns.info['m1_shadow_self_3mm'],
                    shadow_self_6mm=ns.info['m1_shadow_self_6mm'],
                    self_depth_max=jp.max(ms_e['c_peak_depth'],axis=-1).astype(jp.float32),
                    self_rsum_ratio_max=jp.max(ms_e['c_rsum_ratio_max'],axis=-1).astype(jp.float32),
                    self_ev_opened=jp.sum(ms_e['ev_opened_c'],axis=-1).astype(jp.int16),
                    self_ev_closed=jp.sum(ms_e['ev_closed_c'],axis=-1).astype(jp.int16),
                    self_ev_open_any=jp.any(ms_e['ev_open'],axis=-1),
                    self_ev_open_sev25_any=jp.any(ms_e['ev_open_sev25'],axis=-1),
                    self_ev_near_rsum_any=jp.any(ms_e['ev_near_rsum_open'],axis=-1),
                    ground_gap=w['ground_gap'].astype(jp.float32),
                    joint_excess=w['joint_excess'].astype(jp.float32),
                    gross_ground=ns.info['m1_gross_ground_fault'],
                    gross_joint=ns.info['m1_hard_joint_fault'],
                    gross_root=ns.info['m1_hard_severe_root_fault'],
                    source_fault=src_b)
                if row_viol_e is not None:
                    out['row_viol']={k:v for k,v in row_viol_e.items()}
                if 'm1_floor_res_tol_n' in ns.info:
                    z_ie=jp.asarray(0,jp.int32);z_fe=jp.asarray(0.,jp.float32)
                    frt_ne=ns.info['m1_floor_res_tol_n'].astype(jp.int32)
                    frt_se=ns.info.get('m1_floor_res_tol_sep_n',frt_ne).astype(jp.int32)
                    frt_ae=ns.info.get('m1_floor_res_tol_app_n',jp.zeros_like(frt_ne)).astype(jp.int32)
                    frt_mxe=ns.info['m1_floor_res_tol_neg_max'].astype(jp.float32)
                    frt_tme=ns.info.get('m1_floor_res_tol_tau_max',jp.zeros_like(frt_mxe)).astype(jp.float32)
                    frt_rme=ns.info.get('m1_floor_res_tol_ratio_max',jp.zeros_like(frt_mxe)).astype(jp.float32)
                    out.update(
                        floor_res_tol_n=jp.where(was_done,z_ie,frt_ne),
                        floor_res_tol_sep_n=jp.where(was_done,z_ie,frt_se),
                        floor_res_tol_app_n=jp.where(was_done,z_ie,frt_ae),
                        floor_res_tol_neg_max=jp.where(was_done,z_fe,frt_mxe),
                        floor_res_tol_tau_max=jp.where(was_done,z_fe,frt_tme),
                        floor_res_tol_ratio_max=jp.where(was_done,z_fe,frt_rme))
            if hf5_joint_continuation:
                j_e=ns.info['m1_hf5_jnt']
                out.update(
                    joint_old_gate_hit=j_e['c_hard_hit'],
                    joint_peak_exc=jp.maximum(j_e['c_exc_lo_max'],j_e['c_exc_hi_max']),
                    joint_ord_delivered=ns.info['m1_ordinary_reward_delivered'],
                    joint_emergency_penalty=ns.info['m1_emergency_penalty_applied'],
                    joint_raw_penalty=ns.info['m1_raw_reward']['dof_pos_limits'],
                    joint_weighted_penalty=ns.info['m1_weighted_reward']['dof_pos_limits'],
                    joint_reg_scale=ns.info['m1_regularization'])
            if capture_traces:
                # Keep the scan's PRNG carry k numeric; trace names are static metadata.
                for reward_name in HUMANUP_M1_HF5_WHOLE_BODY_TERMS:
                    if reward_name in ns.info.get('m1_weighted_reward',{}):
                        out[reward_name]=jp.where(was_done,jp.asarray(0.,jp.float32),ns.info['m1_weighted_reward'][reward_name])
                for transfer_name in HUMANUP_M1_HF5_TRANSFER_TERMS+HUMANUP_M1_HF5_COORD_HEIGHT_TERMS+HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS+HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS+HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS+HUMANUP_M1_HF5_STAGE2_TRACK_TERMS:
                    if transfer_name in ns.info.get('m1_weighted_reward',{}):
                        out[transfer_name]=jp.where(was_done,jp.asarray(0.,jp.float32),ns.info['m1_weighted_reward'][transfer_name])
                if hf5_transfer_probe:
                    # Evaluation only (34 lanes per actor), no 8192-lane collector
                    # telemetry. Never overwrite scan PRNG carry with a string.
                    for term_name in tr.HUMANUP_M1_WEIGHTS:
                        out['transfer_wgt_'+term_name]=ns.info['m1_weighted_reward'][term_name]
                        out['transfer_raw_'+term_name]=ns.info['m1_raw_reward'][term_name]
                    out.update(feet_xyz=w['feet_xyz'],feet_gravity=w['feet_gravity'],feet_force=w['foot_force'],
                               feet_velocity=w['feet_velocity'],base_linear=w['base_linear'],
                               base_angular=w['base_angular'],gravity=w['gravity'],
                               root_linear=w['root_linear'],root_speed=w['root_speed'],
                               ground_group_load=w['ground_group_load'],com_z=w['com_z'],
                               pre_clipped_action=s.info.get('m1_clipped',jp.zeros((n_lanes,23),jp.float32)))
                out.update(
                    qpos=ns.data.qpos,qvel=ns.data.qvel,time=ns.data.time,
                    latent_z=z_sample,a_env=a_env,
                    a_clipped=ns.info.get('m1_clipped',jp.clip(a_env,-10.,10.)),
                    executed_target=ns.info.get('m1_target',jp.zeros((n_lanes,23),jp.float32)),
                    torque=ns.info.get('m1_last_torque',jp.zeros((n_lanes,23),jp.float32)),
                    foot_load=w['foot_load'],other_load=w['other_load'])
            if hf5_root_cause:
                out.update(pre_qpos=s.data.qpos,pre_qvel=s.data.qvel,pre_time=s.data.time,
                    policy_mean=s_mean,policy_eps=eps,critic_value=critic_value,
                    **{'substep_'+name:value for name,value in ns.info['m1_diagnostic'].items()})
            if has_prov and 'm1_prov_slots' in ns.info:
                _ps_e=ns.info['m1_prov_slots']
                _act_e=(~was_done)
                _pv_cnt_e=jp.where(_act_e,ns.info['m1_prov_count'].astype(jp.int32),jp.asarray(0,jp.int32))
                _pv_ovf_e=_act_e&ns.info['m1_prov_overflow'].astype(bool)
                _Gp=HUMANUP_M1_HF5_PROV_GLOBAL_CAP;_Mstp=HUMANUP_M1_HF5_PROV_STEP_CAP
                _Kloc=int(_ps_e['valid'].shape[1]);_g_ids=jp.arange(_Gp,dtype=jp.int32)
                _pb_e=dict(pbuf)
                _flat_ve=(_ps_e['valid']&_act_e[:,None]).reshape(-1)
                _n_ve=jp.sum(_flat_ve.astype(jp.int32)).astype(jp.int32)
                _n_te=jp.sum(_pv_cnt_e).astype(jp.int32)
                _pb_e['total_count']=(_pb_e['total_count']+_n_te).astype(jp.int32)
                _pb_e['local_overflow']=_pb_e['local_overflow']|jp.any(_pv_ovf_e)
                _pb_e['step_overflow']=_pb_e['step_overflow']|(_n_ve>jp.asarray(_Mstp,jp.int32))
                _pb_e['global_overflow']=_pb_e['global_overflow']|((_pb_e['captured']+_n_ve)>jp.asarray(_Gp,jp.int32))
                _rem_e=_flat_ve;_f_ids=jp.arange(n_lanes*_Kloc,dtype=jp.int32)
                _pre_idx_e=s.info['m1_index'].astype(jp.int32)
                for _ in range(_Mstp):
                    _hp=jp.any(_rem_e)&(_pb_e['captured']<jp.asarray(_Gp,jp.int32))
                    _fi=jp.argmax(_rem_e).astype(jp.int32)
                    _li=(_fi//_Kloc).astype(jp.int32);_si=(_fi%_Kloc).astype(jp.int32)
                    _sm=(_g_ids==_pb_e['captured'])&_hp
                    def _pute(arr,val):
                        return jp.where(_sm.reshape((_Gp,)+(1,)*(arr.ndim-1)),val[None],arr)
                    _pb_e['valid']=_pute(_pb_e['valid'],jp.asarray(True))
                    _pb_e['global_ctrl']=_pute(_pb_e['global_ctrl'],(step_idx-1).astype(jp.int32))
                    _pb_e['local_ctrl']=_pute(_pb_e['local_ctrl'],(step_idx-1).astype(jp.int32))
                    _pb_e['lane_id']=_pute(_pb_e['lane_id'],lane_ids[_li])
                    _pb_e['m1_index']=_pute(_pb_e['m1_index'],_pre_idx_e[_li])
                    for _kp_i in ('substep','c_idx','cat','geom0','geom1','efc_addr','efc_dim','row_idx','row_type'):
                        _pb_e[_kp_i]=_pute(_pb_e[_kp_i],_ps_e[_kp_i][_li,_si].astype(jp.int32))
                    _pb_e['row_mask']=_pute(_pb_e['row_mask'],_ps_e['row_mask'][_li,_si].astype(bool))
                    for _kp_f in ('dist','margin','rel_vn','row_mean_vn','normal','row_force','row_aref','row_r','row_s','row_tau','row_J','qacc'):
                        _pb_e[_kp_f]=_pute(_pb_e[_kp_f],_ps_e[_kp_f][_li,_si].astype(jp.float32))
                    _pb_e['captured']=(_pb_e['captured']+_hp.astype(jp.int32)).astype(jp.int32)
                    _rem_e=_rem_e&(_f_ids!=_fi)
                pbuf2=_pb_e
            else:
                pbuf2=pbuf
            return (ns,k,pbuf2),out
        (_,_,prov_fin),trace=jax.lax.scan(body,(init_s,key,prov_b0),step_indices)
        return trace,prov_fin
    run_jit=jax.jit(run_actor)
    def longest_run(arr):
        best=0;cur=0
        for flag in arr:
            cur=cur+1 if flag else 0
            if cur>best:best=cur
        return best
    def trailing_run(arr):
        cur=0
        for flag in reversed(arr):
            if flag:cur+=1
            else:break
        return cur
    results={};raw_traces={}
    for name,uh in (('privileged',False),('history',True)):
        lane_ids=([8,15] if uh else [12,15]) if hf5_root_cause else list(range(n_lanes))
        tr_raw,prov_raw=run_jit(jp.asarray(uh),jax.random.PRNGKey(seed+(1 if uh else 0)),jp.asarray(lane_ids,jp.int32))
        tr_d=jax.tree_util.tree_map(np.asarray,tr_raw)
        prov_d=(jax.tree_util.tree_map(np.asarray,prov_raw) if isinstance(prov_raw,dict) else None)
        if capture_traces:raw_traces[name]=tr_d
        if hf5_root_cause:
            eval_reval=humanup_m1_hf5_revalidate_provisional_ledger(
                prov_d,known_pairs=known_pairs,expected_ms_im=expected_ms_im,cone=cone,
                allow_prior_floor_engineering=allow_prior_floor_engineering,geom_names=geom_names)
            episodes=[]
            for j,lane in enumerate(lane_ids):
                active=tr_d['active'][:,j]
                surv=int(active.sum())
                submask=tr_d['substep_valid_step'][:,j]&active[:,None]
                finite=all(np.isfinite(a[:,j][active]).all() for a in tr_d.values()
                           if isinstance(a,np.ndarray) and a.dtype.kind=='f')
                subcount=int(submask.sum())
                expected_subcount=int(tr_d['substeps'][:,j][active].sum())
                ok=(surv>0 and bool(np.all(tr_d['valid'][:,j][active])) and finite
                    and subcount==expected_subcount and subcount<=10000
                    and not bool(np.any(tr_d['substep_contact_overflow'][:,j]&submask))
                    and not bool(np.any(tr_d['substep_contact_unknown'][:,j]&submask[:,:,None])))
                episodes.append(dict(lane=lane,stratum='fallen',deterministic=False,
                    survival_controls=surv,actual_substeps=subcount,technical_ok=bool(ok),
                    fatal=bool(tr_d['fatal'][max(0,surv-1),j]),
                    max_root_z=float(np.max(tr_d['root_z'][:,j][active])) if surv else None,
                    max_head_z=float(np.max(tr_d['head_z'][:,j][active])) if surv else None))
            results[name]=dict(episodes=episodes,decision_gates=dict(
                any_technical_fault=not eval_reval['ok'] or not all(e['technical_ok'] for e in episodes),
                exact_revalidation=eval_reval,eval_seed=seed+int(uh),
                total_eval_controls=sum(e['survival_controls'] for e in episodes),
                total_eval_substeps=sum(e['actual_substeps'] for e in episodes)))
            # Preserve original ledger operands for independent exact revalidation.
            for key,val in prov_d.items():
                # Ledger arrays have different leading dimensions; pack flat at caller.
                tr_d['provisional_ledger_'+key]=val
            continue
        episodes=[]
        for lane in range(n_lanes):
            act=tr_d['active'][:,lane]
            surv=int(act.sum())
            last=max(0,surv-1)
            nf_mask=tr_d['valid_nf'][:surv,lane]
            nf_cnt=int(nf_mask.sum())
            ub=tr_d['upright_bilat'][:surv,lane]
            bi=tr_d['bilat'][:surv,lane]
            ms=tr_d['motion_ms'][:surv,lane]
            ep_w=tr_d['early_prog'][:surv,lane]
            dwell=longest_run(ub)
            bilat_dwell=longest_run(bi)
            final_bilat_dwell=trailing_run(bi)
            ms_dwell=longest_run(ms)
            early_dwell=longest_run(ep_w)
            fallen_start=lane<1+num_stochastic
            tech_ok=bool(np.all(tr_d['valid'][:surv,lane])) if surv>0 else False
            fatal=bool(tr_d['fatal'][last,lane]) if surv>0 else True
            timeout=bool(tr_d['timeout'][last,lane]) if surv>0 else False
            max_rz=float(np.max(tr_d['root_z'][:surv,lane])) if surv>0 else 0.
            fin_rz=float(tr_d['root_z'][last,lane]) if surv>0 else 0.
            max_hz=float(np.max(tr_d['head_z'][:surv,lane])) if surv>0 else 0.
            fin_hz=float(tr_d['head_z'][last,lane]) if surv>0 else 0.
            max_up=float(np.max(tr_d['up'][:surv,lane])) if surv>0 else 0.
            fin_up=float(tr_d['up'][last,lane]) if surv>0 else 0.
            # Valid nonfatal motion extrema (never credit fault/collision overshoot).
            nf_max_rz=float(np.max(tr_d['root_z'][:surv,lane][nf_mask])) if nf_cnt>0 else 0.
            nf_max_hz=float(np.max(tr_d['head_z'][:surv,lane][nf_mask])) if nf_cnt>0 else 0.
            nf_max_up=float(np.max(tr_d['up'][:surv,lane][nf_mask])) if nf_cnt>0 else 0.
            ep_rec=dict(
                lane=lane,stratum='fallen' if fallen_start else 'standing',
                deterministic=bool(lane in (0,1+num_stochastic)),
                survival_controls=surv,valid_nonfatal_controls=nf_cnt,
                fatal=fatal,timeout=timeout,technical_ok=tech_ok,
                max_root_z=max_rz,final_root_z=fin_rz,max_head_z=max_hz,final_head_z=fin_hz,
                max_up=max_up,final_up=fin_up,
                nf_max_root_z=nf_max_rz,nf_max_head_z=nf_max_hz,nf_max_up=nf_max_up,
                up_reached_065=bool(nf_max_up>=.65),
                bilateral_controls=int(bi.sum()),
                single_foot_controls=int(tr_d['single_foot'][:surv,lane].sum()),
                max_bilateral_dwell=bilat_dwell,
                final_bilateral_dwell=final_bilat_dwell,
                max_early_progress_dwell=early_dwell,
                max_motion_discovery_dwell=ms_dwell,
                motion_discovery_hit=bool(ms_dwell>=5),
                max_upright_bilateral_dwell=dwell,
                return_sum=float(tr_d['reward'][:surv,lane].sum()),
                unsupported_fallen_to_standing=bool(fallen_start and tech_ok and not fatal and dwell>=25),
                standing_retained=bool((not fallen_start) and tech_ok and not fatal and surv==horizon and fin_rz>=.65 and fin_up>=.90))
            if hf5_self_shadow_only:
                sub_ep=int(np.sum(tr_d['substeps'][:surv,lane])) if surv>0 else 0
                max_sd_mm=float(np.max(tr_d['self_depth_max'][:surv,lane])*1000.) if surv>0 else 0.
                max_rr=float(np.max(tr_d['self_rsum_ratio_max'][:surv,lane])) if surv>0 else 0.
                any_s25=bool(max_sd_mm>25.0)
                fin_ub_dwell=trailing_run(ub)
                ep_rec.update(
                    actual_substeps=sub_ep,
                    final_upright_bilateral_dwell=fin_ub_dwell,
                    final_upright_bilateral_retained=bool(tech_ok and not fatal and surv==horizon and fin_ub_dwell>=25),
                    standing_retained_with_bilat=bool(ep_rec['standing_retained'] and final_bilat_dwell>=25),
                    shadow_self_3mm_ctrls=int(np.sum(tr_d['shadow_self_3mm'][:surv,lane])) if surv>0 else 0,
                    shadow_self_6mm_ctrls=int(np.sum(tr_d['shadow_self_6mm'][:surv,lane])) if surv>0 else 0,
                    max_self_depth_mm=max_sd_mm,
                    max_self_rsum_ratio=max_rr,
                    any_self_sev25=any_s25,
                    any_self_near_rsum=bool(np.any(tr_d['self_ev_near_rsum_any'][:surv,lane])) if surv>0 else False,
                    self_events_opened=int(np.sum(tr_d['self_ev_opened'][:surv,lane])) if surv>0 else 0,
                    self_events_resolved=int(np.sum(tr_d['self_ev_closed'][:surv,lane])) if surv>0 else 0,
                    self_event_open_at_end=bool(tr_d['self_ev_open_any'][last,lane]) if surv>0 else False,
                    self_sev25_open_at_end=bool(tr_d['self_ev_open_sev25_any'][last,lane]) if surv>0 else False,
                    max_ground_depth_mm=float(np.max(np.maximum(-tr_d['ground_gap'][:surv,lane],0.))*1000.) if surv>0 else 0.,
                    max_joint_excess_rad=float(np.max(tr_d['joint_excess'][:surv,lane])) if surv>0 else 0.,
                    joint_strict_ctrls=int(np.sum(tr_d['joint_excess'][:surv,lane]>float(gates['joint_rad']))) if surv>0 else 0,
                    gross_ground_abort=bool(tr_d['gross_ground'][last,lane]) if surv>0 else False,
                    gross_joint_abort=bool(tr_d['gross_joint'][last,lane]) if surv>0 else False,
                    gross_root_abort=bool(tr_d['gross_root'][last,lane]) if surv>0 else False,
                    source_abort=bool(tr_d['source_fault'][last,lane]) if surv>0 else False,
                    overlap_clean_getup=bool(ep_rec['unsupported_fallen_to_standing'] and not any_s25),
                    overlap_clean_getup_note='no_flagged_gt25mm_NOT_proof_of_clean_strict_geometry',
                    geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY')
                if 'floor_res_tol_n' in tr_d:
                    frt_ep=tr_d['floor_res_tol_n'][:surv,lane]
                    frt_sep_ep=tr_d['floor_res_tol_sep_n'][:surv,lane]
                    frt_app_ep=tr_d['floor_res_tol_app_n'][:surv,lane]
                    frt_mx_ep=tr_d['floor_res_tol_neg_max'][:surv,lane]
                    frt_tmx_ep=tr_d['floor_res_tol_tau_max'][:surv,lane]
                    frt_rmx_ep=tr_d['floor_res_tol_ratio_max'][:surv,lane]
                    ep_rec.update(
                        floor_res_tol_contacts=int(np.sum(frt_ep,dtype=np.int64)) if surv>0 else 0,
                        floor_res_tol_sep_contacts=int(np.sum(frt_sep_ep,dtype=np.int64)) if surv>0 else 0,
                        floor_res_tol_app_contacts=int(np.sum(frt_app_ep,dtype=np.int64)) if surv>0 else 0,
                        floor_res_tol_controls=int(np.sum(frt_ep>0,dtype=np.int64)) if surv>0 else 0,
                        floor_res_tol_sep_controls=int(np.sum(frt_sep_ep>0,dtype=np.int64)) if surv>0 else 0,
                        floor_res_tol_app_controls=int(np.sum(frt_app_ep>0,dtype=np.int64)) if surv>0 else 0,
                        floor_res_tol_neg_max=float(np.max(frt_mx_ep)) if surv>0 else 0.,
                        floor_res_tol_tau_max=float(np.max(frt_tmx_ep)) if surv>0 else 0.,
                        floor_res_tol_ratio_max=float(np.max(frt_rmx_ep)) if surv>0 else 0.)
            episodes.append(ep_rec)
        def agg(sub):
            return dict(n=len(sub),mean_survival=float(np.mean([e['survival_controls'] for e in sub])),
                fatal_count=sum(int(e['fatal']) for e in sub),timeout_count=sum(int(e['timeout']) for e in sub),
                technical_ok_count=sum(int(e['technical_ok']) for e in sub),
                mean_max_root_z=float(np.mean([e['max_root_z'] for e in sub])),
                max_root_z=float(np.max([e['max_root_z'] for e in sub])),
                nf_mean_max_root_z=float(np.mean([e['nf_max_root_z'] for e in sub])),
                nf_max_root_z=float(np.max([e['nf_max_root_z'] for e in sub])),
                nf_max_head_z=float(np.max([e['nf_max_head_z'] for e in sub])),
                nf_max_up=float(np.max([e['nf_max_up'] for e in sub])),
                up_reached_065_count=sum(int(e['up_reached_065']) for e in sub),
                mean_final_root_z=float(np.mean([e['final_root_z'] for e in sub])),
                mean_max_up=float(np.mean([e['max_up'] for e in sub])),
                mean_return=float(np.mean([e['return_sum'] for e in sub])),
                survival_ge_100_count=sum(int(e['survival_controls']>=100 and e['technical_ok']) for e in sub),
                mean_max_bilateral_dwell=float(np.mean([e['max_bilateral_dwell'] for e in sub])),
                mean_final_bilateral_dwell=float(np.mean([e['final_bilateral_dwell'] for e in sub])),
                single_foot_episode_count=sum(int(e['single_foot_controls']>0) for e in sub),
                bilateral_episode_count=sum(int(e['bilateral_controls']>0) for e in sub),
                motion_discovery_ge5_count=sum(int(e['motion_discovery_hit']) for e in sub),
                unsupported_getup_count=sum(int(e['unsupported_fallen_to_standing']) for e in sub),
                standing_retained_count=sum(int(e['standing_retained']) for e in sub),
                **(dict(
                    overlap_clean_getup_count=sum(int(e['overlap_clean_getup']) for e in sub),
                    any_self_sev25_count=sum(int(e['any_self_sev25']) for e in sub),
                    max_self_depth_mm=float(np.max([e['max_self_depth_mm'] for e in sub])),
                    max_self_rsum_ratio=float(np.max([e['max_self_rsum_ratio'] for e in sub])),
                    total_actual_controls=sum(int(e['survival_controls']) for e in sub),
                    total_actual_substeps=sum(int(e['actual_substeps']) for e in sub)) if hf5_self_shadow_only else {}),
                **(dict(
                    floor_res_tol_contacts=sum(int(e['floor_res_tol_contacts']) for e in sub),
                    floor_res_tol_sep_contacts=sum(int(e['floor_res_tol_sep_contacts']) for e in sub),
                    floor_res_tol_app_contacts=sum(int(e['floor_res_tol_app_contacts']) for e in sub),
                    floor_res_tol_controls=sum(int(e['floor_res_tol_controls']) for e in sub),
                    floor_res_tol_sep_controls=sum(int(e['floor_res_tol_sep_controls']) for e in sub),
                    floor_res_tol_app_controls=sum(int(e['floor_res_tol_app_controls']) for e in sub),
                    floor_res_tol_neg_max=float(np.max([e['floor_res_tol_neg_max'] for e in sub])) if sub else 0.,
                    floor_res_tol_tau_max=float(np.max([e['floor_res_tol_tau_max'] for e in sub])) if sub else 0.,
                    floor_res_tol_ratio_max=float(np.max([e['floor_res_tol_ratio_max'] for e in sub])) if sub else 0.)
                   if (hf5_self_shadow_only and sub and 'floor_res_tol_contacts' in sub[0]) else {}))
        f_det=episodes[0];f_st=agg([e for e in episodes if e['stratum']=='fallen' and not e['deterministic']])
        s_det=episodes[1+num_stochastic];s_st=agg([e for e in episodes if e['stratum']=='standing' and not e['deterministic']])
        eval_reval=None
        if prov_d is not None:
            eval_reval=humanup_m1_hf5_revalidate_provisional_ledger(
                prov_d,known_pairs=known_pairs,expected_ms_im=expected_ms_im,cone=cone,
                allow_prior_floor_engineering=allow_prior_floor_engineering,geom_names=geom_names)
        any_tech_fault=any(not e['technical_ok'] for e in episodes) or (eval_reval is not None and not eval_reval['ok'])
        gates_summary=dict(
            any_technical_fault=any_tech_fault,
            **(dict(exact_revalidation=eval_reval) if eval_reval is not None else {}),
            motion_discovery_seeds_ge5=f_st['motion_discovery_ge5_count'],
            motion_discovery_progress_met=bool((not any_tech_fault) and f_st['motion_discovery_ge5_count']>=4),
            standing_det_ge100=bool(s_det['survival_controls']>=100 and s_det['technical_ok']),
            standing_stoch_ge100_count=s_st['survival_ge_100_count'],
            standing_progress_met=bool((not any_tech_fault) and s_det['survival_controls']>=100 and s_det['technical_ok'] and s_st['survival_ge_100_count']>=8),
            first_actual_getup_met=bool((not any_tech_fault) and (f_det['unsupported_fallen_to_standing'] or f_st['unsupported_getup_count']>0)),
            **(dict(
                overlap_clean_getup_met=bool((not any_tech_fault) and (f_det['overlap_clean_getup'] or f_st['overlap_clean_getup_count']>0)),
                standing_det_bilat_retained=bool(s_det.get('standing_retained_with_bilat',False)),
                standing_stoch_bilat_retained_count=sum(int(e.get('standing_retained_with_bilat',False)) for e in episodes if e['stratum']=='standing' and not e['deterministic']),
                eval_seed=int(seed+(1 if uh else 0)),
                total_eval_controls=sum(int(e['survival_controls']) for e in episodes),
                total_eval_substeps=sum(int(e['actual_substeps']) for e in episodes),
                invalid_episode_lanes=[int(e['lane']) for e in episodes if not e['technical_ok']],
                row_violation_counts=({k:int(np.sum(v)) for k,v in tr_d['row_viol'].items()} if 'row_viol' in tr_d else {})) if hf5_self_shadow_only else {}),
            **(dict(
                floor_res_tol_contacts=sum(int(e['floor_res_tol_contacts']) for e in episodes),
                floor_res_tol_sep_contacts=sum(int(e['floor_res_tol_sep_contacts']) for e in episodes),
                floor_res_tol_app_contacts=sum(int(e['floor_res_tol_app_contacts']) for e in episodes),
                floor_res_tol_controls=sum(int(e['floor_res_tol_controls']) for e in episodes),
                floor_res_tol_sep_controls=sum(int(e['floor_res_tol_sep_controls']) for e in episodes),
                floor_res_tol_app_controls=sum(int(e['floor_res_tol_app_controls']) for e in episodes),
                floor_res_tol_neg_max=float(np.max([e['floor_res_tol_neg_max'] for e in episodes])) if episodes else 0.,
                floor_res_tol_tau_max=float(np.max([e['floor_res_tol_tau_max'] for e in episodes])) if episodes else 0.,
                floor_res_tol_ratio_max=float(np.max([e['floor_res_tol_ratio_max'] for e in episodes])) if episodes else 0.)
               if (hf5_self_shadow_only and episodes and 'floor_res_tol_contacts' in episodes[0]) else {}))
        results[name]=dict(fallen_det=f_det,fallen_stoch=f_st,standing_det=s_det,standing_stoch=s_st,
            decision_gates=gates_summary,episodes=episodes)
    return (results,raw_traces) if capture_traces else results


def humanup_m1_p3_probe(jax,jp,task,fallen_tpl,standing_tpl,anchor,limits,gates,cp4_params,init_params,
        norm_mean,norm_var,*,n_fallen=HUMANUP_M1_P3_PROBE_FALLEN,n_standing=HUMANUP_M1_P3_PROBE_STANDING,
        horizon=HUMANUP_M1_P3_PROBE_HORIZON,seed=HUMANUP_M1_SEED+310,joints=None,prior_head=None,arms=None):
    """Matched CRN development probe on 64 fallen + 16 standing lanes x 64 controls.
    Default arms=('A','B','C') preserves legacy 3-arm audit; revised P3 runs arms=('B_prior',)
    only (5,120 controls, exact CRN seed 2602233) without re-running A or C.
    Zero optimizer updates; lane-local reset on done preserves per-lane stratum; exports sample traces
    and per-joint actual joint-limit fault counts.
    """
    import numpy as np
    run_arms=tuple(('A','B','C') if arms is None else arms)
    if 'B_prior' in run_arms and prior_head is None:raise ValueError('M1_P3_PROBE_PRIOR_HEAD_REQUIRED')
    n_lanes=n_fallen+n_standing
    anchor_a=jp.asarray(anchor,jp.float32)
    lim_a=jp.asarray(limits,jp.float32)
    nm=jp.asarray(norm_mean,jp.float32);nv=jp.asarray(norm_var,jp.float32)
    lo_b,hi_b,lo_in,hi_in,_=humanup_m1_p3_bounds(jp,limits)
    force_cap=jp.asarray(gates['force_nm'],jp.float32)
    joint_cap=jp.asarray(gates['joint_rad'],jp.float32)
    pen_cap=jp.asarray(-gates['contact_penetration_m'],jp.float32)
    guard_cap=jp.asarray(gates['forbidden_gap_m'],jp.float32)
    has_cap_vec='cap_vec' in gates
    cap_vec=jp.asarray(gates['cap_vec'],jp.float32) if has_cap_vec else None
    is_stand=jp.arange(n_lanes)>=n_fallen
    # Shared common random numbers (horizon, n_lanes, 23) matching historical seed 2602233!
    eps_grid=jax.random.normal(jax.random.PRNGKey(seed),(horizon,n_lanes,23),dtype=jp.float32)
    init_env=jax.tree_util.tree_map(
        lambda f,s:jp.where(is_stand.reshape((n_lanes,)+(1,)*f.ndim),
            jp.broadcast_to(s[None],(n_lanes,)+s.shape),
            jp.broadcast_to(f[None],(n_lanes,)+f.shape)),fallen_tpl,standing_tpl)
    init_env=init_env.replace(info={**init_env.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32)})
    sample_idx=np.array([0,1,2,3,n_fallen,n_fallen+1],dtype=np.int32)
    sample_idx=sample_idx[sample_idx<n_lanes]

    def make_runner(arm):
        def run(params,eps_all):
            def step_fn(carry,eps_t):
                env_s,ep_ticks,bilat_run=carry
                obs_n=tr.humanup_m1_normalize(jp,env_s.obs,nm,nv)
                # Privileged actor used across matched probe (exact historical CRN comparison).
                if arm=='B_prior':
                    s_mean,old_out,_,_,_=humanup_m1_rma_apply_prior(jax,jp,params,obs_n,jp.asarray(False),prior_head)
                    b_cond,c_ref,astd=humanup_m1_p3_prior_condition(jp,env_s.obs,anchor_a)
                    z_mean=(1.-b_cond)*.1*old_out+s_mean
                    z_std=astd*jp.broadcast_to(params['std'],z_mean.shape)
                    z_sample=z_mean+z_std*eps_t
                    a_env=c_ref+z_sample
                else:
                    s_mean,_,_,_=humanup_m1_rma_apply_flag(jax,jp,params,obs_n,jp.asarray(False))
                    if arm=='A':
                        bias,am,astd=humanup_m1_condition_decoupled(jp,env_s.obs,anchor_a,
                            HUMANUP_M1_P3_FALLEN_STD,HUMANUP_M1_P3_STANDING_STD)
                        z_mean=bias+am*s_mean
                        z_std=astd*jp.broadcast_to(params['std'],z_mean.shape)
                        z_sample=z_mean+z_std*eps_t
                        a_env=z_sample
                        c_ref=z_mean
                    else:
                        c_ref,astd=humanup_m1_p3_condition(jp,env_s.obs,anchor_a,lo_in,hi_in)
                        z_std=astd*jp.broadcast_to(params['std'],s_mean.shape)
                        z_sample=s_mean+z_std*eps_t
                        a_env=humanup_m1_p3_transform(jp,z_sample,c_ref,lo_b,hi_b,arm=arm)
                delivered=task.step(env_s,a_env)
                w=delivered.info['m1_witness']
                substeps=delivered.info['m1_substeps']
                done_b=delivered.done!=0
                timeout_b=delivered.info['truncation']!=0
                phys_b=delivered.info['m1_physical_fault']
                src_b=delivered.info['m1_source_fault']
                fatal_b=phys_b|src_b
                chatter=delivered.info['m1_chatter_peak']
                next_ticks=ep_ticks+1
                geom=(w['joint_excess']>joint_cap)|(w['ground_gap']<pen_cap)|(w['guard_gap']<guard_cap)
                envp=(w['root_speed']>2.5)|(w['root_height']<0.)|(w['root_height']>1.2)
                wit=geom|envp
                finite=(jp.all(jp.isfinite(delivered.obs))&jp.all(jp.isfinite(delivered.reward))&
                    jp.all(jp.isfinite(delivered.data.qpos))&jp.all(jp.isfinite(delivered.data.qvel))&
                    jp.all(jp.isfinite(z_sample))&jp.all(jp.isfinite(a_env)))
                clock_ok=(jp.all(delivered.info['steps']==next_ticks)&
                    jp.all(delivered.info['m1_tick']==next_ticks)&
                    jp.all(timeout_b==((next_ticks==HUMANUP_M1_TIMEOUT)&~fatal_b)))
                technical=(~finite|~clock_ok|~jp.all(w['valid'])|jp.any(w['unknown']>0)|
                    ~jp.all(w['no_external'])|jp.any(w['force_excess']>force_cap)|
                    jp.any(w['command_excess']>force_cap)|jp.any(chatter>=tr.HUMANUP_M1_CHATTER_EDGES)|
                    jp.any((substeps<1)|(substeps>20))|jp.any(phys_b&~wit)|jp.any(wit&~phys_b)|
                    jp.any((substeps<20)&~phys_b)|jp.any(fatal_b&~done_b)|jp.any(fatal_b&timeout_b))
                # Preserve exact per-lane stratum on done reset.
                next_env=humanup_m1_merge_two_templates(jax,jp,fallen_tpl,standing_tpl,delivered,done_b,is_stand)
                next_env=next_env.replace(info={**next_env.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32)})
                bw=w['bw']
                l_f=w['foot_load'][:,0]>=.10*bw;r_f=w['foot_load'][:,1]>=.10*bw;oc=w['other_load']>.01*bw
                bilat=(~fatal_b)&l_f&r_f&~oc;sfoot=(~fatal_b)&(l_f^r_f)&~oc
                bilat_cur=jp.where(bilat,bilat_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
                bilat_nxt=jp.where(done_b,jp.asarray(0,jp.int32),bilat_cur)
                ep_nxt=jp.where(done_b,jp.asarray(0,jp.int32),next_ticks)
                tclamp=delivered.info.get('m1_target_clamp',jp.zeros((n_lanes,23),jp.float32))
                tau=delivered.info.get('m1_last_torque',jp.zeros((n_lanes,23),jp.float32))
                tau_sat=(jp.mean((jp.abs(tau)>=.99*cap_vec).astype(jp.float32),axis=-1)
                    if has_cap_vec else jp.zeros((n_lanes,),jp.float32))
                q_j=delivered.data.qpos[:,7:]
                j_exc=jp.maximum(jp.maximum(lim_a[:,0]-q_j,q_j-lim_a[:,1]),0.)
                j_fault_vec=(j_exc>joint_cap).astype(jp.float32)
                out=dict(technical=technical,done=done_b,fatal=fatal_b,timeout=timeout_b,
                    joint_fault=w['joint_excess']>joint_cap,joint_fault_vec=j_fault_vec,
                    pen_fault=w['ground_gap']<pen_cap,
                    guard_fault=w['guard_gap']<guard_cap,env_fault=envp,substeps=substeps,
                    ep_tick=next_ticks,reward=delivered.reward,
                    root_z=w['root_height'],head_z=w['head'][:,1],up=w['up'],
                    bilat=bilat,single_foot=sfoot,other_c=oc,bilat_dwell=bilat_cur,
                    raw_clip=jp.mean((jp.abs(a_env)>=10.).astype(jp.float32),axis=-1),
                    tclamp_any=jp.any(tclamp>0.,axis=-1),tclamp_max=jp.max(tclamp,axis=-1),
                    tclamp_hits=(tclamp>0.).astype(jp.float32),
                    tau_sat=tau_sat,act_spread=jp.sqrt(jp.mean((a_env-c_ref)**2,axis=-1)),
                    # Sample lanes for compact trace inspection
                    s_qpos=delivered.data.qpos[sample_idx],s_qvel=delivered.data.qvel[sample_idx],
                    s_z=z_sample[sample_idx],s_a_env=a_env[sample_idx],s_tau=tau[sample_idx],
                    s_target=delivered.info.get('m1_target',jp.zeros((n_lanes,23),jp.float32))[sample_idx],
                    s_rz=w['root_height'][sample_idx],s_hz=w['head'][sample_idx,1],
                    s_up=w['up'][sample_idx],s_foot=w['foot_load'][sample_idx],
                    s_other=w['other_load'][sample_idx],s_fatal=fatal_b[sample_idx])
                return (next_env,ep_nxt,bilat_nxt),out
            _,tr_out=jax.lax.scan(step_fn,(init_env,jp.zeros((n_lanes,),jp.int32),jp.zeros((n_lanes,),jp.int32)),eps_all)
            return tr_out
        return jax.jit(run)

    arm_reports={};sample_traces={}
    for arm in run_arms:
        p_arm=cp4_params if arm=='A' else init_params
        tr_d=jax.tree_util.tree_map(np.asarray,make_runner(arm)(p_arm,eps_grid))
        tech=bool(np.any(tr_d['technical']))
        def summarize_slice(sl):
            done=tr_d['done'][:,sl];fatal=tr_d['fatal'][:,sl];to=tr_d['timeout'][:,sl]
            nf=~fatal;cnt=int(done.size);nf_cnt=int(nf.sum());d_cnt=int(done.sum());f_cnt=int(fatal.sum())
            rz=tr_d['root_z'][:,sl];hz=tr_d['head_z'][:,sl];up=tr_d['up'][:,sl]
            ep_t=tr_d['ep_tick'][:,sl];rew=tr_d['reward'][:,sl]
            nf_rz=rz[nf];nf_hz=hz[nf];nf_up=up[nf]
            early=nf&(rz>=HUMANUP_M1_P2_EARLY_ROOT_Z)&(hz>=HUMANUP_M1_P2_EARLY_HEAD_Z)
            jh=np.mean(tr_d['tclamp_hits'][:,sl,:],axis=(0,1))
            jf=np.sum(tr_d['joint_fault_vec'][:,sl,:],axis=(0,1))
            res=dict(
                transitions=cnt,actual_mjx_substeps=int(tr_d['substeps'][:,sl].sum()),
                valid_nonfatal_controls=nf_cnt,done=d_cnt,fatal=f_cnt,
                fatal_rate=float(f_cnt/max(cnt,1)),timeout=int(to.sum()),
                joint_fault=int(tr_d['joint_fault'][:,sl].sum()),
                pen_fault=int(tr_d['pen_fault'][:,sl].sum()),
                guard_fault=int(tr_d['guard_fault'][:,sl].sum()),
                env_fault=int(tr_d['env_fault'][:,sl].sum()),
                mean_done_ep_len=float(ep_t[done].mean()) if d_cnt>0 else None,
                max_ep_tick=int(ep_t.max()) if cnt>0 else 0,
                nf_mean_root_z=float(nf_rz.mean()) if nf_cnt>0 else 0.,
                nf_max_root_z=float(nf_rz.max()) if nf_cnt>0 else 0.,
                nf_p95_root_z=float(np.percentile(nf_rz,95)) if nf_cnt>0 else 0.,
                nf_max_head_z=float(nf_hz.max()) if nf_cnt>0 else 0.,
                nf_max_up=float(nf_up.max()) if nf_cnt>0 else 0.,
                nf_early_progress_count=int(early.sum()),
                nf_bilateral_rate=float(tr_d['bilat'][:,sl].sum()/max(nf_cnt,1)),
                nf_single_foot_rate=float(tr_d['single_foot'][:,sl].sum()/max(nf_cnt,1)),
                nf_other_ground_rate=float((tr_d['other_c'][:,sl]&nf).sum()/max(nf_cnt,1)),
                max_bilat_dwell=int(tr_d['bilat_dwell'][:,sl].max()) if cnt>0 else 0,
                raw_clip_rate=float(tr_d['raw_clip'][:,sl].mean()),
                target_clamp_any_rate=float(tr_d['tclamp_any'][:,sl].mean()),
                target_clamp_mean_max_rad=float(tr_d['tclamp_max'][:,sl].mean()),
                torque_sat_rate=float(tr_d['tau_sat'][:,sl].mean()),
                action_spread_rms=float(tr_d['act_spread'][:,sl].mean()),
                nonterminal_mean_reward=float(rew[~done].mean()) if (~done).any() else None,
                terminal_mean_reward=float(rew[done].mean()) if d_cnt>0 else None)
            if joints is not None and len(joints)==len(jh):
                top=sorted(range(len(jh)),key=lambda i:-float(jh[i]))[:5]
                res['top_target_clamp_joints']=[dict(joint=joints[i],rate=float(jh[i])) for i in top if jh[i]>0]
                top_jf=sorted(range(len(jf)),key=lambda i:-float(jf[i]))[:5]
                res['top_joint_fault_joints']=[dict(joint=joints[i],count=int(round(float(jf[i])))) for i in top_jf if jf[i]>0]
            return res
        f_sum=summarize_slice(slice(0,n_fallen))
        s_sum=summarize_slice(slice(n_fallen,n_lanes))
        arm_reports[arm]=dict(
            technical_fault=tech,
            dispatched_controls=horizon*n_lanes,
            actual_mjx_substeps=f_sum['actual_mjx_substeps']+s_sum['actual_mjx_substeps'],
            overall_target_clamp_any_rate=float(tr_d['tclamp_any'].mean()),
            overall_fatal_rate=float(tr_d['fatal'].mean()),
            fallen=f_sum,standing=s_sum)
        for k in ('s_qpos','s_qvel','s_z','s_a_env','s_tau','s_target','s_rz','s_hz','s_up','s_foot','s_other','s_fatal'):
            sample_traces[f'{arm}_{k[2:]}']=tr_d[k]
    sample_traces['sample_lanes']=sample_idx
    return arm_reports,sample_traces


def humanup_m1_p3_paired_actuator_probe(jax,jp,task,fallen_tpl,standing_tpl,anchor,limits,gates,
        params,prior_head,norm_mean,norm_var,reg_scale,b_scale_vec,*,
        n_fallen_pairs=HUMANUP_M1_P3_ACT_FALLEN_PAIRS,n_standing_pairs=HUMANUP_M1_P3_ACT_STANDING_PAIRS,
        horizon=HUMANUP_M1_P3_ACT_HORIZON,chunk_len=HUMANUP_M1_P3_ACT_CHUNK,
        seed=HUMANUP_M1_P3_ACT_CRN_SEED,joints=None,
        micro_root_delta=HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA,
        micro_head_delta=HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA,
        dwell_controls=HUMANUP_M1_P3_ACT_DWELL_CONTROLS):
    """Single vectorized 8,192-lane (4,096 A/B pairs: 3,277 fallen + 819 standing) continuous
    2x32=64-control CRN probe (seed 2602233) on frozen P3 CP4.
    Zero optimizer/DAgger/normalizer updates; exact pair-matched initial state & CRN noise;
    no blanket reset at step 32; ground-only 7-group contact load partition conservation;
    compact streaming aggregates, all-pair first-episode record, and matched 64-step traces.
    """
    import numpy as np
    if horizon<=0 or chunk_len<=0 or horizon%chunk_len!=0:raise ValueError('M1_P3_ACT_HORIZON_CHUNK')
    if n_fallen_pairs<1 or n_standing_pairs<0:raise ValueError('M1_P3_ACT_PAIR_COUNTS')
    n_chunks=horizon//chunk_len
    n_pairs=n_fallen_pairs+n_standing_pairs
    n_lanes=2*n_pairs
    b_scale_np=np.asarray(b_scale_vec,dtype=np.float32)
    if b_scale_np.shape!=(23,) or not np.isfinite(b_scale_np).all() or not np.all(b_scale_np>0.):
        raise ValueError('M1_P3_ACT_SCALE_VEC')
    exp_mask_np=b_scale_np>.20
    ret_mask_np=~exp_mask_np
    if int(exp_mask_np.sum())!=14 or int(ret_mask_np.sum())!=9:raise ValueError('M1_P3_ACT_SCALE_GROUPS')
    # Authenticate actual native reset heights from fallen & standing templates (never guessed).
    fw0=fallen_tpl.info['m1_witness'];sw0=standing_tpl.info['m1_witness']
    if 'ground_group_load' not in fw0 or 'com_z' not in fw0:raise ValueError('M1_P3_ACT_WITNESS_FIELDS')
    reset_fallen_root_z=float(np.asarray(fw0['root_height']))
    reset_fallen_head_z=float(np.asarray(fw0['head'])[1])
    reset_fallen_com_z=float(np.asarray(fw0['com_z']))
    reset_standing_root_z=float(np.asarray(sw0['root_height']))
    reset_standing_head_z=float(np.asarray(sw0['head'])[1])
    reset_standing_com_z=float(np.asarray(sw0['com_z']))
    m_root_thr=float(reset_fallen_root_z+micro_root_delta)
    m_head_thr=float(reset_fallen_head_z+micro_head_delta)
    m_root_thr_j=jp.asarray(m_root_thr,jp.float32)
    m_head_thr_j=jp.asarray(m_head_thr,jp.float32)

    anchor_a=jp.asarray(anchor,jp.float32)
    lim_a=jp.asarray(limits,jp.float32)
    nm=jp.asarray(norm_mean,jp.float32);nv=jp.asarray(norm_var,jp.float32)
    reg_vec=jp.full((n_lanes,),jp.asarray(reg_scale,jp.float32),jp.float32)
    force_cap=jp.asarray(gates['force_nm'],jp.float32)
    joint_cap=jp.asarray(gates['joint_rad'],jp.float32)
    pen_cap=jp.asarray(-gates['contact_penetration_m'],jp.float32)
    guard_cap=jp.asarray(gates['forbidden_gap_m'],jp.float32)
    has_cap_vec='cap_vec' in gates
    cap_vec=jp.asarray(gates['cap_vec'],jp.float32) if has_cap_vec else None

    is_stand_pair_np=np.arange(n_pairs)>=n_fallen_pairs
    is_stand_np=np.repeat(is_stand_pair_np,2)
    is_arm_b_np=(np.arange(n_lanes)%2)==1
    is_stand=jp.asarray(is_stand_np)
    is_arm_b=jp.asarray(is_arm_b_np)
    b_scale_j=jp.asarray(b_scale_np,jp.float32)
    lane_f_scale=jp.where(is_arm_b[:,None],
        jp.broadcast_to(b_scale_j[None,:],(n_lanes,23)),
        jp.full((n_lanes,23),HUMANUP_M1_P3_FALLEN_STD,jp.float32))
    init_env=jax.tree_util.tree_map(
        lambda f,s:jp.where(is_stand.reshape((n_lanes,)+(1,)*f.ndim),
            jp.broadcast_to(s[None],(n_lanes,)+s.shape),
            jp.broadcast_to(f[None],(n_lanes,)+f.shape)),fallen_tpl,standing_tpl)
    init_env=init_env.replace(info={**init_env.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32),
        'm1_regularization':reg_vec})
    # Verify exact pair-matched initial physical state before dispatching any physics.
    qpos0=np.asarray(init_env.data.qpos);qvel0=np.asarray(init_env.data.qvel)
    ctrl0=np.asarray(init_env.data.ctrl);obs0=np.asarray(init_env.obs)
    idx0=np.asarray(init_env.info['m1_index'])
    pair_init_ok=bool(
        np.array_equal(qpos0[0::2],qpos0[1::2]) and np.array_equal(qvel0[0::2],qvel0[1::2])
        and np.array_equal(ctrl0[0::2],ctrl0[1::2]) and np.array_equal(obs0[0::2],obs0[1::2])
        and np.array_equal(idx0[0::2],idx0[1::2]))
    del qpos0,qvel0,ctrl0,obs0,idx0

    cell_masks=(
        ('A_fallen',(~is_stand)&(~is_arm_b)),
        ('B_fallen',(~is_stand)&is_arm_b),
        ('A_standing',is_stand&(~is_arm_b)),
        ('B_standing',is_stand&is_arm_b))

    def run_chunk(carry_in,eps_pair_chunk):
        def step_fn(carry,eps_pair_t):
            env_s,ep_ticks,bilat_run,ep1_done,ep1_e_run,ep1_m_run=carry
            obs_n=tr.humanup_m1_normalize(jp,env_s.obs,nm,nv)
            # Privileged actor on frozen P3 CP4 (params, prior_head, normalizer, reg_scale all frozen).
            res,old_out,_,_,_=humanup_m1_rma_apply_prior(jax,jp,params,obs_n,jp.asarray(False),prior_head)
            b_cond,c_ctr,sigma_scale=humanup_m1_p3_prior_condition(jp,env_s.obs,anchor_a,fallen_std_scale=lane_f_scale)
            mu_z=(1.-b_cond)*.1*old_out+res
            z_std=sigma_scale*jp.broadcast_to(params['std'],mu_z.shape)
            eps_t=jp.repeat(eps_pair_t,2,axis=0)
            z_sample=mu_z+z_std*eps_t
            a_env=c_ctr+z_sample
            env_in=env_s.replace(info={**env_s.info,'m1_regularization':reg_vec})
            delivered=task.step(env_in,a_env)
            w=delivered.info['m1_witness']
            substeps=delivered.info['m1_substeps']
            done_b=delivered.done!=0
            timeout_b=delivered.info['truncation']!=0
            phys_b=delivered.info['m1_physical_fault']
            src_b=delivered.info['m1_source_fault']
            fatal_b=phys_b|src_b
            chatter=delivered.info['m1_chatter_peak']
            next_ticks=ep_ticks+jp.asarray(1,jp.int32)
            j_f=w['joint_excess']>joint_cap
            p_f=w['ground_gap']<pen_cap
            g_f=w['guard_gap']<guard_cap
            envp=(w['root_speed']>2.5)|(w['root_height']<0.)|(w['root_height']>1.2)
            wit=j_f|p_f|g_f|envp
            n_causes=j_f.astype(jp.int32)+p_f.astype(jp.int32)+g_f.astype(jp.int32)+envp.astype(jp.int32)
            multi_fault=n_causes>=2
            gload=w['ground_group_load']
            com_z=w['com_z']
            gsum=jp.sum(gload,axis=-1)
            part_abs=jp.abs(gsum-w['ground_load'])
            part_rel=part_abs/jp.maximum(w['ground_load'],jp.asarray(1.,jp.float32))
            foot_abs=jp.abs(gload[:,0]-jp.sum(w['foot_load'],axis=-1))
            other_abs=jp.abs(jp.sum(gload[:,1:],axis=-1)-w['other_load'])
            part_ok=(jp.all((part_abs<=1e-3)|(part_rel<=1e-5))&
                     jp.all(foot_abs<=1e-3)&jp.all(other_abs<=1e-3))
            finite=(jp.all(jp.isfinite(delivered.obs))&jp.all(jp.isfinite(delivered.reward))&
                jp.all(jp.isfinite(delivered.data.qpos))&jp.all(jp.isfinite(delivered.data.qvel))&
                jp.all(jp.isfinite(mu_z))&jp.all(jp.isfinite(z_std))&
                jp.all(jp.isfinite(z_sample))&jp.all(jp.isfinite(a_env))&
                jp.all(jp.isfinite(gload))&jp.all(jp.isfinite(com_z)))
            clock_ok=(jp.all(delivered.info['steps']==next_ticks)&
                jp.all(delivered.info['m1_tick']==next_ticks)&
                jp.all(timeout_b==((next_ticks==HUMANUP_M1_TIMEOUT)&~fatal_b)))
            technical=(~finite|~clock_ok|~part_ok|~jp.all(w['valid'])|jp.any(w['unknown']>0)|
                ~jp.all(w['no_external'])|jp.any(w['force_excess']>force_cap)|
                jp.any(w['command_excess']>force_cap)|jp.any(chatter>=tr.HUMANUP_M1_CHATTER_EDGES)|
                jp.any((substeps<1)|(substeps>20))|jp.any(phys_b&~wit)|jp.any(wit&~phys_b)|
                jp.any((substeps<20)&~phys_b)|jp.any(fatal_b&~done_b)|jp.any(fatal_b&timeout_b))
            # Preserve exact per-lane stratum on real done; zero blanket reset at chunk boundary.
            next_env=humanup_m1_merge_two_templates(jax,jp,fallen_tpl,standing_tpl,delivered,done_b,is_stand)
            next_env=next_env.replace(info={**next_env.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32),
                'm1_regularization':reg_vec})
            bw=w['bw']
            l_f=w['foot_load'][:,0]>=.10*bw;r_f=w['foot_load'][:,1]>=.10*bw;oc=w['other_load']>.01*bw
            nf_all=~fatal_b
            bilat=nf_all&l_f&r_f&~oc;sfoot=nf_all&(l_f^r_f)&~oc;any_f=nf_all&(l_f|r_f)
            bilat_cur=jp.where(bilat,bilat_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            bilat_nxt=jp.where(done_b,jp.asarray(0,jp.int32),bilat_cur)
            ep_nxt=jp.where(done_b,jp.asarray(0,jp.int32),next_ticks)
            # First-episode witness tracking (before reset; fatal/post-reset NEVER credited).
            rz=w['root_height'];hz=w['head'][:,1];up_v=w['up']
            in_ep1=~ep1_done
            ep1_nf=in_ep1&nf_all
            e_hit=ep1_nf&(rz>=HUMANUP_M1_P2_EARLY_ROOT_Z)&(hz>=HUMANUP_M1_P2_EARLY_HEAD_Z)
            m_hit=ep1_nf&(rz>=m_root_thr_j)&(hz>=m_head_thr_j)
            ep1_e_cur=jp.where(e_hit,ep1_e_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            ep1_m_cur=jp.where(m_hit,ep1_m_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            ep1_done_nxt=ep1_done|done_b
            ep1_e_nxt=jp.where(done_b,jp.asarray(0,jp.int32),ep1_e_cur)
            ep1_m_nxt=jp.where(done_b,jp.asarray(0,jp.int32),ep1_m_cur)

            # Actuation & kinematic quantities (endpoint-matched at end of control).
            q_j=delivered.data.qpos[:,7:];qd_j=delivered.data.qvel[:,6:]
            req_t=delivered.info.get('m1_source_target',jp.zeros((n_lanes,23),jp.float32))
            exec_t=delivered.info.get('m1_target',jp.zeros((n_lanes,23),jp.float32))
            tclamp=delivered.info.get('m1_target_clamp',jp.zeros((n_lanes,23),jp.float32))
            tclamp_hit=(tclamp>0.).astype(jp.float32)
            tclamp_any=jp.any(tclamp>0.,axis=-1)
            tau=delivered.info.get('m1_last_torque',jp.zeros((n_lanes,23),jp.float32))
            tau_sat_j=((jp.abs(tau)>=.99*cap_vec).astype(jp.float32)
                if has_cap_vec else jp.zeros((n_lanes,23),jp.float32))
            tau_sat_lane=jp.mean(tau_sat_j,axis=-1)
            mech_p=tau*qd_j
            j_exc=jp.maximum(jp.maximum(lim_a[:,0]-q_j,q_j-lim_a[:,1]),0.)
            j_fault_vec=(j_exc>joint_cap).astype(jp.float32)
            raw_clip_lane=jp.mean((jp.abs(a_env)>=10.).astype(jp.float32),axis=-1)
            act_spread_lane=jp.sqrt(jp.mean((a_env-c_ctr)**2,axis=-1))
            early_all=nf_all&(rz>=HUMANUP_M1_P2_EARLY_ROOT_Z)&(hz>=HUMANUP_M1_P2_EARLY_HEAD_Z)
            micro_all=nf_all&(rz>=m_root_thr_j)&(hz>=m_head_thr_j)
            motion_all=nf_all&(rz>=.15)&(hz>=.25)

            def cell_agg(cm):
                cnt=jp.sum(cm.astype(jp.float32))
                nf=cm&nf_all;nf_c=jp.sum(nf.astype(jp.float32))
                dd=cm&done_b;ep2=cm&ep1_done
                c2=cm[:,None];nf2=nf[:,None]
                return dict(
                    count=cnt,substeps=jp.sum(jp.where(cm,substeps,0)),
                    valid_nf=nf_c,done=jp.sum(dd.astype(jp.float32)),
                    fatal=jp.sum((cm&fatal_b).astype(jp.float32)),
                    timeout=jp.sum((cm&timeout_b).astype(jp.float32)),
                    true_resets=jp.sum(dd.astype(jp.float32)),
                    ep1_count=jp.sum((cm&in_ep1).astype(jp.float32)),
                    ep1_nf=jp.sum((cm&ep1_nf).astype(jp.float32)),
                    ep1_fatal=jp.sum((cm&in_ep1&fatal_b).astype(jp.float32)),
                    ep2_count=jp.sum(ep2.astype(jp.float32)),
                    ep2_nf=jp.sum((ep2&nf_all).astype(jp.float32)),
                    ep2_fatal=jp.sum((ep2&fatal_b).astype(jp.float32)),
                    joint_fault=jp.sum((cm&j_f).astype(jp.float32)),
                    pen_fault=jp.sum((cm&p_f).astype(jp.float32)),
                    guard_fault=jp.sum((cm&g_f).astype(jp.float32)),
                    env_fault=jp.sum((cm&envp).astype(jp.float32)),
                    multi_fault_overlap=jp.sum((cm&multi_fault).astype(jp.float32)),
                    joint_fault_vec=jp.sum(jp.where(c2,j_fault_vec,0.),axis=0),
                    done_len_sum=jp.sum(jp.where(dd,next_ticks.astype(jp.float32),0.)),
                    rew_nonterm_sum=jp.sum(jp.where(cm&~done_b,delivered.reward,0.)),
                    rew_term_sum=jp.sum(jp.where(dd,delivered.reward,0.)),
                    nf_rz_sum=jp.sum(jp.where(nf,rz,0.)),nf_rz_max=jp.max(jp.where(nf,rz,-1e9)),
                    nf_hz_sum=jp.sum(jp.where(nf,hz,0.)),nf_hz_max=jp.max(jp.where(nf,hz,-1e9)),
                    nf_comz_sum=jp.sum(jp.where(nf,com_z,0.)),nf_comz_max=jp.max(jp.where(nf,com_z,-1e9)),
                    nf_up_sum=jp.sum(jp.where(nf,up_v,0.)),nf_up_max=jp.max(jp.where(nf,up_v,-1e9)),
                    nf_early_sum=jp.sum((cm&early_all).astype(jp.float32)),
                    nf_micro_sum=jp.sum((cm&micro_all).astype(jp.float32)),
                    nf_motion_ms_sum=jp.sum((cm&motion_all).astype(jp.float32)),
                    nf_up_065_sum=jp.sum((nf&(up_v>=.65)).astype(jp.float32)),
                    nf_up_090_sum=jp.sum((nf&(up_v>=.90)).astype(jp.float32)),
                    nf_bilat_sum=jp.sum((cm&bilat).astype(jp.float32)),
                    nf_sfoot_sum=jp.sum((cm&sfoot).astype(jp.float32)),
                    nf_any_foot_sum=jp.sum((cm&any_f).astype(jp.float32)),
                    nf_other_c_sum=jp.sum((nf&oc).astype(jp.float32)),
                    max_bilat_dwell=jp.max(jp.where(cm,bilat_cur,0)),
                    raw_clip_sum=jp.sum(jp.where(cm,raw_clip_lane,0.)),
                    tclamp_any_sum=jp.sum((cm&tclamp_any).astype(jp.float32)),
                    tau_sat_sum=jp.sum(jp.where(cm,tau_sat_lane,0.)),
                    act_spread_sum=jp.sum(jp.where(cm,act_spread_lane,0.)),
                    # Per-joint 23D passive summaries (all dispatched controls in cell)
                    q_sum=jp.sum(jp.where(c2,q_j,0.),axis=0),
                    q_min=jp.min(jp.where(c2,q_j,1e9),axis=0),
                    q_max=jp.max(jp.where(c2,q_j,-1e9),axis=0),
                    qd_abs_sum=jp.sum(jp.where(c2,jp.abs(qd_j),0.),axis=0),
                    qd_abs_max=jp.max(jp.where(c2,jp.abs(qd_j),0.),axis=0),
                    req_t_sum=jp.sum(jp.where(c2,req_t,0.),axis=0),
                    exec_t_sum=jp.sum(jp.where(c2,exec_t,0.),axis=0),
                    tclamp_hits=jp.sum(jp.where(c2,tclamp_hit,0.),axis=0),
                    tclamp_mag_sum=jp.sum(jp.where(c2,tclamp,0.),axis=0),
                    tclamp_max=jp.max(jp.where(c2,tclamp,0.),axis=0),
                    tau_abs_sum=jp.sum(jp.where(c2,jp.abs(tau),0.),axis=0),
                    tau_abs_max=jp.max(jp.where(c2,jp.abs(tau),0.),axis=0),
                    tau_sat_j_sum=jp.sum(jp.where(c2,tau_sat_j,0.),axis=0),
                    power_sum=jp.sum(jp.where(c2,mech_p,0.),axis=0),
                    power_abs_sum=jp.sum(jp.where(c2,jp.abs(mech_p),0.),axis=0),
                    power_pos_sum=jp.sum(jp.where(c2,jp.maximum(mech_p,0.),0.),axis=0),
                    power_abs_max=jp.max(jp.where(c2,jp.abs(mech_p),0.),axis=0),
                    mu_z_abs_sum=jp.sum(jp.where(c2,jp.abs(mu_z),0.),axis=0),
                    res_abs_sum=jp.sum(jp.where(c2,jp.abs(res),0.),axis=0),
                    z_std_sum=jp.sum(jp.where(c2,z_std,0.),axis=0),
                    sigma_scale_sum=jp.sum(jp.where(c2,sigma_scale,0.),axis=0),
                    # Ground-only 7-group contact load decomposition (valid nonfatal + all)
                    nf_foot_load_sum=jp.sum(jp.where(nf2,w['foot_load'],0.),axis=0),
                    nf_other_load_sum=jp.sum(jp.where(nf,w['other_load'],0.)),
                    nf_ground_load_sum=jp.sum(jp.where(nf,w['ground_load'],0.)),
                    nf_gload_sum=jp.sum(jp.where(nf2,gload,0.),axis=0),
                    nf_gload_max=jp.max(jp.where(nf2,gload,0.),axis=0),
                    nf_gload_active_sum=jp.sum(jp.where(nf2,(gload>.01*bw[:,None]).astype(jp.float32),0.),axis=0))

            cells={cname:cell_agg(cm) for cname,cm in cell_masks}
            diag=dict(technical=technical,part_ok=part_ok,
                part_max_abs_err=jp.max(part_abs),part_max_rel_err=jp.max(part_rel),
                foot_max_abs_err=jp.max(foot_abs),other_max_abs_err=jp.max(other_abs),
                clock_ok=clock_ok,finite=finite,cells=cells)
            # Compact per-lane trace (~179 MiB per 32-step chunk on GPU; moved to host RAM per chunk).
            lane_t=dict(
                qpos=delivered.data.qpos,qvel=delivered.data.qvel,
                a_env=a_env,req_target=req_t,exec_target=exec_t,torque=tau,
                ground_group_load=gload,foot_load=w['foot_load'],
                other_load=w['other_load'],ground_load=w['ground_load'],
                rz=rz,hz=hz,com_z=com_z,up=up_v,reward=delivered.reward,
                in_ep1=in_ep1,done=done_b,fatal=fatal_b,timeout=timeout_b,
                bilat=bilat,single_foot=sfoot,e_hit=e_hit,m_hit=m_hit,
                ep1_e_cur=ep1_e_cur.astype(jp.int16),ep1_m_cur=ep1_m_cur.astype(jp.int16),
                bilat_cur=bilat_cur.astype(jp.int16),ep_tick=next_ticks.astype(jp.int16),
                substeps=substeps.astype(jp.int16))
            nxt=(next_env,ep_nxt,bilat_nxt,ep1_done_nxt,ep1_e_nxt,ep1_m_nxt)
            return nxt,(diag,lane_t)
        return jax.lax.scan(step_fn,carry_in,eps_pair_chunk)

    run_chunk_jit=jax.jit(run_chunk)
    chunk_keys=jax.random.split(jax.random.PRNGKey(seed),n_chunks)
    carry=(init_env,jp.zeros((n_lanes,),jp.int32),jp.zeros((n_lanes,),jp.int32),
           jp.zeros((n_lanes,),jp.bool_),jp.zeros((n_lanes,),jp.int32),jp.zeros((n_lanes,),jp.int32))
    diag_chunks=[];lane_chunks=[]
    for ci in range(n_chunks):
        eps_pair_chunk=jax.random.normal(chunk_keys[ci],(chunk_len,n_pairs,23),dtype=jp.float32)
        carry,(d_out,l_out)=run_chunk_jit(carry,eps_pair_chunk)
        diag_chunks.append(jax.tree_util.tree_map(np.asarray,d_out))
        lane_chunks.append(jax.tree_util.tree_map(np.asarray,l_out))
        del d_out,l_out,eps_pair_chunk

    # Concatenate host NumPy arrays across continuous 2x32=64 horizon (ZERO blanket reset at 32).
    def cat_tree(chunks):
        return jax.tree_util.tree_map(lambda *xs:np.concatenate(xs,axis=0),*chunks)
    diag_all=cat_tree(diag_chunks);del diag_chunks
    lane_all=cat_tree(lane_chunks);del lane_chunks

    tech_any=bool(np.any(diag_all['technical']))
    part_ok_all=bool(np.all(diag_all['part_ok']))
    clock_ok_all=bool(np.all(diag_all['clock_ok']))
    finite_all=bool(np.all(diag_all['finite']))
    part_err=dict(
        partition_conservation_ok=part_ok_all,
        max_ground_partition_abs_err_n=float(np.max(diag_all['part_max_abs_err'])),
        max_ground_partition_rel_err=float(np.max(diag_all['part_max_rel_err'])),
        max_foot_group_abs_err_n=float(np.max(diag_all['foot_max_abs_err'])),
        max_other_group_abs_err_n=float(np.max(diag_all['other_max_abs_err'])))

    # Verify standing tick-0 A==B parity (at b=1, A and B distributions & CRN noise are identical!).
    if n_standing_pairs>0:
        s_a=2*np.arange(n_fallen_pairs,n_pairs)
        s_b=s_a+1
        st0_a_err=float(np.max(np.abs(lane_all['a_env'][0,s_b]-lane_all['a_env'][0,s_a])))
        st0_q_err=float(np.max(np.abs(lane_all['qpos'][0,s_b]-lane_all['qpos'][0,s_a])))
        standing_tick0_parity_ok=bool(st0_a_err<=1e-5 and st0_q_err<=1e-5)
    else:
        st0_a_err=0.;st0_q_err=0.;standing_tick0_parity_ok=True

    # Aggregate streaming cell reports across all 64 steps.
    j_names=list(joints) if (joints is not None and len(joints)==23) else [f'j{i}' for i in range(23)]
    caps_np=np.asarray(gates['cap_vec'],dtype=np.float32) if has_cap_vec else np.ones(23,dtype=np.float32)
    cell_reports={}
    total_substeps=0;total_dispatched=0
    for cname,_ in cell_masks:
        cd=diag_all['cells'][cname]
        cnt=int(round(float(np.sum(cd['count']))))
        sub=int(np.sum(cd['substeps']))
        nf_cnt=int(round(float(np.sum(cd['valid_nf']))))
        done_c=int(round(float(np.sum(cd['done']))))
        fat_c=int(round(float(np.sum(cd['fatal']))))
        to_c=int(round(float(np.sum(cd['timeout']))))
        total_substeps+=sub;total_dispatched+=cnt
        denom=max(cnt,1);nf_d=max(nf_cnt,1)
        # Per-joint summaries
        q_mean=np.sum(cd['q_sum'],axis=0)/denom
        q_min=np.min(cd['q_min'],axis=0)
        q_max=np.max(cd['q_max'],axis=0)
        qd_abs_mean=np.sum(cd['qd_abs_sum'],axis=0)/denom
        qd_abs_max=np.max(cd['qd_abs_max'],axis=0)
        req_mean=np.sum(cd['req_t_sum'],axis=0)/denom
        exec_mean=np.sum(cd['exec_t_sum'],axis=0)/denom
        tc_rate=np.sum(cd['tclamp_hits'],axis=0)/denom
        tc_mag_mean=np.sum(cd['tclamp_mag_sum'],axis=0)/denom
        tc_max=np.max(cd['tclamp_max'],axis=0)
        tau_abs_mean=np.sum(cd['tau_abs_sum'],axis=0)/denom
        tau_abs_max=np.max(cd['tau_abs_max'],axis=0)
        tau_sat_j=np.sum(cd['tau_sat_j_sum'],axis=0)/denom
        p_mean=np.sum(cd['power_sum'],axis=0)/denom
        p_abs_mean=np.sum(cd['power_abs_sum'],axis=0)/denom
        p_pos_mean=np.sum(cd['power_pos_sum'],axis=0)/denom
        p_abs_max=np.max(cd['power_abs_max'],axis=0)
        mu_abs_mean=np.sum(cd['mu_z_abs_sum'],axis=0)/denom
        res_abs_mean=np.sum(cd['res_abs_sum'],axis=0)/denom
        zstd_mean=np.sum(cd['z_std_sum'],axis=0)/denom
        sscale_mean=np.sum(cd['sigma_scale_sum'],axis=0)/denom
        jf_vec=np.sum(cd['joint_fault_vec'],axis=0)
        per_joint=[dict(
            joint=j_names[i],group=('expanded_14' if exp_mask_np[i] else 'retained_9'),
            cap_nm=float(caps_np[i]),
            sigma_scale_mean=float(sscale_mean[i]),z_std_mean=float(zstd_mean[i]),
            mu_z_abs_mean=float(mu_abs_mean[i]),residual_abs_mean=float(res_abs_mean[i]),
            q_mean=float(q_mean[i]),q_min=float(q_min[i]),q_max=float(q_max[i]),
            qd_abs_mean=float(qd_abs_mean[i]),qd_abs_max=float(qd_abs_max[i]),
            requested_target_mean=float(req_mean[i]),executed_target_mean=float(exec_mean[i]),
            target_clamp_rate=float(tc_rate[i]),target_clamp_mean_rad=float(tc_mag_mean[i]),
            target_clamp_max_rad=float(tc_max[i]),
            torque_abs_mean_nm=float(tau_abs_mean[i]),torque_abs_max_nm=float(tau_abs_max[i]),
            torque_sat_rate=float(tau_sat_j[i]),
            mech_power_endpoint_mean_w=float(p_mean[i]),mech_power_endpoint_abs_mean_w=float(p_abs_mean[i]),
            mech_power_endpoint_pos_mean_w=float(p_pos_mean[i]),mech_power_endpoint_abs_max_w=float(p_abs_max[i]),
            joint_fault_count=int(round(float(jf_vec[i])))) for i in range(23)]
        def grp_sum(mask):
            return dict(
                joint_count=int(mask.sum()),
                sigma_scale_mean=float(np.mean(sscale_mean[mask])),
                z_std_mean=float(np.mean(zstd_mean[mask])),
                mu_z_abs_mean=float(np.mean(mu_abs_mean[mask])),
                residual_abs_mean=float(np.mean(res_abs_mean[mask])),
                target_clamp_rate_mean=float(np.mean(tc_rate[mask])),
                torque_abs_mean_nm=float(np.mean(tau_abs_mean[mask])),
                torque_sat_rate_mean=float(np.mean(tau_sat_j[mask])),
                mech_power_endpoint_abs_mean_w=float(np.mean(p_abs_mean[mask])),
                joint_fault_total=int(round(float(np.sum(jf_vec[mask])))))
        gload_mean=np.sum(cd['nf_gload_sum'],axis=0)/nf_d
        gload_max=np.max(cd['nf_gload_max'],axis=0)
        gload_act=np.sum(cd['nf_gload_active_sum'],axis=0)/nf_d
        ground_groups={g:dict(
            nf_mean_n=float(gload_mean[gi]),nf_max_n=float(gload_max[gi]),
            nf_active_rate=float(gload_act[gi])) for gi,g in enumerate(HUMANUP_M1_GROUND_LOAD_GROUPS)}
        ep1_c=int(round(float(np.sum(cd['ep1_count']))))
        ep1_nf_c=int(round(float(np.sum(cd['ep1_nf']))))
        ep1_f_c=int(round(float(np.sum(cd['ep1_fatal']))))
        ep2_c=int(round(float(np.sum(cd['ep2_count']))))
        ep2_nf_c=int(round(float(np.sum(cd['ep2_nf']))))
        ep2_f_c=int(round(float(np.sum(cd['ep2_fatal']))))
        cell_reports[cname]=dict(
            dispatched_controls=cnt,actual_mjx_substeps=sub,
            valid_nonfatal_controls=nf_cnt,done=done_c,fatal=fat_c,
            fatal_rate=float(fat_c/denom),timeout=to_c,true_resets=int(round(float(np.sum(cd['true_resets'])))),
            first_episode=dict(dispatched_controls=ep1_c,valid_nonfatal_controls=ep1_nf_c,
                fatal=ep1_f_c,fatal_rate=float(ep1_f_c/max(ep1_c,1))),
            secondary_episodes=dict(dispatched_controls=ep2_c,valid_nonfatal_controls=ep2_nf_c,
                fatal=ep2_f_c,fatal_rate=float(ep2_f_c/max(ep2_c,1))),
            fault_causes=dict(
                joint_fault=int(round(float(np.sum(cd['joint_fault'])))),
                pen_fault=int(round(float(np.sum(cd['pen_fault'])))),
                guard_fault=int(round(float(np.sum(cd['guard_fault'])))),
                env_fault=int(round(float(np.sum(cd['env_fault'])))),
                multi_fault_overlap=int(round(float(np.sum(cd['multi_fault_overlap']))))),
            mean_done_ep_len=float(np.sum(cd['done_len_sum'])/done_c) if done_c>0 else None,
            nonterminal_mean_reward=float(np.sum(cd['rew_nonterm_sum'])/(cnt-done_c)) if cnt>done_c else None,
            terminal_mean_reward=float(np.sum(cd['rew_term_sum'])/done_c) if done_c>0 else None,
            nf_mean_root_z=float(np.sum(cd['nf_rz_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_root_z=float(np.max(cd['nf_rz_max'])) if nf_cnt>0 else 0.,
            nf_mean_head_z=float(np.sum(cd['nf_hz_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_head_z=float(np.max(cd['nf_hz_max'])) if nf_cnt>0 else 0.,
            nf_mean_com_z=float(np.sum(cd['nf_comz_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_com_z=float(np.max(cd['nf_comz_max'])) if nf_cnt>0 else 0.,
            nf_mean_up=float(np.sum(cd['nf_up_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_up=float(np.max(cd['nf_up_max'])) if nf_cnt>0 else 0.,
            nf_early_e_controls=int(round(float(np.sum(cd['nf_early_sum'])))),
            nf_micro_m_controls=int(round(float(np.sum(cd['nf_micro_sum'])))),
            nf_motion_ms_controls=int(round(float(np.sum(cd['nf_motion_ms_sum'])))),
            nf_up_065_controls=int(round(float(np.sum(cd['nf_up_065_sum'])))),
            nf_up_090_controls=int(round(float(np.sum(cd['nf_up_090_sum'])))),
            nf_bilateral_rate=float(np.sum(cd['nf_bilat_sum'])/nf_d),
            nf_single_foot_rate=float(np.sum(cd['nf_sfoot_sum'])/nf_d),
            nf_any_foot_rate=float(np.sum(cd['nf_any_foot_sum'])/nf_d),
            nf_other_ground_rate=float(np.sum(cd['nf_other_c_sum'])/nf_d),
            max_bilat_dwell=int(np.max(cd['max_bilat_dwell'])) if cnt>0 else 0,
            nf_mean_foot_load_n=[float(x/nf_d) for x in np.sum(cd['nf_foot_load_sum'],axis=0)],
            nf_mean_other_load_n=float(np.sum(cd['nf_other_load_sum'])/nf_d),
            nf_mean_ground_load_n=float(np.sum(cd['nf_ground_load_sum'])/nf_d),
            ground_group_load=ground_groups,
            raw_clip_rate=float(np.sum(cd['raw_clip_sum'])/denom),
            target_clamp_any_rate=float(np.sum(cd['tclamp_any_sum'])/denom),
            torque_sat_rate=float(np.sum(cd['tau_sat_sum'])/denom),
            action_spread_rms=float(np.sum(cd['act_spread_sum'])/denom),
            actuator_groups=dict(expanded_14=grp_sum(exp_mask_np),retained_9=grp_sum(ret_mask_np)),
            mech_power_note='endpoint proxy tau*qdot at end of each 20-substep control (not substep integral)',
            per_joint=per_joint)

    # Compact exact per-lane & per-pair first-episode record across ALL n_pairs (failures=False, never excluded).
    in1=lane_all['in_ep1']
    nf1=in1&(~lane_all['fatal'])
    ep1_len=np.sum(in1,axis=0).astype(np.int16)
    ep1_nf_len=np.sum(nf1,axis=0).astype(np.int16)
    ep1_fatal=np.any(in1&lane_all['fatal'],axis=0)
    ep1_timeout=np.any(in1&lane_all['timeout'],axis=0)
    ep1_e_hits=np.sum(lane_all['e_hit'],axis=0).astype(np.int16)
    ep1_m_hits=np.sum(lane_all['m_hit'],axis=0).astype(np.int16)
    ep1_e_max_dwell=np.max(lane_all['ep1_e_cur'],axis=0).astype(np.int16)
    ep1_m_max_dwell=np.max(lane_all['ep1_m_cur'],axis=0).astype(np.int16)
    ep1_e_dwell3=ep1_e_max_dwell>=dwell_controls
    ep1_m_dwell3=ep1_m_max_dwell>=dwell_controls
    ep1_nf_max_rz=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['rz'],-1e9),axis=0),0.).astype(np.float32)
    ep1_nf_max_hz=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['hz'],-1e9),axis=0),0.).astype(np.float32)
    ep1_nf_max_comz=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['com_z'],-1e9),axis=0),0.).astype(np.float32)
    ep1_nf_max_up=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['up'],-1e9),axis=0),0.).astype(np.float32)
    ep1_max_bilat_dwell=np.max(np.where(in1,lane_all['bilat_cur'],0),axis=0).astype(np.int16)
    ep1_bilat_ctrl=np.sum(in1&lane_all['bilat'],axis=0).astype(np.int16)
    ep1_sfoot_ctrl=np.sum(in1&lane_all['single_foot'],axis=0).astype(np.int16)

    # First-episode survival summary for both strata & arms
    for cname,sl_idx in (('A_fallen',2*np.arange(n_fallen_pairs)),
                         ('B_fallen',2*np.arange(n_fallen_pairs)+1),
                         ('A_standing',2*np.arange(n_fallen_pairs,n_pairs)),
                         ('B_standing',2*np.arange(n_fallen_pairs,n_pairs)+1)):
        if len(sl_idx)>0:
            cell_reports[cname]['first_episode'].update(
                lanes=int(len(sl_idx)),
                mean_survival_controls=float(np.mean(ep1_len[sl_idx])),
                survived_full_horizon_count=int(np.sum((ep1_len[sl_idx]==horizon)&(~ep1_fatal[sl_idx]))),
                fatal_episode_count=int(np.sum(ep1_fatal[sl_idx])),
                mean_nf_max_root_z=float(np.mean(ep1_nf_max_rz[sl_idx])),
                max_nf_max_root_z=float(np.max(ep1_nf_max_rz[sl_idx])),
                max_nf_max_head_z=float(np.max(ep1_nf_max_hz[sl_idx])),
                e_any_1ctrl_lanes=int(np.sum(ep1_e_hits[sl_idx]>0)),
                e_dwell3_lanes=int(np.sum(ep1_e_dwell3[sl_idx])),
                m_any_1ctrl_lanes=int(np.sum(ep1_m_hits[sl_idx]>0)),
                m_dwell3_lanes=int(np.sum(ep1_m_dwell3[sl_idx])))

    pair_records=dict(
        pair_id=np.arange(n_pairs,dtype=np.int32),
        is_standing=is_stand_pair_np.astype(np.bool_),
        a_ep1_len=ep1_len[0::2],b_ep1_len=ep1_len[1::2],
        a_ep1_nf_len=ep1_nf_len[0::2],b_ep1_nf_len=ep1_nf_len[1::2],
        a_ep1_fatal=ep1_fatal[0::2],b_ep1_fatal=ep1_fatal[1::2],
        a_ep1_timeout=ep1_timeout[0::2],b_ep1_timeout=ep1_timeout[1::2],
        a_ep1_e_hits=ep1_e_hits[0::2],b_ep1_e_hits=ep1_e_hits[1::2],
        a_ep1_m_hits=ep1_m_hits[0::2],b_ep1_m_hits=ep1_m_hits[1::2],
        a_ep1_e_max_dwell=ep1_e_max_dwell[0::2],b_ep1_e_max_dwell=ep1_e_max_dwell[1::2],
        a_ep1_m_max_dwell=ep1_m_max_dwell[0::2],b_ep1_m_max_dwell=ep1_m_max_dwell[1::2],
        a_ep1_e_dwell3=ep1_e_dwell3[0::2],b_ep1_e_dwell3=ep1_e_dwell3[1::2],
        a_ep1_m_dwell3=ep1_m_dwell3[0::2],b_ep1_m_dwell3=ep1_m_dwell3[1::2],
        a_ep1_nf_max_root_z=ep1_nf_max_rz[0::2],b_ep1_nf_max_root_z=ep1_nf_max_rz[1::2],
        a_ep1_nf_max_head_z=ep1_nf_max_hz[0::2],b_ep1_nf_max_head_z=ep1_nf_max_hz[1::2],
        a_ep1_nf_max_com_z=ep1_nf_max_comz[0::2],b_ep1_nf_max_com_z=ep1_nf_max_comz[1::2],
        a_ep1_nf_max_up=ep1_nf_max_up[0::2],b_ep1_nf_max_up=ep1_nf_max_up[1::2],
        a_ep1_max_bilat_dwell=ep1_max_bilat_dwell[0::2],b_ep1_max_bilat_dwell=ep1_max_bilat_dwell[1::2],
        a_ep1_bilat_ctrl=ep1_bilat_ctrl[0::2],b_ep1_bilat_ctrl=ep1_bilat_ctrl[1::2],
        a_ep1_sfoot_ctrl=ep1_sfoot_ctrl[0::2],b_ep1_sfoot_ctrl=ep1_sfoot_ctrl[1::2])

    # Select matched 64-step traces (predetermined baseline, global best valid B lift, E/M witness,
    # best A lift, B fatal + matching A, standing baseline & standing fatal). No reward cherry-picking.
    picked={}
    def pick(pid,tag):
        pid=int(pid)
        if 0<=pid<n_pairs:
            picked.setdefault(pid,[]).append(tag)
    for pid in range(min(3,n_fallen_pairs)):pick(pid,'fallen_predetermined_baseline')
    f_b_rz=pair_records['b_ep1_nf_max_root_z'][:n_fallen_pairs]
    f_a_rz=pair_records['a_ep1_nf_max_root_z'][:n_fallen_pairs]
    pick(int(np.argmax(f_b_rz)),'fallen_best_valid_B_lift')
    pick(int(np.argmax(f_a_rz)),'fallen_best_valid_A_lift')
    e_b_idx=np.flatnonzero(pair_records['b_ep1_e_dwell3'][:n_fallen_pairs])
    if len(e_b_idx)>0:
        best_e=e_b_idx[int(np.argmax(f_b_rz[e_b_idx]))]
        pick(int(best_e),'fallen_best_B_E_witness')
    m_b_idx=np.flatnonzero(pair_records['b_ep1_m_dwell3'][:n_fallen_pairs])
    if len(m_b_idx)>0:
        best_m=m_b_idx[int(np.argmax(f_b_rz[m_b_idx]))]
        pick(int(best_m),'fallen_best_B_M_witness')
    b_fat_a_surv=np.flatnonzero(pair_records['b_ep1_fatal'][:n_fallen_pairs]&(~pair_records['a_ep1_fatal'][:n_fallen_pairs]))
    if len(b_fat_a_surv)>0:
        pick(int(b_fat_a_surv[0]),'fallen_B_fatal_A_survived_sample')
    else:
        b_fat_any=np.flatnonzero(pair_records['b_ep1_fatal'][:n_fallen_pairs])
        if len(b_fat_any)>0:pick(int(b_fat_any[0]),'fallen_B_fatal_sample')
    for k in range(min(2,n_standing_pairs)):pick(n_fallen_pairs+k,'standing_predetermined_baseline')
    if n_standing_pairs>0:
        sb_fat=np.flatnonzero(pair_records['b_ep1_fatal'][n_fallen_pairs:])
        if len(sb_fat)>0:pick(int(n_fallen_pairs+sb_fat[0]),'standing_B_fatal_sample')

    trace_arrays={};trace_index=[]
    export_keys=('qpos','qvel','a_env','req_target','exec_target','torque',
        'ground_group_load','foot_load','other_load','ground_load',
        'rz','hz','com_z','up','reward','in_ep1','done','fatal','timeout',
        'bilat','single_foot','e_hit','m_hit','ep1_e_cur','ep1_m_cur','bilat_cur','ep_tick','substeps')
    for pid,tags in picked.items():
        la=2*pid;lb=2*pid+1
        st_name='standing' if is_stand_pair_np[pid] else 'fallen'
        pfx=f'pair{pid:04d}_{st_name}'
        for arm_lbl,ln in (('A',la),('B',lb)):
            for k in export_keys:
                trace_arrays[f'{pfx}_{arm_lbl}__{k}']=np.asarray(lane_all[k][:,ln])
        trace_index.append(dict(
            pair_id=pid,stratum=st_name,tags=tags,key_prefix=pfx,
            crn_seed=int(seed),a_lane=la,b_lane=lb,
            a_ep1=dict(len=int(ep1_len[la]),nf_len=int(ep1_nf_len[la]),fatal=bool(ep1_fatal[la]),
                nf_max_root_z=float(ep1_nf_max_rz[la]),nf_max_head_z=float(ep1_nf_max_hz[la]),
                nf_max_com_z=float(ep1_nf_max_comz[la]),nf_max_up=float(ep1_nf_max_up[la]),
                e_max_dwell=int(ep1_e_max_dwell[la]),m_max_dwell=int(ep1_m_max_dwell[la]),
                e_dwell3=bool(ep1_e_dwell3[la]),m_dwell3=bool(ep1_m_dwell3[la])),
            b_ep1=dict(len=int(ep1_len[lb]),nf_len=int(ep1_nf_len[lb]),fatal=bool(ep1_fatal[lb]),
                nf_max_root_z=float(ep1_nf_max_rz[lb]),nf_max_head_z=float(ep1_nf_max_hz[lb]),
                nf_max_com_z=float(ep1_nf_max_comz[lb]),nf_max_up=float(ep1_nf_max_up[lb]),
                e_max_dwell=int(ep1_e_max_dwell[lb]),m_max_dwell=int(ep1_m_max_dwell[lb]),
                e_dwell3=bool(ep1_e_dwell3[lb]),m_dwell3=bool(ep1_m_dwell3[lb]))))
    del lane_all

    dispatched_expected=n_lanes*horizon
    return dict(
        technical_fault=bool(tech_any or (not part_ok_all) or (not standing_tick0_parity_ok) or (not pair_init_ok) or (total_dispatched!=dispatched_expected)),
        raw_step_technical_fault=tech_any,
        clock_and_substeps_verified=bool(clock_ok_all and finite_all and total_substeps<=20*dispatched_expected),
        partition_conservation_ok=part_ok_all,
        partition_errors=part_err,
        standing_tick0_parity_ok=standing_tick0_parity_ok,
        standing_tick0_max_abs_a_env=st0_a_err,
        standing_tick0_max_abs_qpos=st0_q_err,
        pair_init_and_crn_verified=pair_init_ok,
        dispatched_controls_exact=(total_dispatched==dispatched_expected),
        dispatched_controls=total_dispatched,
        expected_dispatched_controls=dispatched_expected,
        actual_mjx_substeps=total_substeps,
        max_allowed_substeps=20*dispatched_expected,
        n_fallen_pairs=n_fallen_pairs,n_standing_pairs=n_standing_pairs,n_pairs=n_pairs,n_lanes=n_lanes,
        horizon=horizon,chunk_len=chunk_len,n_chunks=n_chunks,crn_seed=int(seed),
        reset_witness=dict(
            fallen_root_z=reset_fallen_root_z,fallen_head_z=reset_fallen_head_z,fallen_com_z=reset_fallen_com_z,
            standing_root_z=reset_standing_root_z,standing_head_z=reset_standing_head_z,standing_com_z=reset_standing_com_z,
            e_root_thr=float(HUMANUP_M1_P2_EARLY_ROOT_Z),e_head_thr=float(HUMANUP_M1_P2_EARLY_HEAD_Z),
            m_root_thr=m_root_thr,m_head_thr=m_head_thr,
            micro_root_delta=float(micro_root_delta),micro_head_delta=float(micro_head_delta),
            dwell_controls=int(dwell_controls)),
        cells=cell_reports,
        pair_records=pair_records,
        matched_traces=trace_arrays,
        matched_traces_index=trace_index)


def humanup_m1_stage1_env_map_probe(jax,jp,task,fallen_tpl,standing_tpl,limits,gates,
        params,norm_mean,norm_var,joint_abort_vec,*,
        n_fallen=HUMANUP_M1_STAGE1_ENV_MAP_FALLEN,n_standing=HUMANUP_M1_STAGE1_ENV_MAP_STANDING,
        horizon=HUMANUP_M1_STAGE1_ENV_MAP_HORIZON,chunk_len=HUMANUP_M1_STAGE1_ENV_MAP_CHUNK,
        seed=HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,joints=None,
        micro_root_delta=HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA,
        micro_head_delta=HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA,
        dwell_controls=HUMANUP_M1_P3_ACT_DWELL_CONTROLS,
        stage1_hf_map=False,ground_prim_names=None):
    """Candidate B ONLY integrated Stage I environment-mapping check (8,192 lanes = 6,554 fallen +
    1,638 standing; 2x32=64 continuous controls; ZERO Candidate A lanes; ZERO optimizer/normalizer
    updates). Fresh source-compatible direct Gaussian policy a_raw = mu_theta(obs) + std*eps
    (std=1.0, NO anchor/conditioning/CP4 prior/residual/per-actuator scaling).
    Tracks separated source-learning vs legacy-strict E/M witnesses, recovered post-old-trigger
    opportunities (joint-only vs timing-only), true 1ms integrated mechanical work, 7-group
    ground-only contact load partition conservation, and complete max-violation + fault witnesses.
    """
    import numpy as np
    if horizon<=0 or chunk_len<=0 or horizon%chunk_len!=0:raise ValueError('M1_S1_MAP_HORIZON_CHUNK')
    if n_fallen<1 or n_standing<0:raise ValueError('M1_S1_MAP_LANE_COUNTS')
    n_chunks=horizon//chunk_len
    n_lanes=n_fallen+n_standing
    j_abort_np=np.asarray(joint_abort_vec,dtype=np.float32)
    if j_abort_np.shape!=(23,) or not np.isfinite(j_abort_np).all():raise ValueError('M1_S1_MAP_J_ABORT')

    fw0=fallen_tpl.info['m1_witness'];sw0=standing_tpl.info['m1_witness']
    if 'ground_group_load' not in fw0 or 'com_z' not in fw0:raise ValueError('M1_S1_MAP_WITNESS_FIELDS')
    reset_fallen_root_z=float(np.asarray(fw0['root_height']))
    reset_fallen_head_z=float(np.asarray(fw0['head'])[1])
    reset_fallen_com_z=float(np.asarray(fw0['com_z']))
    reset_standing_root_z=float(np.asarray(sw0['root_height']))
    reset_standing_head_z=float(np.asarray(sw0['head'])[1])
    reset_standing_com_z=float(np.asarray(sw0['com_z']))
    m_root_thr=float(reset_fallen_root_z+micro_root_delta)
    m_head_thr=float(reset_fallen_head_z+micro_head_delta)
    m_root_thr_j=jp.asarray(m_root_thr,jp.float32)
    m_head_thr_j=jp.asarray(m_head_thr,jp.float32)

    nm=jp.asarray(norm_mean,jp.float32);nv=jp.asarray(norm_var,jp.float32)
    reg_vec=jp.ones((n_lanes,),jp.float32)
    force_cap=jp.asarray(gates['force_nm'],jp.float32)
    strict_joint_cap=jp.asarray(gates['joint_rad'],jp.float32)
    has_cap_vec='cap_vec' in gates
    cap_vec=jp.asarray(gates['cap_vec'],jp.float32) if has_cap_vec else None

    # Export actual fresh deterministic actor mean on fallen & standing reset templates (never assume 0).
    obs_tpl2=jp.stack([fallen_tpl.obs,standing_tpl.obs],axis=0)
    obs_tpl2_n=tr.humanup_m1_normalize(jp,obs_tpl2,nm,nv)
    mu_tpl2,_,_,_=humanup_m1_rma_apply_flag(jax,jp,params,obs_tpl2_n,jp.asarray(False))
    mu_tpl2_np=np.asarray(mu_tpl2,dtype=np.float32)
    std_init_np=np.asarray(params['std'],dtype=np.float32)
    init_policy_witness=dict(
        fallen_det_mu_min=float(mu_tpl2_np[0].min()),fallen_det_mu_max=float(mu_tpl2_np[0].max()),
        fallen_det_mu_l2=float(np.linalg.norm(mu_tpl2_np[0])),
        fallen_det_mu_vec=[float(x) for x in mu_tpl2_np[0]],
        standing_det_mu_min=float(mu_tpl2_np[1].min()),standing_det_mu_max=float(mu_tpl2_np[1].max()),
        standing_det_mu_l2=float(np.linalg.norm(mu_tpl2_np[1])),
        standing_det_mu_vec=[float(x) for x in mu_tpl2_np[1]],
        std_min=float(std_init_np.min()),std_max=float(std_init_np.max()),
        std_vec=[float(x) for x in std_init_np],
        direct_gaussian_no_anchor=True,no_cp4_prior=True,no_conditioning=True,no_hidden_lane_id=True)

    is_stand_np=np.arange(n_lanes)>=n_fallen
    is_stand=jp.asarray(is_stand_np)
    init_env=jax.tree_util.tree_map(
        lambda f,s:jp.where(is_stand.reshape((n_lanes,)+(1,)*f.ndim),
            jp.broadcast_to(s[None],(n_lanes,)+s.shape),
            jp.broadcast_to(f[None],(n_lanes,)+f.shape)),fallen_tpl,standing_tpl)
    init_env=init_env.replace(info={**init_env.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32),
        'm1_regularization':reg_vec})
    # Verify exact B-only stratum reset integrity before dispatching any physics.
    idx0=np.asarray(init_env.info['m1_index'])
    f_ok=bool(np.all(idx0[:n_fallen]==0))
    s_ok=bool(np.all(idx0[n_fallen:]==4)) if n_standing>0 else True
    reset_abi_ok=bool(f_ok and s_ok and int(idx0.size)==n_lanes)
    del idx0

    strata_masks=(('fallen',~is_stand),('standing',is_stand))

    def run_chunk(carry_in,eps_chunk):
        def step_fn(carry,eps_t):
            (env_s,ep_ticks,bilat_run,ep1_done,
             ep1_e_src_run,ep1_m_src_run,ep1_e_leg_run,ep1_m_leg_run,
             ep1_leg_comp,ep1_sh_seen,ep1_sh_post_run)=carry
            obs_n=tr.humanup_m1_normalize(jp,env_s.obs,nm,nv)
            # Fresh source-compatible direct Gaussian policy (privileged actor, std=1.0, NO anchor/prior).
            mu_theta,_,_,_=humanup_m1_rma_apply_flag(jax,jp,params,obs_n,jp.asarray(False))
            z_std=jp.broadcast_to(params['std'],mu_theta.shape)
            a_raw=mu_theta+z_std*eps_t
            env_in=env_s.replace(info={**env_s.info,'m1_regularization':reg_vec})
            delivered=task.step(env_in,a_raw)
            w=delivered.info['m1_witness']
            substeps=delivered.info['m1_substeps']
            done_b=delivered.done!=0
            timeout_b=delivered.info['truncation']!=0
            hard_phys_b=delivered.info['m1_physical_fault']
            src_b=delivered.info['m1_source_fault']
            fatal_b=hard_phys_b|src_b
            tech_step_b=delivered.info['m1_tech_fault']
            tech_bits_b=delivered.info.get('m1_tech_cause_bits',jp.zeros((n_lanes,),jp.int32))
            first_tech_sub_b=delivered.info.get('m1_first_tech_substep',jp.zeros((n_lanes,),jp.int32))
            h_jnt_b=delivered.info['m1_hard_joint_fault']
            h_pen_b=delivered.info['m1_hard_pen_fault']
            h_grd_b=delivered.info['m1_hard_guard_fault']
            h_cht_b=delivered.info['m1_hard_chatter_fault']
            h_sroot_b=delivered.info['m1_hard_severe_root_fault']
            if stage1_hf_map:
                h_self_b=delivered.info['m1_hard_self_fault']
                ms_gap_b=delivered.info['m1_mapped_self_gap']
                ms_agap_b=delivered.info['m1_mapped_self_analytic_gap']
                ms_aneg_noc_b=delivered.info['m1_ms_analytic_neg_no_contact']
                ms_nmax_b=delivered.info['m1_mapped_self_normal_max']
                ms_act_b=delivered.info['m1_mapped_self_active']
                ms_load_b=delivered.info['m1_mapped_self_loaded']
                lg_sh_gap_b=delivered.info['m1_legacy_guard_shadow_gap']
                g_deep_b=delivered.info['m1_ground_deepest_idx']
                fl_load_b=delivered.info['m1_floor_loaded_any']
                fl_unload_b=delivered.info['m1_floor_unloaded_any']
                fl_csep_b=delivered.info['m1_floor_cert_sep_any']
                fl_capp_b=delivered.info['m1_floor_cert_app_any']
                fl_inv_b=delivered.info['m1_floor_invalid_any']
                sh_fl_inv_b=delivered.info['m1_shadow_old_fl_inv']
                ms_csep_b=delivered.info['m1_ms_cert_sep_any']
                ms_capp_b=delivered.info['m1_ms_cert_app_any']
                ms_inv_b=delivered.info['m1_ms_invalid_any']
                sh_ms_inv_b=delivered.info['m1_shadow_old_ms_inv']
                oth_inv_b=delivered.info['m1_other_lf0_invalid']
                bnd_eq_b=delivered.info['m1_boundary_eq_any']
                jlim_fmax_b=delivered.info['m1_jlim_efc_max']
                jlim_g23_b=delivered.info['m1_jlim_gen_force_abs_max']
            else:
                h_self_b=jp.zeros((n_lanes,),jp.bool_)
                ms_gap_b=jp.ones((n_lanes,),jp.float32)
                ms_agap_b=jp.ones((n_lanes,),jp.float32)
                ms_aneg_noc_b=jp.zeros((n_lanes,),jp.bool_)
                ms_nmax_b=jp.zeros((n_lanes,),jp.float32)
                ms_act_b=jp.zeros((n_lanes,),jp.bool_)
                ms_load_b=jp.zeros((n_lanes,),jp.bool_)
                lg_sh_gap_b=jp.ones((n_lanes,),jp.float32)
                g_deep_b=jp.zeros((n_lanes,),jp.int32)
                fl_load_b=jp.zeros((n_lanes,),jp.bool_)
                fl_unload_b=jp.zeros((n_lanes,),jp.bool_)
                fl_csep_b=jp.zeros((n_lanes,),jp.bool_)
                fl_capp_b=jp.zeros((n_lanes,),jp.bool_)
                fl_inv_b=jp.zeros((n_lanes,),jp.bool_)
                sh_fl_inv_b=jp.zeros((n_lanes,),jp.bool_)
                ms_csep_b=jp.zeros((n_lanes,),jp.bool_)
                ms_capp_b=jp.zeros((n_lanes,),jp.bool_)
                ms_inv_b=jp.zeros((n_lanes,),jp.bool_)
                sh_ms_inv_b=jp.zeros((n_lanes,),jp.bool_)
                oth_inv_b=jp.zeros((n_lanes,),jp.bool_)
                bnd_eq_b=jp.zeros((n_lanes,),jp.bool_)
                jlim_fmax_b=jp.zeros((n_lanes,),jp.float32)
                jlim_g23_b=jp.zeros((n_lanes,23),jp.float32)
            hard_any_cause=tech_step_b|h_jnt_b|h_pen_b|h_grd_b|h_cht_b|h_sroot_b|h_self_b
            next_ticks=ep_ticks+jp.asarray(1,jp.int32)

            # Ground-only 7-group contact load partition conservation check
            gload=w['ground_group_load'];com_z=w['com_z']
            gsum=jp.sum(gload,axis=-1)
            part_abs=jp.abs(gsum-w['ground_load'])
            part_rel=part_abs/jp.maximum(w['ground_load'],jp.asarray(1.,jp.float32))
            foot_abs=jp.abs(gload[:,0]-jp.sum(w['foot_load'],axis=-1))
            other_abs=jp.abs(jp.sum(gload[:,1:],axis=-1)-w['other_load'])
            part_ok=(jp.all((part_abs<=1e-3)|(part_rel<=1e-5))&
                     jp.all(foot_abs<=1e-3)&jp.all(other_abs<=1e-3))

            raw_dpl=delivered.info['m1_raw_reward']['dof_pos_limits']
            w_dpl=delivered.info['m1_weighted_reward']['dof_pos_limits']
            work_s=delivered.info['m1_work_signed']
            work_p=delivered.info['m1_work_pos']
            work_a=delivered.info['m1_work_abs']
            finite=(jp.all(jp.isfinite(delivered.obs))&jp.all(jp.isfinite(delivered.reward))&
                jp.all(jp.isfinite(delivered.data.qpos))&jp.all(jp.isfinite(delivered.data.qvel))&
                jp.all(jp.isfinite(mu_theta))&jp.all(jp.isfinite(a_raw))&
                jp.all(jp.isfinite(gload))&jp.all(jp.isfinite(com_z))&
                jp.all(jp.isfinite(work_s))&jp.all(jp.isfinite(raw_dpl))&jp.all(jp.isfinite(w_dpl)))
            clock_ok=(jp.all(delivered.info['steps']==next_ticks)&
                jp.all(delivered.info['m1_tick']==next_ticks)&
                jp.all(timeout_b==((next_ticks==HUMANUP_M1_TIMEOUT)&~fatal_b)))
            accounting_ok=(jp.all((substeps>=1)&(substeps<=20))&
                ~jp.any((substeps<20)&~hard_phys_b)&
                ~jp.any(hard_phys_b&~hard_any_cause)&
                ~jp.any(hard_any_cause&~hard_phys_b)&
                ~jp.any(src_b&hard_phys_b)&
                ~jp.any(src_b&(substeps!=20))&
                ~jp.any(fatal_b&~done_b)&~jp.any(fatal_b&timeout_b))
            technical=(~finite|~clock_ok|~part_ok|~accounting_ok|
                jp.any(tech_step_b)|~jp.all(w['valid'])|jp.any(w['unknown']>0)|
                ~jp.all(w['no_external'])|jp.any(w['force_excess']>force_cap)|
                jp.any(w['command_excess']>force_cap))

            # Lane-local reset on genuine done only; zero blanket reset at chunk boundary.
            next_env=humanup_m1_merge_two_templates(jax,jp,fallen_tpl,standing_tpl,delivered,done_b,is_stand)
            next_env=next_env.replace(info={**next_env.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32),
                'm1_regularization':reg_vec})
            bw=w['bw']
            l_f=w['foot_load'][:,0]>=.10*bw;r_f=w['foot_load'][:,1]>=.10*bw;oc=w['other_load']>.01*bw
            nf_all=(~fatal_b)&(~tech_step_b)
            bilat=nf_all&l_f&r_f&~oc;sfoot=nf_all&(l_f^r_f)&~oc;any_f=nf_all&(l_f|r_f)
            bilat_cur=jp.where(bilat,bilat_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            bilat_nxt=jp.where(done_b,jp.asarray(0,jp.int32),bilat_cur)
            ep_nxt=jp.where(done_b,jp.asarray(0,jp.int32),next_ticks)

            # Separated source-learning vs legacy-strict ep1 tracking
            rz=w['root_height'];hz=w['head'][:,1];up_v=w['up']
            sh_sub=delivered.info['m1_shadow_first_substep']
            sh_rsn=delivered.info['m1_shadow_first_reason']
            sh_jnt=delivered.info['m1_shadow_first_joint']
            sh_jsubs=delivered.info['m1_shadow_joint_substeps']
            sh_tsubs=delivered.info['m1_shadow_task_substeps']
            sh_jmax_v=delivered.info['m1_shadow_joint_max_vec']
            sh_hit_now=(sh_sub>0)|fatal_b
            in_ep1=~ep1_done
            ep1_nf=in_ep1&nf_all
            ep1_leg_comp_cur=ep1_leg_comp|(in_ep1&sh_hit_now)
            ep1_leg_nf=ep1_nf&(~ep1_leg_comp_cur)

            # E & M simultaneous dwell under source-learning vs legacy-strict
            e_cond=(rz>=HUMANUP_M1_P2_EARLY_ROOT_Z)&(hz>=HUMANUP_M1_P2_EARLY_HEAD_Z)
            m_cond=(rz>=m_root_thr_j)&(hz>=m_head_thr_j)
            e_src_hit=ep1_nf&e_cond;m_src_hit=ep1_nf&m_cond
            e_leg_hit=ep1_leg_nf&e_cond;m_leg_hit=ep1_leg_nf&m_cond
            ep1_e_src_cur=jp.where(e_src_hit,ep1_e_src_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            ep1_m_src_cur=jp.where(m_src_hit,ep1_m_src_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            ep1_e_leg_cur=jp.where(e_leg_hit,ep1_e_leg_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))
            ep1_m_leg_cur=jp.where(m_leg_hit,ep1_m_leg_run+jp.asarray(1,jp.int32),jp.asarray(0,jp.int32))

            # Post-old-trigger continuation counter (ep1 only):
            # When trigger occurs on control t and lane survives control t (ep1_nf), ep1_sh_seen becomes True;
            # subsequent valid nonterminal controls t+1, t+2, ... increment ep1_sh_post_run.
            ep1_sh_post_cur=jp.where(ep1_nf&ep1_sh_seen,ep1_sh_post_run+jp.asarray(1,jp.int32),
                jp.where(ep1_nf,ep1_sh_post_run,jp.asarray(0,jp.int32)))
            ep1_sh_seen_nxt=ep1_sh_seen|(ep1_nf&(sh_sub>0))
            ep1_done_nxt=ep1_done|done_b
            ep1_e_src_nxt=jp.where(done_b,jp.asarray(0,jp.int32),ep1_e_src_cur)
            ep1_m_src_nxt=jp.where(done_b,jp.asarray(0,jp.int32),ep1_m_src_cur)
            ep1_e_leg_nxt=jp.where(done_b,jp.asarray(0,jp.int32),ep1_e_leg_cur)
            ep1_m_leg_nxt=jp.where(done_b,jp.asarray(0,jp.int32),ep1_m_leg_cur)

            q_j=delivered.data.qpos[:,7:];qd_j=delivered.data.qvel[:,6:]
            req_t=delivered.info['m1_source_target'];exec_t=delivered.info['m1_target']
            tclamp=delivered.info['m1_target_clamp']
            tclamp_hit=(tclamp>0.).astype(jp.float32);tclamp_any=jp.any(tclamp>0.,axis=-1)
            tau=delivered.info['m1_last_torque']
            tau_sat_j=((jp.abs(tau)>=.99*cap_vec).astype(jp.float32)
                if has_cap_vec else jp.zeros((n_lanes,23),jp.float32))
            tau_sat_lane=jp.mean(tau_sat_j,axis=-1)
            a_clipped=delivered.info['m1_clipped']
            raw_clip_lane=jp.mean((jp.abs(a_raw)>=10.).astype(jp.float32),axis=-1)
            strict_j_hit=(sh_jmax_v>strict_joint_cap).astype(jp.float32)
            hard_j_hit=(sh_jmax_v>jp.asarray(j_abort_np)[None,:]).astype(jp.float32)
            completed_20=(substeps==20)
            partial_lt20=(substeps<20)
            sh_transient_task=(sh_tsubs>0)&(~src_b)&(~hard_phys_b)

            def stratum_agg(cm):
                cnt=jp.sum(cm.astype(jp.float32))
                nf=cm&nf_all;nf_c=jp.sum(nf.astype(jp.float32))
                dd=cm&done_b;ep2=cm&ep1_done
                c2=cm[:,None];nf2=nf[:,None]
                return dict(
                    count=cnt,substeps=jp.sum(jp.where(cm,substeps,0)),
                    completed_controls=jp.sum((cm&completed_20).astype(jp.float32)),
                    partial_controls=jp.sum((cm&partial_lt20).astype(jp.float32)),
                    valid_nf=nf_c,done=jp.sum(dd.astype(jp.float32)),
                    fatal=jp.sum((cm&fatal_b).astype(jp.float32)),
                    source_boundary_terminal=jp.sum((cm&src_b).astype(jp.float32)),
                    hard_phys_abort=jp.sum((cm&hard_phys_b).astype(jp.float32)),
                    hard_tech_abort=jp.sum((cm&tech_step_b).astype(jp.float32)),
                    hard_joint_abort=jp.sum((cm&h_jnt_b).astype(jp.float32)),
                    hard_pen_abort=jp.sum((cm&h_pen_b).astype(jp.float32)),
                    hard_guard_abort=jp.sum((cm&h_grd_b).astype(jp.float32)),
                    hard_self_abort=jp.sum((cm&h_self_b).astype(jp.float32)),
                    hard_chatter_abort=jp.sum((cm&h_cht_b).astype(jp.float32)),
                    hard_severe_root_abort=jp.sum((cm&h_sroot_b).astype(jp.float32)),
                    mapped_self_gap_min=jp.min(jp.where(cm,ms_gap_b,1e9)),
                    mapped_self_analytic_gap_min=jp.min(jp.where(cm,ms_agap_b,1e9)),
                    ms_analytic_neg_ctrl=jp.sum((cm&(ms_agap_b<0.)).astype(jp.float32)),
                    ms_analytic_neg_no_contact_ctrl=jp.sum((cm&ms_aneg_noc_b).astype(jp.float32)),
                    mapped_self_normal_max=jp.max(jp.where(cm,ms_nmax_b,0.)),
                    mapped_self_active_ctrl=jp.sum((cm&ms_act_b).astype(jp.float32)),
                    mapped_self_loaded_ctrl=jp.sum((cm&ms_load_b).astype(jp.float32)),
                    legacy_guard_shadow_gap_min=jp.min(jp.where(cm,lg_sh_gap_b,1e9)),
                    legacy_guard_shadow_neg_ctrl=jp.sum((cm&(lg_sh_gap_b<0.)).astype(jp.float32)),
                    floor_loaded_ctrl=jp.sum((cm&fl_load_b).astype(jp.float32)),
                    floor_unloaded_ctrl=jp.sum((cm&fl_unload_b).astype(jp.float32)),
                    floor_cert_sep_ctrl=jp.sum((cm&fl_csep_b).astype(jp.float32)),
                    floor_cert_app_ctrl=jp.sum((cm&fl_capp_b).astype(jp.float32)),
                    floor_invalid_ctrl=jp.sum((cm&fl_inv_b).astype(jp.float32)),
                    shadow_old_floor_inv_ctrl=jp.sum((cm&sh_fl_inv_b).astype(jp.float32)),
                    ms_cert_sep_ctrl=jp.sum((cm&ms_csep_b).astype(jp.float32)),
                    ms_cert_app_ctrl=jp.sum((cm&ms_capp_b).astype(jp.float32)),
                    ms_invalid_ctrl=jp.sum((cm&ms_inv_b).astype(jp.float32)),
                    shadow_old_ms_inv_ctrl=jp.sum((cm&sh_ms_inv_b).astype(jp.float32)),
                    other_lf0_inv_ctrl=jp.sum((cm&oth_inv_b).astype(jp.float32)),
                    boundary_eq_ctrl=jp.sum((cm&bnd_eq_b).astype(jp.float32)),
                    jlim_efc_max=jp.max(jp.where(cm,jlim_fmax_b,0.)),
                    jlim_gen_force_abs_max=jp.max(jp.where(c2,jlim_g23_b,0.),axis=0),
                    nf_ground_load_bw_max=jp.max(jp.where(nf,w['ground_load']/jp.maximum(bw,1.),0.)),
                    timeout=jp.sum((cm&timeout_b).astype(jp.float32)),
                    ep1_count=jp.sum((cm&in_ep1).astype(jp.float32)),
                    ep1_nf=jp.sum((cm&ep1_nf).astype(jp.float32)),
                    ep1_fatal=jp.sum((cm&in_ep1&fatal_b).astype(jp.float32)),
                    ep2_count=jp.sum(ep2.astype(jp.float32)),
                    ep2_nf=jp.sum((ep2&nf_all).astype(jp.float32)),
                    ep2_fatal=jp.sum((ep2&fatal_b).astype(jp.float32)),
                    shadow_any_ctrl=jp.sum((cm&(sh_sub>0)).astype(jp.float32)),
                    shadow_joint_only_ctrl=jp.sum((cm&(sh_rsn==1)).astype(jp.float32)),
                    shadow_task_only_ctrl=jp.sum((cm&(sh_rsn==2)).astype(jp.float32)),
                    shadow_joint_and_task_ctrl=jp.sum((cm&(sh_rsn==3)).astype(jp.float32)),
                    shadow_hard_first_ctrl=jp.sum((cm&(sh_rsn==4)).astype(jp.float32)),
                    shadow_transient_task_ctrl=jp.sum((cm&sh_transient_task).astype(jp.float32)),
                    shadow_joint_substeps_sum=jp.sum(jp.where(cm,sh_jsubs,0)),
                    shadow_task_substeps_sum=jp.sum(jp.where(cm,sh_tsubs,0)),
                    done_len_sum=jp.sum(jp.where(dd,next_ticks.astype(jp.float32),0.)),
                    rew_nonterm_sum=jp.sum(jp.where(cm&~done_b,delivered.reward,0.)),
                    rew_term_sum=jp.sum(jp.where(dd,delivered.reward,0.)),
                    dof_pos_raw_sum=jp.sum(jp.where(cm,raw_dpl,0.)),
                    dof_pos_raw_max=jp.max(jp.where(cm,raw_dpl,0.)),
                    dof_pos_weighted_sum=jp.sum(jp.where(cm,w_dpl,0.)),
                    dof_pos_active_ctrl=jp.sum((cm&(raw_dpl>0.)).astype(jp.float32)),
                    nf_rz_sum=jp.sum(jp.where(nf,rz,0.)),nf_rz_max=jp.max(jp.where(nf,rz,-1e9)),
                    nf_hz_sum=jp.sum(jp.where(nf,hz,0.)),nf_hz_max=jp.max(jp.where(nf,hz,-1e9)),
                    nf_comz_sum=jp.sum(jp.where(nf,com_z,0.)),nf_comz_max=jp.max(jp.where(nf,com_z,-1e9)),
                    nf_up_sum=jp.sum(jp.where(nf,up_v,0.)),nf_up_max=jp.max(jp.where(nf,up_v,-1e9)),
                    nf_rspeed_max=jp.max(jp.where(nf,w['root_speed'],0.)),
                    nf_early_src_ctrl=jp.sum((cm&nf_all&e_cond).astype(jp.float32)),
                    nf_micro_src_ctrl=jp.sum((cm&nf_all&m_cond).astype(jp.float32)),
                    nf_motion_ms_ctrl=jp.sum((cm&nf_all&(rz>=.15)&(hz>=.25)).astype(jp.float32)),
                    nf_bilat_sum=jp.sum((cm&bilat).astype(jp.float32)),
                    nf_sfoot_sum=jp.sum((cm&sfoot).astype(jp.float32)),
                    nf_any_foot_sum=jp.sum((cm&any_f).astype(jp.float32)),
                    nf_other_c_sum=jp.sum((nf&oc).astype(jp.float32)),
                    max_bilat_dwell=jp.max(jp.where(cm,bilat_cur,0)),
                    raw_clip_sum=jp.sum(jp.where(cm,raw_clip_lane,0.)),
                    tclamp_any_sum=jp.sum((cm&tclamp_any).astype(jp.float32)),
                    tau_sat_sum=jp.sum(jp.where(cm,tau_sat_lane,0.)),
                    ground_gap_min=jp.min(jp.where(cm,w['ground_gap'],1e9)),
                    guard_gap_min=jp.min(jp.where(cm,w['guard_gap'],1e9)),
                    joint_excess_max=jp.max(jp.where(cm,w['joint_excess'],0.)),
                    # Per-joint 23D passive summaries + true 1ms integrated mechanical work
                    a_raw_abs_sum=jp.sum(jp.where(c2,jp.abs(a_raw),0.),axis=0),
                    a_clip_abs_sum=jp.sum(jp.where(c2,jp.abs(a_clipped),0.),axis=0),
                    req_t_sum=jp.sum(jp.where(c2,req_t,0.),axis=0),
                    exec_t_sum=jp.sum(jp.where(c2,exec_t,0.),axis=0),
                    tclamp_hits=jp.sum(jp.where(c2,tclamp_hit,0.),axis=0),
                    tclamp_max=jp.max(jp.where(c2,tclamp,0.),axis=0),
                    q_min=jp.min(jp.where(c2,q_j,1e9),axis=0),
                    q_max=jp.max(jp.where(c2,q_j,-1e9),axis=0),
                    qd_abs_mean_sum=jp.sum(jp.where(c2,jp.abs(qd_j),0.),axis=0),
                    qd_abs_max=jp.max(jp.where(c2,jp.abs(qd_j),0.),axis=0),
                    tau_abs_sum=jp.sum(jp.where(c2,jp.abs(tau),0.),axis=0),
                    tau_abs_max=jp.max(jp.where(c2,jp.abs(tau),0.),axis=0),
                    tau_sat_j_sum=jp.sum(jp.where(c2,tau_sat_j,0.),axis=0),
                    j_exc_max=jp.max(jp.where(c2,sh_jmax_v,0.),axis=0),
                    strict_j_hits=jp.sum(jp.where(c2,strict_j_hit,0.),axis=0),
                    hard_j_hits=jp.sum(jp.where(c2,hard_j_hit,0.),axis=0),
                    work_signed_sum=jp.sum(jp.where(c2,work_s,0.),axis=0),
                    work_pos_sum=jp.sum(jp.where(c2,work_p,0.),axis=0),
                    work_abs_sum=jp.sum(jp.where(c2,work_a,0.),axis=0),
                    work_abs_max=jp.max(jp.where(c2,work_a,0.),axis=0),
                    # 7-group ground-only contact load
                    nf_foot_load_sum=jp.sum(jp.where(nf2,w['foot_load'],0.),axis=0),
                    nf_other_load_sum=jp.sum(jp.where(nf,w['other_load'],0.)),
                    nf_ground_load_sum=jp.sum(jp.where(nf,w['ground_load'],0.)),
                    nf_gload_sum=jp.sum(jp.where(nf2,gload,0.),axis=0),
                    nf_gload_max=jp.max(jp.where(nf2,gload,0.),axis=0),
                    nf_gload_active_sum=jp.sum(jp.where(nf2,(gload>.01*bw[:,None]).astype(jp.float32),0.),axis=0))

            strata={sname:stratum_agg(sm) for sname,sm in strata_masks}
            diag=dict(technical=technical,part_ok=part_ok,clock_ok=clock_ok,
                finite=finite,accounting_ok=accounting_ok,
                part_max_abs_err=jp.max(part_abs),part_max_rel_err=jp.max(part_rel),
                foot_max_abs_err=jp.max(foot_abs),other_max_abs_err=jp.max(other_abs),
                strata=strata)
            lane_t=dict(
                qpos=delivered.data.qpos,qvel=delivered.data.qvel,
                a_raw=a_raw,req_target=req_t,exec_target=exec_t,torque=tau,
                work_signed=work_s,ground_group_load=gload,
                foot_load=w['foot_load'],other_load=w['other_load'],ground_load=w['ground_load'],
                rz=rz,hz=hz,com_z=com_z,up=up_v,root_speed=w['root_speed'],
                ground_gap=w['ground_gap'],guard_gap=w['guard_gap'],joint_excess=w['joint_excess'],
                dof_pos_raw=raw_dpl,dof_pos_w=w_dpl,reward=delivered.reward,
                in_ep1=in_ep1,done=done_b,fatal=fatal_b,source_fault=src_b,hard_phys=hard_phys_b,
                hard_tech=tech_step_b,tech_bits=tech_bits_b.astype(jp.int32),first_tech_sub=first_tech_sub_b.astype(jp.int8),
                hard_joint=h_jnt_b,hard_pen=h_pen_b,hard_guard=h_grd_b,hard_self=h_self_b,
                hard_chatter=h_cht_b,hard_sroot=h_sroot_b,timeout=timeout_b,bilat=bilat,single_foot=sfoot,
                mapped_self_gap=ms_gap_b,mapped_self_analytic_gap=ms_agap_b,legacy_guard_shadow_gap=lg_sh_gap_b,
                ground_deepest_idx=g_deep_b.astype(jp.int8),jlim_efc_max=jlim_fmax_b,
                e_src_hit=e_src_hit,m_src_hit=m_src_hit,e_leg_hit=e_leg_hit,m_leg_hit=m_leg_hit,
                sh_sub=sh_sub.astype(jp.int8),sh_rsn=sh_rsn.astype(jp.int8),sh_jnt=sh_jnt.astype(jp.int8),
                sh_jsubs=sh_jsubs.astype(jp.int8),sh_tsubs=sh_tsubs.astype(jp.int8),
                ep1_e_src_cur=ep1_e_src_cur.astype(jp.int16),ep1_m_src_cur=ep1_m_src_cur.astype(jp.int16),
                ep1_e_leg_cur=ep1_e_leg_cur.astype(jp.int16),ep1_m_leg_cur=ep1_m_leg_cur.astype(jp.int16),
                ep1_sh_post_cur=ep1_sh_post_cur.astype(jp.int16),
                bilat_cur=bilat_cur.astype(jp.int16),ep_tick=next_ticks.astype(jp.int16),
                substeps=substeps.astype(jp.int16))
            nxt=(next_env,ep_nxt,bilat_nxt,ep1_done_nxt,
                 ep1_e_src_nxt,ep1_m_src_nxt,ep1_e_leg_nxt,ep1_m_leg_nxt,
                 ep1_leg_comp_cur,ep1_sh_seen_nxt,ep1_sh_post_cur)
            return nxt,(diag,lane_t)
        return jax.lax.scan(step_fn,carry_in,eps_chunk)

    run_chunk_jit=jax.jit(run_chunk)
    chunk_keys=jax.random.split(jax.random.PRNGKey(seed),n_chunks)
    z_i=jp.zeros((n_lanes,),jp.int32);z_b=jp.zeros((n_lanes,),jp.bool_)
    carry=(init_env,z_i,z_i,z_b,z_i,z_i,z_i,z_i,z_b,z_b,z_i)
    diag_chunks=[];lane_chunks=[]
    for ci in range(n_chunks):
        eps_chunk=jax.random.normal(chunk_keys[ci],(chunk_len,n_lanes,23),dtype=jp.float32)
        carry,(d_out,l_out)=run_chunk_jit(carry,eps_chunk)
        diag_chunks.append(jax.tree_util.tree_map(np.asarray,d_out))
        lane_chunks.append(jax.tree_util.tree_map(np.asarray,l_out))
        del d_out,l_out,eps_chunk

    def cat_tree(chunks):
        return jax.tree_util.tree_map(lambda *xs:np.concatenate(xs,axis=0),*chunks)
    diag_all=cat_tree(diag_chunks);del diag_chunks
    lane_all=cat_tree(lane_chunks);del lane_chunks

    tech_any=bool(np.any(diag_all['technical']))
    part_ok_all=bool(np.all(diag_all['part_ok']))
    clock_ok_all=bool(np.all(diag_all['clock_ok']))
    finite_all=bool(np.all(diag_all['finite']))
    accounting_ok_all=bool(np.all(diag_all['accounting_ok']))
    part_err=dict(
        partition_conservation_ok=part_ok_all,
        max_ground_partition_abs_err_n=float(np.max(diag_all['part_max_abs_err'])),
        max_ground_partition_rel_err=float(np.max(diag_all['part_max_rel_err'])),
        max_foot_group_abs_err_n=float(np.max(diag_all['foot_max_abs_err'])),
        max_other_group_abs_err_n=float(np.max(diag_all['other_max_abs_err'])))

    # Vectorized per-lane first-episode summary across ALL n_lanes (6,554 fallen + 1,638 standing)
    in1=lane_all['in_ep1']
    nf1=in1&(~lane_all['fatal'])
    ep1_len=np.sum(in1,axis=0).astype(np.int16)
    ep1_nf_len=np.sum(nf1,axis=0).astype(np.int16)
    ep1_comp_len=np.sum(in1&(lane_all['substeps']==20),axis=0).astype(np.int16)
    ep1_part_len=np.sum(in1&(lane_all['substeps']<20),axis=0).astype(np.int16)
    ep1_substeps=np.sum(np.where(in1,lane_all['substeps'],0),axis=0).astype(np.int32)
    ep1_fatal=np.any(in1&lane_all['fatal'],axis=0)
    ep1_src_term=np.any(in1&lane_all['source_fault'],axis=0)
    ep1_hard_phys=np.any(in1&lane_all['hard_phys'],axis=0)
    ep1_hard_tech=np.any(in1&lane_all['hard_tech'],axis=0)
    ep1_tech_bits=np.bitwise_or.reduce(np.where(in1,lane_all['tech_bits'],0),axis=0).astype(np.int32)
    tech_ep1_mask=in1&lane_all['hard_tech']
    lane_idx_all=np.arange(n_lanes)
    ep1_first_tech_ctrl=np.where(ep1_hard_tech,np.argmax(tech_ep1_mask,axis=0),-1).astype(np.int16)
    ep1_first_tech_sub=np.where(ep1_hard_tech,
        lane_all['first_tech_sub'][np.maximum(ep1_first_tech_ctrl,0),lane_idx_all],0).astype(np.int8)
    ep1_hard_joint=np.any(in1&lane_all['hard_joint'],axis=0)
    ep1_hard_pen=np.any(in1&lane_all['hard_pen'],axis=0)
    ep1_hard_guard=np.any(in1&lane_all['hard_guard'],axis=0)
    ep1_hard_self=np.any(in1&lane_all['hard_self'],axis=0)
    ep1_hard_chatter=np.any(in1&lane_all['hard_chatter'],axis=0)
    ep1_hard_sroot=np.any(in1&lane_all['hard_sroot'],axis=0)
    ep1_timeout=np.any(in1&lane_all['timeout'],axis=0)
    ep1_tech_only=ep1_hard_tech&(~(ep1_hard_joint|ep1_hard_pen|ep1_hard_guard|ep1_hard_self|ep1_hard_chatter|ep1_hard_sroot|ep1_src_term))
    # Final reason code per lane:
    # 0=survived_horizon, 1=source_boundary, 2=hard_joint, 3=hard_pen, 4=hard_guard,
    # 5=hard_chatter, 6=hard_sroot, 7=timeout, 8=hard_self, 9=tech_fault_only (fail-closed tech precedence)
    ep1_final_reason=np.zeros(n_lanes,dtype=np.int8)
    ep1_final_reason=np.where(ep1_timeout,7,ep1_final_reason)
    ep1_final_reason=np.where(ep1_src_term,1,ep1_final_reason)
    ep1_final_reason=np.where(ep1_hard_sroot,6,ep1_final_reason)
    ep1_final_reason=np.where(ep1_hard_chatter,5,ep1_final_reason)
    ep1_final_reason=np.where(ep1_hard_self,8,ep1_final_reason)
    ep1_final_reason=np.where(ep1_hard_guard,4,ep1_final_reason)
    ep1_final_reason=np.where(ep1_hard_pen,3,ep1_final_reason)
    ep1_final_reason=np.where(ep1_hard_joint,2,ep1_final_reason)
    ep1_final_reason=np.where(ep1_hard_tech,9,ep1_final_reason)
    ep1_reason_accounting_ok=not bool(np.any(ep1_fatal&(ep1_final_reason==0)))
    accounting_ok_all=bool(accounting_ok_all and ep1_reason_accounting_ok)

    # First old-strict shadow trigger in ep1 per lane
    sh_ep1_mask=in1&(lane_all['sh_sub']>0)
    has_sh=np.any(sh_ep1_mask,axis=0)
    first_sh_ctrl=np.where(has_sh,np.argmax(sh_ep1_mask,axis=0),-1).astype(np.int16)
    clamped_t=np.maximum(first_sh_ctrl,0)
    first_sh_sub=np.where(has_sh,lane_all['sh_sub'][clamped_t,lane_idx_all],0).astype(np.int8)
    first_sh_rsn=np.where(has_sh,lane_all['sh_rsn'][clamped_t,lane_idx_all],0).astype(np.int8)
    first_sh_jnt=np.where(has_sh,lane_all['sh_jnt'][clamped_t,lane_idx_all],-1).astype(np.int8)
    # Did lane complete the trigger control nonterminally (20 substeps, not fatal)?
    sh_comp_trig=has_sh&nf1[clamped_t,lane_idx_all]
    ep1_post_sh_max=np.max(np.where(in1,lane_all['ep1_sh_post_cur'],0),axis=0).astype(np.int16)
    sh_comp_next=sh_comp_trig&(ep1_post_sh_max>=1)
    sh_sustain_ge3=sh_comp_trig&(ep1_post_sh_max>=dwell_controls)

    # E & M witnesses (source-learning vs legacy-strict)
    ep1_e_src_hits=np.sum(lane_all['e_src_hit'],axis=0).astype(np.int16)
    ep1_m_src_hits=np.sum(lane_all['m_src_hit'],axis=0).astype(np.int16)
    ep1_e_leg_hits=np.sum(lane_all['e_leg_hit'],axis=0).astype(np.int16)
    ep1_m_leg_hits=np.sum(lane_all['m_leg_hit'],axis=0).astype(np.int16)
    ep1_e_src_dwell=np.max(lane_all['ep1_e_src_cur'],axis=0).astype(np.int16)
    ep1_m_src_dwell=np.max(lane_all['ep1_m_src_cur'],axis=0).astype(np.int16)
    ep1_e_leg_dwell=np.max(lane_all['ep1_e_leg_cur'],axis=0).astype(np.int16)
    ep1_m_leg_dwell=np.max(lane_all['ep1_m_leg_cur'],axis=0).astype(np.int16)
    ep1_e_src_d3=ep1_e_src_dwell>=dwell_controls;ep1_m_src_d3=ep1_m_src_dwell>=dwell_controls
    ep1_e_leg_d3=ep1_e_leg_dwell>=dwell_controls;ep1_m_leg_d3=ep1_m_leg_dwell>=dwell_controls

    ep1_nf_max_rz=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['rz'],-1e9),axis=0),0.).astype(np.float32)
    ep1_nf_max_hz=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['hz'],-1e9),axis=0),0.).astype(np.float32)
    ep1_nf_max_comz=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['com_z'],-1e9),axis=0),0.).astype(np.float32)
    ep1_nf_max_up=np.where(np.any(nf1,axis=0),np.max(np.where(nf1,lane_all['up'],-1e9),axis=0),0.).astype(np.float32)
    ep1_max_jexc=np.max(np.where(in1,lane_all['joint_excess'],0.),axis=0).astype(np.float32)
    ep1_min_ggap=np.min(np.where(in1,lane_all['ground_gap'],1e9),axis=0).astype(np.float32)
    ep1_nf_min_ggap=np.where(np.any(nf1,axis=0),np.min(np.where(nf1,lane_all['ground_gap'],1e9),axis=0),np.nan).astype(np.float32)
    ep1_min_guard=np.min(np.where(in1,lane_all['guard_gap'],1e9),axis=0).astype(np.float32)
    ep1_min_ms_gap=np.min(np.where(in1,lane_all['mapped_self_gap'],1e9),axis=0).astype(np.float32)
    ep1_min_ms_agap=np.min(np.where(in1,lane_all['mapped_self_analytic_gap'],1e9),axis=0).astype(np.float32)
    ep1_min_lg_sh=np.min(np.where(in1,lane_all['legacy_guard_shadow_gap'],1e9),axis=0).astype(np.float32)
    ep1_max_rspeed=np.max(np.where(in1,lane_all['root_speed'],0.),axis=0).astype(np.float32)
    ep1_max_bilat_dwell=np.max(np.where(in1,lane_all['bilat_cur'],0),axis=0).astype(np.int16)
    ep1_work_abs_tot=np.sum(np.where(in1[:,:,None],np.abs(lane_all['work_signed']),0.),axis=(0,2)).astype(np.float32)
    # Deepest ground capsule index at the ep1 terminal/deepest ground gap control
    ep1_ggap_argmin_t=np.argmin(np.where(in1,lane_all['ground_gap'],1e9),axis=0)
    ep1_deepest_gidx=lane_all['ground_deepest_idx'][ep1_ggap_argmin_t,lane_idx_all].astype(np.int8)

    def dist_stats(arr):
        a=np.asarray(arr,dtype=np.float64)
        a=a[np.isfinite(a)]
        if a.size==0:return dict(n=0,mean=None,p10=None,median=None,p90=None,p95=None,min=None,max=None)
        return dict(n=int(a.size),mean=float(np.mean(a)),p10=float(np.percentile(a,10)),
            median=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),
            min=float(np.min(a)),max=float(np.max(a)))

    j_names=list(joints) if (joints is not None and len(joints)==23) else [f'j{i}' for i in range(23)]
    caps_np=np.asarray(gates['cap_vec'],dtype=np.float32) if has_cap_vec else np.ones(23,dtype=np.float32)
    strata_reports={};total_substeps=0;total_dispatched=0
    for sname,sl in (('fallen',slice(0,n_fallen)),('standing',slice(n_fallen,n_lanes))):
        sd=diag_all['strata'][sname]
        cnt=int(round(float(np.sum(sd['count']))))
        sub=int(np.sum(sd['substeps']))
        nf_cnt=int(round(float(np.sum(sd['valid_nf']))))
        done_c=int(round(float(np.sum(sd['done']))))
        fat_c=int(round(float(np.sum(sd['fatal']))))
        total_substeps+=sub;total_dispatched+=cnt
        denom=max(cnt,1);nf_d=max(nf_cnt,1)
        per_joint=[dict(
            joint=j_names[i],cap_nm=float(caps_np[i]),hard_abort_rad=float(j_abort_np[i]),
            a_raw_abs_mean=float(np.sum(sd['a_raw_abs_sum'][:,i])/denom),
            a_clipped_abs_mean=float(np.sum(sd['a_clip_abs_sum'][:,i])/denom),
            requested_target_mean=float(np.sum(sd['req_t_sum'][:,i])/denom),
            executed_target_mean=float(np.sum(sd['exec_t_sum'][:,i])/denom),
            target_clamp_rate=float(np.sum(sd['tclamp_hits'][:,i])/denom),
            target_clamp_max_rad=float(np.max(sd['tclamp_max'][:,i])),
            q_min=float(np.min(sd['q_min'][:,i])),q_max=float(np.max(sd['q_max'][:,i])),
            qd_abs_mean=float(np.sum(sd['qd_abs_mean_sum'][:,i])/denom),
            qd_abs_max=float(np.max(sd['qd_abs_max'][:,i])),
            torque_abs_mean_nm=float(np.sum(sd['tau_abs_sum'][:,i])/denom),
            torque_abs_max_nm=float(np.max(sd['tau_abs_max'][:,i])),
            torque_sat_rate=float(np.sum(sd['tau_sat_j_sum'][:,i])/denom),
            joint_excess_max_rad=float(np.max(sd['j_exc_max'][:,i])),
            jlim_gen_force_abs_max_nm=float(np.max(sd['jlim_gen_force_abs_max'][:,i])),
            shadow_strict_joint_ctrl=int(round(float(np.sum(sd['strict_j_hits'][:,i])))),
            hard_joint_abort_ctrl=int(round(float(np.sum(sd['hard_j_hits'][:,i])))),
            work_signed_mean_j_per_ctrl=float(np.sum(sd['work_signed_sum'][:,i])/denom),
            work_pos_mean_j_per_ctrl=float(np.sum(sd['work_pos_sum'][:,i])/denom),
            work_abs_mean_j_per_ctrl=float(np.sum(sd['work_abs_sum'][:,i])/denom),
            work_abs_max_j_per_ctrl=float(np.max(sd['work_abs_max'][:,i]))) for i in range(23)]
        gload_mean=np.sum(sd['nf_gload_sum'],axis=0)/nf_d
        gload_max=np.max(sd['nf_gload_max'],axis=0)
        gload_act=np.sum(sd['nf_gload_active_sum'],axis=0)/nf_d
        ground_groups={g:dict(nf_mean_n=float(gload_mean[gi]),nf_max_n=float(gload_max[gi]),
            nf_active_rate=float(gload_act[gi])) for gi,g in enumerate(HUMANUP_M1_GROUND_LOAD_GROUPS)}

        # First-episode stratum slices
        s_has_sh=has_sh[sl];s_rsn=first_sh_rsn[sl];s_comp_t=sh_comp_trig[sl]
        s_comp_n=sh_comp_next[sl];s_sust3=sh_sustain_ge3[sl];s_post=ep1_post_sh_max[sl]
        n_str=int(ep1_len[sl].size);n_sh=int(s_has_sh.sum())
        def opp_breakdown(mask):
            m=s_has_sh&mask;tot=int(m.sum())
            ct=int((m&s_comp_t).sum());cn=int((m&s_comp_n).sum());s3=int((m&s_sust3).sum())
            return dict(trigger_lanes=tot,
                completed_trigger_control_lanes=ct,completed_trigger_control_rate=float(ct/max(tot,1)),
                completed_next_control_lanes=cn,completed_next_control_rate=float(cn/max(tot,1)),
                sustained_ge3_post_trigger_lanes=s3,sustained_ge3_post_trigger_rate=float(s3/max(tot,1)),
                post_trigger_valid_controls_dist=dist_stats(s_post[m]) if tot>0 else dist_stats([]))

        ep1_h_le5=int(np.sum(ep1_hard_phys[sl]&(ep1_len[sl]<=5)))
        # Exact witness indices (lane_id, control_idx) for every reported extremum across all 64 controls
        off_s=0 if sname=='fallen' else n_fallen
        def arg_ext(arr2d,mode_ext='max',mask2d=None):
            sub_a=arr2d[:,sl]
            if sub_a.size==0:return dict(lane_id=None,control_idx=None,value=None)
            if mask2d is not None:
                m2=mask2d[:,sl]
                if not np.any(m2):return dict(lane_id=None,control_idx=None,value=None)
                fill=-1e30 if mode_ext=='max' else 1e30
                work_a=np.where(m2,sub_a,fill)
            else:
                work_a=sub_a
            flat=int(np.argmax(work_a) if mode_ext=='max' else np.argmin(work_a))
            t_i,l_i=divmod(flat,sub_a.shape[1])
            return dict(lane_id=int(off_s+l_i),control_idx=int(t_i),value=float(sub_a[t_i,l_i]))
        nf_all_mask=~lane_all['fatal']
        wit_idx=dict(
            global_max_joint_excess=arg_ext(lane_all['joint_excess'],'max'),
            global_min_ground_gap=arg_ext(lane_all['ground_gap'],'min'),
            global_min_guard_gap=arg_ext(lane_all['guard_gap'],'min'),
            global_min_mapped_self_gap=arg_ext(lane_all['mapped_self_gap'],'min'),
            global_min_legacy_guard_shadow_gap=arg_ext(lane_all['legacy_guard_shadow_gap'],'min'),
            global_max_root_speed=arg_ext(lane_all['root_speed'],'max'),
            global_nf_max_root_z=arg_ext(lane_all['rz'],'max',nf_all_mask),
            global_nf_max_head_z=arg_ext(lane_all['hz'],'max',nf_all_mask),
            global_nf_max_com_z=arg_ext(lane_all['com_z'],'max',nf_all_mask),
            global_nf_max_up=arg_ext(lane_all['up'],'max',nf_all_mask),
            ep1_nf_max_root_z_lane=int(off_s+int(np.argmax(ep1_nf_max_rz[sl]))) if n_str>0 else None,
            ep1_max_joint_excess_lane=int(off_s+int(np.argmax(ep1_max_jexc[sl]))) if n_str>0 else None,
            ep1_min_ground_gap_lane=int(off_s+int(np.argmin(ep1_min_ggap[sl]))) if n_str>0 else None,
            ep1_min_guard_gap_lane=int(off_s+int(np.argmin(ep1_min_guard[sl]))) if n_str>0 else None,
            ep1_min_mapped_self_gap_lane=int(off_s+int(np.argmin(ep1_min_ms_gap[sl]))) if n_str>0 else None,
            ep1_max_root_speed_lane=int(off_s+int(np.argmax(ep1_max_rspeed[sl]))) if n_str>0 else None)
        # Survival thresholds (completed nonterminal controls >= k) & reason co-occurrence & strict-joint cross-tab
        surv_nf=ep1_nf_len[sl]
        nf_surv_curve={f'ge_{k}':dict(lanes=int(np.sum(surv_nf>=k)),rate=float(np.sum(surv_nf>=k)/max(n_str,1)))
                       for k in (1,5,10,20,32,64)}
        hp_s=ep1_hard_pen[sl];hj_s=ep1_hard_joint[sl];hs_s=ep1_hard_self[sl];hg_s=ep1_hard_guard[sl]
        hc_s=ep1_hard_chatter[sl];hr_s=ep1_hard_sroot[sl];ht_s=ep1_hard_tech[sl];hto_s=ep1_tech_only[sl]
        n_hard_flags=(hp_s.astype(np.int32)+hj_s.astype(np.int32)+hs_s.astype(np.int32)
                      +hg_s.astype(np.int32)+hc_s.astype(np.int32)+hr_s.astype(np.int32)+ht_s.astype(np.int32))
        ep1_cooccur=dict(
            pen_and_joint=int(np.sum(hp_s&hj_s)),pen_and_self=int(np.sum(hp_s&hs_s)),
            joint_and_self=int(np.sum(hj_s&hs_s)),pen_and_guard=int(np.sum(hp_s&hg_s)),
            tech_only=int(np.sum(hto_s)),tech_and_pen=int(np.sum(ht_s&hp_s)),
            tech_and_joint=int(np.sum(ht_s&hj_s)),tech_and_self=int(np.sum(ht_s&hs_s)),
            multi_hard_overlap=int(np.sum(n_hard_flags>=2)))
        tech_lane_ids_s=[int(off_s+i) for i in np.flatnonzero(ht_s).tolist()]
        tb_s=ep1_tech_bits[sl]
        tech_bit_counts={bname:int(np.sum((tb_s&(1<<bi))!=0)) for bi,bname in enumerate(HUMANUP_M1_TECH_CAUSE_BITS)}
        ep1_rsn_counts={rname:int(np.sum(ep1_final_reason[sl]==rc)) for rc,rname in HUMANUP_M1_EP1_REASON_NAMES.items()}
        nonterm_rew_dist=dist_stats(lane_all['reward'][:,sl][(~lane_all['done'])[:,sl]])
        # Strict-joint first trigger cross-tab (mirrors u0fBB4dq NPZ cross-tab)
        sj_mask=s_has_sh&(s_rsn==1)
        sj_crosstab=dict(
            trigger_lanes=int(sj_mask.sum()),
            final_survived=int(np.sum(sj_mask&(~ep1_fatal[sl]))),
            final_pen=int(np.sum(sj_mask&hp_s)),
            final_joint=int(np.sum(sj_mask&hj_s)),
            final_self=int(np.sum(sj_mask&hs_s)),
            final_guard=int(np.sum(sj_mask&hg_s)),
            final_source_boundary=int(np.sum(sj_mask&ep1_src_term[sl])),
            completed_trig_then_pen=int(np.sum(sj_mask&s_comp_t&hp_s)),
            completed_trig_then_joint=int(np.sum(sj_mask&s_comp_t&hj_s)),
            completed_trig_then_self=int(np.sum(sj_mask&s_comp_t&hs_s)))
        gp_names=(list(ground_prim_names) if (ground_prim_names is not None and len(ground_prim_names)==15)
                  else [f'ground_prim_{gi}' for gi in range(15)])
        deep_hist={}
        if stage1_hf_map and n_str>0:
            dg=ep1_deepest_gidx[sl];dg_pen=dg[hp_s]
            for gi,gn in enumerate(gp_names):
                deep_hist[gn]=dict(all_ep1_lanes=int(np.sum(dg==gi)),pen_abort_lanes=int(np.sum(dg_pen==gi)))
        leg_ms=(dict(status='UNKNOWN_LEGACY_GUARD_PAIR_REMOVED',unqualified_lanes=n_str,
                     E_any_1ctrl_lanes=0,E_dwell3_lanes=0,M_any_1ctrl_lanes=0,M_dwell3_lanes=0,
                     note='legacy 3 CP3 guard pairs omitted; geometric shadow != active-contact strict PASS')
                if stage1_hf_map else dict(
                    status='COMPUTED_EXACT_LEGACY_PREDICATES',unqualified_lanes=0,
                    E_any_1ctrl_lanes=int(np.sum(ep1_e_leg_hits[sl]>0)),
                    E_dwell3_lanes=int(np.sum(ep1_e_leg_d3[sl])),
                    M_any_1ctrl_lanes=int(np.sum(ep1_m_leg_hits[sl]>0)),
                    M_dwell3_lanes=int(np.sum(ep1_m_leg_d3[sl]))))
        src_only_ms=(dict(status='UNKNOWN_LEGACY_GUARD_PAIR_REMOVED',E_dwell3_lanes=None,M_dwell3_lanes=None)
                     if stage1_hf_map else dict(
                         E_dwell3_lanes=int(np.sum(ep1_e_src_d3[sl]&(~ep1_e_leg_d3[sl]))),
                         M_dwell3_lanes=int(np.sum(ep1_m_src_d3[sl]&(~ep1_m_leg_d3[sl])))))
        strata_reports[sname]=dict(
            lanes=n_str,
            witness_indices=wit_idx,
            controls=dict(
                dispatched=cnt,completed_20sub=int(round(float(np.sum(sd['completed_controls'])))),
                partial_lt20sub=int(round(float(np.sum(sd['partial_controls'])))),
                valid_nonfatal=nf_cnt,done=done_c,fatal=fat_c,fatal_rate=float(fat_c/denom),
                source_boundary_terminal=int(round(float(np.sum(sd['source_boundary_terminal'])))),
                hard_phys_abort=int(round(float(np.sum(sd['hard_phys_abort'])))),
                timeout=int(round(float(np.sum(sd['timeout']))))),
            actual_mjx_substeps=sub,
            hard_abort_causes=dict(
                hard_tech_abort=int(round(float(np.sum(sd['hard_tech_abort'])))),
                hard_joint_abort=int(round(float(np.sum(sd['hard_joint_abort'])))),
                hard_pen_abort=int(round(float(np.sum(sd['hard_pen_abort'])))),
                hard_guard_abort=int(round(float(np.sum(sd['hard_guard_abort'])))),
                hard_self_abort=int(round(float(np.sum(sd['hard_self_abort'])))),
                hard_chatter_abort=int(round(float(np.sum(sd['hard_chatter_abort'])))),
                hard_severe_root_abort=int(round(float(np.sum(sd['hard_severe_root_abort']))))),
            hard_fault_mapping_diagnostics=dict(
                mapped_self_gap_min_m=float(np.min(sd['mapped_self_gap_min'])),
                mapped_self_analytic_gap_min_m=float(np.min(sd['mapped_self_analytic_gap_min'])),
                mapped_self_analytic_neg_controls=int(round(float(np.sum(sd['ms_analytic_neg_ctrl'])))),
                mapped_self_analytic_neg_no_contact_controls=int(round(float(np.sum(sd['ms_analytic_neg_no_contact_ctrl'])))),
                mapped_self_normal_max_n=float(np.max(sd['mapped_self_normal_max'])),
                mapped_self_active_controls=int(round(float(np.sum(sd['mapped_self_active_ctrl'])))),
                mapped_self_loaded_controls=int(round(float(np.sum(sd['mapped_self_loaded_ctrl'])))),
                mapped_self_lf0_certified_sep_controls=int(round(float(np.sum(sd['ms_cert_sep_ctrl'])))),
                mapped_self_lf0_certified_app_controls=int(round(float(np.sum(sd['ms_cert_app_ctrl'])))),
                mapped_self_lf0_invalid_controls=int(round(float(np.sum(sd['ms_invalid_ctrl'])))),
                mapped_self_shadow_old_invalid_controls=int(round(float(np.sum(sd['shadow_old_ms_inv_ctrl'])))),
                legacy_guard_shadow_gap_min_m=float(np.min(sd['legacy_guard_shadow_gap_min'])),
                legacy_guard_shadow_neg_controls=int(round(float(np.sum(sd['legacy_guard_shadow_neg_ctrl'])))),
                legacy_guard_shadow_note='approximate 15-axis SAT / sampled box-capsule proxy only; NOT Euclidean distance or legacy strict truth',
                floor_lf0_loaded_controls=int(round(float(np.sum(sd['floor_loaded_ctrl'])))),
                floor_lf0_proven_unloaded_controls=int(round(float(np.sum(sd['floor_unloaded_ctrl'])))),
                floor_lf0_certified_sep_controls=int(round(float(np.sum(sd['floor_cert_sep_ctrl'])))),
                floor_lf0_certified_app_controls=int(round(float(np.sum(sd['floor_cert_app_ctrl'])))),
                floor_lf0_invalid_controls=int(round(float(np.sum(sd['floor_invalid_ctrl'])))),
                floor_shadow_old_invalid_controls=int(round(float(np.sum(sd['shadow_old_floor_inv_ctrl'])))),
                other_contact_lf0_invalid_controls=int(round(float(np.sum(sd['other_lf0_inv_ctrl'])))),
                contact_boundary_eq_controls=int(round(float(np.sum(sd['boundary_eq_ctrl'])))),
                jnt_limit_efc_force_abs_max_nm=float(np.max(sd['jlim_efc_max'])),
                nf_max_ground_load_bw=float(np.max(sd['nf_ground_load_bw_max'])),
                ep1_deepest_ground_capsule_hist=deep_hist),
            shadow_old_strict=dict(
                any_trigger_controls=int(round(float(np.sum(sd['shadow_any_ctrl'])))),
                first_reason_joint_only_controls=int(round(float(np.sum(sd['shadow_joint_only_ctrl'])))),
                first_reason_task_only_controls=int(round(float(np.sum(sd['shadow_task_only_ctrl'])))),
                first_reason_joint_and_task_controls=int(round(float(np.sum(sd['shadow_joint_and_task_ctrl'])))),
                first_reason_hard_abort_controls=int(round(float(np.sum(sd['shadow_hard_first_ctrl'])))),
                transient_task_nonterminal_controls=int(round(float(np.sum(sd['shadow_transient_task_ctrl'])))),
                joint_strict_substeps=int(np.sum(sd['shadow_joint_substeps_sum'])),
                task_pred_substeps=int(np.sum(sd['shadow_task_substeps_sum']))),
            first_episode=dict(
                lanes=n_str,
                dispatched_controls=int(round(float(np.sum(sd['ep1_count'])))),
                valid_nonfatal_controls=int(round(float(np.sum(sd['ep1_nf'])))),
                fatal_controls=int(round(float(np.sum(sd['ep1_fatal'])))),
                survival_controls_dist=dist_stats(ep1_len[sl]),
                valid_nonfatal_controls_dist=dist_stats(ep1_nf_len[sl]),
                substeps_dist=dist_stats(ep1_substeps[sl]),
                survived_full_horizon_lanes=int(np.sum((ep1_len[sl]==horizon)&(~ep1_fatal[sl]))),
                fatal_lanes=int(np.sum(ep1_fatal[sl])),
                source_boundary_terminal_lanes=int(np.sum(ep1_src_term[sl])),
                hard_phys_abort_lanes=int(np.sum(ep1_hard_phys[sl])),
                hard_phys_abort_le5_lanes=ep1_h_le5,
                hard_phys_abort_le5_rate=float(ep1_h_le5/max(n_str,1)),
                hard_joint_abort_lanes=int(np.sum(ep1_hard_joint[sl])),
                hard_joint_abort_rate=float(np.sum(ep1_hard_joint[sl])/max(n_str,1)),
                hard_pen_abort_lanes=int(np.sum(ep1_hard_pen[sl])),
                hard_guard_abort_lanes=int(np.sum(ep1_hard_guard[sl])),
                hard_self_abort_lanes=int(np.sum(ep1_hard_self[sl])),
                hard_self_abort_rate=float(np.sum(ep1_hard_self[sl])/max(n_str,1)),
                hard_chatter_abort_lanes=int(np.sum(ep1_hard_chatter[sl])),
                hard_chatter_abort_rate=float(np.sum(ep1_hard_chatter[sl])/max(n_str,1)),
                hard_severe_root_abort_lanes=int(np.sum(ep1_hard_sroot[sl])),
                hard_severe_root_abort_rate=float(np.sum(ep1_hard_sroot[sl])/max(n_str,1)),
                hard_tech_fault_lanes=int(np.sum(ht_s)),
                tech_fault_only_lanes=int(np.sum(hto_s)),
                all_ep1_tech_fault_lane_ids=tech_lane_ids_s,
                tech_cause_bit_counts=tech_bit_counts,
                ep1_final_reason_counts=ep1_rsn_counts,
                timeout_lanes=int(np.sum(ep1_timeout[sl])),
                nf_survival_curve=nf_surv_curve,
                hard_reason_cooccurrence=ep1_cooccur,
                strict_joint_first_trigger_crosstab=sj_crosstab,
                nf_max_root_z_dist=dist_stats(ep1_nf_max_rz[sl]),
                nf_max_head_z_dist=dist_stats(ep1_nf_max_hz[sl]),
                nf_max_com_z_dist=dist_stats(ep1_nf_max_comz[sl]),
                nf_max_up_dist=dist_stats(ep1_nf_max_up[sl]),
                max_joint_excess_dist=dist_stats(ep1_max_jexc[sl]),
                min_ground_gap_dist=dist_stats(ep1_min_ggap[sl]),
                nf_min_ground_gap_dist=dist_stats(ep1_nf_min_ggap[sl]),
                min_guard_gap_dist=dist_stats(ep1_min_guard[sl]),
                min_mapped_self_gap_dist=dist_stats(ep1_min_ms_gap[sl]),
                min_mapped_self_analytic_gap_dist=dist_stats(ep1_min_ms_agap[sl]),
                min_legacy_guard_shadow_gap_dist=dist_stats(ep1_min_lg_sh[sl]),
                max_root_speed_dist=dist_stats(ep1_max_rspeed[sl]),
                recovered_opportunities=dict(
                    all_old_triggers=opp_breakdown(np.ones(n_str,dtype=bool)),
                    joint_only_first=opp_breakdown(s_rsn==1),
                    timing_only_first=opp_breakdown(s_rsn==2),
                    joint_and_task_first=opp_breakdown(s_rsn==3),
                    hard_abort_first=opp_breakdown(s_rsn==4)),
                milestones_source_learning_valid=dict(
                    E_any_1ctrl_lanes=int(np.sum(ep1_e_src_hits[sl]>0)),
                    E_dwell3_lanes=int(np.sum(ep1_e_src_d3[sl])),
                    M_any_1ctrl_lanes=int(np.sum(ep1_m_src_hits[sl]>0)),
                    M_dwell3_lanes=int(np.sum(ep1_m_src_d3[sl]))),
                milestones_legacy_strict_valid=leg_ms,
                milestones_source_only_admitted_residual=src_only_ms),
            secondary_episodes=dict(
                dispatched_controls=int(round(float(np.sum(sd['ep2_count'])))),
                valid_nonfatal_controls=int(round(float(np.sum(sd['ep2_nf'])))),
                fatal_controls=int(round(float(np.sum(sd['ep2_fatal']))))),
            dof_pos_limits_reward=dict(
                unscaled_raw_mean=float(np.sum(sd['dof_pos_raw_sum'])/denom),
                unscaled_raw_max=float(np.max(sd['dof_pos_raw_max'])),
                weighted_scaled_mean=float(np.sum(sd['dof_pos_weighted_sum'])/denom),
                active_controls=int(round(float(np.sum(sd['dof_pos_active_ctrl'])))),
                active_rate=float(np.sum(sd['dof_pos_active_ctrl'])/denom)),
            nonterminal_mean_reward=float(np.sum(sd['rew_nonterm_sum'])/(cnt-done_c)) if cnt>done_c else None,
            nonterminal_reward_dist=nonterm_rew_dist,
            terminal_mean_reward=float(np.sum(sd['rew_term_sum'])/done_c) if done_c>0 else None,
            nf_mean_root_z=float(np.sum(sd['nf_rz_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_root_z=float(np.max(sd['nf_rz_max'])) if nf_cnt>0 else 0.,
            nf_mean_head_z=float(np.sum(sd['nf_hz_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_head_z=float(np.max(sd['nf_hz_max'])) if nf_cnt>0 else 0.,
            nf_mean_com_z=float(np.sum(sd['nf_comz_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_com_z=float(np.max(sd['nf_comz_max'])) if nf_cnt>0 else 0.,
            nf_mean_up=float(np.sum(sd['nf_up_sum'])/nf_d) if nf_cnt>0 else 0.,
            nf_max_up=float(np.max(sd['nf_up_max'])) if nf_cnt>0 else 0.,
            nf_max_root_speed_mps=float(np.max(sd['nf_rspeed_max'])) if nf_cnt>0 else 0.,
            nf_bilateral_rate=float(np.sum(sd['nf_bilat_sum'])/nf_d),
            nf_single_foot_rate=float(np.sum(sd['nf_sfoot_sum'])/nf_d),
            nf_any_foot_rate=float(np.sum(sd['nf_any_foot_sum'])/nf_d),
            nf_other_ground_rate=float(np.sum(sd['nf_other_c_sum'])/nf_d),
            max_bilat_dwell=int(np.max(sd['max_bilat_dwell'])) if cnt>0 else 0,
            nf_mean_foot_load_n=[float(x/nf_d) for x in np.sum(sd['nf_foot_load_sum'],axis=0)],
            nf_mean_other_load_n=float(np.sum(sd['nf_other_load_sum'])/nf_d),
            nf_mean_ground_load_n=float(np.sum(sd['nf_ground_load_sum'])/nf_d),
            ground_group_load=ground_groups,
            raw_clip_rate=float(np.sum(sd['raw_clip_sum'])/denom),
            target_clamp_any_rate=float(np.sum(sd['tclamp_any_sum'])/denom),
            torque_sat_rate=float(np.sum(sd['tau_sat_sum'])/denom),
            ground_gap_min_m=float(np.min(sd['ground_gap_min'])),
            guard_gap_min_m=float(np.min(sd['guard_gap_min'])),
            joint_excess_max_rad=float(np.max(sd['joint_excess_max'])),
            integrated_work_note='true 1ms substep integrated work sum(tau*qd*0.001) in Joules per control',
            telemetry_timing_contract=dict(
                ground_gap='min_across_actual_substeps_in_control',
                foot_load_and_ground_group_load='post_forward_endpoint_same_state_contact_forces',
                torque='pre_integration_applied_pd_torque_last_substep'),
            per_joint=per_joint)

    neg1_i16=np.full((n_lanes,),-1,dtype=np.int16)
    first_ep_records=dict(
        lane_id=np.arange(n_lanes,dtype=np.int32),
        is_standing=is_stand_np.astype(np.bool_),
        ep1_legacy_strict_known=np.asarray(not stage1_hf_map,dtype=np.bool_),
        ep1_len=ep1_len,ep1_nf_len=ep1_nf_len,ep1_comp_len=ep1_comp_len,ep1_part_len=ep1_part_len,
        ep1_substeps=ep1_substeps,ep1_fatal=ep1_fatal,ep1_final_reason=ep1_final_reason,
        ep1_source_term=ep1_src_term,ep1_hard_phys=ep1_hard_phys,
        ep1_hard_tech=ep1_hard_tech,ep1_tech_only=ep1_tech_only,ep1_tech_bits=ep1_tech_bits,
        ep1_first_tech_ctrl=ep1_first_tech_ctrl,ep1_first_tech_sub=ep1_first_tech_sub,
        ep1_hard_joint=ep1_hard_joint,ep1_hard_pen=ep1_hard_pen,ep1_hard_guard=ep1_hard_guard,
        ep1_hard_self=ep1_hard_self,ep1_hard_chatter=ep1_hard_chatter,ep1_hard_sroot=ep1_hard_sroot,ep1_timeout=ep1_timeout,
        first_sh_ctrl=first_sh_ctrl,first_sh_sub=first_sh_sub,first_sh_rsn=first_sh_rsn,first_sh_jnt=first_sh_jnt,
        sh_comp_trig=sh_comp_trig,sh_comp_next=sh_comp_next,sh_sustain_ge3=sh_sustain_ge3,
        ep1_post_sh_max=ep1_post_sh_max,
        ep1_e_src_hits=ep1_e_src_hits,ep1_m_src_hits=ep1_m_src_hits,
        ep1_e_leg_hits=(neg1_i16 if stage1_hf_map else ep1_e_leg_hits),
        ep1_m_leg_hits=(neg1_i16 if stage1_hf_map else ep1_m_leg_hits),
        ep1_e_src_dwell=ep1_e_src_dwell,ep1_m_src_dwell=ep1_m_src_dwell,
        ep1_e_leg_dwell=(neg1_i16 if stage1_hf_map else ep1_e_leg_dwell),
        ep1_m_leg_dwell=(neg1_i16 if stage1_hf_map else ep1_m_leg_dwell),
        ep1_nf_max_root_z=ep1_nf_max_rz,ep1_nf_max_head_z=ep1_nf_max_hz,
        ep1_nf_max_com_z=ep1_nf_max_comz,ep1_nf_max_up=ep1_nf_max_up,
        ep1_max_joint_excess=ep1_max_jexc,ep1_min_ground_gap=ep1_min_ggap,
        ep1_min_guard_gap=ep1_min_guard,ep1_min_mapped_self_gap=ep1_min_ms_gap,
        ep1_min_mapped_self_analytic_gap=ep1_min_ms_agap,
        ep1_min_legacy_guard_shadow_gap=ep1_min_lg_sh,ep1_deepest_gidx=ep1_deepest_gidx,
        ep1_max_root_speed=ep1_max_rspeed,
        ep1_max_bilat_dwell=ep1_max_bilat_dwell,ep1_work_abs_tot_j=ep1_work_abs_tot)

    # Export EVERY max violation witness, first/last fault witnesses (including technical!), longest post-trigger
    # continuations, best lift/E/M witnesses, and predetermined baseline fallen & standing lanes.
    picked={}
    def pick(lid,tag):
        lid=int(lid)
        if 0<=lid<n_lanes:picked.setdefault(lid,[]).append(tag)
    for lid in range(min(3,n_fallen)):pick(lid,'fallen_predetermined_baseline')
    for k in range(min(2,n_standing)):pick(n_fallen+k,'standing_predetermined_baseline')
    # Every max violation witness in fallen & standing
    for sname,off,cnt_s in (('fallen',0,n_fallen),('standing',n_fallen,n_standing)):
        if cnt_s<=0:continue
        sl=slice(off,off+cnt_s)
        pick(off+int(np.argmax(ep1_max_jexc[sl])),f'{sname}_ep1_max_joint_excess_witness')
        pick(off+int(np.argmin(ep1_min_ggap[sl])),f'{sname}_ep1_min_ground_gap_witness')
        pick(off+int(np.argmin(ep1_min_guard[sl])),f'{sname}_ep1_min_guard_gap_witness')
        pick(off+int(np.argmax(ep1_max_rspeed[sl])),f'{sname}_ep1_max_root_speed_witness')
        pick(off+int(np.argmax(ep1_work_abs_tot[sl])),f'{sname}_ep1_max_integrated_work_witness')
        wi=strata_reports[sname]['witness_indices']
        for wk in ('global_max_joint_excess','global_min_ground_gap','global_min_guard_gap',
                   'global_min_mapped_self_gap','global_min_legacy_guard_shadow_gap',
                   'global_max_root_speed','global_nf_max_root_z','global_nf_max_head_z'):
            if wi[wk]['lane_id'] is not None:
                pick(wi[wk]['lane_id'],f'{sname}_{wk}_witness')
        # First & last hard faults, technical faults, and source boundary terminal
        for tag_c,arr_c in (('tech_fault',ep1_hard_tech[sl]),
                            ('hard_joint',ep1_hard_joint[sl]),('hard_pen',ep1_hard_pen[sl]),
                            ('hard_guard',ep1_hard_guard[sl]),('hard_self',ep1_hard_self[sl]),
                            ('hard_chatter',ep1_hard_chatter[sl]),('hard_sroot',ep1_hard_sroot[sl]),
                            ('source_term',ep1_src_term[sl])):
            ix=np.flatnonzero(arr_c)
            if len(ix)>0:
                pick(off+int(ix[0]),f'{sname}_first_{tag_c}_witness')
                if len(ix)>1:pick(off+int(ix[-1]),f'{sname}_last_{tag_c}_witness')
        # Worst technical witness (deepest ground/mapped-self gap among ep1 tech faults)
        ix_t=np.flatnonzero(ep1_hard_tech[sl])
        if len(ix_t)>0:
            worst_t=int(ix_t[int(np.argmin(np.minimum(ep1_min_ggap[sl][ix_t],ep1_min_ms_gap[sl][ix_t])))])
            pick(off+worst_t,f'{sname}_worst_tech_fault_witness')
    # Fallen lifts, E/M, and longest post-old-trigger continuations (omit false legacy tags when legacy guard removed)
    f_sl=slice(0,n_fallen)
    pick(int(np.argmax(ep1_nf_max_rz[f_sl])),'fallen_best_source_valid_lift')
    wit_ms=[('fallen_best_E_source_witness',ep1_e_src_d3[f_sl]),
            ('fallen_best_M_source_witness',ep1_m_src_d3[f_sl])]
    if not stage1_hf_map:
        wit_ms.extend([('fallen_best_E_legacy_strict_witness',ep1_e_leg_d3[f_sl]),
                       ('fallen_best_M_legacy_strict_witness',ep1_m_leg_d3[f_sl])])
    for tag_w,mask_w in wit_ms:
        ix=np.flatnonzero(mask_w)
        if len(ix)>0:pick(int(ix[int(np.argmax(ep1_nf_max_rz[ix]))]),tag_w)
    for tag_p,rsn_v in (('fallen_longest_post_joint_shadow',1),('fallen_longest_post_timing_shadow',2)):
        ix=np.flatnonzero(sh_comp_trig[f_sl]&(first_sh_rsn[f_sl]==rsn_v))
        if len(ix)>0:pick(int(ix[int(np.argmax(ep1_post_sh_max[ix]))]),tag_p)

    trace_arrays={};trace_index=[]
    export_keys=('qpos','qvel','a_raw','req_target','exec_target','torque','work_signed',
        'ground_group_load','foot_load','other_load','ground_load',
        'rz','hz','com_z','up','root_speed','ground_gap','guard_gap',
        'mapped_self_gap','mapped_self_analytic_gap','legacy_guard_shadow_gap',
        'ground_deepest_idx','joint_excess','jlim_efc_max',
        'dof_pos_raw','dof_pos_w','reward','in_ep1','done','fatal','source_fault','hard_phys',
        'hard_tech','tech_bits','first_tech_sub',
        'hard_joint','hard_pen','hard_guard','hard_self','hard_chatter','hard_sroot','timeout',
        'bilat','single_foot','sh_sub','sh_rsn','sh_jnt','sh_jsubs','sh_tsubs',
        'ep1_e_src_cur','ep1_m_src_cur','ep1_e_leg_cur','ep1_m_leg_cur','ep1_post_sh_cur',
        'bilat_cur','ep_tick','substeps')
    # Map ep1_post_sh_cur -> ep1_sh_post_cur in lane_all
    key_map={'ep1_post_sh_cur':'ep1_sh_post_cur'}
    for lid,tags in sorted(picked.items()):
        st_name='standing' if is_stand_np[lid] else 'fallen'
        pfx=f'lane{lid:04d}_{st_name}'
        for k in export_keys:
            src_k=key_map.get(k,k)
            arr_k=np.asarray(lane_all[src_k][:,lid])
            if stage1_hf_map and k in ('ep1_e_leg_cur','ep1_m_leg_cur'):
                arr_k=np.full_like(arr_k,-1)
            trace_arrays[f'{pfx}__{k}']=arr_k
        trace_index.append(dict(
            lane_id=lid,stratum=st_name,tags=tags,key_prefix=pfx,rollout_seed=int(seed),
            legacy_strict_status=('UNKNOWN_LEGACY_GUARD_PAIR_REMOVED' if stage1_hf_map else 'COMPUTED_EXACT_LEGACY_PREDICATES'),
            ep1=dict(len=int(ep1_len[lid]),nf_len=int(ep1_nf_len[lid]),substeps=int(ep1_substeps[lid]),
                fatal=bool(ep1_fatal[lid]),final_reason=int(ep1_final_reason[lid]),
                final_reason_name=HUMANUP_M1_EP1_REASON_NAMES.get(int(ep1_final_reason[lid]),'unknown'),
                hard_tech=bool(ep1_hard_tech[lid]),tech_only=bool(ep1_tech_only[lid]),
                tech_bits=int(ep1_tech_bits[lid]),
                first_tech_ctrl=int(ep1_first_tech_ctrl[lid]),first_tech_sub=int(ep1_first_tech_sub[lid]),
                first_sh_ctrl=int(first_sh_ctrl[lid]),first_sh_sub=int(first_sh_sub[lid]),
                first_sh_rsn=int(first_sh_rsn[lid]),first_sh_jnt=int(first_sh_jnt[lid]),
                post_sh_max=int(ep1_post_sh_max[lid]),
                nf_max_root_z=float(ep1_nf_max_rz[lid]),nf_max_head_z=float(ep1_nf_max_hz[lid]),
                nf_max_com_z=float(ep1_nf_max_comz[lid]),nf_max_up=float(ep1_nf_max_up[lid]),
                max_joint_excess=float(ep1_max_jexc[lid]),min_ground_gap=float(ep1_min_ggap[lid]),
                min_guard_gap=float(ep1_min_guard[lid]),min_mapped_self_gap=float(ep1_min_ms_gap[lid]),
                min_mapped_self_analytic_gap=float(ep1_min_ms_agap[lid]),
                max_root_speed=float(ep1_max_rspeed[lid]),
                e_src_dwell=int(ep1_e_src_dwell[lid]),m_src_dwell=int(ep1_m_src_dwell[lid]),
                e_leg_dwell=(None if stage1_hf_map else int(ep1_e_leg_dwell[lid])),
                m_leg_dwell=(None if stage1_hf_map else int(ep1_m_leg_dwell[lid])))))
    del lane_all

    dispatched_expected=n_lanes*horizon
    return dict(
        mode=('CANDIDATE_B_ONLY_STAGE1_HARD_FAULT_MAPPING' if stage1_hf_map else 'CANDIDATE_B_ONLY_HUMANUP_ENV_MAPPING'),
        technical_fault=bool(tech_any or (not part_ok_all) or (not reset_abi_ok) or (not accounting_ok_all) or (total_dispatched!=dispatched_expected)),
        raw_step_technical_fault=tech_any,
        clock_and_substeps_verified=bool(clock_ok_all and finite_all and accounting_ok_all and total_substeps<=20*dispatched_expected),
        partition_conservation_ok=part_ok_all,
        partition_errors=part_err,
        reset_abi_verified=reset_abi_ok,
        dispatched_controls_exact=(total_dispatched==dispatched_expected),
        dispatched_controls=total_dispatched,
        expected_dispatched_controls=dispatched_expected,
        actual_mjx_substeps=total_substeps,
        max_allowed_substeps=20*dispatched_expected,
        n_fallen=n_fallen,n_standing=n_standing,n_lanes=n_lanes,
        horizon=horizon,chunk_len=chunk_len,n_chunks=n_chunks,rollout_seed=int(seed),
        init_policy_witness=init_policy_witness,
        reset_witness=dict(
            fallen_root_z=reset_fallen_root_z,fallen_head_z=reset_fallen_head_z,fallen_com_z=reset_fallen_com_z,
            standing_root_z=reset_standing_root_z,standing_head_z=reset_standing_head_z,standing_com_z=reset_standing_com_z,
            e_root_thr=float(HUMANUP_M1_P2_EARLY_ROOT_Z),e_head_thr=float(HUMANUP_M1_P2_EARLY_HEAD_Z),
            m_root_thr=m_root_thr,m_head_thr=m_head_thr,
            micro_root_delta=float(micro_root_delta),micro_head_delta=float(micro_head_delta),
            dwell_controls=int(dwell_controls)),
        strata=strata_reports,
        first_episode_records=first_ep_records,
        witness_traces=trace_arrays,
        witness_traces_index=trace_index)


def humanup_m1_stage1_hf_matched_diag(jax,jp,arms_tasks,params,norm_mean,norm_var,limits,gates,*,
        target_lanes=HUMANUP_M1_S1_HF2_DIAG_LANES,
        n_fallen=HUMANUP_M1_STAGE1_ENV_MAP_FALLEN,n_standing=HUMANUP_M1_STAGE1_ENV_MAP_STANDING,
        max_controls=HUMANUP_M1_S1_HF2_DIAG_MAX_CTRL,
        chunk_len=HUMANUP_M1_STAGE1_ENV_MAP_CHUNK,n_chunks=2,
        seed=HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,reg_scale=1.0,
        joints=None,dhs_ep1_ref=None,ground_prim_names=None,
        execution_mode='closed_loop',baseline_arm='iter3',
        lane_horizons=None,fixed_actions=None,baseline_valid_controls=None,
        sim_dt=None,compact_traces=False,return_raw_actions=False,common_prefix_bodyweight_n=None):
    """Bounded matched 1ms (or conditional 0.5ms) attribution & multi-arm diagnostic.
    Backward-compatible with HF2 Block 1 (iter3 vs iter8, 8 lanes x 18 controls, closed_loop)
    and supports HF3 dual-mode 14-lane matched verification (A_hf2, B_foot_only, C_waist_only,
    D_combined) across both:
      - 'closed_loop': exact sliced Gaussian noise eps_chunk[:, target_lanes, :] from rollout_seed,
        identical reset bank/actor/normalizer; observations and actions allowed to diverge.
      - 'fixed_action_replay': replays exact baseline raw actions a_raw_baseline verbatim into all
        arms strictly within each lane's valid baseline prefix (ctrl_idx < baseline_valid_controls[i]);
        NEVER replays past baseline terminal and explicitly verifies target-processing parity.
    Strictly stops each lane at first episode done or per-lane horizon (NO auto-reset,
    NO continuation past hard physical/technical gate; censoring reported explicitly).
    """
    import numpy as np
    if execution_mode not in ('closed_loop','fixed_action_replay'):
        raise ValueError('M1_S1_HF_DIAG_EXECUTION_MODE:'+str(execution_mode))
    tlanes=tuple(int(x) for x in target_lanes)
    k_lanes=len(tlanes);n_total=int(n_fallen)+int(n_standing)
    if k_lanes<1 or any(l<0 or l>=n_total for l in tlanes):
        raise ValueError('M1_S1_HF2_DIAG_TARGET_LANES_ABI')
    if max_controls<1 or max_controls>chunk_len*n_chunks:
        raise ValueError('M1_S1_HF2_DIAG_MAX_CTRL_ABI')
    arm_names=tuple(arms_tasks.keys())
    if baseline_arm not in arms_tasks:
        raise ValueError('M1_S1_HF2_DIAG_ITER3_REQUIRED' if baseline_arm=='iter3' else f'M1_S1_HF_DIAG_BASELINE_REQUIRED:{baseline_arm}')

    if lane_horizons is None:
        lh=np.full((k_lanes,),int(max_controls),dtype=np.int32)
    else:
        lh=np.asarray(lane_horizons,dtype=np.int32)
        if lh.shape!=(k_lanes,) or int(np.min(lh))<1 or int(np.max(lh))>int(max_controls):
            raise ValueError('M1_S1_HF_DIAG_LANE_HORIZONS_ABI')

    if execution_mode=='fixed_action_replay':
        if fixed_actions is None or baseline_valid_controls is None:
            raise ValueError('M1_S1_HF_DIAG_FIXED_REPLAY_ARGS_REQUIRED')
        fa_np=np.asarray(fixed_actions,dtype=np.float32)
        bvc_np=np.asarray(baseline_valid_controls,dtype=np.int32)
        if fa_np.shape!=(int(max_controls),k_lanes,23) or not np.isfinite(fa_np).all():
            raise ValueError('M1_S1_HF_DIAG_FIXED_ACTIONS_ABI')
        if bvc_np.shape!=(k_lanes,) or int(np.min(bvc_np))<0 or int(np.max(bvc_np))>int(max_controls):
            raise ValueError('M1_S1_HF_DIAG_BASELINE_VALID_CTRL_ABI')
        eff_cap=np.minimum(lh,bvc_np).astype(np.int32)
        scan_in=jp.asarray(fa_np,jp.float32)
    else:
        bvc_np=None
        eff_cap=lh.copy()
        # Reproduce BIT-EXACT chunked Gaussian stream from rollout_seed & slice exact target lane indices
        chunk_keys=jax.random.split(jax.random.PRNGKey(seed),n_chunks)
        t_idx=np.asarray(tlanes,dtype=np.int32)
        eps_parts=[];rem=int(max_controls)
        for ci in range(n_chunks):
            if rem<=0:break
            take=min(rem,int(chunk_len))
            e_c=jax.random.normal(chunk_keys[ci],(chunk_len,n_total,23),dtype=jp.float32)
            eps_parts.append(e_c[:take,t_idx,:])
            rem-=take
        scan_in=jp.concatenate(eps_parts,axis=0)  # (max_controls, K, 23)

    eff_cap_jp=jp.asarray(eff_cap,jp.int32)
    ctrl_idx_seq=jp.arange(int(max_controls),dtype=jp.int32)
    is_stand_np=np.asarray([l>=int(n_fallen) for l in tlanes],dtype=bool)
    is_stand=jp.asarray(is_stand_np)
    nm=jp.asarray(norm_mean,jp.float32);nv=jp.asarray(norm_var,jp.float32)
    reg_vec=jp.full((k_lanes,),jp.asarray(reg_scale,jp.float32),jp.float32)
    j_names=list(joints) if (joints is not None and len(joints)==23) else [f'j{i}' for i in range(23)]
    wp_idx=j_names.index('waist_pitch_joint') if 'waist_pitch_joint' in j_names else 14
    wr_idx=j_names.index('waist_roll_joint') if 'waist_roll_joint' in j_names else None
    hip_idxs=[i for i,jn in enumerate(j_names) if 'hip_' in jn]
    ankle_idxs=[i for i,jn in enumerate(j_names) if 'ankle_' in jn]
    lim_np=np.asarray(limits,dtype=np.float32)
    lim_lo=lim_np[:,0];lim_hi=lim_np[:,1]
    dt_eff=float(tr.HUMANUP_M1_PHYSICS_DT if sim_dt is None else sim_dt)
    gp_list=list(ground_prim_names) if ground_prim_names is not None else []
    if common_prefix_bodyweight_n is not None:
        if not (np.isfinite(common_prefix_bodyweight_n) and common_prefix_bodyweight_n>0
                and len(gp_list)==15 and len(set(gp_list))==15
                and set(tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS+tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS)<=set(gp_list)):
            raise ValueError('M1_S1_HF4_COMMON_PREFIX_ABI')


    diag_export_fields=(
        'valid_step','physical_stop','time','qpos','qvel','qacc','ctrl','pre_step_applied_tau',
        'predicted_unclipped_tau','qfrc_actuator','qfrc_constraint','qfrc_bias','qfrc_passive',
        'contact_geom','contact_dim','contact_address','contact_dist','contact_margin',
        'efc_force','efc_type','efc_aref','efc_J_qacc','efc_J_qvel',
        'contact_lf0_cls','contact_old_lf0_cls','contact_rel_vn','contact_row_mean_vn',
        'contact_res_min','contact_res_max_abs','contact_total_normal',
        'contact_boundary_eq','contact_overlap',
        'ground_gaps_15','mapped_self_analytic_8','legacy_guard_shadow_3',
        'ms_pair_analytic_neg_no_contact_8','other_constraint_force_23',
        'foot_ground_gaps_4','foot_contact_detected_4','foot_constraint_active_4',
        'foot_contact_dist_4','foot_contact_normal_4','foot_contact_rel_vn_4','foot_world_vz_2',
        'upper_ground_gaps_3','upper_contact_detected_3','upper_constraint_active_3',
        'upper_contact_dist_3','upper_contact_normal_3','upper_contact_rel_vn_3',
        'w_foot_load','w_other_load','w_ground_load','w_joint_exc_vec','w_ground_group_load',
        'jlim_gen_force_23','tech_bits')
    compact_keep_fields=(
        'valid_step','physical_stop','time','qpos','qvel','qacc','ctrl','pre_step_applied_tau',
        'predicted_unclipped_tau','qfrc_actuator','qfrc_constraint','qfrc_bias','qfrc_passive',
        'ground_gaps_15','mapped_self_analytic_8','legacy_guard_shadow_3',
        'ms_pair_analytic_neg_no_contact_8','other_constraint_force_23',
        'foot_ground_gaps_4','foot_contact_detected_4','foot_constraint_active_4',
        'foot_contact_dist_4','foot_contact_normal_4','foot_contact_rel_vn_4','foot_world_vz_2',
        'upper_ground_gaps_3','upper_contact_detected_3','upper_constraint_active_3',
        'upper_contact_dist_3','upper_contact_normal_3','upper_contact_rel_vn_3',
        'w_foot_load','w_other_load','w_ground_load','w_joint_exc_vec','w_ground_group_load',
        'jlim_gen_force_23','tech_bits')

    arm_raw={};trace_arrays={};arm_meta={}
    for arm in arm_names:
        task_a,f_tpl,s_tpl=arms_tasks[arm]
        init_a=jax.tree_util.tree_map(
            lambda f,s:jp.where(is_stand.reshape((k_lanes,)+(1,)*f.ndim),
                jp.broadcast_to(s[None],(k_lanes,)+s.shape),
                jp.broadcast_to(f[None],(k_lanes,)+f.shape)),f_tpl,s_tpl)
        init_a=init_a.replace(info={**init_a.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32),
            'm1_regularization':reg_vec})
        is_fixed=(execution_mode=='fixed_action_replay')
        def run_arm(s0,in_seq):
            def step_a(carry,u_t):
                env_s,c_idx=carry
                in_cap=(c_idx<eff_cap_jp)
                alive_pre=(env_s.done==0)&in_cap
                if is_fixed:
                    a_raw=u_t
                else:
                    obs_n=tr.humanup_m1_normalize(jp,env_s.obs,nm,nv)
                    mu_theta,_,_,_=humanup_m1_rma_apply_flag(jax,jp,params,obs_n,jp.asarray(False))
                    z_std=jp.broadcast_to(params['std'],mu_theta.shape)
                    a_raw=mu_theta+z_std*u_t
                # Force done=1 on lanes past eff_cap so Teacher.step executes ZERO MJX substeps on them!
                env_in=env_s.replace(
                    done=jp.where(alive_pre,env_s.done,jp.asarray(1.,env_s.done.dtype)),
                    info={**env_s.info,'m1_regularization':reg_vec})
                delivered=task_a.step(env_in,a_raw)
                w=delivered.info['m1_witness']
                md=delivered.info['m1_diagnostic']
                # Mask diagnostic valid_step strictly to controls that started alive within eff_cap
                d_out={k:md[k] for k in diag_export_fields if k in md}
                if 'valid_step' in d_out:
                    d_out['valid_step']=d_out['valid_step']&alive_pre[:,None]
                ctrl_out=dict(
                    alive_pre=alive_pre,a_raw=a_raw,
                    req_target=delivered.info['m1_source_target'],exec_target=delivered.info['m1_target'],
                    done=delivered.done!=0,substeps=jp.where(alive_pre,delivered.info['m1_substeps'],0),
                    fatal=alive_pre&(delivered.info['m1_physical_fault']|delivered.info['m1_source_fault']),
                    hard_phys=alive_pre&delivered.info['m1_physical_fault'],
                    source_fault=alive_pre&delivered.info['m1_source_fault'],
                    hard_tech=alive_pre&delivered.info['m1_tech_fault'],
                    tech_bits=jp.where(alive_pre,delivered.info['m1_tech_cause_bits'],0),
                    hard_joint=alive_pre&delivered.info['m1_hard_joint_fault'],
                    hard_pen=alive_pre&delivered.info['m1_hard_pen_fault'],
                    hard_self=alive_pre&delivered.info['m1_hard_self_fault'],
                    hard_guard=alive_pre&delivered.info['m1_hard_guard_fault'],
                    hard_chatter=alive_pre&delivered.info['m1_hard_chatter_fault'],
                    hard_sroot=alive_pre&delivered.info['m1_hard_severe_root_fault'],
                    timeout=alive_pre&(delivered.info['m1_timeout']),
                    ground_gap=w['ground_gap'],joint_excess=w['joint_excess'],
                    mapped_self_gap=delivered.info['m1_mapped_self_gap'],
                    mapped_self_analytic_gap=delivered.info['m1_mapped_self_analytic_gap'],
                    legacy_guard_shadow_gap=delivered.info['m1_legacy_guard_shadow_gap'],
                    foot_load=w['foot_load'],ground_load=w['ground_load'],
                    rz=w['root_height'],hz=w['head'][:,1],
                    diag=d_out)
                return (delivered,c_idx+jp.asarray(1,jp.int32)),ctrl_out
            _,out=jax.lax.scan(step_a,(s0,jp.asarray(0,jp.int32)),in_seq)
            return out
        res_arm=jax.tree_util.tree_map(np.asarray,jax.jit(run_arm)(init_a,scan_in))
        arm_raw[arm]=res_arm
        decim_arm=int(res_arm['diag']['valid_step'].shape[2]) if 'valid_step' in res_arm['diag'] else tr.HUMANUP_M1_DECIMATION
        tot_subs=int(np.sum(res_arm['substeps']))
        tot_ctrls=int(np.sum(res_arm['alive_pre']))
        cap_sum=int(np.sum(eff_cap))
        core_cap_sum=int(np.sum(np.minimum(eff_cap,HUMANUP_M1_S1_HF3_CORE_CTRL)))
        supp_cap_sum=int(np.sum(np.maximum(eff_cap-HUMANUP_M1_S1_HF3_CORE_CTRL,0)))
        arm_meta[arm]=dict(
            dispatched_controls_cap=cap_sum,
            core_controls_cap=core_cap_sum,
            supplementary_controls_cap=supp_cap_sum,
            active_controls_executed=tot_ctrls,
            actual_mjx_substeps=tot_subs,
            decimation=decim_arm,
            max_allowed_substeps=int(decim_arm*cap_sum))
        # Export per-lane substep diagnostic traces into NPZ dict
        for li,lid in enumerate(tlanes):
            pfx=f'lane{lid:04d}_{arm}'
            ep_l=int(np.sum(res_arm['alive_pre'][:,li]))
            tb_l=int(np.bitwise_or.reduce(res_arm['tech_bits'][:,li])) if ep_l>0 else 0
            sl_t=slice(0,max(ep_l,1)) if compact_traces else slice(None)
            trace_arrays[f'{pfx}__ctrl_alive_pre']=res_arm['alive_pre'][sl_t,li]
            trace_arrays[f'{pfx}__ctrl_a_raw']=res_arm['a_raw'][sl_t,li]
            trace_arrays[f'{pfx}__ctrl_req_target']=res_arm['req_target'][sl_t,li]
            trace_arrays[f'{pfx}__ctrl_exec_target']=res_arm['exec_target'][sl_t,li]
            trace_arrays[f'{pfx}__ctrl_substeps']=res_arm['substeps'][sl_t,li].astype(np.int16)
            trace_arrays[f'{pfx}__ctrl_tech_bits']=res_arm['tech_bits'][sl_t,li].astype(np.int32)
            dm_a=res_arm['diag']
            if compact_traces and tb_l==0:
                for fk in compact_keep_fields:
                    if fk in dm_a:
                        trace_arrays[f'{pfx}__{fk}']=np.asarray(dm_a[fk][sl_t,li])
                if 'contact_lf0_cls' in dm_a:
                    cc=np.asarray(dm_a['contact_lf0_cls'][sl_t,li])
                    trace_arrays[f'{pfx}__lf0_cls_counts_5']=np.stack([np.sum(cc==c,axis=-1) for c in (0,1,2,3,4)],axis=-1).astype(np.int16)
                if 'contact_boundary_eq' in dm_a:
                    trace_arrays[f'{pfx}__lf0_boundary_eq_cnt']=np.sum(np.asarray(dm_a['contact_boundary_eq'][sl_t,li]),axis=-1).astype(np.int16)
                if 'contact_res_min' in dm_a:
                    trace_arrays[f'{pfx}__lf0_res_min']=np.min(np.asarray(dm_a['contact_res_min'][sl_t,li]),axis=-1).astype(np.float32)
                if 'contact_res_max_abs' in dm_a:
                    trace_arrays[f'{pfx}__lf0_res_max_abs']=np.max(np.asarray(dm_a['contact_res_max_abs'][sl_t,li]),axis=-1).astype(np.float32)
            else:
                for fk,fv in dm_a.items():
                    trace_arrays[f'{pfx}__{fk}']=np.asarray(fv[sl_t,li])

    def summarize_arm_lane(arm,li):
        r=arm_raw[arm]
        al=r['alive_pre'][:,li]
        ep_len=int(np.sum(al));ep_subs=int(np.sum(r['substeps'][:,li]))
        fat=bool(np.any(r['fatal'][:,li]))
        ep_nf_len=int(max(ep_len-1,0) if fat else ep_len)
        ht=bool(np.any(r['hard_tech'][:,li]));hj=bool(np.any(r['hard_joint'][:,li]))
        hp=bool(np.any(r['hard_pen'][:,li]));hs=bool(np.any(r['hard_self'][:,li]))
        hg=bool(np.any(r['hard_guard'][:,li]));hc=bool(np.any(r['hard_chatter'][:,li]))
        hr=bool(np.any(r['hard_sroot'][:,li]));sr=bool(np.any(r['source_fault'][:,li]))
        to=bool(np.any(r['timeout'][:,li]))
        tb=int(np.bitwise_or.reduce(r['tech_bits'][:,li])) if ep_len>0 else 0
        rsn=0
        if to:rsn=7
        if sr:rsn=1
        if hr:rsn=6
        if hc:rsn=5
        if hs:rsn=8
        if hg:rsn=4
        if hp:rsn=3
        if hj:rsn=2
        if ht:rsn=9
        dm=r['diag']
        vs=dm['valid_step'][:,li].astype(bool)  # (T, decim)
        n_vs=int(np.sum(vs))
        cls_a=dm['contact_lf0_cls'][:,li]
        old_a=dm['contact_old_lf0_cls'][:,li]
        res_min_a=dm['contact_res_min'][:,li]
        res_abs_a=dm['contact_res_max_abs'][:,li]
        bnd_a=dm['contact_boundary_eq'][:,li]
        gg15=dm['ground_gaps_15'][:,li]
        ms8=dm['mapped_self_analytic_8'][:,li]
        lg3=dm['legacy_guard_shadow_3'][:,li]
        jl23=dm['jlim_gen_force_23'][:,li]
        qp=dm['qpos'][:,li];qv=dm['qvel'][:,li];qa=dm['qacc'][:,li]
        v_cls=cls_a[vs] if n_vs>0 else np.zeros((0,1),np.int32)
        v_old=old_a[vs] if n_vs>0 else np.zeros((0,1),np.int32)
        cls_counts={str(c):int(np.sum(v_cls==c)) for c in (0,1,2,3,4)}
        old_cls_counts={str(c):int(np.sum(v_old==c)) for c in (0,1,2,3)}
        act_mask=(v_cls>0)
        res_min_v=res_min_a[vs][act_mask] if (n_vs>0 and np.any(act_mask)) else np.zeros((0,),np.float32)
        res_abs_v=res_abs_a[vs][act_mask] if (n_vs>0 and np.any(act_mask)) else np.zeros((0,),np.float32)
        ms_an_min=float(np.min(ms8[vs])) if n_vs>0 else 1.0
        gg_min=float(np.min(gg15[vs])) if n_vs>0 else 1.0
        lg_min=float(np.min(lg3[vs])) if n_vs>0 else 1.0
        if n_vs>0:
            gg_flat=gg15[vs]
            g_per_prim_min=np.min(gg_flat,axis=0)
            deep_idx=int(np.argmin(g_per_prim_min))
        else:
            deep_idx=None
        deep_name=(gp_list[deep_idx] if (deep_idx is not None and deep_idx<len(gp_list)) else None)
        jlim_max_23=[float(x) for x in np.max(np.abs(jl23[vs]),axis=0)] if n_vs>0 else [0.]*23
        q_sub=qp[vs,7:30] if n_vs>0 else np.zeros((0,23),np.float32)
        qd_sub=qv[vs,6:29] if n_vs>0 else np.zeros((0,23),np.float32)
        qa_sub=qa[vs] if n_vs>0 else np.zeros((0,29),np.float32)
        j_exc_sub=np.maximum(np.maximum(lim_lo[None,:]-q_sub,q_sub-lim_hi[None,:]),0.) if n_vs>0 else np.zeros((0,23),np.float32)
        if n_vs>0:
            j_exc_max_23=np.max(j_exc_sub,axis=0)
            max_j_idx=int(np.argmax(j_exc_max_23))
            wp_q=q_sub[:,wp_idx];wp_qd=qd_sub[:,wp_idx];wp_qa=qa_sub[:,6+wp_idx]
            wp_exc=j_exc_sub[:,wp_idx]
            wp_pos_exc=float(np.max(np.maximum(wp_q-float(lim_hi[wp_idx]),0.)))
            wp_neg_exc=float(np.max(np.maximum(float(lim_lo[wp_idx])-wp_q,0.)))
            near_pos=wp_q>=(float(lim_hi[wp_idx])-.05)
            near_neg=wp_q<=(float(lim_lo[wp_idx])+.05)
            wp_app_subs=int(np.sum((near_pos&(wp_qd>0.))|(near_neg&(wp_qd<0.))))
            wp_leave_subs=int(np.sum((near_pos&(wp_qd<0.))|(near_neg&(wp_qd>0.))))
            wp_jl_abs=np.abs(jl23[vs,wp_idx])
            wp_first_lim=(int(np.argmax(wp_jl_abs>1e-6))+1) if np.any(wp_jl_abs>1e-6) else None
            wp_exc_mask=wp_exc>0.
            wp_exc_cnt=int(np.sum(wp_exc_mask))
            if wp_exc_cnt>0:
                f_ex=int(np.argmax(wp_exc_mask))
                wp_first_exc=f_ex+1
                after=np.flatnonzero(~wp_exc_mask[f_ex+1:])
                wp_rec_subs=int(after[0]+1) if len(after)>0 else None
            else:
                wp_first_exc=None;wp_rec_subs=None
            wp_tau_abs=float(np.max(np.abs(dm['pre_step_applied_tau'][:,li][vs,wp_idx]))) if 'pre_step_applied_tau' in dm else None
            if 'other_constraint_force_23' in dm:
                wp_oth_c=float(np.max(np.abs(dm['other_constraint_force_23'][:,li][vs,wp_idx])))
            elif 'qfrc_constraint' in dm:
                wp_oth_c=float(np.max(np.abs(dm['qfrc_constraint'][:,li][vs,6+wp_idx]-jl23[vs,wp_idx])))
            else:
                wp_oth_c=None
            wr_exc_max=float(j_exc_max_23[wr_idx]) if wr_idx is not None else None
            hip_exc_max=float(np.max(j_exc_max_23[hip_idxs])) if hip_idxs else None
            ankle_exc_max=float(np.max(j_exc_max_23[ankle_idxs])) if ankle_idxs else None
            other_j_exc_max=float(np.max(np.delete(j_exc_max_23,wp_idx)))
            peak_r_lin_acc=float(np.max(np.linalg.norm(qa_sub[:,:3],axis=-1)))
            peak_r_ang_acc=float(np.max(np.linalg.norm(qa_sub[:,3:6],axis=-1)))
            wp_range_trav=float(np.max(wp_q)-np.min(wp_q))
        else:
            max_j_idx=None;wp_q=np.zeros((0,),np.float32);wp_qd=np.zeros((0,),np.float32);wp_qa=np.zeros((0,),np.float32)
            wp_exc=np.zeros((0,),np.float32);wp_pos_exc=0.;wp_neg_exc=0.;wp_app_subs=0;wp_leave_subs=0
            wp_first_lim=None;wp_exc_cnt=0;wp_first_exc=None;wp_rec_subs=None
            wp_tau_abs=None;wp_oth_c=None;wr_exc_max=None;hip_exc_max=None;ankle_exc_max=None;other_j_exc_max=0.
            peak_r_lin_acc=0.;peak_r_ang_acc=0.;wp_range_trav=0.
        # Foot capsule telemetry (P0)
        if 'foot_ground_gaps_4' in dm and n_vs>0:
            fg4=dm['foot_ground_gaps_4'][:,li][vs]
            foot_min_gap=float(np.min(fg4))
            foot_min_gap_4=[float(x) for x in np.min(fg4,axis=0)]
        elif n_vs>0 and all(fn in gp_list for fn in tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS):
            f_idxs=[gp_list.index(fn) for fn in tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS]
            fg4=gg15[vs][:,f_idxs]
            foot_min_gap=float(np.min(fg4))
            foot_min_gap_4=[float(x) for x in np.min(fg4,axis=0)]
        else:
            foot_min_gap=gg_min;foot_min_gap_4=None
        if 'foot_contact_detected_4' in dm and 'foot_constraint_active_4' in dm and n_vs>0:
            f_det=dm['foot_contact_detected_4'][:,li][vs].astype(bool)
            f_act=dm['foot_constraint_active_4'][:,li][vs].astype(bool)
            foot_det_4=[int(x) for x in np.sum(f_det,axis=0)]
            foot_act_4=[int(x) for x in np.sum(f_act,axis=0)]
            foot_det_not_act_4=[int(x) for x in np.sum(f_det&(~f_act),axis=0)]
        else:
            f_det=None;foot_det_4=None;foot_act_4=None;foot_det_not_act_4=None
        if 'foot_contact_normal_4' in dm and n_vs>0:
            fn4=dm['foot_contact_normal_4'][:,li][vs]
            foot_peak_n=float(np.max(np.sum(fn4,axis=-1)))
            foot_peak_n_4=[float(x) for x in np.max(fn4,axis=0)]
            foot_imp_4=[float(x*dt_eff) for x in np.sum(fn4,axis=0)]
            foot_imp_tot=float(sum(foot_imp_4))
        else:
            foot_peak_n=float(np.max(np.sum(r['foot_load'][al,li],axis=-1))) if ep_len>0 else 0.
            foot_peak_n_4=None;foot_imp_4=None;foot_imp_tot=None
        if 'foot_contact_rel_vn_4' in dm and f_det is not None and np.any(f_det):
            fvn=dm['foot_contact_rel_vn_4'][:,li][vs][f_det]
            foot_min_rvn=float(np.min(fvn));foot_max_rvn=float(np.max(fvn))
        else:
            foot_min_rvn=None;foot_max_rvn=None
        foot_max_reb=(float(np.max(dm['foot_world_vz_2'][:,li][vs]))
            if ('foot_world_vz_2' in dm and n_vs>0) else None)
        if 'ms_pair_analytic_neg_no_contact_8' in dm and n_vs>0:
            ms_p8=dm['ms_pair_analytic_neg_no_contact_8'][:,li][vs].astype(bool)
            ms_p8_cnt=[int(x) for x in np.sum(ms_p8,axis=0)]
            ms_p8_any=int(np.sum(np.any(ms_p8,axis=-1)))
        else:
            ms_p8_cnt=None;ms_p8_any=0
        # Compact per-named-pair telemetry for the 3 upper-support floor pairs (reusing per-foot mask logic)
        upper_pair_telem=None
        if all(k in dm for k in ('upper_ground_gaps_3','upper_contact_detected_3',
                                 'upper_constraint_active_3','upper_contact_normal_3','upper_contact_rel_vn_3')):
            upper_pair_telem=dict(source='named_pair_lf0_contact_proof',load_timing='post-forward endpoint samples, not integrator impulse',pairs={})
            if n_vs>0:
                ug3=dm['upper_ground_gaps_3'][:,li][vs]
                ud3=dm['upper_contact_detected_3'][:,li][vs].astype(bool)
                ua3=dm['upper_constraint_active_3'][:,li][vs].astype(bool)
                un3=dm['upper_contact_normal_3'][:,li][vs]
                uv3=dm['upper_contact_rel_vn_3'][:,li][vs]
                for ui,uname in enumerate(tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS):
                    det_u=ud3[:,ui];act_u=ua3[:,ui]
                    vn_u=uv3[det_u,ui]
                    upper_pair_telem['pairs'][uname]=dict(
                        min_gap_m=float(np.min(ug3[:,ui])),
                        detected_substeps=int(np.sum(det_u)),
                        active_substeps=int(np.sum(act_u)),
                        first_active_substep=(int(np.argmax(act_u))+1 if np.any(act_u) else None),
                        peak_normal_n=float(np.max(un3[:,ui])),
                        endpoint_load_integral_ns=float(np.sum(un3[:,ui],dtype=np.float64)*dt_eff),
                        min_rel_vn_mps=(float(np.min(vn_u)) if vn_u.size>0 else None),
                        max_rel_vn_mps=(float(np.max(vn_u)) if vn_u.size>0 else None))
        elif n_vs>0 and all(un in gp_list for un in tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS):
            upper_pair_telem=dict(source='group_only_pair_contact_unavailable',
                pairs={un:dict(min_gap_m=float(np.min(gg15[vs][:,gp_list.index(un)])))
                       for un in tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS})
        return dict(
            ep1_len=ep_len,ep1_nf_len=ep_nf_len,ep1_substeps=ep_subs,valid_substeps=n_vs,
            lane_horizon=int(lh[li]),effective_cap=int(eff_cap[li]),
            censored_at_hard_or_source_stop=fat,
            stopped_at_horizon=bool((not fat) and ep_len==int(lh[li])),
            stopped_at_baseline_terminal=bool(execution_mode=='fixed_action_replay' and (not fat) and ep_len==int(eff_cap[li])),
            time_to_first_fault_ms=(float(ep_subs*dt_eff*1000.) if fat else None),
            final_reason=rsn,final_reason_name=HUMANUP_M1_EP1_REASON_NAMES[rsn],
            tech_bits=tb,
            tech_causes=[b for bi,b in enumerate(HUMANUP_M1_TECH_CAUSE_BITS) if (tb&(1<<bi))!=0],
            min_ground_gap_m=float(np.min(r['ground_gap'][al,li])) if ep_len>0 else 1.0,
            min_ground_gap_substep_m=gg_min,
            deepest_ground_prim_idx=deep_idx,deepest_ground_prim_name=deep_name,
            foot_min_gap_m=foot_min_gap,foot_min_gap_per_capsule_4_m=foot_min_gap_4,
            foot_contact_detected_substeps_4=foot_det_4,
            foot_constraint_active_substeps_4=foot_act_4,
            foot_detected_not_active_substeps_4=foot_det_not_act_4,
            foot_peak_normal_n=foot_peak_n,foot_peak_normal_per_capsule_4_n=foot_peak_n_4,
            foot_impulse_ns=foot_imp_tot,foot_impulse_per_capsule_4_ns=foot_imp_4,
            foot_min_rel_vn_mps=foot_min_rvn,foot_max_rel_vn_mps=foot_max_rvn,
            foot_max_rebound_vz_mps=foot_max_reb,
            upper_pair_telemetry=upper_pair_telem,
            peak_root_lin_acc_mps2=peak_r_lin_acc,peak_root_ang_acc_rads2=peak_r_ang_acc,
            max_ground_load_n=(float(np.max(r['ground_load'][al,li])) if ep_len>0 else 0.),
            max_root_z_m=(float(np.max(r['rz'][al,li])) if ep_len>0 else None),
            min_root_z_m=(float(np.min(r['rz'][al,li])) if ep_len>0 else None),
            max_head_z_m=(float(np.max(r['hz'][al,li])) if ep_len>0 else None),
            max_joint_excess_rad=float(np.max(r['joint_excess'][al,li])) if ep_len>0 else 0.0,
            max_joint_excess_joint_idx=max_j_idx,
            max_joint_excess_joint_name=(j_names[max_j_idx] if max_j_idx is not None else None),
            min_mapped_self_gap_m=float(np.min(r['mapped_self_gap'][al,li])) if ep_len>0 else 1.0,
            min_mapped_self_analytic_gap_m=ms_an_min,
            ms_pair_analytic_neg_no_contact_substeps_8=ms_p8_cnt,
            ms_analytic_neg_no_contact_substeps_any=ms_p8_any,
            min_legacy_guard_shadow_gap_m=lg_min,
            lf0_contact_slot_class_counts=cls_counts,
            old_heuristic_contact_slot_class_counts=old_cls_counts,
            boundary_eq_slot_count=int(np.sum(bnd_a[vs])) if n_vs>0 else 0,
            active_contact_res_min=(float(np.min(res_min_v)) if res_min_v.size>0 else None),
            active_contact_res_max_abs=(float(np.max(res_abs_v)) if res_abs_v.size>0 else None),
            waist_pitch_q_min=(float(np.min(wp_q)) if wp_q.size>0 else None),
            waist_pitch_q_max=(float(np.max(wp_q)) if wp_q.size>0 else None),
            waist_pitch_range_traversed_rad=wp_range_trav,
            waist_pitch_excess_max_rad=(float(np.max(wp_exc)) if wp_exc.size>0 else 0.0),
            waist_pitch_pos_bound_excess_max_rad=wp_pos_exc,
            waist_pitch_neg_bound_excess_max_rad=wp_neg_exc,
            waist_pitch_approaching_bound_substeps=wp_app_subs,
            waist_pitch_leaving_bound_substeps=wp_leave_subs,
            waist_pitch_qd_abs_max=(float(np.max(np.abs(wp_qd))) if wp_qd.size>0 else None),
            waist_pitch_qacc_abs_max=(float(np.max(np.abs(wp_qa))) if wp_qa.size>0 else None),
            waist_pitch_tau_abs_max_nm=wp_tau_abs,
            waist_pitch_jlim_gen_force_abs_max_nm=float(jlim_max_23[wp_idx]),
            waist_pitch_other_constraint_abs_max_nm=wp_oth_c,
            waist_pitch_first_limit_active_substep=wp_first_lim,
            waist_pitch_first_excess_substep=wp_first_exc,
            waist_pitch_excess_substeps=wp_exc_cnt,
            waist_pitch_recovery_substeps=wp_rec_subs,
            waist_roll_excess_max_rad=wr_exc_max,
            hip_excess_max_rad=hip_exc_max,
            ankle_excess_max_rad=ankle_exc_max,
            other_joints_excess_max_rad=other_j_exc_max,
            jlim_gen_force_abs_max_23_nm=jlim_max_23)

    def compare_pair(arm_b,arm_c,li,sum_b,sum_c):
        rb=arm_raw[arm_b];rc=arm_raw[arm_c]
        db=rb['diag'];dc=rc['diag']
        vb=db['valid_step'][:,li].astype(bool).reshape(-1)
        vc=dc['valid_step'][:,li].astype(bool).reshape(-1)
        same_grid=(vb.shape==vc.shape)
        if same_grid:
            both=vb&vc;n_both=int(np.sum(both))
            qb=db['qpos'][:,li].reshape(-1,db['qpos'].shape[-1])
            qc=dc['qpos'][:,li].reshape(-1,dc['qpos'].shape[-1])
            gb=db['ground_gaps_15'][:,li].reshape(-1,15)
            gc=dc['ground_gaps_15'][:,li].reshape(-1,15)
            qpos_diff=(float(np.max(np.abs(qb[both]-qc[both]))) if n_both>0 else None)
            cp_gg_b=(float(np.min(gb[both])) if n_both>0 else None)
            cp_gg_c=(float(np.min(gc[both])) if n_both>0 else None)
            if 'foot_ground_gaps_4' in db and 'foot_ground_gaps_4' in dc and n_both>0:
                fgb=db['foot_ground_gaps_4'][:,li].reshape(-1,4)
                fgc=dc['foot_ground_gaps_4'][:,li].reshape(-1,4)
                cp_fg_b=float(np.min(fgb[both]));cp_fg_c=float(np.min(fgc[both]))
            else:
                cp_fg_b=cp_gg_b;cp_fg_c=cp_gg_c
            if n_both>0:
                wp_eb=np.maximum(np.maximum(lim_lo[wp_idx]-qb[both,7+wp_idx],qb[both,7+wp_idx]-lim_hi[wp_idx]),0.)
                wp_ec=np.maximum(np.maximum(lim_lo[wp_idx]-qc[both,7+wp_idx],qc[both,7+wp_idx]-lim_hi[wp_idx]),0.)
                cp_wp_b=float(np.max(wp_eb));cp_wp_c=float(np.max(wp_ec))
            else:
                cp_wp_b=None;cp_wp_c=None
            b_only=int(np.sum(vb&(~vc)));c_only=int(np.sum(vc&(~vb)))
        else:
            n_both=0;qpos_diff=None;cp_gg_b=None;cp_gg_c=None;cp_fg_b=None;cp_fg_c=None
            cp_wp_b=None;cp_wp_c=None;b_only=int(np.sum(vb));c_only=int(np.sum(vc))
        al_both=rb['alive_pre'][:,li]&rc['alive_pre'][:,li]
        n_al_both=int(np.sum(al_both))
        a0_diff=(float(np.max(np.abs(rb['a_raw'][0,li]-rc['a_raw'][0,li])))
            if (rb['alive_pre'][0,li] and rc['alive_pre'][0,li]) else 0.0)
        sh_a_diff=(float(np.max(np.abs(rb['a_raw'][al_both,li]-rc['a_raw'][al_both,li]))) if n_al_both>0 else 0.0)
        sh_req_diff=(float(np.max(np.abs(rb['req_target'][al_both,li]-rc['req_target'][al_both,li]))) if n_al_both>0 else 0.0)
        sh_exec_diff=(float(np.max(np.abs(rb['exec_target'][al_both,li]-rc['exec_target'][al_both,li]))) if n_al_both>0 else 0.0)
        d_fg=float(sum_c['foot_min_gap_m']-sum_b['foot_min_gap_m'])
        d_gg=float(sum_c['min_ground_gap_substep_m']-sum_b['min_ground_gap_substep_m'])
        d_wp=float(sum_c['waist_pitch_excess_max_rad']-sum_b['waist_pitch_excess_max_rad'])
        d_je=float(sum_c['max_joint_excess_rad']-sum_b['max_joint_excess_rad'])
        d_oj=float(sum_c['other_joints_excess_max_rad']-sum_b['other_joints_excess_max_rad'])
        d_nf=int(sum_c['ep1_nf_len']-sum_b['ep1_nf_len'])
        d_sub=int(sum_c['ep1_substeps']-sum_b['ep1_substeps'])
        d_ms=float(sum_c['min_mapped_self_gap_m']-sum_b['min_mapped_self_gap_m'])
        d_imp=(float(sum_c['foot_impulse_ns']-sum_b['foot_impulse_ns'])
            if (sum_c['foot_impulse_ns'] is not None and sum_b['foot_impulse_ns'] is not None) else None)
        d_reb=(float(sum_c['foot_max_rebound_vz_mps']-sum_b['foot_max_rebound_vz_mps'])
            if (sum_c['foot_max_rebound_vz_mps'] is not None and sum_b['foot_max_rebound_vz_mps'] is not None) else None)
        t_b=sum_b['time_to_first_fault_ms'];t_c=sum_c['time_to_first_fault_ms']
        d_ttff=(float(t_c-t_b) if (t_b is not None and t_c is not None) else None)
        b_fat=sum_b['censored_at_hard_or_source_stop'];c_fat=sum_c['censored_at_hard_or_source_stop']
        mig=dict(
            baseline_reason=sum_b['final_reason_name'],arm_reason=sum_c['final_reason_name'],
            migrated=bool(b_fat and c_fat and sum_b['final_reason']!=sum_c['final_reason']),
            resolved=bool(b_fat and (not c_fat)),
            new_fault=bool((not b_fat) and c_fat))
        worsened=dict(
            worsened_nf_len=bool(d_nf<0),
            worsened_substeps=bool(d_sub<0),
            worsened_foot_gap=bool(d_fg<-1e-4),
            worsened_waist_excess=bool(d_wp>5e-4),
            worsened_other_joint_excess=bool(d_oj>5e-4),
            worsened_self_gap=bool(d_ms<-1e-4),
            new_fault=bool(mig['new_fault']),
            new_tech_fault=bool(sum_c['tech_bits']!=0))
        extra={}
        if common_prefix_bodyweight_n is not None:
            # Never compare maxima/loads over unequal physical exposure. Retain
            # historical whole-trajectory metrics separately. Endpoint load sums
            # approximate time-integrals; they are not integrator impulses.
            if not (same_grid and n_both>0):
                raise ValueError('M1_S1_HF4_NO_COMMON_PHYSICAL_PREFIX')
            def prefix_values(di):
                required=('time','ground_gaps_15','w_foot_load','w_joint_exc_vec',
                          'mapped_self_analytic_8','qpos','qvel','other_constraint_force_23',
                          'jlim_gen_force_23','pre_step_applied_tau')
                missing=[k for k in required if k not in di]
                if missing:raise ValueError('M1_S1_HF4_PREFIX_MISSING:'+','.join(missing))
                vals={k:di[k][:,li].reshape((len(vb),)+di[k].shape[3:])[both] for k in required}
                for opt_k in ('foot_world_vz_2','upper_contact_detected_3','upper_constraint_active_3',
                              'upper_contact_normal_3','upper_contact_rel_vn_3'):
                    if opt_k in di:
                        vals[opt_k]=di[opt_k][:,li].reshape((len(vb),)+di[opt_k].shape[3:])[both]
                if not all(np.isfinite(x).all() for x in vals.values()):
                    raise ValueError('M1_S1_HF4_PREFIX_NONFINITE')
                return vals
            xb,xc=prefix_values(db),prefix_values(dc)
            if not np.allclose(xb['time'],xc['time'],atol=1e-6,rtol=0):
                raise ValueError('M1_S1_HF4_PREFIX_TIME_MISMATCH')
            if not np.array_equal(np.flatnonzero(both),np.arange(n_both)):
                raise ValueError('M1_S1_HF4_PREFIX_NONCONTIGUOUS')
            if n_both>1 and not np.allclose(np.diff(xb['time']),dt_eff,atol=1e-6,rtol=0):
                raise ValueError('M1_S1_HF4_PREFIX_TIME_GRID')
            _f_pidx=[gp_list.index(fn) for fn in tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS]
            def stats(x):
                load=x['w_foot_load'].sum(axis=-1)
                loaded=load>.1*common_prefix_bodyweight_n
                late=x['time']>.4+1e-7
                edges=np.diff(np.r_[False,~loaded,False].astype(np.int8))
                starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
                joint=x['w_joint_exc_vec']
                out_s=dict(
                    foot_min_gap_m=float(x['ground_gaps_15'][:,_f_pidx].min()),
                    foot_peak_normal_bw=float(load.max()/common_prefix_bodyweight_n),
                    foot_endpoint_integral_ns=float(load.sum(dtype=np.float64)*dt_eff),
                    foot_max_rebound_vz_mps=(float(x['foot_world_vz_2'].max()) if 'foot_world_vz_2' in x else None),
                    support_sample_fraction=float(loaded.mean()),
                    late_support_samples=int(late.sum()),
                    late_support_fraction=(float(loaded[late].mean()) if late.any() else None),
                    longest_low_support_ms=float((ends-starts).max()*dt_eff*1000.) if len(starts) else 0.,
                    upper_min_gap_m={n:float(x['ground_gaps_15'][:,gp_list.index(n)].min())
                                     for n in tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS},
                    joint_excess_max_rad_23=joint.max(axis=0).tolist(),
                    joint_excess_substeps_23=(joint>0.).sum(axis=0).astype(int).tolist(),
                    joint_excess_endpoint_integral_rad_s_23=(joint.sum(axis=0,dtype=np.float64)*dt_eff).tolist(),
                    other_constraint_peak_abs_23_nm=np.abs(x['other_constraint_force_23']).max(axis=0).tolist(),
                    limit_constraint_peak_abs_23_nm=np.abs(x['jlim_gen_force_23']).max(axis=0).tolist(),
                    applied_torque_peak_abs_23_nm=np.abs(x['pre_step_applied_tau']).max(axis=0).tolist(),
                    min_mapped_self_gap_m=float(x['mapped_self_analytic_8'].min()),
                    root_z_final_m=float(x['qpos'][-1,2]),
                    root_speed_final_mps=float(np.linalg.norm(x['qvel'][-1,:3])),
                    root_vz_final_mps=float(x['qvel'][-1,2]))
                if all(k in x for k in ('upper_contact_detected_3','upper_constraint_active_3',
                                        'upper_contact_normal_3','upper_contact_rel_vn_3')):
                    ud=x['upper_contact_detected_3'].astype(bool)
                    ua=x['upper_constraint_active_3'].astype(bool)
                    un=x['upper_contact_normal_3'];uv=x['upper_contact_rel_vn_3']
                    out_s['upper_pair_response']=dict(
                        source='named_pair_lf0_contact_proof',
                        pairs={uname:dict(
                            active_substeps=int(ua[:,ui].sum()),
                            peak_normal_n=float(un[:,ui].max()),
                            endpoint_load_integral_ns=float(un[:,ui].sum(dtype=np.float64)*dt_eff),
                            min_rel_vn_mps=(float(uv[ud[:,ui],ui].min()) if ud[:,ui].any() else None),
                            max_rel_vn_mps=(float(uv[ud[:,ui],ui].max()) if ud[:,ui].any() else None))
                            for ui,uname in enumerate(tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS)})
                else:
                    out_s['upper_pair_response']=dict(source='group_only_pair_contact_unavailable',pairs={})
                return out_s
            extra['common_prefix_response']=dict(
                substeps=n_both,duration_ms=float(n_both*dt_eff*1000.),
                bodyweight_n=float(common_prefix_bodyweight_n),
                support_threshold_bw=.1,load_timing='post-forward endpoint samples, not integrator impulse',
                baseline=stats(xb),candidate=stats(xc))
        return dict(
            **extra,baseline_arm=arm_b,arm=arm_c,
            shared_active_controls=n_al_both,
            ctrl0_identical_action_max_abs_diff=a0_diff,
            shared_controls_a_raw_max_abs_diff=sh_a_diff,
            shared_controls_req_target_max_abs_diff=sh_req_diff,
            shared_controls_exec_target_max_abs_diff=sh_exec_diff,
            common_valid_substeps=n_both,
            baseline_only_extra_substeps=b_only,arm_only_extra_substeps=c_only,
            common_prefix_max_abs_qpos_diff=qpos_diff,
            common_prefix_min_ground_gap_base_m=cp_gg_b,common_prefix_min_ground_gap_arm_m=cp_gg_c,
            common_prefix_foot_min_gap_base_m=cp_fg_b,common_prefix_foot_min_gap_arm_m=cp_fg_c,
            common_prefix_waist_pitch_excess_base_rad=cp_wp_b,common_prefix_waist_pitch_excess_arm_rad=cp_wp_c,
            delta_foot_min_gap_m=d_fg,delta_min_ground_gap_m=d_gg,
            delta_waist_pitch_excess_max_rad=d_wp,delta_max_joint_excess_rad=d_je,
            delta_other_joints_excess_max_rad=d_oj,
            delta_ep1_nf_len=d_nf,delta_ep1_substeps=d_sub,delta_time_to_first_fault_ms=d_ttff,
            delta_foot_peak_normal_n=float(sum_c['foot_peak_normal_n']-sum_b['foot_peak_normal_n']),
            delta_foot_impulse_ns=d_imp,delta_foot_max_rebound_vz_mps=d_reb,
            delta_peak_root_lin_acc_mps2=float(sum_c['peak_root_lin_acc_mps2']-sum_b['peak_root_lin_acc_mps2']),
            delta_min_mapped_self_gap_m=d_ms,
            fault_migration=mig,worsened_flags=worsened)

    lane_reports=[]
    for li,lid in enumerate(tlanes):
        per_arm={arm:summarize_arm_lane(arm,li) for arm in arm_names}
        # Archived reference & honest replay parity verification against baseline_arm
        dhs_ref=None;parity=None
        if dhs_ep1_ref is not None and lid<len(dhs_ep1_ref['ep1_len']):
            dhs_ref=dict(
                ep1_len=int(dhs_ep1_ref['ep1_len'][lid]),
                ep1_nf_len=(int(dhs_ep1_ref['ep1_nf_len'][lid]) if 'ep1_nf_len' in dhs_ep1_ref else None),
                ep1_substeps=int(dhs_ep1_ref['ep1_substeps'][lid]),
                ep1_fatal=bool(dhs_ep1_ref['ep1_fatal'][lid]),
                ep1_final_reason_old_schema=int(dhs_ep1_ref['ep1_final_reason'][lid]),
                ep1_min_ground_gap_m=float(dhs_ep1_ref['ep1_min_ground_gap'][lid]),
                ep1_max_joint_excess_rad=float(dhs_ep1_ref['ep1_max_joint_excess'][lid]),
                ep1_min_mapped_self_gap_m=float(dhs_ep1_ref['ep1_min_mapped_self_gap'][lid]))
            i_base=per_arm[baseline_arm]
            cap_i=int(eff_cap[li])
            same_len=(i_base['ep1_len']==min(dhs_ref['ep1_len'],cap_i))
            same_subs=(i_base['ep1_substeps']==dhs_ref['ep1_substeps']) if dhs_ref['ep1_len']<=cap_i else None
            parity=dict(
                baseline_arm=baseline_arm,
                exact_len_match_within_cap=same_len,
                exact_substeps_match=same_subs,
                delta_len=int(i_base['ep1_len']-min(dhs_ref['ep1_len'],cap_i)),
                delta_substeps=(int(i_base['ep1_substeps']-dhs_ref['ep1_substeps']) if dhs_ref['ep1_len']<=cap_i else None),
                delta_min_ground_gap_m=float(i_base['min_ground_gap_m']-dhs_ref['ep1_min_ground_gap_m']),
                delta_max_joint_excess_rad=float(i_base['max_joint_excess_rad']-dhs_ref['ep1_max_joint_excess_rad']),
                note='batch-size XLA float32 reduction differences vs 8,192-lane run are expected on chaotic trajectories; baseline_arm runs in the exact same batch/mode for causal comparison')
        paired_vs_base={
            arm:compare_pair(baseline_arm,arm,li,per_arm[baseline_arm],per_arm[arm])
            for arm in arm_names if arm!=baseline_arm}
        # Preserve exact HF2 matched_iter3_vs_iter8 schema when running HF2 Block 1
        matched_cmp=None
        if baseline_arm=='iter3' and 'iter8' in arm_raw:
            d3=arm_raw['iter3']['diag'];d8=arm_raw['iter8']['diag']
            v3=d3['valid_step'][:,li].astype(bool).reshape(-1)
            v8=d8['valid_step'][:,li].astype(bool).reshape(-1)
            both=v3&v8;n_both=int(np.sum(both))
            c0_both=d3['valid_step'][0,li].astype(bool)&d8['valid_step'][0,li].astype(bool)
            n_c0=int(np.sum(c0_both))
            q3=d3['qpos'][:,li].reshape(-1,d3['qpos'].shape[-1])
            q8=d8['qpos'][:,li].reshape(-1,d8['qpos'].shape[-1])
            g3=d3['ground_gaps_15'][:,li].reshape(-1,15)
            g8=d8['ground_gaps_15'][:,li].reshape(-1,15)
            a0_diff=float(np.max(np.abs(arm_raw['iter3']['a_raw'][0,li]-arm_raw['iter8']['a_raw'][0,li])))
            matched_cmp=dict(
                ctrl0_identical_action_max_abs_diff=a0_diff,
                ctrl0_common_valid_substeps=n_c0,
                ctrl0_min_ground_gap_iter3_m=(float(np.min(d3['ground_gaps_15'][0,li][c0_both])) if n_c0>0 else None),
                ctrl0_min_ground_gap_iter8_m=(float(np.min(d8['ground_gaps_15'][0,li][c0_both])) if n_c0>0 else None),
                common_valid_substeps=n_both,
                iter3_only_extra_substeps=int(np.sum(v3&(~v8))),
                iter8_only_extra_substeps=int(np.sum(v8&(~v3))),
                common_prefix_max_abs_qpos_diff=(float(np.max(np.abs(q3[both]-q8[both]))) if n_both>0 else None),
                common_prefix_min_ground_gap_iter3_m=(float(np.min(g3[both])) if n_both>0 else None),
                common_prefix_min_ground_gap_iter8_m=(float(np.min(g8[both])) if n_both>0 else None))
        lane_reports.append(dict(
            lane_id=lid,stratum=('standing' if is_stand_np[li] else 'fallen'),
            lane_horizon=int(lh[li]),effective_cap=int(eff_cap[li]),
            archived_dhs_ref=dhs_ref,iter3_vs_dhs_parity=parity,
            arms=per_arm,paired_vs_baseline=paired_vs_base,
            matched_iter3_vs_iter8=matched_cmp))

    _schema=('IARL_HUMANUP_M1_STAGE1_HF2_MATCHED_DIAG_1' if baseline_arm=='iter3'
             else ('IARL_HUMANUP_M1_STAGE1_HF4_MATCHED_DIAG_1' if baseline_arm=='D_combined'
                   else 'IARL_HUMANUP_M1_STAGE1_HF3_MATCHED_DIAG_1'))
    out=dict(
        schema=_schema,
        execution_mode=execution_mode,baseline_arm=baseline_arm,
        target_lanes=list(tlanes),lane_horizons=[int(x) for x in lh],
        effective_caps=[int(x) for x in eff_cap],
        max_controls=int(max_controls),sim_dt=dt_eff,
        rollout_seed=int(seed),arm_names=list(arm_names),
        arm_accounting=arm_meta,
        censoring_policy='strict stop at first hard/source terminal or per-lane cap; zero continuation past hard gate; zero replay past baseline terminal in fixed_action_replay; zero auto-reset',
        solver_ablation_note=('iter8 is an isolated numerical engineering ablation (iterations 3->8, ls_iterations=5 unchanged); NOT auto-selected for Block 2 full check and NOT a claim of optimality'
            if baseline_arm=='iter3' else
            ('HF4 matched verification rebases E_foot/F_upper/G_combined on same-run D_combined with opt-in same-time common_prefix_response; no auto-selection or auto-promotion to population check'
             if baseline_arm=='D_combined' else
             'HF3 matched verification runs baseline_arm in the exact same batch and execution_mode as candidate arms; no auto-selection or auto-promotion to population check')),
        telemetry_timing_contract=dict(
            pre_step_applied_tau='pre-integration PD torque applied into mjx.step',
            qpos_qvel_qacc_efc_contact='post-forward same-state endpoint tensors; no across-time residual mixing',
            contact_detected_vs_active='foot_contact_detected_4 and upper_contact_detected_3 mark slot presence; foot_constraint_active_4 and upper_constraint_active_3 mark strict dist<includemargin active constraint; analytic gaps are always exact even when contact absent'),
        lanes=lane_reports,
        traces=trace_arrays)
    if return_raw_actions:
        rb=arm_raw[baseline_arm]
        out['baseline_a_raw']=np.asarray(rb['a_raw'],dtype=np.float32)
        out['baseline_ep1_len']=np.asarray([int(np.sum(rb['alive_pre'][:,li])) for li in range(k_lanes)],dtype=np.int32)
    return out


# =============================================================================
# P1 Stage I — HF5: Environment Learning Semantics & Direct-Gaussian Admission
# =============================================================================
HUMANUP_M1_S1_HF5_GROUND_GROSS_M=.008
HUMANUP_M1_S1_HF5_SELF_GROSS_M=.006
HUMANUP_M1_S1_HF5_EMERGENCY_PENALTY=-10.
HUMANUP_M1_S1_HF5_WITNESS_LANES=(1,2,18,6489,1901,3194,1117)
HUMANUP_M1_S1_HF5_FOOT_WITNESS_LANES=(1,2,18,6489,1901)
HUMANUP_M1_S1_HF5_SELF_WITNESS_LANES=(3194,)
HUMANUP_M1_S1_HF5_SHOULDER_WITNESS_LANES=(1117,)
HUMANUP_M1_S1_HF5_WITNESS_EXTRA_MS=40
HUMANUP_M1_S1_HF5_WITNESS_MAX_CTRL=28
HUMANUP_M1_S1_HF5_POP_CTRL=32


def humanup_m1_hf5_classify_event(depth_mm,*,gross_cap_mm,trigger_mm=3.,resolve_consec=3,
        bounded_last5_max_deep_mm=.25,ended_by_tech=False,ended_by_gross=False,ended_by_source=False):
    """Classify a single HF5 >3mm contact continuation event on actual valid substeps.
    Distinguishes:
      - 'technical': Category A invalidity (fail-closed)
      - 'gross_abort': Category B gross bound exceeded (>8mm ground / >6mm mapped self) or gross stop
      - 'resolved': >=3 consecutive real substeps <=3mm after first trigger without unresolved final >3mm
      - 'bounded_loaded': valid active contact below gross cap, >=5 post-trigger substeps,
        last-5ms net deepening <= 0.25mm (descriptive plateau; explicitly NOT 'resolved'!)
      - 'unresolved_deepening': stays >3mm and deepening (>0.25mm over last 5ms)
      - 'source_terminal': ended by Category C source boundary before resolving
      - 'time_censored': <5 post-trigger substeps (cannot count truncated trace as resolved)
      - 'no_trigger': never exceeded trigger_mm
    """
    import numpy as np
    d=np.asarray(depth_mm,dtype=np.float64).reshape(-1)
    if d.size==0 or not np.isfinite(d).all():
        return dict(classification='technical',reason='empty_or_nonfinite_depth_series',
                    triggered=False,post_trigger_substeps=0)
    trig_idxs=np.flatnonzero(d>float(trigger_mm))
    if trig_idxs.size==0:
        cls=('technical' if ended_by_tech else ('gross_abort' if ended_by_gross
             else ('source_terminal' if ended_by_source else 'no_trigger')))
        return dict(classification=cls,triggered=False,first_trigger_substep=None,
                    total_substeps=int(d.size),post_trigger_substeps=0,dwell_gt3mm_substeps=0,
                    peak_depth_mm=float(d.max()),peak_substep=int(np.argmax(d)),
                    final_depth_mm=float(d[-1]),last5ms_net_deepening_mm=0.,
                    resolved_once=False,relapse_count=0)
    t0=int(trig_idxs[0])
    post=d[t0:]
    n_post=int(post.size)
    dwell_gt3=int(np.sum(post>float(trigger_mm)))
    peak_i=int(np.argmax(post))
    peak_mm=float(post[peak_i])
    final_mm=float(post[-1])
    last5_base=float(post[max(0,n_post-6)])
    last5_deep=float(final_mm-last5_base)
    # Count resolution (>=resolve_consec consecutive <=trigger_mm) and subsequent relapses (>trigger_mm)
    resolved_once=False;relapse_cnt=0;consec=0;in_resolved=False
    for v in post[1:]:
        if v<=float(trigger_mm):
            consec+=1
            if consec>=int(resolve_consec):
                resolved_once=True;in_resolved=True
        else:
            if in_resolved:
                relapse_cnt+=1;in_resolved=False
            consec=0
    trailing_resolved=(consec>=int(resolve_consec))
    if ended_by_tech:
        cls='technical'
    elif ended_by_gross or peak_mm>float(gross_cap_mm):
        cls='gross_abort'
    elif trailing_resolved:
        cls='resolved'
    elif ended_by_source:
        cls='source_terminal'
    elif n_post<5:
        cls='time_censored'
    elif final_mm<=float(gross_cap_mm) and last5_deep<=float(bounded_last5_max_deep_mm):
        cls='bounded_loaded'
    else:
        cls='unresolved_deepening'
    return dict(
        classification=cls,
        triggered=True,
        first_trigger_substep=t0,
        total_substeps=int(d.size),
        post_trigger_substeps=n_post,
        dwell_gt3mm_substeps=dwell_gt3,
        peak_depth_mm=peak_mm,
        peak_substep=t0+peak_i,
        final_depth_mm=final_mm,
        last5ms_net_deepening_mm=last5_deep,
        resolved_once=bool(resolved_once),
        trailing_resolved=bool(trailing_resolved),
        relapse_count=int(relapse_cnt),
        gross_cap_mm=float(gross_cap_mm),
        trigger_mm=float(trigger_mm))


def humanup_m1_hf5_phase1_screen(witness_reports,*,foot_lanes=HUMANUP_M1_S1_HF5_FOOT_WITNESS_LANES,
        self_lanes=HUMANUP_M1_S1_HF5_SELF_WITNESS_LANES,
        shoulder_lanes=HUMANUP_M1_S1_HF5_SHOULDER_WITNESS_LANES,
        min_foot_admitted=4):
    """Predeclared Phase 1 engineering screen across the 7 archived F witnesses.
    - Fail-closed on ANY Category A technical fault, action replay parity breach, or missing lane.
    - Foot cases (5): require >=4/5 classified as 'resolved' or 'bounded_loaded' under 8mm gross cap
      without persistent deepening.
    - Shoulder (1117) and mapped self (3194) reported separately; fail-closed if invalid contact
      (already caught by Category A) OR if severe unresolved gross abort occurs on BOTH nonfoot cases.
    """
    by_id={int(w['lane_id']):w for w in witness_reports}
    req_all=list(foot_lanes)+list(self_lanes)+list(shoulder_lanes)
    missing=[lid for lid in req_all if lid not in by_id]
    tech_fault_lanes=[lid for lid in req_all if lid in by_id and bool(by_id[lid].get('tech_fault',True))]
    parity_fail_lanes=[lid for lid in req_all if lid in by_id and float(by_id[lid].get('archived_a_raw_max_abs_diff',1.))>1e-6]
    tech_ok=(not missing) and (not tech_fault_lanes) and (not parity_fail_lanes)
    foot_admitted=[];foot_resolved=[];foot_bounded=[];foot_failed=[]
    for lid in foot_lanes:
        if lid not in by_id:continue
        c=by_id[lid]['event']['classification']
        if c in ('resolved','bounded_loaded'):
            foot_admitted.append(lid)
            if c=='resolved':foot_resolved.append(lid)
            else:foot_bounded.append(lid)
        else:
            foot_failed.append((lid,c))
    self_summary={lid:(by_id[lid]['event']['classification'] if lid in by_id else 'missing') for lid in self_lanes}
    shoulder_summary={lid:(by_id[lid]['event']['classification'] if lid in by_id else 'missing') for lid in shoulder_lanes}
    nonfoot_gross_both=all(
        (by_id[lid]['event']['classification'] in ('gross_abort','technical'))
        for lid in list(self_lanes)+list(shoulder_lanes) if lid in by_id) and (len(self_lanes)+len(shoulder_lanes)>0)
    if not tech_ok:
        admit=False;status='HOLD_TECHNICAL'
        reason=f'Phase 1 technical/parity failure (missing={missing}, tech={tech_fault_lanes}, parity={parity_fail_lanes})'
    elif len(foot_admitted)<int(min_foot_admitted):
        admit=False;status='HOLD_HF5_PHASE1_CONTINUATION'
        reason=f'Foot continuation screen failed: {len(foot_admitted)}/{len(foot_lanes)} resolved/bounded_loaded (need >= {min_foot_admitted}); failed={foot_failed}'
    elif nonfoot_gross_both:
        admit=False;status='HOLD_HF5_PHASE1_CONTINUATION'
        reason=f'Both nonfoot witnesses (self={self_summary}, shoulder={shoulder_summary}) suffered gross/technical abort; stop before population check'
    else:
        admit=True;status='PHASE1_ADMIT_PHASE2'
        reason=f'Phase 1 screen passed ({len(foot_admitted)}/{len(foot_lanes)} foot resolved/bounded_loaded: resolved={foot_resolved}, bounded={foot_bounded}; self={self_summary}; shoulder={shoulder_summary})'
    return dict(
        admit_phase2=bool(admit),status=status,reason=reason,
        tech_ok=bool(tech_ok),missing_lanes=missing,
        tech_fault_lanes=tech_fault_lanes,parity_fail_lanes=parity_fail_lanes,
        foot_admitted_count=len(foot_admitted),foot_total_count=len(foot_lanes),
        foot_resolved_lanes=foot_resolved,foot_bounded_loaded_lanes=foot_bounded,
        foot_failed_lanes=foot_failed,
        self_witness_outcomes=self_summary,shoulder_witness_outcomes=shoulder_summary,
        min_foot_admitted_required=int(min_foot_admitted))


def humanup_m1_stage1_hf5_witness_check(jax,jp,task_f,fallen_tpl,params,norm_mean,norm_var,limits,
        archived_f_witnesses,*,n_fallen=HUMANUP_M1_STAGE1_ENV_MAP_FALLEN,
        n_standing=HUMANUP_M1_STAGE1_ENV_MAP_STANDING,chunk_len=HUMANUP_M1_STAGE1_ENV_MAP_CHUNK,
        seed=HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,ground_prim_names=None,mapped_self_pairs=None,
        max_controls=HUMANUP_M1_S1_HF5_WITNESS_MAX_CTRL,extra_obs_ms=HUMANUP_M1_S1_HF5_WITNESS_EXTRA_MS,
        ground_gross_m=HUMANUP_M1_S1_HF5_GROUND_GROSS_M,self_gross_m=HUMANUP_M1_S1_HF5_SELF_GROSS_M):
    """HF5 Phase 1: replay the 7 archived HF4 F witnesses from exact canonical fallen reset
    with ZERO mid-trajectory state injection:
      - Controls t < archived_ep1_len[lid]: dispatch exact archived F ctrl_a_raw[t] (finishing
        the old terminal control cleanly without mid-control resampling!).
      - Controls t >= archived_ep1_len[lid]: continue with frozen fresh F direct-Gaussian actor
        using the exact sliced rollout_seed=2602333 Gaussian noise for each lane.
      - Observe up to +40ms actual physics past first >3mm trigger (completing the control cleanly),
        hard-capped at <=28 controls/witness (<=196 decisions / 3,920 substeps total).
    """
    import numpy as np
    tlanes=list(HUMANUP_M1_S1_HF5_WITNESS_LANES)
    k=len(tlanes);n_total=int(n_fallen+n_standing)
    need(all(int(lid)<n_fallen for lid in tlanes),'M1_HF5_WITNESS_FALLEN_ONLY')
    need(int(max_controls)<=HUMANUP_M1_S1_HF5_WITNESS_MAX_CTRL,'M1_HF5_WITNESS_CTRL_CAP')
    # Exact sliced rollout_seed=2602333 noise matching 8,192-lane direct Gaussian layout
    n_chunks=max(1,(int(max_controls)+int(chunk_len)-1)//int(chunk_len))
    chunk_keys=jax.random.split(jax.random.PRNGKey(int(seed)),n_chunks)
    eps_chunks=[]
    lane_idx_jp=jp.asarray(tlanes,jp.int32)
    for ci in range(n_chunks):
        e_full=jax.random.normal(chunk_keys[ci],(int(chunk_len),n_total,23),dtype=jp.float32)
        eps_chunks.append(np.asarray(e_full[:,lane_idx_jp,:],dtype=np.float32))
    eps_seq=np.concatenate(eps_chunks,axis=0)[:int(max_controls)]
    del eps_chunks

    nm=jp.asarray(norm_mean,jp.float32);nv=jp.asarray(norm_var,jp.float32)
    lim_np=np.asarray(limits,dtype=np.float32)
    qdef_np=np.asarray(tr.HUMANUP_M1_DEFAULT,dtype=np.float32)
    # Build batched 7-lane state from exact canonical fallen reset template
    s_cur=jax.tree_util.tree_map(lambda x:jp.broadcast_to(x[None],(k,)+x.shape),fallen_tpl)
    s_cur=s_cur.replace(info={**s_cur.info,'m1_index':jp.zeros((k,),jp.int32),
        'm1_regularization':jp.ones((k,),jp.float32)})
    step_jit=jax.jit(task_f.step)
    @jax.jit
    def policy_step(obs_raw,eps_t):
        obs_n=tr.humanup_m1_normalize(jp,obs_raw,nm,nv)
        mu,_,_,_=humanup_m1_rma_apply_flag(jax,jp,params,obs_n,jp.asarray(False))
        std=jp.broadcast_to(params['std'],mu.shape)
        return mu+std*eps_t,mu,std

    # Prepare archived action arrays and initial lengths
    arc_len=[int(archived_f_witnesses[lid]['ep1_len']) for lid in tlanes]
    arc_a=[np.asarray(archived_f_witnesses[lid]['ctrl_a_raw'],dtype=np.float32) for lid in tlanes]
    alive=np.ones((k,),dtype=bool)
    first_3mm_sub=[-1]*k
    total_valid_subs=[0]*k
    init_qpos=np.asarray(s_cur.data.qpos,dtype=np.float32).copy()
    init_qvel=np.asarray(s_cur.data.qvel,dtype=np.float32).copy()
    init_ctrl=np.asarray(s_cur.data.ctrl,dtype=np.float32).copy()

    diag_keys=('valid_step','physical_stop','time','qpos','qvel','ctrl',
        'pre_step_applied_tau','ground_gaps_15','mapped_self_analytic_8',
        'foot_ground_gaps_4','foot_contact_detected_4','foot_constraint_active_4',
        'foot_contact_normal_4','foot_contact_rel_vn_4',
        'upper_ground_gaps_3','upper_contact_detected_3','upper_constraint_active_3',
        'upper_contact_normal_3','upper_contact_rel_vn_3',
        'w_foot_load','w_other_load','w_ground_load','w_joint_exc_vec',
        'contact_lf0_cls','contact_res_min','contact_res_max_abs','tech_bits')
    ctrl_recs=[[] for _ in range(k)]
    sub_recs=[{dk:[] for dk in diag_keys} for _ in range(k)]
    dispatched_total=0;substeps_total=0
    for t in range(int(max_controls)):
        if not bool(np.any(alive)):break
        pol_a,pol_mu,pol_std=policy_step(s_cur.obs,jp.asarray(eps_seq[t],jp.float32))
        pol_a_np=np.asarray(pol_a,dtype=np.float32)
        pol_mu_np=np.asarray(pol_mu,dtype=np.float32)
        pol_std_np=np.asarray(pol_std,dtype=np.float32)
        a_cmd=pol_a_np.copy()
        src_mode=[]
        for li in range(k):
            if t<arc_len[li]:
                a_cmd[li]=arc_a[li][t]
                src_mode.append('archived_f_raw')
            else:
                src_mode.append('frozen_f_actor_continuation')
        ns=step_jit(s_cur,jp.asarray(a_cmd,jp.float32))
        d_np=jax.tree_util.tree_map(np.asarray,ns.info['m1_diagnostic'])
        done_np=np.asarray(ns.done!=0)
        subs_np=np.asarray(ns.info['m1_substeps'],dtype=np.int32)
        tech_np=np.asarray(ns.info['m1_tech_fault'],dtype=bool)
        tbits_np=np.asarray(ns.info['m1_tech_cause_bits'],dtype=np.int32)
        gross_np=np.asarray(ns.info['m1_gross_fault'],dtype=bool)
        ggross_np=np.asarray(ns.info['m1_gross_ground_fault'],dtype=bool)
        sgross_np=np.asarray(ns.info['m1_gross_self_fault'],dtype=bool)
        hjnt_np=np.asarray(ns.info['m1_hard_joint_fault'],dtype=bool)
        hsroot_np=np.asarray(ns.info['m1_hard_severe_root_fault'],dtype=bool)
        srcf_np=np.asarray(ns.info['m1_source_fault'],dtype=bool)
        ord_rew_np=np.asarray(ns.info['m1_ordinary_reward_called'],dtype=bool)
        emg_pen_np=np.asarray(ns.info['m1_emergency_penalty_applied'],dtype=bool)
        rew_np=np.asarray(ns.reward,dtype=np.float32)
        sh_pen_np=np.asarray(ns.info['m1_shadow_pen_3mm'],dtype=bool)
        sh_self_np=np.asarray(ns.info['m1_shadow_self_3mm'],dtype=bool)
        sh_cht_np=np.asarray(ns.info['m1_shadow_chatter'],dtype=bool)
        for li,lid in enumerate(tlanes):
            if not alive[li]:continue
            dispatched_total+=1
            ns_i=int(subs_np[li]);substeps_total+=ns_i
            a_clip=np.clip(a_cmd[li],-10.,10.)
            req_t=qdef_np+.5*a_clip
            exec_t=np.clip(req_t,lim_np[:,0],lim_np[:,1])
            ctrl_recs[li].append(dict(
                ctrl=t,action_source=src_mode[li],substeps=ns_i,
                done=bool(done_np[li]),tech_fault=bool(tech_np[li]),tech_bits=int(tbits_np[li]),
                gross_fault=bool(gross_np[li]),gross_ground=bool(ggross_np[li]),
                gross_self=bool(sgross_np[li]),gross_joint=bool(hjnt_np[li]),
                gross_root=bool(hsroot_np[li]),source_fault=bool(srcf_np[li]),
                ordinary_reward_called=bool(ord_rew_np[li]),
                emergency_penalty_applied=bool(emg_pen_np[li]),
                reward=float(rew_np[li]),
                shadow_pen_3mm=bool(sh_pen_np[li]),shadow_self_3mm=bool(sh_self_np[li]),
                shadow_chatter=bool(sh_cht_np[li]),
                a_raw=a_cmd[li].copy(),req_target=req_t.copy(),exec_target=exec_t.copy(),
                policy_mu=pol_mu_np[li].copy(),policy_std=pol_std_np[li].copy()))
            for dk in diag_keys:
                if dk in d_np:
                    # d_np[dk] has shape (20, k, ...) or (k, 20, ...) — EpisodeWrapper(vmap) puts k at axis 0!
                    arr=d_np[dk]
                    sub_recs[li][dk].append(arr[li] if arr.shape[0]==k else arr[:,li])
            # Track first >3mm trigger on target channel (mapped self for 3194, ground for others)
            gg_c=sub_recs[li]['ground_gaps_15'][-1]
            ms_c=sub_recs[li]['mapped_self_analytic_8'][-1]
            vs_c=sub_recs[li]['valid_step'][-1].astype(bool)
            for si in range(int(vs_c.size)):
                if not vs_c[si]:continue
                if first_3mm_sub[li]<0:
                    depth_now=(float(-ms_c[si].min()) if lid in HUMANUP_M1_S1_HF5_SELF_WITNESS_LANES
                               else float(-gg_c[si].min()))
                    if depth_now>.003:
                        first_3mm_sub[li]=total_valid_subs[li]
                total_valid_subs[li]+=1
            # Stop lane cleanly at episode terminal OR after observing >= +40ms post-trigger at control boundary
            if bool(done_np[li]) or (first_3mm_sub[li]>=0 and (total_valid_subs[li]-first_3mm_sub[li])>=int(extra_obs_ms)):
                alive[li]=False
        s_cur=ns

    witness_reports=[];traces={}
    gp_names=list(ground_prim_names) if ground_prim_names is not None else [f'prim_{i}' for i in range(15)]
    ms_names=[f'{a}__{b}' for a,b in mapped_self_pairs] if mapped_self_pairs is not None else [f'self_{i}' for i in range(8)]
    for li,lid in enumerate(tlanes):
        crecs=ctrl_recs[li]
        n_ctrl=len(crecs)
        cat={dk:np.concatenate(sub_recs[li][dk],axis=0) for dk in diag_keys if sub_recs[li][dk]}
        vs=cat['valid_step'].astype(bool).reshape(-1)
        n_valid=int(vs.sum())
        is_self=(lid in HUMANUP_M1_S1_HF5_SELF_WITNESS_LANES)
        gg_v=cat['ground_gaps_15'][vs]
        ms_v=cat['mapped_self_analytic_8'][vs]
        depth_mm=(-ms_v.min(axis=-1)*1000. if is_self else -gg_v.min(axis=-1)*1000.)
        gross_cap_mm=(float(self_gross_m)*1000. if is_self else float(ground_gross_m)*1000.)
        ended_tech=any(r['tech_fault'] for r in crecs)
        ended_gross=any(r['gross_fault'] for r in crecs)
        ended_source=any(r['source_fault'] for r in crecs)
        ev=humanup_m1_hf5_classify_event(
            depth_mm,gross_cap_mm=gross_cap_mm,trigger_mm=3.,resolve_consec=3,
            bounded_last5_max_deep_mm=.25,ended_by_tech=ended_tech,
            ended_by_gross=ended_gross,ended_by_source=ended_source)
        # Verify archived F action parity and shared prefix physics parity against UMl03psE
        a_run=np.stack([r['a_raw'] for r in crecs],axis=0)
        n_arc_cmp=min(arc_len[li],n_ctrl)
        a_diff=float(np.max(np.abs(a_run[:n_arc_cmp]-arc_a[li][:n_arc_cmp]))) if n_arc_cmp>0 else 0.
        arc_sub=int(archived_f_witnesses[lid]['ep1_substeps'])
        n_sub_cmp=min(arc_sub,n_valid)
        arc_q=np.asarray(archived_f_witnesses[lid]['qpos_valid'],dtype=np.float32)
        arc_gg=np.asarray(archived_f_witnesses[lid]['ground_gaps_valid'],dtype=np.float32)
        q_pref_diff=float(np.max(np.abs(cat['qpos'][vs][:n_sub_cmp]-arc_q[:n_sub_cmp]))) if n_sub_cmp>0 else None
        gg_pref_diff=float(np.max(np.abs(gg_v[:n_sub_cmp]-arc_gg[:n_sub_cmp]))) if n_sub_cmp>0 else None
        deepest_idx=(int(np.argmin(ms_v[ev['peak_substep']])) if (is_self and ev['peak_substep'] is not None)
                     else (int(np.argmin(gg_v[ev['peak_substep']])) if ev['peak_substep'] is not None else -1))
        deepest_name=(ms_names[deepest_idx] if is_self else gp_names[deepest_idx]) if deepest_idx>=0 else None
        cls_counts=(np.asarray([(cat['contact_lf0_cls'][vs]==c).sum() for c in range(5)],dtype=np.int64).tolist()
                    if 'contact_lf0_cls' in cat else None)
        res_min_v=cat['contact_res_min'][vs]
        res_max_v=cat['contact_res_max_abs'][vs]
        lf0_res_min_val=(float(np.min(res_min_v[res_min_v<1e8])) if np.any(res_min_v<1e8) else None)
        lf0_res_max_val=float(np.max(res_max_v)) if res_max_v.size else None
        last_r=crecs[-1]
        true_reason=('technical' if ended_tech else (
            'gross_ground' if last_r['gross_ground'] else (
            'gross_self' if last_r['gross_self'] else (
            'gross_joint' if last_r['gross_joint'] else (
            'gross_root' if last_r['gross_root'] else (
            'source_terminal' if ended_source else 'observation_window_complete'))))))
        witness_reports.append(dict(
            lane_id=int(lid),
            channel=('mapped_self' if is_self else ('shoulder_ground' if lid in HUMANUP_M1_S1_HF5_SHOULDER_WITNESS_LANES else 'foot_ground')),
            archived_f_ep1_len=arc_len[li],archived_f_ep1_substeps=arc_sub,
            hf5_controls_executed=n_ctrl,hf5_valid_substeps=n_valid,
            extra_substeps_beyond_archived=int(n_valid-arc_sub),
            tech_fault=bool(ended_tech),tech_bits_or=int(np.bitwise_or.reduce([r['tech_bits'] for r in crecs])),
            gross_fault=bool(ended_gross),source_fault=bool(ended_source),
            true_stop_reason=true_reason,
            archived_a_raw_max_abs_diff=a_diff,
            shared_prefix_substeps=n_sub_cmp,
            shared_prefix_qpos_max_abs_diff=q_pref_diff,
            shared_prefix_ground_gap_max_abs_diff=gg_pref_diff,
            peak_depth_geom_or_pair=deepest_name,
            peak_foot_load_n=float(cat['w_foot_load'][vs].sum(axis=-1).max()) if n_valid else 0.,
            peak_other_load_n=float(cat['w_other_load'][vs].max()) if n_valid else 0.,
            peak_ground_load_n=float(cat['w_ground_load'][vs].max()) if n_valid else 0.,
            lf0_cls_counts_5=cls_counts,
            lf0_res_min=lf0_res_min_val,lf0_res_max_abs=lf0_res_max_val,
            ordinary_reward_calls=int(sum(int(r['ordinary_reward_called']) for r in crecs)),
            emergency_penalty_calls=int(sum(int(r['emergency_penalty_applied']) for r in crecs)),
            event=ev))
        pfx=f'witness_lane{lid:04d}__'
        traces[pfx+'init_qpos']=init_qpos[li]
        traces[pfx+'init_qvel']=init_qvel[li]
        traces[pfx+'init_ctrl']=init_ctrl[li]
        traces[pfx+'ctrl_a_raw']=a_run
        traces[pfx+'ctrl_req_target']=np.stack([r['req_target'] for r in crecs],axis=0)
        traces[pfx+'ctrl_exec_target']=np.stack([r['exec_target'] for r in crecs],axis=0)
        traces[pfx+'ctrl_policy_mu']=np.stack([r['policy_mu'] for r in crecs],axis=0)
        traces[pfx+'ctrl_policy_std']=np.stack([r['policy_std'] for r in crecs],axis=0)
        traces[pfx+'ctrl_substeps']=np.asarray([r['substeps'] for r in crecs],dtype=np.int32)
        traces[pfx+'ctrl_reward']=np.asarray([r['reward'] for r in crecs],dtype=np.float32)
        for tk in ('valid_step','time','qpos','qvel','ground_gaps_15','mapped_self_analytic_8',
                   'foot_ground_gaps_4','foot_contact_detected_4','foot_constraint_active_4',
                   'foot_contact_normal_4','foot_contact_rel_vn_4',
                   'upper_ground_gaps_3','upper_contact_detected_3','upper_constraint_active_3',
                   'upper_contact_normal_3','upper_contact_rel_vn_3',
                   'w_foot_load','w_other_load','w_ground_load','tech_bits'):
            if tk in cat:
                traces[pfx+tk]=cat[tk][vs]
        if 'contact_lf0_cls' in cat:
            c5=np.stack([(cat['contact_lf0_cls'][vs]==c).sum(axis=-1) for c in range(5)],axis=-1).astype(np.int32)
            traces[pfx+'lf0_cls_counts_5']=c5
            traces[pfx+'lf0_res_min']=cat['contact_res_min'][vs].min(axis=-1).astype(np.float32)
            traces[pfx+'lf0_res_max_abs']=cat['contact_res_max_abs'][vs].max(axis=-1).astype(np.float32)

    screen=humanup_m1_hf5_phase1_screen(witness_reports)
    return dict(
        schema='IARL_HUMANUP_M1_STAGE1_HF5_PHASE1_1',
        witness_lanes=tlanes,
        max_controls_per_witness=int(max_controls),
        extra_observation_window_ms=int(extra_obs_ms),
        total_decisions_executed=int(dispatched_total),
        total_substeps_executed=int(substeps_total),
        budget_cap_decisions=int(k*max_controls),
        budget_cap_substeps=int(k*max_controls*20),
        witnesses=witness_reports,
        screen=screen,
        traces=traces)


def humanup_m1_stage1_hf5_pop_probe(jax,jp,task_f,fallen_tpl,standing_tpl,params,norm_mean,norm_var,
        gates,*,n_fallen=HUMANUP_M1_STAGE1_ENV_MAP_FALLEN,n_standing=HUMANUP_M1_STAGE1_ENV_MAP_STANDING,
        rollout_len=HUMANUP_M1_S1_HF5_POP_CTRL,seed=HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,
        joints=None,run_pure_grad_check=True,microbatches=HUMANUP_M1_PPO_MICROBATCHES,
        hf5_self_shadow_only=False,limits=None,caps=None,joint_abort_vec=None,mapped_self_pairs=None):
    """HF5 Phase 2: execute the ACTUAL production direct-Gaussian PPORMA collector on 8,192 envs
    (6,554 fallen + 1,638 standing) x 32 controls (max 262,144 controls / 5,242,880 substeps),
    it0 use_history=True + verify use_history=False forward parity, exact GAE, unconditioned
    PPORMA loss & pure minibatch value_and_grad check with ZERO Adam apply and ZERO normalizer mutation.
    """
    import numpy as np, time
    n_lanes=int(n_fallen+n_standing);T=int(rollout_len)
    is_stand_np=np.arange(n_lanes)>=int(n_fallen)
    is_stand=jp.asarray(is_stand_np)
    init_env=jax.tree_util.tree_map(
        lambda f,s:jp.where(is_stand.reshape((n_lanes,)+(1,)*f.ndim),
            jp.broadcast_to(s[None],(n_lanes,)+s.shape),
            jp.broadcast_to(f[None],(n_lanes,)+f.shape)),fallen_tpl,standing_tpl)
    init_env=init_env.replace(info={**init_env.info,'m1_index':jp.where(is_stand,4,0).astype(jp.int32),
        'm1_regularization':jp.ones((n_lanes,),jp.float32)})
    nm=jp.asarray(norm_mean,jp.float32);nv=jp.asarray(norm_var,jp.float32);nc=jp.asarray(0.,jp.float32)
    init_obs_n=tr.humanup_m1_normalize(jp,init_env.obs,nm,nv)
    cstate0=dict(
        env_state=init_env,obs_norm=init_obs_n,norm_mean=nm,norm_var=nv,norm_count=nc,
        reg_scale=jp.asarray(1.,jp.float32),term_heights=jp.zeros((n_lanes,),jp.float32),
        control_counter=jp.asarray(0,jp.int32),episode_ticks=jp.zeros((n_lanes,),jp.int32),
        bilat_dwell=jp.zeros((n_lanes,),jp.int32),rng_key=jax.random.PRNGKey(int(seed)))
    collector=humanup_m1_production_collector(
        jax,jp,task_f,fallen_tpl,standing_tpl,None,gates,
        num_envs=n_lanes,rollout_len=T,direct_gaussian=True,stage1_hf5=True,
        freeze_normalizer=True,return_hf5_lane_trace=True,
        hf5_self_shadow_only=bool(hf5_self_shadow_only))

    t0=time.monotonic()
    cstate1,rollout,telem=collector(cstate0,params,jp.asarray(True))
    jax.block_until_ready(rollout['reward'])
    collect_wall_s=float(time.monotonic()-t0)
    tech_any=bool(np.any(np.asarray(telem['technical'])))

    # Verify it1..19 privileged mode forward pass on exact collected obs (no extra simulation)
    obs_0=rollout['obs'][0]
    priv_mu,priv_v,priv_l,hist_l=humanup_m1_rma_apply_flag(jax,jp,params,obs_0,jp.asarray(False))
    priv_mode_finite=bool(np.all(np.isfinite(np.asarray(priv_mu))) and np.all(np.isfinite(np.asarray(priv_v)))
        and np.all(np.isfinite(np.asarray(priv_l))) and np.all(np.isfinite(np.asarray(hist_l))))

    # Exact PPORMA GAE on real (T, n_lanes) rollout
    valid_all=jp.ones((T,n_lanes),jp.bool_)
    returns,adv_norm,adv_raw=humanup_m1_gae(
        jp,rollout['reward'],rollout['value'],rollout['next_value'],
        rollout['done'],rollout['timeout'],valid_all)

    # Exact unconditioned PPORMA loss + pure value_and_grad (ZERO Adam apply!)
    flat_batch=dict(
        obs=rollout['obs'].reshape(-1,868),
        raw=rollout['raw'].reshape(-1,23),
        mean=rollout['mean'].reshape(-1,23),
        std=rollout['std'].reshape(-1,23),
        logp=rollout['logp'].reshape(-1),
        value=rollout['value'].reshape(-1),
        returns=returns.reshape(-1),
        adv=adv_norm.reshape(-1),
        valid=valid_all.reshape(-1),
        fallen_mask=rollout['fallen_mask'].reshape(-1))
    n_rows=int(flat_batch['obs'].shape[0])
    mb_size=n_rows//HUMANUP_M1_PPO_MINIBATCHES
    mb_idx=jp.arange(mb_size,dtype=jp.int32)
    zero_ctr=jp.asarray(0,jp.int32)

    t_g0=time.monotonic()
    # Evaluate exact unconditioned loss on minibatch 0 (pure eval; ratio=1.0 at zero update)
    sub0={k:v[mb_idx] for k,v in flat_batch.items()}
    eval_loss,eval_hloss,eval_parts=humanup_m1_rma_losses(jax,jp,params,sub0,zero_ctr)
    # Independent ratio verification on same raw actions
    mu_chk,val_chk,_,_=humanup_m1_rma_apply(jax,jp,params,sub0['obs'],history=True)
    logp_chk,ent_chk=humanup_m1_gaussian(jp,mu_chk,jp.broadcast_to(params['std'],mu_chk.shape),sub0['raw'])
    ratio_max_err=float(np.max(np.abs(np.asarray(jp.exp(logp_chk-sub0['logp']))-1.)))
    logp_max_err=float(np.max(np.abs(np.asarray(logp_chk-sub0['logp']))))
    ent_expected=float(23.*.5*math.log(2.*math.pi*math.e))
    ent_err=float(abs(float(np.mean(np.asarray(ent_chk)))-ent_expected))
    # Note: eval_parts['kl'] evaluates privileged actor against it0 history actor, so also check same-actor KL
    mu_p0,_,_,_=humanup_m1_rma_apply(jax,jp,params,sub0['obs'],history=False)
    kl_expected_same=float(23.*math.log(1.+1e-5))
    kl_same_hist=float(np.mean(np.asarray(jp.sum(
        jp.log(sub0['std']/sub0['std']+1e-5)+(sub0['std']**2+(sub0['mean']-mu_chk)**2)/(2.*sub0['std']**2)-.5,axis=-1))))
    kl_same_err=float(abs(kl_same_hist-kl_expected_same))

    grad_check=dict(executed=False,blocked_reason=None,adam_updates=0,history_dagger_updates=0)
    if tech_any:
        # Fail-closed: NEVER run gradient check on a rollout contaminated by a Category A technical fault!
        grad_check=dict(executed=False,blocked_reason='COLLECTOR_CATEGORY_A_TECHNICAL_FAULT',
                        adam_updates=0,history_dagger_updates=0)
    elif run_pure_grad_check and (mb_size%int(microbatches)==0):
        ppo_l,ppo_parts,ppo_g=humanup_m1_rma_minibatch_grad(
            jax,jp,params,flat_batch,mb_idx,zero_ctr,mode='ppo',microbatches=int(microbatches))
        hist_l,hist_parts,hist_g=humanup_m1_rma_minibatch_grad(
            jax,jp,params,flat_batch,mb_idx,zero_ctr,mode='history',microbatches=int(microbatches))
        ppo_leaves=[np.asarray(x) for x in jax.tree_util.tree_leaves(ppo_g)]
        hist_leaves=[np.asarray(x) for x in jax.tree_util.tree_leaves(hist_g)]
        ppo_fin=bool(np.isfinite(float(ppo_l)) and all(np.isfinite(x).all() for x in ppo_leaves))
        hist_fin=bool(np.isfinite(float(hist_l)) and all(np.isfinite(x).all() for x in hist_leaves))
        ppo_gnorm=float(np.sqrt(sum(float(np.sum(x*x)) for x in ppo_leaves)))
        hist_gnorm=float(np.sqrt(sum(float(np.sum(x*x)) for x in hist_leaves)))
        loss_parity_err=float(abs(float(ppo_l)-float(eval_loss)))
        hloss_parity_err=float(abs(float(hist_l)-float(eval_hloss)))
        grad_check=dict(
            executed=True,blocked_reason=None,adam_updates=0,history_dagger_updates=0,
            minibatch_rows=int(mb_size),microbatches=int(microbatches),
            ppo_loss=float(ppo_l),ppo_grad_finite=ppo_fin,ppo_grad_l2_norm=ppo_gnorm,
            ppo_loss_parity_vs_full_mb=loss_parity_err,
            history_loss=float(hist_l),history_grad_finite=hist_fin,history_grad_l2_norm=hist_gnorm,
            history_loss_parity_vs_full_mb=hloss_parity_err,
            ppo_parts={k:float(v) for k,v in ppo_parts.items()})
    grad_wall_s=float(time.monotonic()-t_g0)

    # Move compact host arrays for exact accounting, quantiles, M/E dwell3, and lift-vs-stillness analysis
    hl=jax.tree_util.tree_map(np.asarray,telem['hf5_lane'])
    adv_raw_np=np.asarray(adv_raw,dtype=np.float32)
    ret_np=np.asarray(returns,dtype=np.float32)
    val_np=np.asarray(rollout['value'],dtype=np.float32)
    rew_np=np.asarray(rollout['reward'],dtype=np.float32)
    gae_finite=bool(np.isfinite(adv_raw_np).all() and np.isfinite(ret_np).all() and np.isfinite(val_np).all())

    # Reset reference heights from exact templates for canonical M & E milestones
    fw0=fallen_tpl.info['m1_witness']
    reset_fallen_rz=float(np.asarray(fw0['root_height']))
    reset_fallen_hz=float(np.asarray(fw0['head'][1]))
    m_rz_thr=reset_fallen_rz+HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA
    m_hz_thr=reset_fallen_hz+HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA
    e_rz_thr=HUMANUP_M1_P2_EARLY_ROOT_Z
    e_hz_thr=HUMANUP_M1_P2_EARLY_HEAD_Z

    # Compute exact first-episode statistics per stratum (same first episode, no credit from reset/terminal)
    done_a=hl['done'].astype(bool)
    fatal_a=hl['fatal'].astype(bool)
    src_a=hl['source_fault'].astype(bool)
    gross_a=hl['gross_fault'].astype(bool)
    gg_a=hl['gross_ground'].astype(bool)
    gs_a=hl['gross_self'].astype(bool)
    gj_a=hl['gross_joint'].astype(bool)
    gr_a=hl['gross_root'].astype(bool)
    tech_a=hl['tech_fault'].astype(bool)
    to_a=hl['timeout'].astype(bool)
    sub_a=hl['substeps'].astype(np.int32)
    ord_a=hl['ord_rew_called'].astype(bool)
    emg_a=hl['emg_pen_applied'].astype(bool)
    sh_pen_a=hl['shadow_pen_3mm'].astype(bool)
    sh_self_a=hl['shadow_self_3mm'].astype(bool)
    sh_cht_a=hl['shadow_chatter'].astype(bool)
    sh_jnt_a=hl['shadow_joint_strict'].astype(bool)
    rz_a=hl['root_z'];hz_a=hl['head_z'];up_a=hl['up']
    gap_a=hl['ground_gap'];ms_a=hl['mapped_self_gap'];jex_a=hl['joint_excess']

    # First-episode mask: step t is in ep1 iff no done occurred strictly before t
    prior_done=np.vstack([np.zeros((1,n_lanes),dtype=bool),np.cumsum(done_a[:-1],axis=0)>0])
    in_ep1=~prior_done
    ep1_ended=np.any(done_a,axis=0)
    ep1_first_done=np.where(ep1_ended,np.argmax(done_a,axis=0),T-1)
    ep1_len=np.where(ep1_ended,ep1_first_done+1,T)
    ep1_nf_len=np.sum(in_ep1&(~fatal_a)&(~tech_a),axis=0).astype(np.int32)
    ep1_substeps=np.sum(np.where(in_ep1,sub_a,0),axis=0).astype(np.int32)
    lanes_ar=np.arange(n_lanes)
    last_t=ep1_first_done
    # Terminal reason code on ep1: 0=alive_32, 1=source_fault, 2=gross_ground, 3=gross_self, 4=gross_joint, 5=gross_root, 6=timeout, 7=tech
    ep1_reason=np.zeros((n_lanes,),dtype=np.int32)
    for idx_c,cond in ((7,tech_a[last_t,lanes_ar]),
                       (2,gg_a[last_t,lanes_ar]),(3,gs_a[last_t,lanes_ar]),
                       (4,gj_a[last_t,lanes_ar]),(5,gr_a[last_t,lanes_ar]),
                       (1,src_a[last_t,lanes_ar]),(6,to_a[last_t,lanes_ar])):
        ep1_reason=np.where(ep1_ended&(ep1_reason==0)&cond,idx_c,ep1_reason)

    # M & E milestones on valid nonfatal nonterminal fallen ep1 endpoints (any & dwell>=3)
    valid_nf_ep1=in_ep1&(~done_a)&(~fatal_a)&(~tech_a)&ord_a
    m_hit_ep1=valid_nf_ep1&(rz_a>=m_rz_thr)&(hz_a>=m_hz_thr)
    e_hit_ep1=valid_nf_ep1&(rz_a>=e_rz_thr)&(hz_a>=e_hz_thr)
    def max_consec_axis0(mask2d):
        cur=np.zeros((mask2d.shape[1],),dtype=np.int32)
        best=np.zeros((mask2d.shape[1],),dtype=np.int32)
        for ti in range(mask2d.shape[0]):
            cur=np.where(mask2d[ti],cur+1,0)
            best=np.maximum(best,cur)
        return best
    m_dwell=max_consec_axis0(m_hit_ep1)
    e_dwell=max_consec_axis0(e_hit_ep1)

    def summarize_stratum(sname,lmask):
        idx=np.flatnonzero(lmask);n_l=int(idx.size)
        nf_l=ep1_nf_len[idx];len_l=ep1_len[idx];rsn_l=ep1_reason[idx];sub_l=ep1_substeps[idx]
        ended_m=(rsn_l!=0)
        n_term=int(np.sum(ended_m))
        n_gross=int(np.sum((rsn_l>=2)&(rsn_l<=5)))
        n_src=int(np.sum(rsn_l==1))
        n_tech=int(np.sum(rsn_l==7))
        n_non_tech_term=max(n_term-n_tech,0)
        gross_share=(float(n_gross/n_non_tech_term) if n_non_tech_term>0 else 0.)
        gross_share_all_term=(float(n_gross/n_term) if n_term>0 else 0.)
        gross_rate_pop=(float(n_gross/n_l) if n_l>0 else 0.)
        gross_dom=bool(n_non_tech_term>=20 and gross_share>.50)
        # All-controls stratum telemetry from collector
        st=jax.tree_util.tree_map(np.asarray,telem[sname])
        disp=int(round(float(np.sum(st['count']))))
        denom=max(disp,1)
        ord_c=int(round(float(np.sum(st['ordinary_reward_calls']))))
        emg_c=int(round(float(np.sum(st['emergency_penalty_calls']))))
        # Depth quantiles across all controls in this stratum (substep-extrema per control)
        m2=hl['pre_fallen'] if sname=='fallen' else (~hl['pre_fallen'])
        g_vals=-gap_a[m2]*1000.;s_vals=-ms_a[m2]*1000.;j_vals=jex_a[m2]*1000.
        def qdict(arr):
            if arr.size==0:return dict(p50=0.,p90=0.,p99=0.,max=0.)
            return dict(p50=float(np.percentile(arr,50)),p90=float(np.percentile(arr,90)),
                        p99=float(np.percentile(arr,99)),max=float(np.max(arr)))
        # Duration >3mm (consecutive controls with shadow_pen_3mm in ep1)
        pen_run=max_consec_axis0(in_ep1[:,idx]&sh_pen_a[:,idx])
        # Lift vs stillness return comparison on comparable live fallen ep1 lanes (surviving >=10 controls)
        lift_cmp=None
        if sname=='fallen':
            live10=idx[nf_l>=10]
            if live10.size>0:
                ep1_ret=np.sum(np.where(in_ep1[:,live10],rew_np[:,live10],0.),axis=0)
                ep1_max_rz=np.max(np.where(valid_nf_ep1[:,live10],rz_a[:,live10],-1e9),axis=0)
                lifted=(ep1_max_rz>=m_rz_thr)
                still=~lifted
                lift_cmp=dict(
                    comparable_live_ge10_lanes=int(live10.size),
                    lifted_lanes=int(np.sum(lifted)),still_lanes=int(np.sum(still)),
                    lifted_mean_ep1_return=(float(np.mean(ep1_ret[lifted])) if np.any(lifted) else None),
                    still_mean_ep1_return=(float(np.mean(ep1_ret[still])) if np.any(still) else None))
        # GAE / reward signal quantiles for this stratum
        adv_s=adv_raw_np[m2];ret_s=ret_np[m2];val_s=val_np[m2]
        rew_ord_terms={k:float(np.sum(v))/max(ord_c,1) for k,v in st['weighted_reward_terms'].items() if k not in HUMANUP_M1_HF5_WHOLE_BODY_TERMS}
        raw_ord_terms={k:float(np.sum(v))/max(ord_c,1) for k,v in st['raw_reward_terms'].items()}
        out_s=dict(
            lanes=n_l,
            ep1_nf_p10=float(np.percentile(nf_l,10)),
            ep1_nf_median=float(np.median(nf_l)),
            ep1_nf_p90=float(np.percentile(nf_l,90)),
            ep1_nf_mean=float(np.mean(nf_l)),
            ep1_substeps_median=float(np.median(sub_l)),
            ep1_survive_ge1=int(np.sum(nf_l>=1)),
            ep1_survive_ge5=int(np.sum(nf_l>=5)),
            ep1_survive_ge10=int(np.sum(nf_l>=10)),
            ep1_survive_ge20=int(np.sum(nf_l>=20)),
            ep1_survive_32=int(np.sum(nf_l>=T)),
            ep1_survive_32_rate=float(np.mean(nf_l>=T)),
            ep1_alive_at_32=int(np.sum(rsn_l==0)),
            ep1_terminated_total=n_term,
            ep1_terminated_non_tech=n_non_tech_term,
            ep1_gross_terminations=n_gross,
            ep1_gross_share_of_terminations=gross_share,
            ep1_gross_share_of_all_terminations=gross_share_all_term,
            ep1_gross_rate_of_population=gross_rate_pop,
            ep1_gross_rates_explicit=dict(
                gross_count=n_gross,
                over_non_tech_terminations=gross_share,
                non_tech_terminations_denom=n_non_tech_term,
                over_all_terminations=gross_share_all_term,
                all_terminations_denom=n_term,
                over_stratum_population=gross_rate_pop,
                stratum_population_denom=n_l,
                note='Conditional termination share (gross/terminated) and unconditional population rate (gross/stratum_lanes) are distinct metrics and must never be conflated'),
            ep1_gross_dominated=gross_dom,
            ep1_reasons=dict(
                alive_32=int(np.sum(rsn_l==0)),source_fault=n_src,
                gross_ground=int(np.sum(rsn_l==2)),gross_self=int(np.sum(rsn_l==3)),
                gross_joint=int(np.sum(rsn_l==4)),gross_root=int(np.sum(rsn_l==5)),
                timeout=int(np.sum(rsn_l==6)),tech_fault=n_tech),
            all_controls=dict(
                dispatched=disp,actual_substeps=int(np.sum(st['substeps'])),
                full20=int(round(float(np.sum(st['full20_count'])))),
                partial=int(round(float(np.sum(st['partial_count'])))),
                ordinary_reward_calls=ord_c,emergency_penalty_calls=emg_c,
                done=int(round(float(np.sum(st['done'])))),
                fatal=int(round(float(np.sum(st['fatal'])))),
                source_fault=int(round(float(np.sum(st['source_fault'])))),
                gross_fault=int(round(float(np.sum(st['gross_fault'])))),
                gross_fault_rate_per_control=float(np.sum(st['gross_fault'])/denom),
                gross_ground=int(round(float(np.sum(st['gross_ground'])))),
                gross_self=int(round(float(np.sum(st['gross_self'])))),
                gross_joint=int(round(float(np.sum(st['gross_joint'])))),
                gross_root=int(round(float(np.sum(st['gross_root'])))),
                timeout=int(round(float(np.sum(st['timeout'])))),
                shadow_pen_3mm=int(round(float(np.sum(st['shadow_pen_3mm'])))),
                shadow_self_3mm=int(round(float(np.sum(st['shadow_self_3mm'])))),
                **(dict(shadow_self_6mm=int(round(float(np.sum(st['shadow_self_6mm']))))) if hf5_self_shadow_only else {}),
                shadow_chatter=int(round(float(np.sum(st['shadow_chatter'])))),
                shadow_joint_strict=int(round(float(np.sum(st['joint_fault'])))),
                shadow_cooccur_pen_self=int(round(float(np.sum(st['shadow_cooccur_pen_self'])))),
                shadow_cooccur_pen_joint=int(round(float(np.sum(st['shadow_cooccur_pen_joint'])))),
                bilat_rate=float(np.sum(st['nf_bilat_sum'])/max(float(np.sum(st['nf_count'])),1.)),
                single_foot_rate=float(np.sum(st['nf_single_foot_sum'])/max(float(np.sum(st['nf_count'])),1.)),
                any_foot_rate=float(np.sum(st['nf_any_foot_sum'])/max(float(np.sum(st['nf_count'])),1.)),
                other_ground_rate=float(np.sum(st['nf_other_c_sum'])/max(float(np.sum(st['nf_count'])),1.)),
                raw_clip_rate=float(np.sum(st['raw_clip_sum'])/denom),
                tau_sat_rate=float(np.sum(st['tau_sat_sum'])/denom),
                target_clamp_any_rate=float(np.sum(st['target_clamp_any_sum'])/denom),
                work_abs_total_j=float(np.sum(st['work_abs_sum'])),
                rew_nonterm_mean=float(np.sum(st['rew_nonterm_sum'])/max(disp-int(round(float(np.sum(st['done'])))),1)),
                rew_emergency_total=float(np.sum(st['rew_emergency_sum'])),
                rew_source_fatal_total=float(np.sum(st['rew_source_fatal_sum'])),
                weighted_reward_24_mean=rew_ord_terms,
                raw_reward_24_mean=raw_ord_terms),
            depth_mm_quantiles=dict(ground=qdict(g_vals),mapped_self=qdict(s_vals),joint_mrad=qdict(j_vals)),
            ep1_shadow_pen_3mm_max_consec_ctrl_quantiles=qdict(pen_run.astype(np.float64)),
            learning_signal=dict(
                adv_raw_mean=float(np.mean(adv_s)),adv_raw_std=float(np.std(adv_s)),
                adv_raw_p10=float(np.percentile(adv_s,10)),adv_raw_p50=float(np.percentile(adv_s,50)),
                adv_raw_p90=float(np.percentile(adv_s,90)),adv_raw_pos_frac=float(np.mean(adv_s>0.)),
                return_mean=float(np.mean(ret_s)),return_p10=float(np.percentile(ret_s,10)),
                return_p50=float(np.percentile(ret_s,50)),return_p90=float(np.percentile(ret_s,90)),
                critic_value_mean=float(np.mean(val_s)),critic_value_std=float(np.std(val_s))),
            lift_vs_stillness_comparable_live=lift_cmp)
        if sname=='fallen':
            m_any=int(np.sum(m_dwell[idx]>=1));m_d3=int(np.sum(m_dwell[idx]>=3))
            e_any=int(np.sum(e_dwell[idx]>=1));e_d3=int(np.sum(e_dwell[idx]>=3))
            nf_rz_max=float(np.max(np.where(valid_nf_ep1[:,idx],rz_a[:,idx],-1e9))) if np.any(valid_nf_ep1[:,idx]) else reset_fallen_rz
            nf_hz_max=float(np.max(np.where(valid_nf_ep1[:,idx],hz_a[:,idx],-1e9))) if np.any(valid_nf_ep1[:,idx]) else reset_fallen_hz
            nf_up_max=float(np.max(np.where(valid_nf_ep1[:,idx],up_a[:,idx],-1e9))) if np.any(valid_nf_ep1[:,idx]) else -1.
            out_s['mechanical_milestones']=dict(
                source_learning_valid=dict(
                    m_root_thr_m=m_rz_thr,m_head_thr_m=m_hz_thr,m_any_lanes=m_any,m_dwell3_lanes=m_d3,
                    e_root_thr_m=e_rz_thr,e_head_thr_m=e_hz_thr,e_any_lanes=e_any,e_dwell3_lanes=e_d3,
                    nf_ep1_max_root_z_m=nf_rz_max,nf_ep1_max_head_z_m=nf_hz_max,nf_ep1_max_up=nf_up_max),
                legacy_strict_valid='UNKNOWN_LEGACY_GUARD_PAIR_REMOVED',
                note='Milestones M/E are motion discovery indicators only, NEVER actual get-up; standing resets excluded')
        return out_s

    fallen_sum=summarize_stratum('fallen',~is_stand_np)
    standing_sum=summarize_stratum('standing',is_stand_np)

    # Disposable normalizer reference stats (NEVER committed to frozen check normalizer!)
    obs_sum=np.sum(hl['obs_raw_sum'],axis=0,dtype=np.float64)
    obs_sq=np.sum(hl['obs_raw_sq_sum'],axis=0,dtype=np.float64)
    obs_n_cnt=float(T*n_lanes)
    obs_mean_ref=obs_sum/obs_n_cnt
    obs_var_ref=np.maximum(obs_sq/obs_n_cnt-obs_mean_ref*obs_mean_ref,0.)
    disposable_norm=dict(
        committed_to_policy_state=False,
        samples=int(T*n_lanes),
        obs_mean_min=float(obs_mean_ref.min()),obs_mean_max=float(obs_mean_ref.max()),
        obs_std_min=float(np.sqrt(obs_var_ref).min()),obs_std_max=float(np.sqrt(obs_var_ref).max()),
        obs_finite=bool(np.isfinite(obs_mean_ref).all() and np.isfinite(obs_var_ref).all()))

    # Select bounded informative witness lanes (up to 12) for raw per-control trace export
    f_idx=np.arange(n_fallen);s_idx=np.arange(n_fallen,n_lanes)
    sel=[]
    def _pick(cand):
        for x in cand:
            xi=int(x)
            if xi not in sel:sel.append(xi)
    _pick([f_idx[int(np.argmax(ep1_nf_len[f_idx]))],
           f_idx[int(np.argmax(np.max(np.where(valid_nf_ep1[:,f_idx],rz_a[:,f_idx],-1e9),axis=0)))]])
    for rcode in (2,3,4,1):
        hits=f_idx[ep1_reason[f_idx]==rcode]
        if hits.size>0:_pick([hits[0]])
    _pick(f_idx[:2])
    if s_idx.size>0:
        _pick([s_idx[int(np.argmax(ep1_nf_len[s_idx]))],s_idx[int(np.argmin(ep1_nf_len[s_idx]))]])
    sel_arr=np.asarray(sel[:12],dtype=np.int32)
    pop_traces=dict(
        selected_lane_ids=sel_arr,
        ep1_len_all=ep1_len.astype(np.int16),
        ep1_nf_len_all=ep1_nf_len.astype(np.int16),
        ep1_substeps_all=ep1_substeps.astype(np.int16),
        ep1_reason_all=ep1_reason.astype(np.int8),
        ep1_m_dwell_all=m_dwell.astype(np.int16),
        ep1_e_dwell_all=e_dwell.astype(np.int16),
        sel_substeps=sub_a[:,sel_arr].astype(np.int8),
        sel_reward=rew_np[:,sel_arr].astype(np.float32),
        sel_done=done_a[:,sel_arr].astype(np.int8),
        sel_root_z=rz_a[:,sel_arr].astype(np.float32),
        sel_head_z=hz_a[:,sel_arr].astype(np.float32),
        sel_up=up_a[:,sel_arr].astype(np.float32),
        sel_ground_gap=gap_a[:,sel_arr].astype(np.float32),
        sel_mapped_self_gap=ms_a[:,sel_arr].astype(np.float32),
        sel_joint_excess=jex_a[:,sel_arr].astype(np.float32),
        sel_foot_load=hl['foot_load'][:,sel_arr].astype(np.float32),
        sel_other_load=hl['other_load'][:,sel_arr].astype(np.float32))

    total_disp=fallen_sum['all_controls']['dispatched']+standing_sum['all_controls']['dispatched']
    total_subs=fallen_sum['all_controls']['actual_substeps']+standing_sum['all_controls']['actual_substeps']
    self_telem=None;joint_telem=None
    if hf5_self_shadow_only:
        ep1_tr=jax.tree_util.tree_map(np.asarray,cstate1['ep1_track'])
        pair_names=([f'{p[0]}__{p[1]}' for p in mapped_self_pairs]
            if mapped_self_pairs is not None and len(mapped_self_pairs)==8
            else [f'pair_{i}' for i in range(8)])
        j_names=(list(joints) if joints is not None and len(joints)==23
            else [f'joint_{i}' for i in range(23)])
        lim_np=(np.asarray(limits,dtype=np.float64) if limits is not None else np.zeros((23,2),dtype=np.float64))
        cap_np=(np.asarray(caps,dtype=np.float64) if caps is not None else np.ones((23,),dtype=np.float64))
        eps_np=(np.asarray(joint_abort_vec,dtype=np.float64) if joint_abort_vec is not None else np.full((23,),.020,dtype=np.float64))
        s_mid=.5*(lim_np[:,0]+lim_np[:,1]);s_half=.475*(lim_np[:,1]-lim_np[:,0])
        s_lo=s_mid-s_half;s_hi=s_mid+s_half
        def _qd(arr):
            if arr.size==0:return dict(count=0,p50=0.,p90=0.,p99=0.,max=0.)
            return dict(count=int(arr.size),p50=float(np.percentile(arr,50)),p90=float(np.percentile(arr,90)),
                        p99=float(np.percentile(arr,99)),max=float(np.max(arr)))
        self_strata={};joint_strata={}
        for sname,lmask in (('fallen',~is_stand_np),('standing',is_stand_np)):
            idx=np.flatnonzero(lmask);n_l=int(idx.size)
            st=jax.tree_util.tree_map(np.asarray,telem[sname])
            alive_end=ep1_tr['alive'][idx]
            s_gt3=ep1_tr['ms_seen_gt3'][idx];s_gt6=ep1_tr['ms_seen_gt6'][idx]
            s_res3=ep1_tr['ms_resolved_3mm'][idx];s_ret6=ep1_tr['ms_returned_6mm'][idx]
            s_cterm=ep1_tr['ms_censored_term'][idx]
            s_cend=alive_end[:,None]&s_gt6&(~s_res3)
            s_pkd=ep1_tr['ms_peak_depth'][idx]*1000.
            s_g6mc=ep1_tr['ms_gt6_max_consec'][idx]
            s_g6tot=ep1_tr['ms_gt6_subs'][idx]
            s_pa=ep1_tr['ms_pos_act_subs'][idx];s_pb=ep1_tr['ms_pos_brk_subs'][idx]
            s_nmx=ep1_tr['ms_norm_max'][idx];s_derr=ep1_tr['ms_dist_err_max'][idx]*1000.
            s_sep6=ep1_tr['ms_sep_gt6_subs'][idx];s_app6=ep1_tr['ms_app_gt6_subs'][idx]
            per_pair=[]
            for pi in range(8):
                m6=s_gt6[:,pi]
                per_pair.append(dict(
                    pair_index=pi,pair_name=pair_names[pi],
                    ep1_lanes_gt3=int(np.sum(s_gt3[:,pi])),
                    ep1_lanes_gt6=int(np.sum(m6)),
                    ep1_lanes_resolved_3mm=int(np.sum(s_res3[:,pi])),
                    ep1_lanes_returned_6mm=int(np.sum(s_ret6[:,pi])),
                    ep1_lanes_censored_term=int(np.sum(s_cterm[:,pi])),
                    ep1_lanes_censored_rollout_end=int(np.sum(s_cend[:,pi])),
                    ep1_lanes_active=int(np.sum(ep1_tr['ms_active_any'][idx,pi])),
                    ep1_lanes_loaded=int(np.sum(ep1_tr['ms_loaded_any'][idx,pi])),
                    ep1_lanes_cert_sep=int(np.sum(ep1_tr['ms_cert_sep_any'][idx,pi])),
                    ep1_lanes_cert_app=int(np.sum(ep1_tr['ms_cert_app_any'][idx,pi])),
                    ep1_lanes_pos_gap_active=int(np.sum(s_pa[:,pi]>0)),
                    ep1_lanes_pos_gap_braking=int(np.sum(s_pb[:,pi]>0)),
                    ep1_peak_depth_mm_max=float(np.max(s_pkd[:,pi])) if n_l>0 else 0.,
                    ep1_peak_depth_mm_gt6_quantiles=_qd(s_pkd[m6,pi]),
                    ep1_gt6_max_consec_ms_max=int(np.max(s_g6mc[:,pi])) if n_l>0 else 0,
                    ep1_gt6_max_consec_ms_quantiles=_qd(s_g6mc[m6,pi].astype(np.float64)),
                    ep1_normal_max_n=float(np.max(s_nmx[:,pi])) if n_l>0 else 0.,
                    ep1_dist_vs_analytic_err_max_mm=float(np.max(s_derr[:,pi])) if n_l>0 else 0.,
                    ep1_gt6_sep_substeps=int(np.sum(s_sep6[:,pi])),
                    ep1_gt6_app_substeps=int(np.sum(s_app6[:,pi])),
                    all_controls_gt3=int(round(float(np.sum(st['ms_gt3_ctrl'][:,pi])))),
                    all_controls_gt6=int(round(float(np.sum(st['ms_gt6_ctrl'][:,pi])))),
                    all_controls_pos_gap_active=int(round(float(np.sum(st['ms_pos_act_ctrl'][:,pi])))),
                    all_controls_pos_gap_braking=int(round(float(np.sum(st['ms_pos_brk_ctrl'][:,pi])))),
                    all_substeps_gt3=int(round(float(np.sum(st['ms_gt3_subs'][:,pi])))),
                    all_substeps_gt6=int(round(float(np.sum(st['ms_gt6_subs'][:,pi])))),
                    all_substeps_pos_gap_active=int(round(float(np.sum(st['ms_pos_act_subs'][:,pi])))),
                    all_substeps_pos_gap_braking=int(round(float(np.sum(st['ms_pos_brk_subs'][:,pi])))),
                    all_substeps_sep_gt6=int(round(float(np.sum(st['ms_sep_gt6_subs'][:,pi])))),
                    all_substeps_app_gt6=int(round(float(np.sum(st['ms_app_gt6_subs'][:,pi]))))))
            # Representative bounded self-contact witnesses (max 6 per stratum)
            ms_wits=[];ms_seen_lid=set()
            def _add_ms_wit(tag,li_local,pi_sel):
                lid=int(idx[li_local])
                if (lid,pi_sel) in ms_seen_lid or len(ms_wits)>=6:return
                ms_seen_lid.add((lid,pi_sel))
                pk_t=int(ep1_tr['ms_peak_ctrl'][lid,pi_sel])
                pk_t=max(0,min(T-1,pk_t)) if pk_t>=0 else 0
                ms_wits.append(dict(
                    tag=tag,lane_id=lid,stratum=sname,pair_index=int(pi_sel),pair_name=pair_names[int(pi_sel)],
                    first_gt3_ctrl=int(ep1_tr['ms_first_gt3_ctrl'][lid,pi_sel]),
                    first_gt6_ctrl=int(ep1_tr['ms_first_gt6_ctrl'][lid,pi_sel]),
                    peak_ctrl=int(ep1_tr['ms_peak_ctrl'][lid,pi_sel]),
                    peak_depth_mm=float(ep1_tr['ms_peak_depth'][lid,pi_sel]*1000.),
                    gt6_total_ms=int(ep1_tr['ms_gt6_subs'][lid,pi_sel]),
                    gt6_max_consec_ms=int(ep1_tr['ms_gt6_max_consec'][lid,pi_sel]),
                    resolved_3mm_same_ep=bool(ep1_tr['ms_resolved_3mm'][lid,pi_sel]),
                    returned_6mm_same_ep=bool(ep1_tr['ms_returned_6mm'][lid,pi_sel]),
                    censored_term=bool(ep1_tr['ms_censored_term'][lid,pi_sel]),
                    censored_rollout_end=bool(ep1_tr['alive'][lid] and ep1_tr['ms_seen_gt6'][lid,pi_sel] and not ep1_tr['ms_resolved_3mm'][lid,pi_sel]),
                    ep1_reason=int(ep1_reason[lid]),ep1_len=int(ep1_len[lid]),
                    normal_max_n=float(ep1_tr['ms_norm_max'][lid,pi_sel]),
                    dist_vs_analytic_err_max_mm=float(ep1_tr['ms_dist_err_max'][lid,pi_sel]*1000.),
                    pos_gap_active_ms=int(ep1_tr['ms_pos_act_subs'][lid,pi_sel]),
                    pos_gap_braking_ms=int(ep1_tr['ms_pos_brk_subs'][lid,pi_sel]),
                    peak_ctrl_worst_pair_snapshot=dict(
                        ctrl=pk_t,pair_index=int(hl['ws_idx'][pk_t,lid]),
                        pair_name=pair_names[int(hl['ws_idx'][pk_t,lid])],
                        depth_mm=float(hl['ws_depth'][pk_t,lid]*1000.),
                        solver_dist_m=float(hl['ws_dist'][pk_t,lid]),
                        analytic_gap_m=float(hl['ws_analytic'][pk_t,lid]),
                        includemargin_m=float(hl['ws_im'][pk_t,lid]),
                        normal_max_n=float(hl['ws_normal'][pk_t,lid]),
                        rel_vn_mps=float(hl['ws_rel_vn'][pk_t,lid]),
                        dist_err_mm=float(hl['ws_dist_err'][pk_t,lid]*1000.))))
            if n_l>0:
                if float(np.max(s_pkd))>0.:
                    li0,pi0=np.unravel_index(int(np.argmax(s_pkd)),s_pkd.shape);_add_ms_wit('worst_depth',int(li0),int(pi0))
                if int(np.max(s_g6mc))>0:
                    li0,pi0=np.unravel_index(int(np.argmax(s_g6mc)),s_g6mc.shape);_add_ms_wit('longest_gt6_consec',int(li0),int(pi0))
                res_m=s_gt6&s_res3
                if np.any(res_m):
                    r_sc=np.where(res_m,s_pkd,-1.)
                    li0,pi0=np.unravel_index(int(np.argmax(r_sc)),r_sc.shape);_add_ms_wit('deepest_resolved_3mm',int(li0),int(pi0))
                unr_m=s_gt6&(~s_res3)
                if np.any(unr_m):
                    u_sc=np.where(unr_m,s_pkd,-1.)
                    li0,pi0=np.unravel_index(int(np.argmax(u_sc)),u_sc.shape);_add_ms_wit('deepest_unresolved_gt6',int(li0),int(pi0))
                if np.any(s_pb>0):
                    li0,pi0=np.unravel_index(int(np.argmax(s_pb)),s_pb.shape);_add_ms_wit('positive_gap_braking',int(li0),int(pi0))
                if float(np.max(s_derr))>0.:
                    li0,pi0=np.unravel_index(int(np.argmax(s_derr)),s_derr.shape);_add_ms_wit('max_dist_analytic_err',int(li0),int(pi0))
            any_gt6_lane=np.any(s_gt6,axis=1)
            any_res3_lane=np.any(s_gt6&s_res3,axis=1)
            any_ret6_lane=np.any(s_gt6&s_ret6,axis=1)
            any_cterm_lane=np.any(s_cterm,axis=1)
            any_cend_lane=np.any(s_cend,axis=1)
            any_unr_lane=np.any(s_gt6&(~s_res3),axis=1)
            any_pb_lane=np.any(s_pb>0,axis=1)
            lane_pk_d=np.max(s_pkd,axis=1) if n_l>0 else np.zeros((0,),dtype=np.float64)
            lane_g6mc=np.max(s_g6mc,axis=1) if n_l>0 else np.zeros((0,),dtype=np.int32)
            self_strata[sname]=dict(
                stratum_lanes=n_l,
                ep1_lanes_any_gt3=int(np.sum(np.any(s_gt3,axis=1))),
                ep1_lanes_any_gt6=int(np.sum(any_gt6_lane)),
                ep1_lanes_any_gt6_rate_of_population=float(np.mean(any_gt6_lane)) if n_l>0 else 0.,
                ep1_lanes_resolved_3mm=int(np.sum(any_res3_lane)),
                ep1_lanes_returned_6mm=int(np.sum(any_ret6_lane)),
                ep1_lanes_censored_term=int(np.sum(any_cterm_lane)),
                ep1_lanes_censored_rollout_end=int(np.sum(any_cend_lane)),
                ep1_lanes_unresolved_gt6=int(np.sum(any_unr_lane)),
                ep1_lanes_pos_gap_active=int(np.sum(np.any(s_pa>0,axis=1))),
                ep1_lanes_pos_gap_braking=int(np.sum(any_pb_lane)),
                pos_gap_braking_status=('OBSERVED' if int(np.sum(any_pb_lane))>0 else 'UNOBSERVED'),
                ep1_max_depth_mm=float(np.max(lane_pk_d)) if n_l>0 else 0.,
                ep1_depth_gt6_peak_mm_quantiles=_qd(lane_pk_d[any_gt6_lane]),
                ep1_gt6_max_consec_ms_max=int(np.max(lane_g6mc)) if n_l>0 else 0,
                ep1_gt6_max_consec_ms_quantiles=_qd(lane_g6mc[any_gt6_lane].astype(np.float64)),
                ep1_max_dist_vs_analytic_err_mm=float(np.max(s_derr)) if n_l>0 else 0.,
                ep1_gt6_sep_substeps=int(np.sum(s_sep6)),
                ep1_gt6_app_substeps=int(np.sum(s_app6)),
                all_controls_shadow_self_3mm=int(round(float(np.sum(st['shadow_self_3mm'])))),
                all_controls_shadow_self_6mm=int(round(float(np.sum(st['shadow_self_6mm'])))),
                per_pair=per_pair,
                representative_witnesses=ms_wits)
            # Joint-limit stratum telemetry (per 23 named joints + bounded representative events)
            j_soft=ep1_tr['j_soft_any'][idx];j_str=ep1_tr['j_strict_any'][idx];j_hrd=ep1_tr['j_hard_any'][idx]
            j_lo=ep1_tr['j_exc_lo_max'][idx];j_hi=ep1_tr['j_exc_hi_max'][idx]
            j_rst=ep1_tr['j_restoring_any'][idx];j_wsg=ep1_tr['j_wrong_sign_any'][idx]
            j_out=ep1_tr['j_outward_any'][idx];j_inw=ep1_tr['j_inward_any'][idx]
            j_renv=ep1_tr['j_returned_env'][idx]
            j_fstr=ep1_tr['j_first_strict_ctrl'][idx];j_fhrd=ep1_tr['j_first_hard_ctrl'][idx]
            per_joint=[]
            for ji in range(23):
                fs_v=j_fstr[:,ji];fh_v=j_fhrd[:,ji]
                lo_mx=float(np.max(j_lo[:,ji])) if n_l>0 else 0.
                hi_mx=float(np.max(j_hi[:,ji])) if n_l>0 else 0.
                per_joint.append(dict(
                    joint_index=ji,joint_name=j_names[ji],
                    lo_rad=float(lim_np[ji,0]),hi_rad=float(lim_np[ji,1]),
                    soft_lo_rad=float(s_lo[ji]),soft_hi_rad=float(s_hi[ji]),
                    eps_i_rad=float(eps_np[ji]),torque_cap_nm=float(cap_np[ji]),
                    ep1_lanes_soft=int(np.sum(j_soft[:,ji])),
                    ep1_lanes_strict_shadow=int(np.sum(j_str[:,ji])),
                    ep1_lanes_hard_eps=int(np.sum(j_hrd[:,ji])),
                    ep1_lanes_hard_rate_of_population=float(np.mean(j_hrd[:,ji])) if n_l>0 else 0.,
                    ep1_lanes_restoring_force=int(np.sum(j_rst[:,ji])),
                    ep1_lanes_wrong_sign_force=int(np.sum(j_wsg[:,ji])),
                    ep1_lanes_outward_vel=int(np.sum(j_out[:,ji])),
                    ep1_lanes_inward_vel=int(np.sum(j_inw[:,ji])),
                    ep1_lanes_returned_inside_env_full20=int(np.sum(j_renv[:,ji])),
                    ep1_cooccur_hard_with_gross_ground=int(np.sum(ep1_tr['j_hard_cooccur_gg'][idx,ji])),
                    ep1_cooccur_hard_with_gross_root=int(np.sum(ep1_tr['j_hard_cooccur_gr'][idx,ji])),
                    ep1_cooccur_hard_with_shadow_self6=int(np.sum(ep1_tr['j_hard_cooccur_sh_self6'][idx,ji])),
                    ep1_cooccur_hard_with_shadow_pen3=int(np.sum(ep1_tr['j_hard_cooccur_sh_pen3'][idx,ji])),
                    ep1_cooccur_hard_with_source=int(np.sum(ep1_tr['j_hard_cooccur_src'][idx,ji])),
                    ep1_max_exc_lo_rad=lo_mx,ep1_max_exc_hi_rad=hi_mx,
                    ep1_max_exc_rad=max(lo_mx,hi_mx),
                    ep1_max_exc_sign=('upper' if hi_mx>=lo_mx and hi_mx>0. else ('lower' if lo_mx>0. else 'none')),
                    ep1_earliest_strict_ctrl=(int(np.min(fs_v[fs_v>=0])) if np.any(fs_v>=0) else -1),
                    ep1_earliest_hard_ctrl=(int(np.min(fh_v[fh_v>=0])) if np.any(fh_v>=0) else -1),
                    ep1_strict_substeps_total=int(np.sum(ep1_tr['j_strict_subs'][idx,ji])),
                    all_controls_soft=int(round(float(np.sum(st['j_soft_ctrl'][:,ji])))),
                    all_controls_strict_shadow=int(round(float(np.sum(st['j_strict_ctrl'][:,ji])))),
                    all_controls_hard_eps=int(round(float(np.sum(st['j_hard_ctrl'][:,ji])))),
                    all_controls_restoring_force=int(round(float(np.sum(st['j_restoring_ctrl'][:,ji])))),
                    all_controls_wrong_sign_force=int(round(float(np.sum(st['j_wrong_sign_ctrl'][:,ji])))),
                    all_controls_outward_vel=int(round(float(np.sum(st['j_outward_ctrl'][:,ji])))),
                    all_controls_inward_vel=int(round(float(np.sum(st['j_inward_ctrl'][:,ji])))),
                    all_controls_active_jlim_row=int(round(float(np.sum(st['j_act_row_ctrl'][:,ji])))),
                    all_substeps_strict_shadow=int(round(float(np.sum(st['j_strict_subs'][:,ji]))))))
            # Bounded representative joint events (up to 6 per stratum: first/worst hard + worst non-aborting strict)
            j_evts=[];j_seen=set()
            def _add_j_evt(tag,lid,ti):
                if (int(lid),int(ti)) in j_seen or len(j_evts)>=6:return
                j_seen.add((int(lid),int(ti)))
                ji=int(hl['wj_idx'][ti,lid])
                elo=float(hl['wj_exc_lo'][ti,lid]);ehi=float(hl['wj_exc_hi'][ti,lid])
                is_hrd_t=bool(gj_a[ti,lid])
                t_pre=float(hl['wj_tgt_pre'][ti,lid]);t_post=float(hl['wj_tgt_post'][ti,lid])
                tau_pre=float(hl['wj_pre_tau'][ti,lid]);cap_j=float(cap_np[ji])
                j_evts.append(dict(
                    tag=tag,lane_id=int(lid),stratum=sname,ctrl=int(ti),
                    substeps_executed=int(sub_a[ti,lid]),
                    joint_index=ji,joint_name=j_names[ji],
                    hard_joint_abort=is_hrd_t,
                    post_abort_motion=('CENSORED_UNKNOWN' if is_hrd_t else 'CONTINUED_VALID_CONTROL'),
                    post_forward_same_state=dict(
                        q_rad=float(hl['wj_q'][ti,lid]),qdot_radps=float(hl['wj_qd'][ti,lid]),
                        qacc_radps2=float(hl['wj_qacc'][ti,lid]),
                        lo_rad=float(lim_np[ji,0]),hi_rad=float(lim_np[ji,1]),
                        soft_lo_rad=float(s_lo[ji]),soft_hi_rad=float(s_hi[ji]),
                        eps_i_rad=float(eps_np[ji]),
                        exc_lo_rad=elo,exc_hi_rad=ehi,
                        excess_sign=('upper' if ehi>=elo and ehi>0. else ('lower' if elo>0. else 'none')),
                        active_jlim_row=bool(hl['wj_active_row'][ti,lid]),
                        signed_jlim_gen_force_nm=float(hl['wj_jlim_f'][ti,lid]),
                        other_constraint_force_nm=float(hl['wj_other_cf'][ti,lid]),
                        total_qfrc_constraint_nm=float(hl['wj_qfrc_c'][ti,lid]),
                        restoring_sign_ok=bool(hl['wj_restoring'][ti,lid]),
                        outward_vel=bool(hl['wj_outward'][ti,lid]),
                        inward_vel=bool(hl['wj_inward'][ti,lid])),
                    pre_step_command=dict(
                        q_target_pre_clamp_rad=t_pre,q_target_post_clamp_rad=t_post,
                        target_clamped=bool(abs(t_pre-t_post)>1e-7),
                        pre_step_applied_tau_nm=tau_pre,torque_cap_nm=cap_j,
                        torque_cap_abs_ratio=float(abs(tau_pre)/max(cap_j,1e-9))),
                    control_reward_accounting=dict(
                        is_full20=bool(sub_a[ti,lid]==20),
                        ordinary_reward_delivered=bool(ord_a[ti,lid]),
                        emergency_penalty_applied=bool(emg_a[ti,lid]),
                        dof_pos_limits_raw=float(hl['dof_pos_limits_raw'][ti,lid]),
                        dof_pos_limits_weighted=float(hl['dof_pos_limits_wgt'][ti,lid]),
                        reg_scale=float(hl['reg_scale_step'][ti,lid]))))
            hard_m2=in_ep1[:,idx]&gj_a[:,idx]
            if np.any(hard_m2):
                ht_arr,hl_arr=np.nonzero(hard_m2)
                # Earliest hard joint abort
                k0=int(np.argmin(ht_arr));_add_j_evt('earliest_hard_joint',idx[hl_arr[k0]],ht_arr[k0])
                # Worst excess hard joint abort
                hex_v=jex_a[ht_arr,idx[hl_arr]]
                k1=int(np.argmax(hex_v));_add_j_evt('worst_hard_joint',idx[hl_arr[k1]],ht_arr[k1])
                # Top 2 distinct joints hitting hard abort
                seen_j=set()
                for ord_k in np.argsort(-hex_v):
                    lid_k=int(idx[hl_arr[ord_k]]);ti_k=int(ht_arr[ord_k]);ji_k=int(hl['wj_idx'][ti_k,lid_k])
                    if ji_k not in seen_j:
                        seen_j.add(ji_k);_add_j_evt(f'hard_joint_{j_names[ji_k]}',lid_k,ti_k)
                    if len(j_evts)>=4:break
            non_hrd_str=in_ep1[:,idx]&(~gj_a[:,idx])&(~done_a[:,idx])&sh_jnt_a[:,idx]&ord_a[:,idx]
            if np.any(non_hrd_str):
                st_arr,sl_arr=np.nonzero(non_hrd_str)
                sex_v=jex_a[st_arr,idx[sl_arr]]
                ks=int(np.argmax(sex_v));_add_j_evt('worst_non_aborting_strict_full20',idx[sl_arr[ks]],st_arr[ks])
            any_hrd_lane=np.any(j_hrd,axis=1);any_str_lane=np.any(j_str,axis=1);any_soft_lane=np.any(j_soft,axis=1)
            joint_strata[sname]=dict(
                stratum_lanes=n_l,
                all_dispatched_controls=int(round(float(np.sum(st['count'])))),
                full20_controls=int(round(float(np.sum(st['full20_count'])))),
                ep1_lanes_soft=int(np.sum(any_soft_lane)),
                ep1_lanes_strict_shadow=int(np.sum(any_str_lane)),
                ep1_lanes_hard_eps=int(np.sum(any_hrd_lane)),
                ep1_lanes_hard_rate_of_population=float(np.mean(any_hrd_lane)) if n_l>0 else 0.,
                all_controls_soft=int(round(float(np.sum(st['j_soft_ctrl'])))),
                all_controls_strict_shadow=int(round(float(np.sum(st['j_strict_ctrl'])))),
                all_controls_hard_eps=int(round(float(np.sum(st['j_hard_ctrl'])))),
                per_joint=per_joint,
                representative_events=j_evts)
        self_telem=dict(
            schema='IARL_HUMANUP_M1_HF5_SELF_TELEM_1',
            mapped_self_pairs=pair_names,
            positive_dist_never_labelled_overlap=True,
            resolution_rule='after >6mm on exact pair, >=3 consecutive valid 1ms substeps <=3mm in SAME episode with zero reset credit; censored on termination/reset vs rollout end reported separately',
            fallen=self_strata['fallen'],standing=self_strata['standing'])
        joint_telem=dict(
            schema='IARL_HUMANUP_M1_HF5_JOINT_TELEM_1',
            joint_names=j_names,
            attribution_note='Passive same-rollout telemetry ONLY; pre_step_command vs post_forward_same_state explicitly separated; post_abort_motion is CENSORED_UNKNOWN on hard abort (never claims self-recovery from stopped trace)',
            fallen=joint_strata['fallen'],standing=joint_strata['standing'])
        pop_traces.update(
            ep1_ms_seen_gt6_all=ep1_tr['ms_seen_gt6'].astype(np.int8),
            ep1_ms_resolved_3mm_all=ep1_tr['ms_resolved_3mm'].astype(np.int8),
            ep1_ms_peak_depth_mm_all=(ep1_tr['ms_peak_depth']*1000.).astype(np.float32),
            ep1_ms_gt6_max_consec_all=ep1_tr['ms_gt6_max_consec'].astype(np.int16),
            ep1_ms_pos_brk_subs_all=ep1_tr['ms_pos_brk_subs'].astype(np.int16),
            ep1_j_hard_any_all=ep1_tr['j_hard_any'].astype(np.int8),
            ep1_j_strict_any_all=ep1_tr['j_strict_any'].astype(np.int8))
    return dict(
        schema=('IARL_HUMANUP_M1_STAGE1_HF5_FINAL_POP_1' if hf5_self_shadow_only else 'IARL_HUMANUP_M1_STAGE1_HF5_PHASE2_POP_1'),
        hf5_self_shadow_only=bool(hf5_self_shadow_only),
        num_envs=n_lanes,n_fallen=int(n_fallen),n_standing=int(n_standing),
        rollout_len=T,actor_mode_collected='history_it0',
        privileged_mode_forward_finite=priv_mode_finite,
        collect_wall_s=collect_wall_s,grad_wall_s=grad_wall_s,
        effective_control_sps=float(total_disp/max(collect_wall_s,1e-6)),
        total_dispatched_controls=int(total_disp),
        total_actual_substeps=int(total_subs),
        collector_technical_fault=bool(tech_any),
        gae_finite=bool(gae_finite),
        direct_gaussian_parity=dict(
            logp_max_abs_err=logp_max_err,ratio_max_abs_err=ratio_max_err,
            same_actor_kl_err=kl_same_err,entropy_err=ent_err,
            eval_loss=float(eval_loss),eval_hist_loss=float(eval_hloss)),
        pure_grad_check=grad_check,
        disposable_normalizer_reference=disposable_norm,
        post_norm_count=float(np.asarray(cstate1['norm_count'])),
        fallen=fallen_sum,standing=standing_sum,
        **(dict(self_contact_telemetry=self_telem,joint_limit_telemetry=joint_telem) if hf5_self_shadow_only else {}),
        optimizer_updates=0,normalizer_updates=0,
        traces=pop_traces)


def humanup_m1_stage1_hf5_summarize_unroll(telem,u_track,env_state_end,raw_adv,adv_norm,rollout_rew,
        unroll_idx,collect_wall_s,*,reset_fallen_rz,reset_fallen_hz,joints=None,mapped_self_pairs=None,
        open_start_8=None,open_sev25_start_8=None,standing_lanes_start=None,curriculum_target_standing_frac=None,
        geom_names=None):
    """Passive per-unroll reducer for continuous P1 Stage I PPO on admitted HF5.
    Computes:
      - Exact per-row conservation violation counts & exhaustive 6-cell control buckets
        (full20_ordinary, partial_ordinary, full20_emergency, partial_emergency,
         full20_tech, partial_tech, plus tech_invalid).
      - Standing exposure diagnostics (start/end lane counts, at-risk lanes, active transition frac,
        curriculum target standing share).
      - Window-local M/E/higher-lift milestones with explicit reference heights and true
        same-episode consecutive E-prefix clean vs severe co-occurrence (no mixed-lane masking).
      - Explicit M-hit vs non-M-hit and matched nonterminal severe vs clean advantage diagnostics.
      - Per-joint target-clamp & torque-saturation breakdown alongside joint-limit telemetry.
      - True per-event self-contact conservation (carry_in + opened == closed + censored_term + carry_out)
        separately from unique-lane OR metrics, plus honestly labelled peak-vs-endpoint witnesses.
    """
    import numpy as np
    def _np(x):return np.asarray(x)
    tech_any=bool(np.any(_np(telem['technical'])))
    row_viol_totals=({k:int(np.sum(_np(v))) for k,v in telem['hf5_row_violations'].items()}
                     if 'hf5_row_violations' in telem else {})
    hl={k:_np(v) for k,v in telem['hf5_lane'].items()}
    ut={k:_np(v) for k,v in u_track.items()}
    ms_end={k:_np(v) for k,v in env_state_end.info['m1_hf5_ms'].items()}
    raw_adv_np=np.asarray(raw_adv,dtype=np.float32)
    adv_norm_np=np.asarray(adv_norm,dtype=np.float32)
    rew_np=np.asarray(rollout_rew,dtype=np.float32)
    T,n_lanes=rew_np.shape
    pair_names=([f'{p[0]}__{p[1]}' for p in mapped_self_pairs]
        if mapped_self_pairs is not None and len(mapped_self_pairs)==8 else [f'pair_{i}' for i in range(8)])
    j_names=(list(joints) if joints is not None and len(joints)==23 else [f'joint_{i}' for i in range(23)])

    m_rz_thr=float(reset_fallen_rz)+HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA
    m_hz_thr=float(reset_fallen_hz)+HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA
    e_rz_thr=float(HUMANUP_M1_P2_EARLY_ROOT_Z);e_hz_thr=float(HUMANUP_M1_P2_EARLY_HEAD_Z)
    hl_rz_thr=0.15;hl_hz_thr=0.25
    pre_f=hl['pre_fallen'].astype(bool)
    done_a=hl['done'].astype(bool);fatal_a=hl['fatal'].astype(bool);tech_a=hl['tech_fault'].astype(bool)
    ord_a=hl['ord_rew_called'].astype(bool);rz_a=hl['root_z'];hz_a=hl['head_z'];up_a=hl['up']
    ep_s25_a=hl['ep_any_sev25_lane'].astype(bool)

    def _same_ep_dwell_split(hit_mask,dwell_req):
        """Scan same-episode consecutive runs (done breaks streak!) and classify each qualifying
        endpoint (cur >= dwell_req) by episode-prefix ep_any_sev25 at THAT qualified control.
        Never masks a lane that achieves a clean streak first and a contaminated streak later!
        """
        cur=np.zeros((n_lanes,),dtype=np.int32)
        best=np.zeros((n_lanes,),dtype=np.int32)
        any_l=np.zeros((n_lanes,),dtype=bool)
        clean_l=np.zeros((n_lanes,),dtype=bool)
        sev_l=np.zeros((n_lanes,),dtype=bool)
        for ti in range(T):
            cur=np.where(hit_mask[ti],cur+1,0)
            best=np.maximum(best,cur)
            q=(cur>=dwell_req)
            any_l|=q
            clean_l|=(q&(~ep_s25_a[ti]))
            sev_l|=(q&ep_s25_a[ti])
            # Explicit episode boundary reset for next step
            cur=np.where(done_a[ti],0,cur)
        return best,any_l,clean_l,sev_l

    valid_nf_f=pre_f&(~done_a)&(~fatal_a)&(~tech_a)&ord_a
    m_hit=valid_nf_f&(rz_a>=m_rz_thr)&(hz_a>=m_hz_thr)
    e_hit=valid_nf_f&(rz_a>=e_rz_thr)&(hz_a>=e_hz_thr)
    hl_hit=valid_nf_f&(rz_a>=hl_rz_thr)&(hz_a>=hl_hz_thr)
    m_dw,m_any_l,m_clean_l,m_sev_l=_same_ep_dwell_split(m_hit,3)
    e_dw,e_any_l,e_clean_l,e_sev_l=_same_ep_dwell_split(e_hit,3)
    hl_dw,hl_any_l,hl_clean_l,hl_sev_l=_same_ep_dwell_split(hl_hit,5)
    e_dw_all_n=int(np.sum(e_any_l));e_dw_clean_n=int(np.sum(e_clean_l))
    e_dw_sev_n=int(np.sum(e_sev_l));e_dw_both_n=int(np.sum(e_clean_l&e_sev_l))

    # M-hit vs non-M-hit (absolute milestone threshold, NOT velocity!) & severe-overlap vs clean advantages
    ws_d_mm=hl['ws_depth']*1000.
    f_val_m=pre_f&(~tech_a)
    f_mhit_m=m_hit
    f_nonm_m=valid_nf_f&(~m_hit)
    s25_ctrl_m=f_val_m&(ws_d_mm>25.0)
    cln_ctrl_m=f_val_m&(~ep_s25_a)&(ws_d_mm<=6.0)
    # Matched nonterminal subsets (excludes gross fatal -10 confounder)
    s25_nf_m=valid_nf_f&(ws_d_mm>25.0)
    cln_nf_m=valid_nf_f&(~ep_s25_a)&(ws_d_mm<=6.0)
    def _opt_mean(arr,mask):
        return (float(np.mean(arr[mask])) if bool(np.any(mask)) else None)
    adv_s25_r=_opt_mean(raw_adv_np,s25_ctrl_m);adv_cln_r=_opt_mean(raw_adv_np,cln_ctrl_m)
    adv_nf_s25_r=_opt_mean(raw_adv_np,s25_nf_m);adv_nf_cln_r=_opt_mean(raw_adv_np,cln_nf_m)
    adv_diag=dict(
        m_hit_definition='absolute_M_milestone_threshold_on_valid_nonterminal_controls_NOT_velocity',
        fallen_m_hit_ctrls=int(np.sum(f_mhit_m)),fallen_non_m_hit_ctrls=int(np.sum(f_nonm_m)),
        adv_raw_m_hit_mean=_opt_mean(raw_adv_np,f_mhit_m),adv_raw_non_m_hit_mean=_opt_mean(raw_adv_np,f_nonm_m),
        adv_norm_m_hit_mean=_opt_mean(adv_norm_np,f_mhit_m),adv_norm_non_m_hit_mean=_opt_mean(adv_norm_np,f_nonm_m),
        # Backward-compatible aliases (same absolute M-hit subsets, explicitly labelled above)
        fallen_moving_ctrls=int(np.sum(f_mhit_m)),fallen_still_ctrls=int(np.sum(f_nonm_m)),
        adv_raw_moving_mean=_opt_mean(raw_adv_np,f_mhit_m),adv_raw_still_mean=_opt_mean(raw_adv_np,f_nonm_m),
        adv_norm_moving_mean=_opt_mean(adv_norm_np,f_mhit_m),adv_norm_still_mean=_opt_mean(adv_norm_np,f_nonm_m),
        # All-finite severe (>25mm) vs clean (used by existing prospective monitor threshold)
        fallen_sev25_ctrls=int(np.sum(s25_ctrl_m)),fallen_clean_ctrls=int(np.sum(cln_ctrl_m)),
        adv_raw_sev25_mean=adv_s25_r,adv_raw_clean_mean=adv_cln_r,
        adv_raw_sev25_minus_clean=(float(adv_s25_r-adv_cln_r) if (adv_s25_r is not None and adv_cln_r is not None) else None),
        adv_norm_sev25_mean=_opt_mean(adv_norm_np,s25_ctrl_m),adv_norm_clean_mean=_opt_mean(adv_norm_np,cln_ctrl_m),
        # Matched valid-nonterminal severe vs clean (excludes gross fatal -10 rows)
        fallen_nf_sev25_ctrls=int(np.sum(s25_nf_m)),fallen_nf_clean_ctrls=int(np.sum(cln_nf_m)),
        adv_raw_nf_sev25_mean=adv_nf_s25_r,adv_raw_nf_clean_mean=adv_nf_cln_r,
        adv_raw_nf_sev25_minus_clean=(float(adv_nf_s25_r-adv_nf_cln_r) if (adv_nf_s25_r is not None and adv_nf_cln_r is not None) else None),
        adv_norm_nf_sev25_mean=_opt_mean(adv_norm_np,s25_nf_m),adv_norm_nf_clean_mean=_opt_mean(adv_norm_np,cln_nf_m))

    ev_cens_tot_8=np.zeros((8,),dtype=np.int64)
    ev_s25_cens_tot_8=np.zeros((8,),dtype=np.int64)
    strata={}
    for sname in ('fallen','standing'):
        st={k:(_np(v) if not isinstance(v,dict) else {kk:_np(vv) for kk,vv in v.items()}) for k,v in telem[sname].items()}
        if 'ev_censored_term_8' in st:
            ev_cens_tot_8+=np.rint(np.sum(st['ev_censored_term_8'],axis=0)).astype(np.int64)
        if 'ev_sev25_censored_term_8' in st:
            ev_s25_cens_tot_8+=np.rint(np.sum(st['ev_sev25_censored_term_8'],axis=0)).astype(np.int64)
        disp=int(round(float(np.sum(st['count']))));denom=max(disp,1)
        ord_c=int(round(float(np.sum(st['ordinary_reward_calls']))))
        emg_c=int(round(float(np.sum(st['emergency_penalty_calls']))))
        f20_c=int(round(float(np.sum(st['full20_count']))))
        par_c=int(round(float(np.sum(st['partial_count']))))
        f20_ord_c=int(round(float(np.sum(st['full20_ordinary'])))) if 'full20_ordinary' in st else ord_c
        par_ord_c=int(round(float(np.sum(st['partial_ordinary'])))) if 'partial_ordinary' in st else 0
        f20_emg_c=int(round(float(np.sum(st['full20_emergency'])))) if 'full20_emergency' in st else max(0,f20_c-ord_c)
        par_emg_c=int(round(float(np.sum(st['partial_emergency'])))) if 'partial_emergency' in st else par_c
        t_inv_c=int(round(float(np.sum(st['tech_invalid'])))) if 'tech_invalid' in st else 0
        f20_tech_c=int(round(float(np.sum(st['full20_tech'])))) if 'full20_tech' in st else max(0,f20_c-f20_ord_c-f20_emg_c)
        par_tech_c=int(round(float(np.sum(st['partial_tech'])))) if 'partial_tech' in st else max(0,par_c-par_ord_c-par_emg_c)
        done_c=int(round(float(np.sum(st['done']))))
        fat_c=int(round(float(np.sum(st['fatal']))))
        grs_c=int(round(float(np.sum(st['gross_fault']))))
        at_risk_m=ut['at_risk_fallen'] if sname=='fallen' else ut['at_risk_standing']
        grs_lane_m=ut['gross_fallen'] if sname=='fallen' else ut['gross_standing']
        n_at_risk=int(np.sum(at_risk_m));n_grs_l=int(np.sum(grs_lane_m))
        nf_c=max(float(np.sum(st['nf_count'])),1.)
        j_hrd_23=np.sum(st['j_hard_ctrl'],axis=0)
        j_str_23=np.sum(st['j_strict_ctrl'],axis=0)
        top_j=[dict(joint_index=int(ji),joint_name=j_names[int(ji)],hard_ctrl=int(round(float(j_hrd_23[ji]))),
                    strict_ctrl=int(round(float(j_str_23[ji]))),
                    restoring_ctrl=int(round(float(np.sum(st['j_restoring_ctrl'][:,ji])))),
                    wrong_sign_ctrl=int(round(float(np.sum(st['j_wrong_sign_ctrl'][:,ji])))),
                    max_exc_lo_rad=float(np.max(st['j_exc_lo_max'][:,ji])),
                    max_exc_hi_rad=float(np.max(st['j_exc_hi_max'][:,ji])))
               for ji in np.argsort(-j_hrd_23)[:5] if j_hrd_23[ji]>0 or j_str_23[ji]>0]
        tc_hits_23=(np.sum(st['target_clamp_joint_hits'],axis=0) if 'target_clamp_joint_hits' in st else np.zeros(23))
        tc_max_23=(np.max(st['target_clamp_joint_max'],axis=0) if 'target_clamp_joint_max' in st else np.zeros(23))
        tc_rates_23=(tc_hits_23/denom).tolist()
        top_tc=[dict(joint_index=int(ji),joint_name=j_names[int(ji)],
                     clamp_rate=float(tc_rates_23[ji]),max_clamp_excess_rad=float(tc_max_23[ji]))
                for ji in np.argsort(-tc_hits_23)[:5] if tc_hits_23[ji]>0]
        ts_hits_23=(np.sum(st['tau_sat_joint_hits'],axis=0) if 'tau_sat_joint_hits' in st else np.zeros(23))
        m2=pre_f if sname=='fallen' else (~pre_f)
        adv_s=raw_adv_np[m2]
        strata[sname]=dict(
            at_risk_unique_lanes=n_at_risk,
            gross_unique_lanes=n_grs_l,
            gross_rate_of_at_risk_lanes=float(n_grs_l/max(n_at_risk,1)),
            gross_share_of_fatal_controls=float(grs_c/max(fat_c,1)),
            gross_rate_per_control=float(grs_c/denom),
            dispatched=disp,actual_substeps=int(np.sum(st['substeps'])),
            full20=f20_c,partial=par_c,
            full20_ordinary=f20_ord_c,partial_ordinary=par_ord_c,
            full20_emergency=f20_emg_c,partial_emergency=par_emg_c,
            full20_tech=f20_tech_c,partial_tech=par_tech_c,
            tech_invalid=t_inv_c,
            **(dict(
                floor_res_tol_contacts=int(np.sum(st['floor_res_tol_contacts'],dtype=np.int64)),
                floor_res_tol_sep_contacts=int(np.sum(st['floor_res_tol_sep_contacts'],dtype=np.int64)),
                floor_res_tol_app_contacts=int(np.sum(st['floor_res_tol_app_contacts'],dtype=np.int64)),
                floor_res_tol_controls=int(np.sum(st['floor_res_tol_controls'],dtype=np.int64)),
                floor_res_tol_sep_controls=int(np.sum(st['floor_res_tol_sep_controls'],dtype=np.int64)),
                floor_res_tol_app_controls=int(np.sum(st['floor_res_tol_app_controls'],dtype=np.int64)),
                floor_res_tol_neg_max=float(np.max(st['floor_res_tol_neg_max'])),
                floor_res_tol_tau_max=float(np.max(st['floor_res_tol_tau_max'])),
                floor_res_tol_ratio_max=float(np.max(st['floor_res_tol_ratio_max'])))
               if 'floor_res_tol_contacts' in st else {}),
            ordinary_reward_calls=ord_c,emergency_penalty_calls=emg_c,
            done=done_c,fatal=fat_c,
            mean_done_ep_len=(float(np.sum(st['done_len_sum'])/done_c) if (done_c>0 and 'done_len_sum' in st) else None),
            max_ep_tick=(int(np.max(st['max_tick'])) if 'max_tick' in st else 0),
            source_fault=int(round(float(np.sum(st['source_fault'])))),
            gross_fault=grs_c,
            gross_ground=int(round(float(np.sum(st['gross_ground'])))),
            gross_self=int(round(float(np.sum(st['gross_self'])))),
            gross_joint=int(round(float(np.sum(st['gross_joint'])))),
            gross_root=int(round(float(np.sum(st['gross_root'])))),
            timeout=int(round(float(np.sum(st['timeout'])))),
            shadow_pen_3mm=int(round(float(np.sum(st['shadow_pen_3mm'])))),
            shadow_self_3mm=int(round(float(np.sum(st['shadow_self_3mm'])))),
            shadow_self_6mm=int(round(float(np.sum(st['shadow_self_6mm'])))),
            shadow_chatter=int(round(float(np.sum(st['shadow_chatter'])))),
            shadow_joint_strict=int(round(float(np.sum(st['joint_fault'])))),
            mean_root_z=float(np.sum(st['nf_root_z_sum'])/nf_c),
            max_root_z=float(np.max(st['nf_root_z_max'])),
            mean_head_z=float(np.sum(st['nf_head_z_sum'])/nf_c),
            max_head_z=float(np.max(st['nf_head_z_max'])),
            mean_up=float(np.sum(st['nf_up_sum'])/nf_c),
            max_up=float(np.max(st['nf_up_max'])),
            up_065_rate=(float(np.sum(st['nf_up_065_sum'])/nf_c) if 'nf_up_065_sum' in st else 0.),
            up_090_rate=(float(np.sum(st['nf_up_090_sum'])/nf_c) if 'nf_up_090_sum' in st else 0.),
            bilat_rate=float(np.sum(st['nf_bilat_sum'])/nf_c),
            single_foot_rate=float(np.sum(st['nf_single_foot_sum'])/nf_c),
            any_foot_rate=float(np.sum(st['nf_any_foot_sum'])/nf_c),
            other_ground_rate=float(np.sum(st['nf_other_c_sum'])/nf_c),
            max_bilat_dwell=int(np.max(st['max_bilat_dwell'])),
            raw_clip_rate=float(np.sum(st['raw_clip_sum'])/denom),
            tau_sat_rate=float(np.sum(st['tau_sat_sum'])/denom),
            tau_sat_per_joint_23=(ts_hits_23/denom).tolist(),
            target_clamp_any_rate=float(np.sum(st['target_clamp_any_sum'])/denom),
            target_clamp_any_rate_definition='fraction_of_controls_with_at_least_1_of_23_joints_clamped_NOT_all_joints',
            target_clamp_per_joint=dict(rate_per_joint_23=tc_rates_23,
                max_excess_rad_23=tc_max_23.tolist(),top5_clamped_joints=top_tc),
            work_abs_total_j=float(np.sum(st['work_abs_sum'])),
            rew_nonterm_mean=float(np.sum(st['rew_nonterm_sum'])/max(disp-done_c,1)),
            rew_emergency_total=float(np.sum(st['rew_emergency_sum'])),
            weighted_reward_24_mean={k:float(np.sum(v))/max(ord_c,1) for k,v in st['weighted_reward_terms'].items() if k in tr.HUMANUP_M1_WEIGHTS},
            **(dict(whole_body_reward_delta_mean={k:float(np.sum(st['weighted_reward_terms'][k]))/max(ord_c,1)
                    for k in HUMANUP_M1_HF5_WHOLE_BODY_TERMS}) if HUMANUP_M1_HF5_WHOLE_BODY_TERMS[0] in st['weighted_reward_terms'] else {}),
            **(dict(transfer_reward_delta_mean={k:float(np.sum(st['weighted_reward_terms'][k]))/max(ord_c,1)
                    for k in HUMANUP_M1_HF5_TRANSFER_TERMS})
                if HUMANUP_M1_HF5_TRANSFER_TERMS[0] in st['weighted_reward_terms'] else {}),
            **(dict(support_transfer={k:int(np.sum(st[k])) for k in
                    ('transfer_coordinated_count','transfer_support_count','transfer_bilateral_count')})
                if 'transfer_coordinated_count' in st else {}),
            **(dict(coord_height_delta_mean=float(np.sum(st['weighted_reward_terms'][HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0]]))/max(ord_c,1))
                if HUMANUP_M1_HF5_COORD_HEIGHT_TERMS[0] in st['weighted_reward_terms'] else {}),
            **(dict(loaded_lift_potential_delta_mean=float(np.sum(st['weighted_reward_terms'][HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS[0]]))/max(ord_c,1))
                if HUMANUP_M1_HF5_LOADED_LIFT_POTENTIAL_TERMS[0] in st['weighted_reward_terms'] else {}),
            **(dict(stage1_nosym_delta_mean=float(np.sum(st['weighted_reward_terms'][HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0]]))/max(ord_c,1))
                if HUMANUP_M1_HF5_STAGE1_NOSYM_TERMS[0] in st['weighted_reward_terms'] else {}),
            **(dict(stage1_liftoff_gate_delta_mean=float(np.sum(st['weighted_reward_terms'][HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0]]))/max(ord_c,1),
                    stage1_clean_pbrs_delta_mean=float(np.sum(st['weighted_reward_terms'][HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[1]]))/max(ord_c,1))
                if HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0] in st['weighted_reward_terms'] else {}),
            **(dict(stage2_track_delta_mean=float(np.sum(st['weighted_reward_terms'][HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0]]))/max(ord_c,1))
                if HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0] in st['weighted_reward_terms'] else {}),
            raw_reward_24_mean={k:float(np.sum(v))/max(ord_c,1) for k,v in st['raw_reward_terms'].items()},
            adv_raw_mean=(float(np.mean(adv_s)) if adv_s.size>0 else 0.),
            adv_raw_pos_frac=(float(np.mean(adv_s>0.)) if adv_s.size>0 else 0.),
            top_joints=top_j)
        if sname=='fallen':
            if (HUMANUP_M1_HF5_WHOLE_BODY_TERMS[0] in st['weighted_reward_terms']) or (HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0] in st['weighted_reward_terms']) or (HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0] in st['weighted_reward_terms']):
                inv=valid_nf_f&(rz_a>=.15)&(hz_a<=.05)&(up_a<=-.65)
                wb_slices=[('inverted',inv),('early_lift',e_hit),('higher_lift',hl_hit)]
                if (HUMANUP_M1_HF5_STAGE1_LIFTOFF_TERMS[0] in st['weighted_reward_terms']) or (HUMANUP_M1_HF5_STAGE2_TRACK_TERMS[0] in st['weighted_reward_terms']):
                    wb_slices+=[('sitting_up90',valid_nf_f&(rz_a<.22)&(up_a>=.90)),
                                ('forward_lean',valid_nf_f&(rz_a<.24)&(up_a>=.20)&(up_a<.80)),
                                ('upright_standing',valid_nf_f&(rz_a>=.65)&(up_a>=.90))]
                strata['fallen']['whole_body_learning_signal']={
                    k:dict(controls=int(np.sum(v)),reward_mean=_opt_mean(rew_np,v),
                           adv_raw_mean=_opt_mean(raw_adv_np,v),adv_norm_mean=_opt_mean(adv_norm_np,v))
                    for k,v in wb_slices}
            f_no_fat=ut['at_risk_fallen']&(~np.any(pre_f&fatal_a,axis=0))
            strata['fallen']['unroll_survive_all_steps_rate']=float(np.sum(f_no_fat)/max(n_at_risk,1))
            strata['fallen']['milestones']=dict(
                scope='unroll_window_local_no_blanket_reset',
                denominator_lanes=n_at_risk,
                reference_heights=dict(
                    reset_fallen_rz=float(reset_fallen_rz),reset_fallen_hz=float(reset_fallen_hz),
                    m_rz_thr=m_rz_thr,m_hz_thr=m_hz_thr,e_rz_thr=e_rz_thr,e_hz_thr=e_hz_thr,
                    higher_lift_rz_thr=hl_rz_thr,higher_lift_hz_thr=hl_hz_thr),
                m_any_lanes=int(np.sum(m_dw>=1)),m_dwell3_lanes=int(np.sum(m_any_l)),
                m_dwell3_prefix_clean_lanes=int(np.sum(m_clean_l)),
                m_dwell3_prefix_sev25_lanes=int(np.sum(m_sev_l)),
                m_dwell3_no_sev25_lanes=int(np.sum(m_clean_l)),
                e_any_lanes=int(np.sum(e_dw>=1)),e_dwell3_lanes=e_dw_all_n,
                e_dwell3_prefix_clean_lanes=e_dw_clean_n,
                e_dwell3_prefix_sev25_lanes=e_dw_sev_n,
                e_dwell3_both_clean_and_sev25_lanes=e_dw_both_n,
                e_dwell3_no_sev25_lanes=e_dw_clean_n,
                e_dwell3_with_sev25_lanes=e_dw_sev_n,
                e_dwell3_with_sev25_frac=float(e_dw_sev_n/max(e_dw_all_n,1)),
                e_cooccur_semantics='same_episode_prefix_ep_any_sev25_at_qualifying_dwell3_endpoint_NOT_future_hindsight',
                higher_lift_15_25_dwell5_lanes=int(np.sum(hl_any_l)),
                higher_lift_15_25_prefix_clean_lanes=int(np.sum(hl_clean_l)),
                higher_lift_15_25_prefix_sev25_lanes=int(np.sum(hl_sev_l)))

    # Per-event self-contact lifecycle: TRUE integer event conservation + SEPARATE unique-lane OR counts
    open_end=ms_end['ev_open'].astype(bool)
    open_s25_end=ms_end['ev_open_sev25'].astype(bool)
    open_nr_end=ms_end['ev_near_rsum_open'].astype(bool)
    open_in=(np.asarray(open_start_8,dtype=bool) if open_start_8 is not None else np.zeros((n_lanes,8),dtype=bool))
    open_s25_in=(np.asarray(open_sev25_start_8,dtype=bool) if open_sev25_start_8 is not None else np.zeros((n_lanes,8),dtype=bool))
    unres_s25_mat=ut['sev25_censored_term_8'].astype(bool)|open_s25_end
    unres_nr_mat=ut['near_rsum_censored_term_8'].astype(bool)|open_nr_end
    per_pair=[]
    ev_cons_all=True;s25_cons_all=True
    for pi in range(8):
        ci=int(np.sum(open_in[:,pi]));co=int(np.sum(open_end[:,pi]))
        op=int(np.sum(ut['ev_opened_8'][:,pi]));cl=int(np.sum(ut['ev_closed_8'][:,pi]))
        ct=int(ev_cens_tot_8[pi])
        cons_p=(ci+op==cl+ct+co);ev_cons_all=ev_cons_all and cons_p
        sci=int(np.sum(open_s25_in[:,pi]));sco=int(np.sum(open_s25_end[:,pi]))
        sop=int(np.sum(ut['ev_sev25_opened_8'][:,pi]));scl=int(np.sum(ut['ev_sev25_closed_8'][:,pi]))
        sct=int(ev_s25_cens_tot_8[pi])
        scons_p=(sci+sop==scl+sct+sco);s25_cons_all=s25_cons_all and scons_p
        per_pair.append(dict(
            pair_index=pi,pair_name=pair_names[pi],
            # True integer event conservation counts
            ev_open_carry_in=ci,ev_opened=op,ev_closed_3mm=cl,
            ev_censored_term_events=ct,ev_open_at_unroll_end=co,
            ev_conservation_exact=cons_p,
            ev_sev25_open_carry_in=sci,ev_sev25_opened=sop,ev_sev25_closed_3mm=scl,
            ev_sev25_censored_term_events=sct,ev_sev25_open_at_unroll_end=sco,
            ev_sev25_conservation_exact=scons_p,
            # Separate unique-lane OR counts (never conflated with integer event counts)
            lanes_sev25_any=int(np.sum(ut['sev25_any_8'][:,pi])),
            lanes_sev25_censored_term_unique=int(np.sum(ut['sev25_censored_term_8'][:,pi])),
            lanes_sev25_unresolved_term_or_end=int(np.sum(unres_s25_mat[:,pi])),
            ev_near_rsum_unresolved_lanes=int(np.sum(unres_nr_mat[:,pi])),
            max_depth_mm=float(np.max(ut['ev_peak_depth_8'][:,pi])*1000.) if n_lanes>0 else 0.,
            max_rsum_ratio=float(np.max(ut['ev_peak_rsum_ratio_8'][:,pi])) if n_lanes>0 else 0.))

    # Honestly labelled bounded witnesses: control-peak depth/normal vs endpoint dist/analytic/vn/event flags
    wits=[];seen_wl=set()
    def _add_wit(tag,ti,li):
        key=(int(ti),int(li))
        if key in seen_wl or len(wits)>=4:return
        seen_wl.add(key);pi=int(hl['ws_idx'][ti,li])
        wits.append(dict(
            tag=tag,unroll=int(unroll_idx),ctrl_in_unroll=int(ti),lane_id=int(li),
            stratum=('fallen' if bool(pre_f[ti,li]) else 'standing'),
            pair_index=pi,pair_name=pair_names[pi],
            witness_temporality='CONTROL_PEAK_VS_ENDPOINT_SAME_LANE_PAIR_CONTROL_NOT_SAME_1MS',
            witness_pair_selection_note='selected_from_per_control_worst_pair_not_global_all_pairs',
            control_peak_depth_mm=float(ws_d_mm[ti,li]),
            control_peak_rsum_ratio=float(hl['ws_rsum_ratio'][ti,li]),
            control_peak_normal_n=float(hl['ws_normal'][ti,li]),
            endpoint_solver_dist_m=float(hl['ws_dist'][ti,li]),
            endpoint_analytic_gap_m=float(hl['ws_analytic'][ti,li]),
            endpoint_includemargin_m=float(hl['ws_im'][ti,li]),
            endpoint_rel_vn_mps=float(hl['ws_rel_vn'][ti,li]),
            endpoint_ev_open=bool(hl['ws_ev_open'][ti,li]),
            endpoint_ev_open_sev25=bool(hl['ws_ev_open_sev25'][ti,li]),
            endpoint_ev_near_rsum=bool(hl['ws_ev_near_rsum'][ti,li]),
            endpoint_ev_dur_ms=int(hl['ws_ev_dur'][ti,li]),
            post_control_root_z=float(rz_a[ti,li]),
            post_control_head_z=float(hz_a[ti,li]),
            post_control_up=float(up_a[ti,li]),
            control_reward=float(rew_np[ti,li]),
            control_raw_adv=float(raw_adv_np[ti,li]),
            control_norm_adv=float(adv_norm_np[ti,li]),
            # Backward-compatible aliases (same control-peak values)
            depth_mm=float(ws_d_mm[ti,li]),rsum_ratio=float(hl['ws_rsum_ratio'][ti,li]),
            done=bool(done_a[ti,li]),geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY'))
    if ws_d_mm.size>0 and float(np.max(ws_d_mm))>0.:
        t0,l0=np.unravel_index(int(np.argmax(ws_d_mm)),ws_d_mm.shape);_add_wit('worst_depth_overall',t0,l0)
    rr_a=hl['ws_rsum_ratio']
    if rr_a.size>0 and float(np.max(rr_a))>0.:
        t1,l1=np.unravel_index(int(np.argmax(rr_a)),rr_a.shape);_add_wit('worst_rsum_ratio',t1,l1)
    nr_m=hl['ws_ev_near_rsum'].astype(bool)
    if np.any(nr_m):
        nr_sc=np.where(nr_m,raw_adv_np,-1e9)
        t2,l2=np.unravel_index(int(np.argmax(nr_sc)),nr_sc.shape);_add_wit('highest_adv_near_rsum_open_selected_pair',t2,l2)
    s25_e=e_hit&ep_s25_a
    if np.any(s25_e):
        se_sc=np.where(s25_e,ws_d_mm,-1.)
        t3,l3=np.unravel_index(int(np.argmax(se_sc)),se_sc.shape);_add_wit('e_lift_cooccur_sev25',t3,l3)

    self_event_monitor=dict(
        total_ev_open_carry_in=int(np.sum(open_in)),
        total_ev_opened=int(np.sum(ut['ev_opened_8'])),
        total_ev_closed_3mm=int(np.sum(ut['ev_closed_8'])),
        total_ev_censored_term_events=int(np.sum(ev_cens_tot_8)),
        total_ev_open_at_unroll_end=int(np.sum(open_end)),
        ev_conservation_exact=bool(ev_cons_all),
        total_ev_sev25_open_carry_in=int(np.sum(open_s25_in)),
        total_ev_sev25_opened=int(np.sum(ut['ev_sev25_opened_8'])),
        total_ev_sev25_closed_3mm=int(np.sum(ut['ev_sev25_closed_8'])),
        total_ev_sev25_censored_term_events=int(np.sum(ev_s25_cens_tot_8)),
        total_ev_sev25_open_at_unroll_end=int(np.sum(open_s25_end)),
        ev_sev25_conservation_exact=bool(s25_cons_all),
        lanes_sev25_any=int(np.sum(np.any(ut['sev25_any_8'],axis=1))),
        lanes_sev25_censored_term_unique=int(np.sum(np.any(ut['sev25_censored_term_8'],axis=1))),
        lanes_sev25_unresolved_term_or_end=int(np.sum(np.any(unres_s25_mat,axis=1))),
        lanes_near_rsum_unresolved_term_or_end=int(np.sum(np.any(unres_nr_mat,axis=1))),
        max_depth_mm=float(np.max(ut['ev_peak_depth_8'])*1000.) if n_lanes>0 else 0.,
        max_rsum_ratio=float(np.max(ut['ev_peak_rsum_ratio_8'])) if n_lanes>0 else 0.,
        geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY',
        window_carry_note='ev_open_at_unroll_end is pending carry-out across continuous unroll boundary, NOT permanent unresolved',
        per_pair=per_pair,
        time_aligned_witnesses=wits)

    total_disp=strata['fallen']['dispatched']+strata['standing']['dispatched']
    total_subs=strata['fallen']['actual_substeps']+strata['standing']['actual_substeps']
    end_idx_arr=env_state_end.info.get('m1_index')
    stand_end_n=(int(np.sum(np.asarray(end_idx_arr)==4)) if end_idx_arr is not None else int(np.sum(~pre_f[-1])))
    stand_start_n=(int(standing_lanes_start) if standing_lanes_start is not None else int(np.sum(~pre_f[0])))
    standing_exposure=dict(
        standing_lanes_start=stand_start_n,
        standing_lanes_end=stand_end_n,
        standing_at_risk_unique_lanes=int(strata['standing']['at_risk_unique_lanes']),
        standing_dispatched=int(strata['standing']['dispatched']),
        standing_active_transition_frac=float(strata['standing']['dispatched']/max(total_disp,1)),
        curriculum_target_standing_frac=(float(curriculum_target_standing_frac) if curriculum_target_standing_frac is not None else None),
        note='Target curriculum standing share applies ONLY at genuine episode reset; actual active transitions reflect survival-weighted stratum occupancy')
    frt_wits=[]
    if isinstance(telem.get('hf5_frt_buf'),dict) and 'valid' in telem['hf5_frt_buf']:
        fb={k:_np(v) for k,v in telem['hf5_frt_buf'].items()}
        def _gn(gid):
            gi=int(gid)
            if gi<0:return None
            return str(geom_names[gi]) if (geom_names is not None and gi<len(geom_names)) else f'geom_{gi}'
        for di,dlabel in ((0,'separating'),(1,'approaching')):
            for si in range(int(fb['valid'].shape[1])):
                if not bool(fb['valid'][di,si]):continue
                g0=int(fb['geom0'][di,si]);g1=int(fb['geom1'][di,si])
                frt_wits.append(dict(
                    direction=dlabel,slot=si,
                    global_ctrl=int(fb['global_ctrl'][di,si]),local_ctrl=int(fb['local_ctrl'][di,si]),
                    lane_id=int(fb['lane_id'][di,si]),
                    stratum=('fallen' if int(fb['m1_index'][di,si])<4 else 'standing'),
                    substep=int(fb['substep'][di,si]),contact_idx=int(fb['c_idx'][di,si]),
                    geom0=g0,geom1=g1,geom0_name=_gn(g0),geom1_name=_gn(g1),
                    efc_address=int(fb['efc_addr'][di,si]),efc_dim=int(fb['efc_dim'][di,si]),
                    row_idx=int(fb['row_idx'][di,si]),row_type=int(fb['row_type'][di,si]),
                    dist_m=float(fb['dist'][di,si]),includemargin_m=float(fb['margin'][di,si]),
                    rel_vn_mps=float(fb['rel_vn'][di,si]),row_mean_vn_mps=float(fb['row_mean_vn'][di,si]),
                    row_force_n=float(fb['row_force'][di,si]),row_aref=float(fb['row_aref'][di,si]),
                    row_r=float(fb['row_r'][di,si]),row_s=float(fb['row_s'][di,si]),
                    row_tau=float(fb['row_tau'][di,si]),
                    row_J=[float(x) for x in fb['row_J'][di,si].tolist()],
                    qacc=[float(x) for x in fb['qacc'][di,si].tolist()]))
    return dict(
        unroll=int(unroll_idx),
        dispatched_controls=int(total_disp),actual_substeps=int(total_subs),
        collect_wall_s=float(collect_wall_s),
        sps=float(total_disp/max(float(collect_wall_s),1e-6)),
        technical_fault=bool(tech_any),
        row_conservation_violations=row_viol_totals,
        action_clip_rate=float(np.mean(_np(telem['act_clip']))),
        torque_sat_rate=float(np.mean(_np(telem['tau_sat']))),
        standing_exposure=standing_exposure,
        fallen=strata['fallen'],standing=strata['standing'],
        advantage_diagnostics=adv_diag,
        self_event_monitor=self_event_monitor,
        **(dict(floor_residual_allowance_witnesses=frt_wits) if isinstance(telem.get('hf5_frt_buf'),dict) else {}))


HUMANUP_M1_TECH_ENV_BIT_NAMES=(
    (0,'nonfinite_state_or_contact'),(1,'unknown_active_contact'),(2,'external_force_nonzero'),
    (3,'actuator_force_excess'),(4,'command_torque_excess'),(5,'mapped_self_lf0_invalid'),
    (6,'floor_lf0_invalid'),(7,'other_pair_lf0_invalid'),(8,'action_obs_or_reward_nonfinite'),
    (9,'unmapped_deep_gap_gt3mm'))
HUMANUP_M1_TECH_COL_BIT_NAMES=(
    (0,'env_cat_a_tech_fault'),(1,'collector_nonfinite_step'),(2,'collector_clock_mismatch'),
    (3,'collector_witness_invalid_or_force_cap'),(4,'collector_row_conservation_breach'))
HUMANUP_M1_TECH_NF_BIT_NAMES=(
    (0,'qpos'),(1,'qvel'),(2,'qacc'),(3,'efc_force'),(4,'contact_dist'),(5,'root_speed'),
    (6,'mapped_self_gap'),(7,'force_or_ctrl'),(8,'ground_gap_or_body_net'),(9,'dynamics_terms'),
    (10,'action'),(11,'obs'),(12,'reward'))
HUMANUP_M1_TECH_BOUNDARY_CODES={
    0:'substep_or_none',1:'action_nonfinite_pre_substep',2:'obs_nonfinite_at_boundary',
    3:'reward_nonfinite_at_boundary',4:'obs_and_reward_nonfinite_at_boundary',5:'prior_physical_fault'}
HUMANUP_M1_TECH_CONTACT_CATS={0:'none',1:'floor',2:'mapped_self',3:'other'}
HUMANUP_M1_TECH_UDG_KINDS={0:'none',1:'floor_prim_15',2:'mapped_self_8'}


def humanup_m1_hf5_json_report_safe(report):
    """Losslessly label nonfinite scalar evidence in JSON; raw witness values remain in NPZ."""
    import numpy as np
    bad=[]
    def visit(v,path):
        if isinstance(v,np.generic):v=v.item()
        if isinstance(v,float) and not math.isfinite(v):
            bad.append(dict(path=path,kind=('NaN' if math.isnan(v) else '+Inf' if v>0 else '-Inf')))
            return None
        if isinstance(v,dict):return {k:visit(x,f'{path}.{k}' if path else str(k)) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [visit(x,f'{path}[{i}]') for i,x in enumerate(v)]
        return v
    safe=visit(report,'')
    if bad:safe['nonfinite_json_fields']=safe.get('nonfinite_json_fields',[])+bad
    return safe


def humanup_m1_build_tech_fault_report(telem,tech_buf,*,unroll_idx,global_ctrl_start,
        geom_names=None,joints=None,ground_prim_names=None,mapped_self_pairs=None,max_index_rows=256):
    """Build structured Cat A technical fault report & compact pre-reset witness arrays from
    existing collector outputs (ZERO re-integration, bounded memory, explicit missing flags).
    """
    import numpy as np
    def _decode(mask,table):
        m=int(mask);return [name for bit,name in table if m&(1<<bit)]
    def _gname(gid):
        gi=int(gid)
        if gi<0:return None
        if geom_names is not None and gi<len(geom_names):return str(geom_names[gi])
        return f'geom_{gi}'
    def _jname(jid):
        ji=int(jid)
        if ji<0:return None
        if joints is not None and ji<len(joints):return str(joints[ji])
        return f'joint_{ji}'

    hl={k:np.asarray(v) for k,v in telem.get('hf5_lane',{}).items()}
    row_viol={k:int(np.sum(np.asarray(v))) for k,v in telem.get('hf5_row_violations',{}).items()}
    tech_step_flags=np.asarray(telem.get('technical',[]),dtype=bool)
    offending_rows=[]
    total_offending=0
    if 'col_tech_bits' in hl and 'tech_cause_bits' in hl:
        ctb=hl['col_tech_bits'].astype(np.int32)
        etb=hl['tech_cause_bits'].astype(np.int32)
        fsub=(hl['first_tech_substep'].astype(np.int32) if 'first_tech_substep' in hl else np.zeros_like(ctb))
        pre_f=(hl['pre_fallen'].astype(bool) if 'pre_fallen' in hl else np.ones(ctb.shape,dtype=bool))
        subs=(hl['substeps'].astype(np.int32) if 'substeps' in hl else np.zeros_like(ctb))
        bad_mask=(ctb!=0)|(etb!=0)
        ts,ls=np.nonzero(bad_mask)
        total_offending=int(ts.shape[0])
        for ti,li in zip(ts[:max_index_rows],ls[:max_index_rows]):
            ti_i=int(ti);li_i=int(li)
            offending_rows.append(dict(
                global_ctrl=int(global_ctrl_start+ti_i),local_ctrl=ti_i,lane_id=li_i,
                stratum=('fallen' if bool(pre_f[ti_i,li_i]) else 'standing'),
                substeps=int(subs[ti_i,li_i]),first_tech_substep=int(fsub[ti_i,li_i]),
                env_accum_bits=int(etb[ti_i,li_i]),env_accum_causes=_decode(etb[ti_i,li_i],HUMANUP_M1_TECH_ENV_BIT_NAMES),
                col_tech_bits=int(ctb[ti_i,li_i]),col_tech_causes=_decode(ctb[ti_i,li_i],HUMANUP_M1_TECH_COL_BIT_NAMES)))

    detailed=[];wit_arrays={}
    buf_captured=0;buf_truncated=False
    if isinstance(tech_buf,dict) and 'count' in tech_buf:
        tb={k:np.asarray(v) for k,v in tech_buf.items()}
        buf_captured=int(tb['count'])
        valid_slots=[i for i in range(int(tb['valid'].shape[0])) if bool(tb['valid'][i])]
        buf_truncated=(total_offending>len(valid_slots))
        for si in valid_slots:
            g0=int(tb['c_geom0'][si]);g1=int(tb['c_geom1'][si])
            udg_k=int(tb['udg_kind'][si]);udg_i=int(tb['udg_idx'][si])
            udg_name=None
            if udg_k==1 and udg_i>=0:
                udg_name=(str(ground_prim_names[udg_i]) if (ground_prim_names is not None and udg_i<len(ground_prim_names)) else f'floor_prim_{udg_i}')
            elif udg_k==2 and udg_i>=0:
                udg_name=(f'{mapped_self_pairs[udg_i][0]}__{mapped_self_pairs[udg_i][1]}' if (mapped_self_pairs is not None and udg_i<len(mapped_self_pairs)) else f'mapped_self_{udg_i}')
            eb1=int(tb['env_first_bits'][si]);eb2=int(tb['env_accum_bits'][si]);cb=int(tb['col_tech_bits'][si])
            bc=int(tb['boundary_code'][si]);nfm=int(tb['nf_mask'][si])
            detailed.append(dict(
                witness_slot=si,
                global_ctrl=int(tb['global_ctrl'][si]),local_ctrl=int(tb['local_ctrl'][si]),
                lane_id=int(tb['lane_id'][si]),m1_index=int(tb['m1_index'][si]),
                stratum=('fallen' if int(tb['m1_index'][si])<4 else 'standing'),
                ep_tick=int(tb['ep_tick'][si]),substeps=int(tb['substeps'][si]),
                first_tech_substep=int(tb['first_tech_substep'][si]),
                boundary_code=bc,boundary_reason=HUMANUP_M1_TECH_BOUNDARY_CODES.get(bc,'unknown'),
                env_first_bits=eb1,env_first_causes=_decode(eb1,HUMANUP_M1_TECH_ENV_BIT_NAMES),
                env_accum_bits=eb2,env_accum_causes=_decode(eb2,HUMANUP_M1_TECH_ENV_BIT_NAMES),
                col_tech_bits=cb,col_tech_causes=_decode(cb,HUMANUP_M1_TECH_COL_BIT_NAMES),
                nonfinite_field_mask=nfm,nonfinite_fields=_decode(nfm,HUMANUP_M1_TECH_NF_BIT_NAMES),
                done=bool(tb['done'][si]),fatal=bool(tb['fatal'][si]),
                source_fault=bool(tb['source_fault'][si]),timeout=bool(tb['timeout'][si]),
                reward=float(tb['reward'][si]),end_time=float(tb['end_time'][si]),
                contact_witness=dict(
                    contact_idx=int(tb['c_idx'][si]),geom0=g0,geom1=g1,
                    geom0_name=_gname(g0),geom1_name=_gname(g1),
                    category=HUMANUP_M1_TECH_CONTACT_CATS.get(int(tb['c_cat'][si]),'unknown'),
                    lf0_cls=int(tb['c_lf0_cls'][si]),
                    dist_m=float(tb['c_dist'][si]),includemargin_m=float(tb['c_im'][si]),
                    normal_n=float(tb['c_normal'][si]),rel_vn_mps=float(tb['c_rel_vn'][si]),
                    row_mean_vn_mps=float(tb['c_row_mean_vn'][si]),
                    res_min=float(tb['c_res_min'][si]),res_max_abs=float(tb['c_res_max_abs'][si]),
                    efc_address=int(tb['c_efc_addr'][si]),efc_dim=int(tb['c_efc_dim'][si]),
                    efc_type=int(tb['c_efc_type'][si]),
                    active=bool(tb['c_active'][si]),loaded=bool(tb['c_loaded'][si]),
                    certified_sep=bool(tb['c_cert_sep'][si]),certified_app=bool(tb['c_cert_app'][si]),
                    row_ok=bool(tb['c_row_ok'][si]),overlap=bool(tb['c_overlap'][si]),
                    invalid=bool(tb['c_invalid'][si]),unknown_active=bool(tb['c_unknown'][si]),
                    **(dict(
                        row_idx=int(tb['c_row_idx'][si]),row_type=int(tb['c_row_type'][si]),
                        row_force_n=float(tb['c_row_force'][si]),row_aref=float(tb['c_row_aref'][si]),
                        row_r=float(tb['c_row_r'][si]),row_s=float(tb['c_row_s'][si]),
                        row_tau=float(tb['c_row_tau'][si])) if 'c_row_idx' in tb else {})),
                unmapped_deep_gap_witness=dict(
                    kind=HUMANUP_M1_TECH_UDG_KINDS.get(udg_k,'unknown'),
                    index=udg_i,name=udg_name,gap_m=float(tb['udg_gap'][si])),
                force_command_witness=dict(
                    force_joint=int(tb['frc_joint'][si]),force_joint_name=_jname(tb['frc_joint'][si]),
                    force_excess_nm=float(tb['frc_excess'][si]),
                    command_joint=int(tb['cmd_joint'][si]),command_joint_name=_jname(tb['cmd_joint'][si]),
                    command_excess_nm=float(tb['cmd_excess'][si]))))
            for ak in ('pre_qpos','pre_qvel','pre_ctrl','raw_action','clipped_action','target','torque','end_qpos','end_qvel','c_row_J','c_qacc'):
                if ak in tb:wit_arrays[f'w{si:02d}__{ak}']=np.asarray(tb[ak][si],dtype=np.float32)
        if valid_slots:
            wit_arrays['slot_global_ctrl']=np.asarray([int(tb['global_ctrl'][i]) for i in valid_slots],dtype=np.int32)
            wit_arrays['slot_local_ctrl']=np.asarray([int(tb['local_ctrl'][i]) for i in valid_slots],dtype=np.int32)
            wit_arrays['slot_lane_id']=np.asarray([int(tb['lane_id'][i]) for i in valid_slots],dtype=np.int32)
            wit_arrays['slot_first_substep']=np.asarray([int(tb['first_tech_substep'][i]) for i in valid_slots],dtype=np.int32)
            wit_arrays['slot_env_first_bits']=np.asarray([int(tb['env_first_bits'][i]) for i in valid_slots],dtype=np.int32)
            wit_arrays['slot_env_accum_bits']=np.asarray([int(tb['env_accum_bits'][i]) for i in valid_slots],dtype=np.int32)
            wit_arrays['slot_col_tech_bits']=np.asarray([int(tb['col_tech_bits'][i]) for i in valid_slots],dtype=np.int32)
            # Preserve exact raw scalar contact/fault evidence even when JSON must use null.
            for k in ('reward','end_time','c_dist','c_im','c_normal','c_rel_vn','c_row_mean_vn',
                      'c_res_min','c_res_max_abs','udg_gap','frc_excess','cmd_excess'):
                wit_arrays['slot_'+k]=tb[k][valid_slots].copy()
    report=dict(
        schema='IARL_HUMANUP_M1_STAGE1_HF5_TECH_FAULT_REPORT_1',
        unroll=int(unroll_idx),
        global_ctrl_start=int(global_ctrl_start),
        any_collector_technical_flag=bool(np.any(tech_step_flags)),
        technical_control_indices=[int(i) for i in np.nonzero(tech_step_flags)[0].tolist()],
        row_conservation_violations=row_viol,
        total_offending_rows=int(total_offending),
        offending_rows_truncated=bool(total_offending>len(offending_rows)),
        offending_rows_summary=offending_rows,
        detailed_witness_count=len(detailed),
        detailed_witness_buffer_count=int(buf_captured),
        detailed_witnesses_truncated=bool(buf_truncated),
        captured_before_autoreset=True,
        reintegrated=False,
        detailed_witnesses=detailed)
    return humanup_m1_hf5_json_report_safe(report),wit_arrays


# ==============================================================================
# P2-HANDOFF-EVAL: Unified 29-DoF Closed-Loop Recovery + Locomotion Supervisor
# Zero-SGD matched benchmark comparing Arm A (V1_TERRAIN) vs Arm B (PROGRESSIVE_R10)
# paired with frozen HumanUP Stage II BEST_U622 History actor (terrain_recovery.py UNCHANGED).
# ==============================================================================
HUMANUP_M1_S2_HANDOFF_MODE_LOCO=0
HUMANUP_M1_S2_HANDOFF_MODE_REC=1
HUMANUP_M1_S2_HANDOFF_MODE_BLEND=2
HUMANUP_M1_S2_HANDOFF_MODE_RAMP=3
HUMANUP_M1_S2_HANDOFF_MODE_SETTLE=4
HUMANUP_M1_S2_HANDOFF_WRIST_KP=20.0
HUMANUP_M1_S2_HANDOFF_WRIST_KD=1.0
HUMANUP_M1_S2_HANDOFF_DEFAULTS=dict(
    fall_up_threshold=0.45,
    fall_root_z_m=0.42,
    fall_dwell_controls=2,
    abort_up_threshold=0.55,
    abort_root_z_m=0.48,
    handoff_root_z_m=0.725,
    handoff_up_threshold=0.930,
    handoff_total_foot_bw=0.50,
    handoff_each_foot_bw=0.08,
    handoff_each_foot_min_hits=2,
    handoff_max_other_bw=0.01,
    handoff_max_lin_speed_mps=0.80,
    handoff_max_ang_speed_radps=1.50,
    handoff_window_controls=8,
    blend_controls=25,
    blend_gait_release_alpha=0.35,
    settle_min_controls=25,
    settle_max_controls=60,
    settle_max_waist_pitch_rad=0.175,
    settle_min_root_z_m=0.72,
    settle_min_up_threshold=0.96,
    settle_max_lin_speed_mps=0.25,
    ramp_controls=35,
    wrist_kp=HUMANUP_M1_S2_HANDOFF_WRIST_KP,
    wrist_kd=HUMANUP_M1_S2_HANDOFF_WRIST_KD)


def humanup_m1_s2_handoff_cosine_alpha(xp,blend_tick,blend_controls=25):
    """Exact C^1 cosine weight alpha(k) in [0, 1] with zero endpoint slope at k=0 and k=K."""
    k=xp.clip(xp.asarray(blend_tick,xp.float32),0.,float(blend_controls))
    denom=xp.maximum(xp.asarray(float(blend_controls),xp.float32),1.)
    return (.5*(1.-xp.cos(math.pi*k/denom))).astype(xp.float32)


def humanup_m1_s2_handoff_blended_torque(xp,*,alpha,q_29,qd_29,rec_target_23,loco_target_29,
        ids_23,wrists_6,kp_rec_23,kd_rec_23,cap_rec_23,kp_loco_29,kd_loco_29,cap_loco_29,
        wrist_kp=HUMANUP_M1_S2_HANDOFF_WRIST_KP,wrist_kd=HUMANUP_M1_S2_HANDOFF_WRIST_KD):
    """Substep-exact 29-DoF torque unification across RECOVERY, C^1 BLEND, and LOCOMOTION:
      - Recovery torque: exact HumanUP PD + isolated cap on 23 active joints; damped neutral q=0 on 6 wrists.
      - Locomotion torque: exact G1Env position-actuator PD + force cap on all 29 joints.
      - Blend torque: (1 - alpha) * tau_rec_29 + alpha * tau_loco_29, clamped to physical 29-DoF force envelope.
    Guarantees zero torque discontinuity at k=0 even when waist_pitch = -29 deg @ -40 Nm."""
    q=xp.asarray(q_29,xp.float32);qd=xp.asarray(qd_29,xp.float32)
    ids=xp.asarray(ids_23,xp.int32);wr=xp.asarray(wrists_6,xp.int32)
    a=xp.clip(xp.asarray(alpha,xp.float32),0.,1.)
    if q.shape[-1]!=29 or qd.shape[-1]!=29 or ids.shape!=(23,) or wr.shape!=(6,):
        raise ValueError('M1_S2_HANDOFF_TORQUE_ABI')
    q_m1=q[...,ids];qd_m1=qd[...,ids]
    raw_rec_23=kp_rec_23*(rec_target_23-q_m1)-kd_rec_23*qd_m1
    tau_rec_23=xp.clip(raw_rec_23,-cap_rec_23,cap_rec_23)
    q_wr=q[...,wr];qd_wr=qd[...,wr]
    cap_wr=cap_loco_29[wr]
    tau_wr_6=xp.clip(-xp.asarray(wrist_kp,xp.float32)*q_wr-xp.asarray(wrist_kd,xp.float32)*qd_wr,-cap_wr,cap_wr)
    proj_23=(xp.arange(29,dtype=xp.int32)[:,None]==ids[None,:]).astype(xp.float32)
    proj_6=(xp.arange(29,dtype=xp.int32)[:,None]==wr[None,:]).astype(xp.float32)
    tau_rec_29=tau_rec_23@proj_23.T+tau_wr_6@proj_6.T
    raw_loco_29=kp_loco_29*(loco_target_29-q)-kd_loco_29*qd
    tau_loco_29=xp.clip(raw_loco_29,-cap_loco_29,cap_loco_29)
    while a.ndim<tau_rec_29.ndim:
        a=a[...,None]
    tau_blend=xp.clip((1.-a)*tau_rec_29+a*tau_loco_29,-cap_loco_29,cap_loco_29)
    return tau_blend.astype(xp.float32),tau_rec_29.astype(xp.float32),tau_loco_29.astype(xp.float32)


def humanup_m1_s2_handoff_warm_last_act(xp,q_ref_29,default_pose_29,action_scale=.5):
    """Map actual/target 29-DoF joint angles into bounded [-1, 1] locomotion last_act coordinates
    during RECOVERY so obs['state'][70:99] has zero cold-start derivative jump at BLEND entry."""
    scale=xp.maximum(xp.asarray(action_scale,xp.float32),1e-6)
    return xp.clip((xp.asarray(q_ref_29,xp.float32)-xp.asarray(default_pose_29,xp.float32))/scale,-1.,1.).astype(xp.float32)


def humanup_m1_s2_handoff_loco_target(xp,raw_loco_action_29,default_pose_29,jnt_range_29,ctrl_range_29,
        height,up,*,arm,recovery_assist_active,action_scale=.5):
    """Exact locomotion target mapping for Arm A (V1_TERRAIN nominal) vs Arm B (PROGRESSIVE_R10 crouch-aware):
      - Arm A ('V1_TERRAIN' / 'M37'): nominal default_pose + 0.5 * tanh_action, bounded to physical ctrl/joint envelope.
      - Arm B ('PROGRESSIVE_R10'): exact progressive_target (1.25 rad recovery authority tapering smoothly to
        0.5 rad nominal as height->0.65m and up->0.90) during BLEND/RAMP, then bounded 0.5 nominal once walking."""
    act=xp.clip(xp.asarray(raw_loco_action_29,xp.float32),-1.,1.)
    qdef=xp.asarray(default_pose_29,xp.float32)
    jlim=xp.asarray(jnt_range_29,xp.float32);clim=xp.asarray(ctrl_range_29,xp.float32)
    lo=xp.maximum(jlim[:,0],clim[:,0]);hi=xp.minimum(jlim[:,1],clim[:,1])
    if arm in ('V1_TERRAIN','M37'):
        return xp.clip(qdef+act*xp.asarray(action_scale,xp.float32),lo,hi).astype(xp.float32)
    if arm=='PROGRESSIVE_R10':
        h_a=xp.asarray(height,xp.float32);u_a=xp.asarray(up,xp.float32)
        m_a=xp.asarray(recovery_assist_active,bool)
        while h_a.ndim<act.ndim:h_a=h_a[...,None]
        while u_a.ndim<act.ndim:u_a=u_a[...,None]
        while m_a.ndim<act.ndim:m_a=m_a[...,None]
        prog=tr.progressive_target(xp,qdef,act,jlim,clim,h_a,u_a,m_a)
        nom=tr.progressive_target(xp,qdef,act,jlim,clim,
            xp.asarray(.65,xp.float32),xp.asarray(.90,xp.float32),xp.asarray(True))
        return xp.where(m_a,prog,nom).astype(xp.float32)
    raise ValueError(f'M1_S2_HANDOFF_UNKNOWN_LOCO_ARM:{arm}')


def humanup_m1_s2_handoff_supervisor_init(xp,n_lanes,*,start_in_recovery,cfg=None):
    """Initialize batched 100% proprioceptive 4-phase supervisor state:
      mode 0 = LOCOMOTION, 1 = RECOVERY (BEST_U622 History), 2 = TRANSITION_BLEND (C^1 torque), 3 = COMMAND_RAMP."""
    c=dict(HUMANUP_M1_S2_HANDOFF_DEFAULTS if cfg is None else {**HUMANUP_M1_S2_HANDOFF_DEFAULTS,**cfg})
    W=int(c['handoff_window_controls'])
    rec_b=xp.broadcast_to(xp.asarray(start_in_recovery,bool),(n_lanes,))
    mode=xp.where(rec_b,HUMANUP_M1_S2_HANDOFF_MODE_REC,HUMANUP_M1_S2_HANDOFF_MODE_LOCO).astype(xp.int32)
    zi=xp.zeros((n_lanes,),xp.int32);zb=xp.zeros((n_lanes,),bool)
    return dict(
        mode=mode,
        mode_tick=zi,
        rec_tick=zi,
        fall_streak=zi,
        qual_buf=xp.zeros((n_lanes,W),bool),
        left_buf=xp.zeros((n_lanes,W),bool),
        right_buf=xp.zeros((n_lanes,W),bool),
        seen_recovery=rec_b.copy() if hasattr(rec_b,'copy') else rec_b,
        handoff_count=zi,
        relapse_count=zi,
        fall_trigger_count=zi,
        ever_blend=zb,
        ever_loco_post_rec=zb)


def humanup_m1_s2_handoff_supervisor_step(xp,sup,*,root_z,up,left_load_bw,right_load_bw,other_load_bw,
        nonfoot_active,lin_speed,ang_speed,goal_cmd,active_mask,waist_pitch_rad=None,cfg=None):
    """Advance 100% proprioceptive 5-phase supervisor by one 50 Hz control step:
      1) LOCO -> REC on sustained fall (up < 0.45 or root_z < 0.42 for >= 2 controls).
      2) REC -> BLEND when trailing W=8 controls satisfy upright calm total-foot support
         (rz >= 0.725 m, up >= 0.930 matching S-curve -29 deg pelvis tilt, v <= 0.80 m/s)
         AND both feet bear >= 0.08 BW at least 2/8 controls.
      3) BLEND (25 controls, cmd=[0,0,0], alpha: 0->1, gait clock live from alpha>=0.35)
         -> STAND_SETTLE (alpha=1, cmd=[0,0,0], 25..60 controls so V1_TERRAIN absorbs the
            -29->0 deg waist_pitch unbending wave and centers feet under CoM before walking)
         -> RAMP (35 controls, alpha=1, cmd: 0->goal) -> LOCO.
      4) BLEND/SETTLE/RAMP -> REC immediate abort fuse if up < 0.55 or root_z < 0.48."""
    c=dict(HUMANUP_M1_S2_HANDOFF_DEFAULTS if cfg is None else {**HUMANUP_M1_S2_HANDOFF_DEFAULTS,**cfg})
    W=int(c['handoff_window_controls']);Kb=int(c['blend_controls']);Kr=int(c['ramp_controls'])
    Ks_min=int(c['settle_min_controls']);Ks_max=int(c['settle_max_controls'])
    act=xp.asarray(active_mask,bool)
    mode=sup['mode'];mtick=sup['mode_tick'];rtick=sup['rec_tick']
    rz=xp.asarray(root_z,xp.float32);up_v=xp.asarray(up,xp.float32)
    ll=xp.asarray(left_load_bw,xp.float32);rl=xp.asarray(right_load_bw,xp.float32)
    ol=xp.asarray(other_load_bw,xp.float32);nf=xp.asarray(nonfoot_active,bool)
    v_s=xp.asarray(lin_speed,xp.float32);w_s=xp.asarray(ang_speed,xp.float32)
    wp_abs=(xp.zeros_like(rz) if waist_pitch_rad is None else xp.abs(xp.asarray(waist_pitch_rad,xp.float32)))
    gcmd=xp.asarray(goal_cmd,xp.float32)

    fall_cond=(up_v<float(c['fall_up_threshold']))|(rz<float(c['fall_root_z_m']))
    f_streak=xp.where(mode==HUMANUP_M1_S2_HANDOFF_MODE_LOCO,
                      xp.where(fall_cond,sup['fall_streak']+1,0),0).astype(xp.int32)
    trig_fall=act&(mode==HUMANUP_M1_S2_HANDOFF_MODE_LOCO)&(f_streak>=int(c['fall_dwell_controls']))

    abort_cond=(up_v<float(c['abort_up_threshold']))|(rz<float(c['abort_root_z_m']))
    in_trans=((mode==HUMANUP_M1_S2_HANDOFF_MODE_BLEND)
              |(mode==HUMANUP_M1_S2_HANDOFF_MODE_SETTLE)
              |(mode==HUMANUP_M1_S2_HANDOFF_MODE_RAMP))
    trig_abort=act&in_trans&abort_cond

    in_rec=(mode==HUMANUP_M1_S2_HANDOFF_MODE_REC)
    qual_now=(in_rec&(rz>=float(c['handoff_root_z_m']))&(up_v>=float(c['handoff_up_threshold']))
              &((ll+rl)>=float(c['handoff_total_foot_bw']))
              &(ol<=float(c['handoff_max_other_bw']))&(~nf)
              &(v_s<=float(c['handoff_max_lin_speed_mps']))
              &(w_s<=float(c['handoff_max_ang_speed_radps'])))
    l_hit=in_rec&(ll>=float(c['handoff_each_foot_bw']))
    r_hit=in_rec&(rl>=float(c['handoff_each_foot_bw']))
    q_buf=xp.where(in_rec[:,None],xp.concatenate([sup['qual_buf'][:,1:],qual_now[:,None]],axis=1),
                   xp.zeros_like(sup['qual_buf']))
    l_buf=xp.where(in_rec[:,None],xp.concatenate([sup['left_buf'][:,1:],l_hit[:,None]],axis=1),
                   xp.zeros_like(sup['left_buf']))
    r_buf=xp.where(in_rec[:,None],xp.concatenate([sup['right_buf'][:,1:],r_hit[:,None]],axis=1),
                   xp.zeros_like(sup['right_buf']))
    min_hits=int(c['handoff_each_foot_min_hits'])
    trig_handoff=(act&in_rec&(rtick+1>=W)&xp.all(q_buf,axis=1)
                  &(xp.sum(l_buf.astype(xp.int32),axis=1)>=min_hits)
                  &(xp.sum(r_buf.astype(xp.int32),axis=1)>=min_hits))

    next_mtick=mtick+1
    done_blend=act&(mode==HUMANUP_M1_S2_HANDOFF_MODE_BLEND)&(~trig_abort)&(next_mtick>=Kb)
    settle_calm=((wp_abs<=float(c['settle_max_waist_pitch_rad']))
                 &(rz>=float(c['settle_min_root_z_m']))
                 &(up_v>=float(c['settle_min_up_threshold']))
                 &(v_s<=float(c['settle_max_lin_speed_mps'])))
    done_settle=(act&(mode==HUMANUP_M1_S2_HANDOFF_MODE_SETTLE)&(~trig_abort)
                 &(((next_mtick>=Ks_min)&settle_calm)|(next_mtick>=Ks_max)))
    done_ramp=act&(mode==HUMANUP_M1_S2_HANDOFF_MODE_RAMP)&(~trig_abort)&(next_mtick>=Kr)

    enter_rec=trig_fall|trig_abort
    relapsed=enter_rec&sup['ever_blend']

    n_mode=xp.where(~act,mode,
        xp.where(enter_rec,HUMANUP_M1_S2_HANDOFF_MODE_REC,
        xp.where(trig_handoff,HUMANUP_M1_S2_HANDOFF_MODE_BLEND,
        xp.where(done_blend,(HUMANUP_M1_S2_HANDOFF_MODE_SETTLE if Ks_max>0 else HUMANUP_M1_S2_HANDOFF_MODE_RAMP),
        xp.where(done_settle,HUMANUP_M1_S2_HANDOFF_MODE_RAMP,
        xp.where(done_ramp,HUMANUP_M1_S2_HANDOFF_MODE_LOCO,mode)))))).astype(xp.int32)
    changed=(n_mode!=mode)&act
    n_mtick=xp.where(~act,mtick,xp.where(changed,0,next_mtick)).astype(xp.int32)
    n_rtick=xp.where(~act,rtick,
        xp.where(enter_rec,0,
        xp.where(n_mode==HUMANUP_M1_S2_HANDOFF_MODE_REC,rtick+1,0))).astype(xp.int32)
    clear_buf=enter_rec|trig_handoff|(n_mode!=HUMANUP_M1_S2_HANDOFF_MODE_REC)
    q_buf=xp.where(clear_buf[:,None],xp.zeros_like(q_buf),q_buf)
    l_buf=xp.where(clear_buf[:,None],xp.zeros_like(l_buf),l_buf)
    r_buf=xp.where(clear_buf[:,None],xp.zeros_like(r_buf),r_buf)

    seen_rec=sup['seen_recovery']|(n_mode==HUMANUP_M1_S2_HANDOFF_MODE_REC)
    ever_blend=sup['ever_blend']|trig_handoff
    ever_loco=sup['ever_loco_post_rec']|(seen_rec&(n_mode==HUMANUP_M1_S2_HANDOFF_MODE_LOCO))

    # Compute effective torque-blend alpha and effective command for the NEXT control step:
    # - In REC: alpha = 0, cmd = [0, 0, 0]
    # - In BLEND (tick k in 0..Kb-1): alpha = cosine((k+1)/Kb), cmd = [0, 0, 0]
    # - In SETTLE (tick k in 0..Ks-1): alpha = 1, cmd = [0, 0, 0] (in-place posture settling!)
    # - In RAMP (tick k in 0..Kr-1): alpha = 1, cmd = ((k+1)/Kr) * goal_cmd
    # - In LOCO: alpha = 1, cmd = goal_cmd
    alpha_blend=humanup_m1_s2_handoff_cosine_alpha(xp,n_mtick+1,Kb)
    alpha=xp.where(n_mode==HUMANUP_M1_S2_HANDOFF_MODE_REC,0.,
          xp.where(n_mode==HUMANUP_M1_S2_HANDOFF_MODE_BLEND,alpha_blend,1.)).astype(xp.float32)
    ramp_frac=xp.clip((n_mtick.astype(xp.float32)+1.)/float(max(1,Kr)),0.,1.)[:,None]
    z_cmd=xp.zeros_like(gcmd)
    zero_cmd_mode=((n_mode==HUMANUP_M1_S2_HANDOFF_MODE_REC)
                   |(n_mode==HUMANUP_M1_S2_HANDOFF_MODE_BLEND)
                   |(n_mode==HUMANUP_M1_S2_HANDOFF_MODE_SETTLE))
    eff_cmd=xp.where(zero_cmd_mode[:,None],z_cmd,
            xp.where((n_mode==HUMANUP_M1_S2_HANDOFF_MODE_RAMP)[:,None],ramp_frac*gcmd,gcmd)).astype(xp.float32)

    next_sup=dict(
        mode=n_mode,
        mode_tick=n_mtick,
        rec_tick=n_rtick,
        fall_streak=xp.where(enter_rec,0,f_streak).astype(xp.int32),
        qual_buf=q_buf,
        left_buf=l_buf,
        right_buf=r_buf,
        seen_recovery=seen_rec,
        handoff_count=(sup['handoff_count']+trig_handoff.astype(xp.int32)).astype(xp.int32),
        relapse_count=(sup['relapse_count']+relapsed.astype(xp.int32)).astype(xp.int32),
        fall_trigger_count=(sup['fall_trigger_count']+enter_rec.astype(xp.int32)).astype(xp.int32),
        ever_blend=ever_blend,
        ever_loco_post_rec=ever_loco)
    events=dict(
        enter_rec=enter_rec,
        trig_fall=trig_fall,
        trig_abort=trig_abort,
        trig_handoff=trig_handoff,
        done_blend=done_blend,
        done_settle=done_settle,
        done_ramp=done_ramp,
        relapsed=relapsed,
        alpha=alpha,
        effective_cmd=eff_cmd)
    return next_sup,events


def humanup_m1_compile_unified_29dof_handoff_model(mj,source_spec,*,include_wrist_hand_floor=False):
    """Compile an isolated in-memory 29-DoF G1 MuJoCo model (terrain_recovery.py UNTOUCHED)
    that unifies:
      (1) All 29 G1 joints (nq=36, nv=35, nu=29, njnt=30), all original sites & sensors
          required by G1JoystickFlatTerrain _get_obs (103D state, 216D privileged_state),
          plus the symmetric right_hip_roll range correction and HumanUP head/foot sites;
      (2) Direct motor torque actuators (gear=1, biastype=NONE) bounded to G1 force limits
          so the 1 ms substep loop drives exact HumanUP 23-DoF PD + firm neutral wrists
          in RECOVERY, exact G1Env position-actuator PD in LOCOMOTION, and C^1 cosine
          torque blend during TRANSITION_BLEND;
      (3) Exact HF5 ('hf5_self_margin') 15 floor capsule pairs + 97 non-adjacent self-contact
          pairs (including 8 mapped cross-side foot/shin pairs with margin=3mm, gap=2mm ->
          includemargin=1mm) at sim_dt = 0.001 s (20 substeps = 50 Hz). By default
          include_wrist_hand_floor=False so forearm floor push-off uses the exact 15 HF5
          capsules trained in Stage I/II without alien hand-geom lever-arm perturbation."""
    import xml.etree.ElementTree as ET
    import numpy as np
    from scipy.spatial.transform import Rotation
    from mujoco_playground import locomotion
    from mujoco_playground._src.locomotion.g1 import base as g1_base

    cfg=locomotion.get_default_config('G1JoystickFlatTerrain')
    cfg.push_config.enable=False
    base_env=locomotion.load('G1JoystickFlatTerrain',config=cfg)
    orig=base_env.mj_model
    need((orig.nq,orig.nv,orig.nu,orig.njnt)==(36,35,29,30) and abs(float(base_env.dt)-.02)<1e-9,
         'M1_S2_HANDOFF_BASE_ENV_ABI')

    joint_names=[mj.mj_id2name(orig,mj.mjtObj.mjOBJ_JOINT,j) for j in range(1,30)]
    need(np.array_equal(orig.actuator_trnid[:,0],np.arange(1,30))
         and np.array_equal(orig.jnt_qposadr[1:],np.arange(7,36))
         and np.array_equal(orig.jnt_dofadr[1:],np.arange(6,35)),'M1_S2_HANDOFF_JOINT_ORDER')
    ids_23=np.array([joint_names.index(n) for n in tr.HUMANUP_JOINTS],dtype=np.int32)
    wrists_6=np.array([joint_names.index(n) for n in tr.HUMANUP_WRISTS],dtype=np.int32)
    need(len(set(ids_23.tolist())|set(wrists_6.tolist()))==29,'M1_S2_HANDOFF_JOINT_PARTITION')

    # Extract exact G1Env position-PD gains & physical force caps BEFORE converting XML actuators to motor!
    kp_loco_29=np.asarray(orig.actuator_gainprm[:,0],dtype=np.float32).copy()
    kd_loco_29=np.asarray(-orig.actuator_biasprm[:,2],dtype=np.float32).copy()
    need(np.allclose(orig.actuator_biasprm[:,1],-kp_loco_29,atol=1e-6,rtol=0)
         and np.all(kp_loco_29>0.) and np.all(kd_loco_29>=0.),'M1_S2_HANDOFF_LOCO_PD_ABI')
    cap_loco_29=np.minimum(-orig.jnt_actfrcrange[1:,0],orig.jnt_actfrcrange[1:,1]).astype(np.float32)
    need(np.all(cap_loco_29>0.),'M1_S2_HANDOFF_LOCO_CAPS')

    jnt_range_29=np.asarray(orig.jnt_range[1:],dtype=np.float32).copy()
    ctrl_range_29=np.asarray(orig.actuator_ctrlrange,dtype=np.float32).copy()
    # Apply the standard right_hip_roll symmetric reflection (matching redesign_hip_roll_model)
    l_hr=joint_names.index('left_hip_roll_joint');r_hr=joint_names.index('right_hip_roll_joint')
    jnt_range_29[r_hr]=-jnt_range_29[l_hr,::-1]
    ctrl_range_29[r_hr]=-ctrl_range_29[l_hr,::-1]

    mech=source_spec['source_mechanical']
    comp_rows={r['name']:r for r in source_spec['mechanical_comparison']['joints']}
    hard_23=np.array([[mech['joints'][n]['limit'][k] for k in ('lower','upper')] for n in tr.HUMANUP_JOINTS],dtype=np.float32)
    lim_23=np.stack((np.maximum.reduce([jnt_range_29[ids_23,0],ctrl_range_29[ids_23,0],hard_23[:,0]]),
                     np.minimum.reduce([jnt_range_29[ids_23,1],ctrl_range_29[ids_23,1],hard_23[:,1]])),axis=1)
    jnt_range_29[ids_23]=lim_23
    kp_rec_23=np.array([float(comp_rows[n]['source_kp']) for n in tr.HUMANUP_JOINTS],dtype=np.float32)
    kd_rec_23=np.array([float(comp_rows[n]['source_kd']) for n in tr.HUMANUP_JOINTS],dtype=np.float32)
    cap_rec_23=np.array([float(comp_rows[n]['proposed_isolated_cap_nm']) for n in tr.HUMANUP_JOINTS],dtype=np.float32)
    need(np.all(cap_rec_23>0.) and np.all(cap_rec_23<=cap_loco_29[ids_23]+1e-5),'M1_S2_HANDOFF_REC_CAPS')

    scene_path=Path(base_env.xml_path)
    assets=dict(g1_base.get_assets())
    scene_raw=scene_path.read_bytes()
    robot_raw=assets['g1_mjx_feetonly.xml']
    tree=ET.fromstring(robot_raw)
    scene=ET.fromstring(scene_raw)

    def fmt(x):return ' '.join(format(float(v),'.17g') for v in np.ravel(x))
    def vec(attrs,key,default):return np.array(list(map(float,attrs.get(key,default).split())))
    def rot(attrs):return Rotation.from_euler('xyz',vec(attrs,'rpy','0 0 0')).as_matrix()
    def quat(R):
        q=Rotation.from_matrix(R).as_quat()
        return np.r_[q[3],q[:3]]
    def compose(parent,p,R):return parent[0]+parent[1]@p,parent[1]@R

    identity=(np.zeros(3),np.eye(3));source_frames={'pelvis':identity};target_frames={}
    pending=dict(mech['joints'])
    while pending:
        before=len(pending)
        for name,j in list(pending.items()):
            if j['parent'] in source_frames:
                source_frames[j['child']]=compose(source_frames[j['parent']],vec(j['origin'],'xyz','0 0 0'),rot(j['origin']))
                del pending[name]
        need(len(pending)<before,'M1_S2_HANDOFF_SOURCE_TREE')

    pelvis_node=tree.find(".//body[@name='pelvis']")
    need(pelvis_node is not None,'M1_S2_HANDOFF_PELVIS')
    bodies={};parents={}
    def walk(node,parent):
        nm=node.get('name');need(nm and nm not in bodies,'M1_S2_HANDOFF_BODY')
        p=vec(node.attrib,'pos','0 0 0');q=vec(node.attrib,'quat','1 0 0 0')
        R=Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
        target_frames[nm]=identity if parent is None else compose(target_frames[parent],p,R)
        bodies[nm]=node;parents[nm]=parent
        for child in node.findall('body'):walk(child,nm)
    walk(pelvis_node,None)
    def map_frame(body,p,R):
        sp,sr=source_frames[body];tp,tr_m=target_frames[body]
        return tr_m.T@(sp+sr@p-tp),tr_m.T@sr@R

    _,prof=tr.humanup_m1_resolve_hf_profile(True,'hf5_self_margin')
    # Update all 29 hinge joint ranges, force limits, and HF5 joint solreflimit (keeping all 6 wrists active hinges!)
    for idx29,jname in enumerate(joint_names):
        jnodes=[x for x in tree.iter('joint') if x.get('name')==jname]
        need(len(jnodes)==1,'M1_S2_HANDOFF_XML_JOINT:'+jname)
        jn=jnodes[0]
        jn.set('range',fmt(jnt_range_29[idx29]))
        jn.set('actuatorfrcrange',fmt([-cap_loco_29[idx29],cap_loco_29[idx29]]))
        jn.set('actuatorfrclimited','true')
        if jname==tr.HUMANUP_M1_STAGE1_HF3_WAIST_JOINT:
            jn.set('solreflimit',fmt(prof['waist_pitch_solreflimit']))
            if float(prof['waist_pitch_margin_rad'])>0.:
                jn.set('margin',fmt([prof['waist_pitch_margin_rad']]))
        else:
            jn.set('solreflimit',fmt(tr.HUMANUP_M1_STAGE1_HF_JOINT_SOLREF))

    contact_sec=tree.find('contact');actuator_sec=tree.find('actuator')
    need(contact_sec is not None and actuator_sec is not None,'M1_S2_HANDOFF_XML_SECTIONS')
    for item in list(contact_sec):contact_sec.remove(item)
    for item in list(actuator_sec):actuator_sec.remove(item)
    for idx29,jname in enumerate(joint_names):
        bound=fmt([-cap_loco_29[idx29],cap_loco_29[idx29]])
        ET.SubElement(actuator_sec,'motor',name=jname,joint=jname,gear='1',
                      ctrllimited='true',ctrlrange=bound,forcelimited='true',forcerange=bound)

    floor_node=scene.find(".//geom[@name='floor']");need(floor_node is not None,'M1_S2_HANDOFF_FLOOR')
    floor_node.set('contype','0');floor_node.set('conaffinity','0')
    for g in tree.iter('geom'):
        g.set('contype','0');g.set('conaffinity','0')

    foot_set=set(tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS)
    primitives=[]
    for body,cols in mech['active_collision'].items():
        for i,c in enumerate(cols):
            radius=float(c['parameters']['radius']);half=float(c['parameters']['length'])/2.
            p,R=map_frame(body,vec(c['origin'],'xyz','0 0 0'),rot(c['origin']))
            gname='m1_'+body+'_'+str(i)
            ET.SubElement(bodies[body],'geom',name=gname,type='capsule',pos=fmt(p),quat=fmt(quat(R)),
                size=fmt([radius,half]),mass='0',contype='0',conaffinity='0',condim='3',group='3')
            pair_kw=dict(name='m1_floor_'+gname,geom1=gname,geom2='floor',
                         condim='3',friction='1 1',margin='0',gap='0')
            if gname in foot_set:
                pair_kw['solref']=fmt(prof['foot_floor_solref'])
            elif gname in tr.HUMANUP_M1_STAGE1_HF4_UPPER_PRIMS:
                pair_kw['solref']=fmt(prof['upper_floor_solref'])
            else:
                pair_kw['solref']=fmt(tr.HUMANUP_M1_STAGE1_HF_FLOOR_SOLREF)
            ET.SubElement(contact_sec,'pair',**pair_kw)
            primitives.append(dict(name=gname,body=body,radius_m=radius,cylinder_half_length_m=half,
                target_local_pos=p.tolist(),target_local_quat=quat(R).tolist()))
    need(len(primitives)==15,'M1_S2_HANDOFF_PRIM_COUNT')

    # Optional hand-floor pairs (disabled by default in P2-v2 to preserve exact 15-capsule HF5 forearm push-off geometry)
    wrist_hand_floor_pairs=[]
    if include_wrist_hand_floor:
        for hgeom in ('left_hand_collision','right_hand_collision'):
            if any(g.get('name')==hgeom for g in tree.iter('geom')):
                pname='m1_floor_'+hgeom
                ET.SubElement(contact_sec,'pair',name=pname,geom1=hgeom,geom2='floor',
                              condim='3',friction='1 1',margin='0',gap='0',
                              solref=fmt(tr.HUMANUP_M1_STAGE1_HF_FLOOR_SOLREF))
                wrist_hand_floor_pairs.append(hgeom)

    mapped_self_set={frozenset((ga,gb)) for _,_,_,eps in tr.HUMANUP_M1_STAGE1_HF_MAPPED_SELF_SPEC for ga,gb in eps}
    self_pairs=[];mapped_self_names=[]
    for i,a in enumerate(primitives):
        for b in primitives[i+1:]:
            ba,bb=a['body'],b['body']
            if ba==bb or parents[ba]==bb or parents[bb]==ba:continue
            sname='m1_self_'+str(len(self_pairs))
            if frozenset((a['name'],b['name'])) in mapped_self_set:
                mg_s=fmt([prof['mapped_self_margin_m']]);gp_s=fmt([prof['mapped_self_gap_m']])
                mapped_self_names.append([a['name'],b['name']])
            else:
                mg_s='0';gp_s='0'
            ET.SubElement(contact_sec,'pair',name=sname,geom1=a['name'],geom2=b['name'],
                          condim='3',friction='1 1',margin=mg_s,gap=gp_s)
            self_pairs.append([a['name'],b['name']])
    need(len(self_pairs)==97 and len(mapped_self_names)==8,'M1_S2_HANDOFF_SELF_PAIRS')

    hf=source_spec['head_frame']
    hp=vec(hf['joint_origin'],'xyz','0 0 0');hR=rot(hf['joint_origin'])
    hcom=hp+hR@vec(hf['inertial_origin'],'xyz','0 0 0')
    for sname,xyz in (('m1_head_origin',hp),('m1_head_com',hcom)):
        q_loc,_=map_frame('torso_link',xyz,np.eye(3))
        ET.SubElement(bodies['torso_link'],'site',name=sname,pos=fmt(q_loc),size='.005')
    for side in ('left','right'):
        bname=side+'_ankle_roll_link';p_f,R_f=map_frame(bname,np.zeros(3),np.eye(3))
        ET.SubElement(bodies[bname],'site',name='m1_'+side+'_foot_frame',pos=fmt(p_f),quat=fmt(quat(R_f)),size='.005')

    robot_xml=ET.tostring(tree,encoding='utf-8')
    scene_xml=ET.tostring(scene,encoding='utf-8')
    assets['g1_mjx_feetonly.xml']=robot_xml
    m=mj.MjModel.from_xml_string(scene_xml.decode(),assets=assets)
    m.opt.timestep=float(tr.HUMANUP_M1_PHYSICS_DT)  # 0.001s x 20 substeps = 0.02s (50 Hz)
    m.jnt_range[1:]=jnt_range_29
    m.vis.global_.offwidth=orig.vis.global_.offwidth
    m.vis.global_.offheight=orig.vis.global_.offheight

    need((m.nq,m.nv,m.nu,m.njnt,m.nbody,m.nsensor,m.nsensordata)==
         (36,35,29,30,orig.nbody,orig.nsensor,orig.nsensordata),'M1_S2_HANDOFF_COMPILED_DIMS')
    for k in ('body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat','body_parentid',
              'dof_armature','dof_damping','dof_frictionloss','qpos0'):
        need(np.array_equal(getattr(m,k),getattr(orig,k)),'M1_S2_HANDOFF_INVARIANT_'+k)

    # Verify all mandatory G1Joystick sensors survived intact
    sensor_adr={}
    for sname in ('gyro_pelvis','local_linvel_pelvis','upvector_torso','accelerometer_pelvis','global_angvel_pelvis'):
        sid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_SENSOR,sname)
        need(sid>=0,'M1_S2_HANDOFF_SENSOR:'+sname)
        sensor_adr[sname]=(int(m.sensor_adr[sid]),int(m.sensor_dim[sid]))

    default_pose_29=np.asarray(base_env._default_pose,dtype=np.float32).copy()
    foot_vel_adr=np.asarray(base_env._foot_linvel_sensor_adr,dtype=np.int32).copy()
    need(default_pose_29.shape==(29,) and foot_vel_adr.shape==(2,3),'M1_S2_HANDOFF_DEFAULT_POSE_ABI')

    floor_id=int(m.geom('floor').id)
    ground_15=np.array([int(m.geom(p['name']).id) for p in primitives],dtype=np.int32)
    hand_ground=np.array([int(m.geom(g).id) for g in wrist_hand_floor_pairs],dtype=np.int32)
    all_ground_ids=np.concatenate([ground_15,hand_ground]) if len(hand_ground) else ground_15
    foot_prim_ids=np.array([int(m.geom(fn).id) for fn in tr.HUMANUP_M1_STAGE1_HF3_FOOT_PRIMS],dtype=np.int32)
    left_foot_prims=np.array([int(m.geom('m1_left_ankle_roll_link_0').id),int(m.geom('m1_left_ankle_roll_link_1').id)],dtype=np.int32)
    right_foot_prims=np.array([int(m.geom('m1_right_ankle_roll_link_0').id),int(m.geom('m1_right_ankle_roll_link_1').id)],dtype=np.int32)
    mapped_self_ids=np.array([sorted([int(m.geom(a).id),int(m.geom(b).id)]) for a,b in mapped_self_names],dtype=np.int32)
    foot_bodies=[int(m.body('left_ankle_roll_link').id),int(m.body('right_ankle_roll_link').id)]
    head_sites=[int(m.site('m1_head_origin').id),int(m.site('m1_head_com').id)]
    foot_sites=[int(m.site('m1_left_foot_frame').id),int(m.site('m1_right_foot_frame').id)]
    pelvis_imu_site=int(m.site('imu_in_pelvis').id)
    pelvis_body=int(m.body('pelvis').id)
    bw=float(np.sum(m.body_mass)*abs(float(m.opt.gravity[2])))

    binding=dict(
        schema='IARL_HUMANUP_M1_S2_UNIFIED_29DOF_HANDOFF_MODEL_1',
        sim_dt=float(m.opt.timestep),
        decimation=int(tr.HUMANUP_M1_DECIMATION),
        control_dt=float(tr.HUMANUP_M1_CONTROL_DT),
        nq=int(m.nq),nv=int(m.nv),nu=int(m.nu),njnt=int(m.njnt),nbody=int(m.nbody),npair=int(m.npair),
        joint_names=joint_names,
        ids_23=ids_23.tolist(),
        wrists_6=wrists_6.tolist(),
        default_pose_29=default_pose_29.tolist(),
        m1_default_23=list(tr.HUMANUP_M1_DEFAULT),
        jnt_range_29=jnt_range_29.tolist(),
        ctrl_range_29=ctrl_range_29.tolist(),
        limits_23=lim_23.tolist(),
        kp_rec_23=kp_rec_23.tolist(),
        kd_rec_23=kd_rec_23.tolist(),
        cap_rec_23=cap_rec_23.tolist(),
        kp_loco_29=kp_loco_29.tolist(),
        kd_loco_29=kd_loco_29.tolist(),
        cap_loco_29=cap_loco_29.tolist(),
        floor_id=floor_id,
        ground_15_ids=ground_15.tolist(),
        all_ground_ids=all_ground_ids.tolist(),
        wrist_hand_floor_geoms=wrist_hand_floor_pairs,
        foot_prim_ids=foot_prim_ids.tolist(),
        left_foot_prims=left_foot_prims.tolist(),
        right_foot_prims=right_foot_prims.tolist(),
        mapped_self_ids=mapped_self_ids.tolist(),
        mapped_self_pairs=mapped_self_names,
        self_pairs=self_pairs,
        primitives=primitives,
        foot_bodies=foot_bodies,
        head_sites=head_sites,
        foot_sites=foot_sites,
        pelvis_imu_site=pelvis_imu_site,
        pelvis_body=pelvis_body,
        sensor_adr=sensor_adr,
        foot_linvel_sensor_adr=foot_vel_adr.tolist(),
        phase_dt_default=float(2.*math.pi*float(tr.HUMANUP_M1_CONTROL_DT)*float(cfg.gait_freq)) if hasattr(cfg,'gait_freq') else float(2.*math.pi*.02*1.5),
        action_scale=float(cfg.action_scale),
        bodyweight_n=bw,
        robot_xml_sha256=sha(robot_xml),
        scene_xml_sha256=sha(scene_xml))
    binding['model_sha256']=sha(canonical(binding))
    return m,binding,base_env


def humanup_m1_embed_23_bank_to_29(np,bank_23,ids_23,wrists_6,default_pose_29):
    """Losslessly embed the 5-slot 23-DoF teacher_reset_bank (qpos 30, qvel 29, ctrl 23)
    into the unified 29-DoF G1 state space (qpos 36, qvel 35) with wrists at neutral q=0, qd=0."""
    qb=np.asarray(bank_23['qpos'],dtype=np.float32)
    vb=np.asarray(bank_23['qvel'],dtype=np.float32)
    ids=np.asarray(ids_23,dtype=np.int32);wr=np.asarray(wrists_6,dtype=np.int32)
    qdef=np.asarray(default_pose_29,dtype=np.float32)
    need(qb.shape==(5,30) and vb.shape==(5,29) and ids.shape==(23,) and wr.shape==(6,),'M1_S2_EMBED_BANK_ABI')
    q29=np.zeros((5,36),dtype=np.float32)
    v29=np.zeros((5,35),dtype=np.float32)
    q29[:,:7]=qb[:,:7]
    q29[:,7+ids]=qb[:,7:]
    q29[:,7+wr]=qdef[wr]  # neutral 0.0 for all 6 wrists in G1 default_pose
    v29[:,:6]=vb[:,:6]
    v29[:,6+ids]=vb[:,6:]
    v29[:,6+wr]=0.0
    return dict(qpos=q29,qvel=v29)


def humanup_m1_build_multipose_fallen_batch_29(mj,np,model,binding,bank_29,*,n_poses=17,seed=20261226):
    """Construct n_poses deterministic, physically clearance-audited 29-DoF initial fallen poses
    from the authenticated supine reset bank:
      - Pose 0: exact canonical supine slot 0 (yaw=0 deg, zero joint perturbation) — baseline witness;
      - Poses 1..n_poses-1: 360-deg compass yaw rotations + bounded roll/pitch tilt (+-6 deg) +
        bounded limb joint perturbations (+-0.14 rad within joint limits), statically audited via
        CPU mj_forward against the 15 HF5 floor capsules with LF0-style minimal upward root-Z-only
        clearance repair if any perturbed limb capsule dips below -2.0 mm."""
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(int(seed))
    q0=np.asarray(bank_29['qpos'][0],dtype=np.float64).copy()
    v0=np.asarray(bank_29['qvel'][0],dtype=np.float64).copy()
    jlim=np.asarray(binding['jnt_range_29'],dtype=np.float64)
    ids_23=np.asarray(binding['ids_23'],dtype=np.int32)
    wrists_6=np.asarray(binding['wrists_6'],dtype=np.int32)
    ground_15=np.asarray(binding['ground_15_ids'],dtype=np.int32)
    floor_id=int(binding['floor_id'])
    floor_z=float(model.geom_pos[floor_id,2])

    base_R=Rotation.from_quat(np.r_[q0[4:7],q0[3]]).as_matrix()
    q_out=np.zeros((int(n_poses),36),dtype=np.float32)
    v_out=np.zeros((int(n_poses),35),dtype=np.float32)
    pose_meta=[]
    d=mj.MjData(model)

    for idx in range(int(n_poses)):
        qp=q0.copy();qv=v0.copy()
        if idx==0:
            yaw_deg=0.0;d_roll_deg=0.0;d_pitch_deg=0.0;j_max_delta=0.0
        else:
            yaw_deg=float(((idx-1)*360.0/max(1,int(n_poses)-1))%360.0)
            d_roll_deg=float(rng.uniform(-6.0,6.0))
            d_pitch_deg=float(rng.uniform(-5.0,5.0))
            R_yaw=Rotation.from_euler('z',yaw_deg,degrees=True).as_matrix()
            R_tilt=Rotation.from_euler('xy',[d_roll_deg,d_pitch_deg],degrees=True).as_matrix()
            R_new=R_yaw@base_R@R_tilt
            q_xyzw=Rotation.from_matrix(R_new).as_quat()
            qp[3:7]=np.r_[q_xyzw[3],q_xyzw[:3]]
            # Rotate initial linear velocity into new world yaw; keep body angular & joint velocities gentle
            qv[:3]=R_yaw@v0[:3]
            dq_23=rng.uniform(-0.14,0.14,size=(23,))
            # Keep waist roll/pitch perturbation smaller (+-0.06 rad) to avoid starting on joint limit stops
            dq_23[12:15]*=0.45
            q29=qp[7:].copy()
            margin=0.03
            lo_safe=np.minimum(jlim[ids_23,0]+margin,0.5*(jlim[ids_23,0]+jlim[ids_23,1]))
            hi_safe=np.maximum(jlim[ids_23,1]-margin,0.5*(jlim[ids_23,0]+jlim[ids_23,1]))
            q29[ids_23]=np.clip(q29[ids_23]+dq_23,lo_safe,hi_safe)
            q29[wrists_6]=0.0
            j_max_delta=float(np.max(np.abs(q29[ids_23]-q0[7+ids_23])))
            qp[7:]=q29

        # Static CPU FK floor-clearance audit on the 15 HF5 capsules (0 dynamics steps)
        d.qpos[:]=qp;d.qvel[:]=qv;d.ctrl[:]=0.0
        mj.mj_forward(model,d)
        gaps=tr.humanup_m1_analytic_capsule_plane_gap(
            np,d.geom_xpos[ground_15],d.geom_xmat[ground_15],model.geom_size[ground_15],floor_z)
        min_gap=float(np.min(gaps))
        dz=0.0
        if min_gap<-0.0020:
            dz=float(-0.0015-min_gap)
            need(dz<=0.250,'M1_S2_MULTIPOSE_EXCESSIVE_Z_SHIFT')
            qp[2]+=dz
            d.qpos[:]=qp
            mj.mj_forward(model,d)
            gaps=tr.humanup_m1_analytic_capsule_plane_gap(
                np,d.geom_xpos[ground_15],d.geom_xmat[ground_15],model.geom_size[ground_15],floor_z)
            min_gap=float(np.min(gaps))
        elif min_gap>0.015:
            # If upward limb perturbation lifted entire body >15mm into mid-air, lower gently to 4mm clearance
            dz=float(0.004-min_gap)
            qp[2]+=dz
            d.qpos[:]=qp
            mj.mj_forward(model,d)
            gaps=tr.humanup_m1_analytic_capsule_plane_gap(
                np,d.geom_xpos[ground_15],d.geom_xmat[ground_15],model.geom_size[ground_15],floor_z)
            min_gap=float(np.min(gaps))
        need(min_gap>=-0.0025,'M1_S2_MULTIPOSE_CLEARANCE_POSTCHECK_FAIL')
        q_out[idx]=qp.astype(np.float32)
        v_out[idx]=qv.astype(np.float32)
        pose_meta.append(dict(
            pose_index=idx,
            canonical_baseline=(idx==0),
            yaw_deg=round(yaw_deg,2),
            delta_roll_deg=round(d_roll_deg,2),
            delta_pitch_deg=round(d_pitch_deg,2),
            max_joint_perturbation_rad=round(j_max_delta,4),
            root_z_shift_m=round(dz,5),
            audited_min_ground_gap_mm=round(1000.0*min_gap,3)))
    return q_out,v_out,pose_meta


def humanup_m1_s2_handoff_route_prone_specialist(xp,prev_use_prone,*,enter_rec,in_rec,grav_x,
        has_prone_specialist=True,threshold=HUMANUP_M1_S2_HANDOFF_PRONE_GRAV_X_THRESHOLD):
    """Latching Dual-Specialist IMU Router (100% proprioceptive pelvis IMU grav_x):
      - When entering RECOVERY (t=0 start_in_recovery OR supervisor enter_rec=trig_fall|trig_abort),
        routes to Prone-Recovery Specialist iff has_prone_specialist and grav_x > threshold (+0.15),
        otherwise routes to frozen BEST_U622 Supine/Side Specialist (grav_x <= +0.15).
      - Remains latched throughout the entire active get-up attempt (and subsequent BLEND tail) so
        rolling through grav_x = 0.15 mid-getup NEVER causes policy/normalizer chattering; clears
        once out of REC/BLEND."""
    en=xp.asarray(has_prone_specialist,bool)
    gx=xp.asarray(grav_x,xp.float32)
    ent=xp.asarray(enter_rec,bool)
    keep=xp.asarray(in_rec,bool)
    prev=xp.asarray(prev_use_prone,bool)
    pick_new=en&(gx>float(threshold))
    return xp.where(ent,pick_new,xp.where(keep,prev&en,xp.zeros_like(prev,dtype=bool)))


def humanup_m1_s2_handoff_closed_loop_rollout(jax,jp,mjx,model,binding,*,
        rec_params,rec_norm_mean,rec_norm_var,loco_policy_fn,arm_name,
        init_qpos_b,init_qvel_b,start_in_recovery_b,is_det_b,goal_cmd_b,
        horizon,rng_key,push_tick=None,push_delta_xy_b=None,push_schedule=None,sup_cfg=None,
        ground_gross_m=.008,enforce_training_speed_abort=False,
        prone_rec_params=None,prone_rec_norm_mean=None,prone_rec_norm_var=None,
        prone_grav_x_threshold=HUMANUP_M1_S2_HANDOFF_PRONE_GRAV_X_THRESHOLD):
    """Batched 50 Hz (20 x 1 ms substeps) closed-loop unified 29-DoF MJX scan for a single
    locomotion arm ('V1_TERRAIN' or 'PROGRESSIVE_R10') paired with frozen BEST_U622 History actor.
    Zero SGD, zero AutoReset, exact same-state physics/contact/supervisor telemetry."""
    from mujoco_playground._src import mjx_env
    n_lanes=int(init_qpos_b.shape[0])
    decim=int(binding['decimation'])
    dt_ctrl=float(binding['control_dt'])
    mm=mjx.put_model(model)

    ids_23=jp.asarray(binding['ids_23'],jp.int32)
    wrists_6=jp.asarray(binding['wrists_6'],jp.int32)
    qdef_29=jp.asarray(binding['default_pose_29'],jp.float32)
    m1_def_29=jp.zeros((29,),jp.float32).at[ids_23].set(jp.asarray(binding['m1_default_23'],jp.float32))
    jlim_29=jp.asarray(binding['jnt_range_29'],jp.float32)
    clim_29=jp.asarray(binding['ctrl_range_29'],jp.float32)
    kp_rec_23=jp.asarray(binding['kp_rec_23'],jp.float32)
    kd_rec_23=jp.asarray(binding['kd_rec_23'],jp.float32)
    cap_rec_23=jp.asarray(binding['cap_rec_23'],jp.float32)
    kp_loco_29=jp.asarray(binding['kp_loco_29'],jp.float32)
    kd_loco_29=jp.asarray(binding['kd_loco_29'],jp.float32)
    cap_loco_29=jp.asarray(binding['cap_loco_29'],jp.float32)
    act_scale=float(binding['action_scale'])

    floor_id=int(binding['floor_id'])
    ground_15=jp.asarray(binding['ground_15_ids'],jp.int32)
    all_ground=jp.asarray(binding['all_ground_ids'],jp.int32)
    l_foot_prims=jp.asarray(binding['left_foot_prims'],jp.int32)
    r_foot_prims=jp.asarray(binding['right_foot_prims'],jp.int32)
    foot_prims=jp.asarray(binding['foot_prim_ids'],jp.int32)
    mapped_self=jp.asarray(binding['mapped_self_ids'],jp.int32)
    pelvis_imu_site=int(binding['pelvis_imu_site'])
    pelvis_body=int(binding['pelvis_body'])
    head_com_site=int(binding['head_sites'][1])
    bw=jp.asarray(float(binding['bodyweight_n']),jp.float32)
    root_ids=jp.asarray(model.body_rootid,jp.int32)
    geom_bodies=jp.asarray(model.geom_bodyid,jp.int32)

    s_adr=binding['sensor_adr']
    adr_gyro,dim_gyro=s_adr['gyro_pelvis']
    adr_linv,dim_linv=s_adr['local_linvel_pelvis']
    adr_acc,dim_acc=s_adr['accelerometer_pelvis']
    adr_gang,dim_gang=s_adr['global_angvel_pelvis']
    foot_vel_adr=jp.asarray(binding['foot_linvel_sensor_adr'],jp.int32)

    nm_rec=jp.asarray(rec_norm_mean,jp.float32)
    nv_rec=jp.asarray(rec_norm_var,jp.float32)
    has_prone_spec=(prone_rec_params is not None and prone_rec_norm_mean is not None and prone_rec_norm_var is not None)
    nm_prone=(jp.asarray(prone_rec_norm_mean,jp.float32) if has_prone_spec else nm_rec)
    nv_prone=(jp.asarray(prone_rec_norm_var,jp.float32) if has_prone_spec else nv_rec)
    c_sup=dict(HUMANUP_M1_S2_HANDOFF_DEFAULTS if sup_cfg is None else {**HUMANUP_M1_S2_HANDOFF_DEFAULTS,**sup_cfg})
    w_kp=float(c_sup['wrist_kp']);w_kd=float(c_sup['wrist_kd'])

    def _measure_single(d):
        c=d.contact;geom=jp.asarray(c.geom,jp.int32)
        adr=jp.asarray(c.efc_address,jp.int32);dim=jp.asarray(c.dim,jp.int32)
        n_efc=int(d.efc_force.shape[0])
        ix=jp.clip(adr[:,None]+jp.arange(4,dtype=jp.int32)[None,:],0,max(0,n_efc-1))
        edges=d.efc_force[ix]
        valid_c=jp.all(geom>=0,axis=-1)&(adr>=0)&(dim==3)&(adr<=n_efc-4)&(c.dist<c.includemargin)
        normal=jp.where(valid_c,jp.sum(edges,axis=1),0.)
        good_f=jp.all((~valid_c)|jp.all(jp.isfinite(edges)&(edges>=0.),axis=1))
        fl_pair=valid_c&((geom[:,0]==floor_id)|(geom[:,1]==floor_id))
        other_g=jp.where(geom[:,0]==floor_id,geom[:,1],geom[:,0])
        is_lf=fl_pair&jp.any(other_g[:,None]==l_foot_prims[None,:],axis=1)
        is_rf=fl_pair&jp.any(other_g[:,None]==r_foot_prims[None,:],axis=1)
        is_any_foot=is_lf|is_rf
        l_load=jp.sum(jp.where(is_lf,normal,0.))
        r_load=jp.sum(jp.where(is_rf,normal,0.))
        other_load=jp.sum(jp.where(fl_pair&(~is_any_foot),normal,0.))
        nonfoot_act=jp.any(fl_pair&(~is_any_foot))
        l_contact=jp.any(is_lf);r_contact=jp.any(is_rf)

        # Analytic capsule-plane gap on the 15 HF5 body/limb primitives
        ax15=d.geom_xmat[ground_15].reshape(-1,3,3)[:,2,2]
        sz15=mm.geom_size[ground_15]
        gap15=d.geom_xpos[ground_15,2]-mm.geom_pos[floor_id,2]-sz15[:,0]-sz15[:,1]*jp.abs(ax15)
        min_ground_gap=jp.min(gap15)
        ms_agap,ms_avec=tr.humanup_m1_analytic_capsule_capsule_gap(jp,d.geom_xpos,d.geom_xmat,mm.geom_size,mapped_self)

        # Check all active contacts belong to known pairs (floor or 97 self pairs)
        g_sort=jp.sort(geom,axis=1)
        ms_hit=jp.any(jp.all(g_sort[:,None,:]==mapped_self[None,:,:],axis=2),axis=1)&valid_c
        ms_dist_min=jp.min(jp.where(ms_hit,c.dist,jp.asarray(1.,jp.float32)))

        q29=d.qpos[7:];qd29=d.qvel[6:];frc29=d.qfrc_actuator[6:]
        j_exc_29=jp.maximum(jp.maximum(jlim_29[:,0]-q29,q29-jlim_29[:,1]),0.)
        j_exc_max=jp.max(j_exc_29)
        f_exc_max=jp.max(jp.maximum(jp.abs(frc29)-cap_loco_29,0.))
        c_exc_max=jp.max(jp.maximum(jp.abs(d.ctrl)-cap_loco_29,0.))

        imu_R=d.site_xmat[pelvis_imu_site].reshape(3,3)
        grav_local=imu_R.T@jp.asarray([0.,0.,-1.],jp.float32)
        up_cos=jp.clip(-grav_local[2],-1.,1.)
        gyro=d.sensordata[adr_gyro:adr_gyro+dim_gyro]
        linvel=d.sensordata[adr_linv:adr_linv+dim_linv]
        accel=d.sensordata[adr_acc:adr_acc+dim_acc]
        gang=d.sensordata[adr_gang:adr_gang+dim_gang]
        f_vel=d.sensordata[foot_vel_adr]  # (2, 3)
        slip=(jp.where(l_contact,jp.linalg.norm(f_vel[0,:2]),0.)
              +jp.where(r_contact,jp.linalg.norm(f_vel[1,:2]),0.))

        twist=d.cvel[pelvis_body]
        pelvis_R=d.xmat[pelvis_body].reshape(3,3)
        base_angular=pelvis_R.T@twist[:3]
        root_p=d.xpos[pelvis_body]
        root_v=twist[3:]+jp.cross(twist[:3],root_p-d.subtree_com[root_ids[pelvis_body]])
        root_speed=jp.linalg.norm(root_v)
        ang_speed=jp.linalg.norm(gyro)
        root_z=d.qpos[2]-mm.geom_pos[floor_id,2]
        head_z=d.site_xpos[head_com_site,2]-mm.geom_pos[floor_id,2]

        fin=(jp.all(jp.isfinite(d.qpos))&jp.all(jp.isfinite(d.qvel))&jp.all(jp.isfinite(d.qacc))
             &jp.all(jp.isfinite(d.ctrl))&jp.all(jp.isfinite(frc29))&jp.all(jp.isfinite(d.efc_force))
             &jp.all(jp.isfinite(gap15))&jp.isfinite(ms_agap)&jp.isfinite(root_speed)
             &jp.all(jp.isfinite(gyro))&jp.all(jp.isfinite(base_angular))&jp.all(jp.isfinite(linvel))&good_f)
        tech_fault=(~fin)|(f_exc_max>1e-3)|(c_exc_max>1e-3)
        gross_ground=(min_ground_gap<-float(ground_gross_m))
        gross_joint=(j_exc_max>float(HUMANUP_M1_HF5_JOINT_EMERGENCY_RAD))
        gross_root=(root_speed>10.)|(root_z<-.25)|(root_z>3.0)
        gross_fault=gross_ground|gross_joint|gross_root
        return dict(
            finite=fin,tech_fault=tech_fault,gross_fault=gross_fault,
            gross_ground=gross_ground,gross_joint=gross_joint,gross_root=gross_root,
            min_ground_gap=min_ground_gap.astype(jp.float32),
            ms_analytic_gap=ms_agap.astype(jp.float32),
            ms_dist_min=ms_dist_min.astype(jp.float32),
            joint_excess_max=j_exc_max.astype(jp.float32),
            force_excess_max=f_exc_max.astype(jp.float32),
            left_load=l_load.astype(jp.float32),right_load=r_load.astype(jp.float32),
            other_load=other_load.astype(jp.float32),nonfoot_active=nonfoot_act,
            left_contact=l_contact,right_contact=r_contact,
            grav_local=grav_local.astype(jp.float32),up=up_cos.astype(jp.float32),
            gyro=gyro.astype(jp.float32),base_angular=base_angular.astype(jp.float32),
            linvel=linvel.astype(jp.float32),
            accel=accel.astype(jp.float32),global_angvel=gang.astype(jp.float32),
            feet_vel=f_vel.astype(jp.float32),slip=slip.astype(jp.float32),
            root_v=root_v.astype(jp.float32),root_speed=root_speed.astype(jp.float32),
            ang_speed=ang_speed.astype(jp.float32),
            root_z=root_z.astype(jp.float32),head_z=head_z.astype(jp.float32))

    measure_b=jax.vmap(_measure_single)

    def _build_loco_obs_single(d,w,cmd_3,last_act_29,phase_2,feet_air_2):
        q29=d.qpos[7:];qd29=d.qvel[6:]
        ph_cs=jp.concatenate([jp.cos(phase_2),jp.sin(phase_2)])
        st=jp.concatenate([
            w['linvel'],w['gyro'],w['grav_local'],cmd_3,
            q29-qdef_29,qd29,last_act_29,ph_cs]).astype(jp.float32)
        contact_f=jp.stack([w['left_contact'],w['right_contact']]).astype(jp.float32)
        priv=jp.concatenate([
            st,w['gyro'],w['accel'],w['grav_local'],w['linvel'],w['global_angvel'],
            q29-qdef_29,qd29,jp.reshape(d.qpos[2],(1,)),d.qfrc_actuator[6:],
            contact_f,w['feet_vel'].reshape((6,)),feet_air_2]).astype(jp.float32)
        return dict(state=st,privileged_state=priv)

    build_loco_obs_b=jax.vmap(_build_loco_obs_single)

    def _build_m1_obs_single(d,w,raw_act_23,hist_10x74,rec_tick):
        return tr.humanup_m1_observation(
            jp,gyro=w['base_angular'],quaternion_wxyz=d.qpos[3:7],
            q=d.qpos[7:],qd=d.qvel[6:],default=m1_def_29,ids=ids_23,
            raw_action=raw_act_23,history=hist_10x74,tick=rec_tick)

    build_m1_obs_b=jax.vmap(_build_m1_obs_single)

    # Initialize batched MjData
    init_Single=lambda qp,qv:mjx.forward(mm,mjx_env.init(mm,qpos=qp,qvel=qv,ctrl=jp.zeros((29,),jp.float32)))
    d0=jax.vmap(init_Single)(jp.asarray(init_qpos_b,jp.float32),jp.asarray(init_qvel_b,jp.float32))
    w0=measure_b(d0)

    start_rec=jp.asarray(start_in_recovery_b,bool)
    is_det=jp.asarray(is_det_b,bool)
    goal_cmd=jp.asarray(goal_cmd_b,jp.float32)
    sup0=humanup_m1_s2_handoff_supervisor_init(jp,n_lanes,start_in_recovery=start_rec,cfg=c_sup)
    use_prone0=humanup_m1_s2_handoff_route_prone_specialist(
        jp,jp.zeros((n_lanes,),bool),enter_rec=start_rec,in_rec=start_rec,
        grav_x=w0['grav_local'][:,0],has_prone_specialist=has_prone_spec,
        threshold=prone_grav_x_threshold)

    # Initial locomotion observation state (phase = [0, pi] matching G1Joystick alternating gait phase!)
    phase0=jp.broadcast_to(jp.asarray([0.,math.pi],jp.float32),(n_lanes,2))
    phase_dt=jp.full((n_lanes,2),float(binding['phase_dt_default']),jp.float32)
    feet_air0=jp.zeros((n_lanes,2),jp.float32)
    last_act_loco0=humanup_m1_s2_handoff_warm_last_act(jp,d0.qpos[:,7:],qdef_29,act_scale)
    eff_cmd0=jp.where(start_rec[:,None],jp.zeros_like(goal_cmd),goal_cmd)
    alpha0=jp.where(start_rec,0.,1.).astype(jp.float32)
    loco_obs0=build_loco_obs_b(d0,w0,eff_cmd0,last_act_loco0,phase0,feet_air0)

    raw_m1_0=jp.zeros((n_lanes,23),jp.float32)
    m1_obs0,m1_hist0=build_m1_obs_b(d0,w0,raw_m1_0,jp.zeros((n_lanes,10,74),jp.float32),jp.zeros((n_lanes,),jp.int32))
    alive0=(~w0['tech_fault'])&(~w0['gross_fault'])
    sched_list=[]
    if push_schedule is not None:
        for pt,pd in push_schedule:
            sched_list.append((int(pt),jp.asarray(pd,jp.float32)))
    elif push_tick is not None and push_delta_xy_b is not None:
        sched_list.append((int(push_tick),jp.asarray(push_delta_xy_b,jp.float32)))
    has_push=(len(sched_list)>0)
    if has_push:
        p_ticks_arr=jp.asarray([pt for pt,_ in sched_list],jp.int32)
        p_dxys_arr=jp.stack([pd for _,pd in sched_list],axis=0)  # (K_push, N, 2)
    else:
        p_ticks_arr=jp.asarray([-1],jp.int32)
        p_dxys_arr=jp.zeros((1,n_lanes,2),jp.float32)

    def _step_physics_20(d_in,alive_in,alpha_in,rec_tgt_23,loco_tgt_29):
        def _sub_body(carry,_):
            d_c,stop_c,sub_cnt,tf_any,gf_any,gg_min,ms_min,je_max,tau_max,last_tau=carry
            def _lane_step(d_l,st_l,sc_l,tfa_l,gfa_l,ggm_l,msm_l,jem_l,tmx_l,ltau_l,alp_l,rt_l,lt_l):
                def _adv_l(_):
                    tb,_,_=humanup_m1_s2_handoff_blended_torque(
                        jp,alpha=alp_l,q_29=d_l.qpos[7:],qd_29=d_l.qvel[6:],
                        rec_target_23=rt_l,loco_target_29=lt_l,
                        ids_23=ids_23,wrists_6=wrists_6,
                        kp_rec_23=kp_rec_23,kd_rec_23=kd_rec_23,cap_rec_23=cap_rec_23,
                        kp_loco_29=kp_loco_29,kd_loco_29=kd_loco_29,cap_loco_29=cap_loco_29,
                        wrist_kp=w_kp,wrist_kd=w_kd)
                    nd=mjx.forward(mm,mjx.step(mm,d_l.replace(ctrl=tb)))
                    mw=_measure_single(nd)
                    bad=mw['tech_fault']|mw['gross_fault']
                    return (nd,bad,sc_l+jp.asarray(1,jp.int32),tfa_l|mw['tech_fault'],gfa_l|mw['gross_fault'],
                            jp.minimum(ggm_l,mw['min_ground_gap']),jp.minimum(msm_l,mw['ms_analytic_gap']),
                            jp.maximum(jem_l,mw['joint_excess_max']),jp.maximum(tmx_l,jp.max(jp.abs(tb))),tb)
                return jax.lax.cond(st_l,lambda _:(d_l,st_l,sc_l,tfa_l,gfa_l,ggm_l,msm_l,jem_l,tmx_l,ltau_l),_adv_l,None)
            return jax.vmap(_lane_step)(d_c,stop_c,sub_cnt,tf_any,gf_any,gg_min,ms_min,je_max,tau_max,last_tau,
                                        alpha_in,rec_tgt_23,loco_tgt_29),None

        init_sub=(d_in,~alive_in,jp.zeros((n_lanes,),jp.int32),
                  jp.zeros((n_lanes,),bool),jp.zeros((n_lanes,),bool),
                  jp.full((n_lanes,),1.,jp.float32),jp.full((n_lanes,),1.,jp.float32),
                  jp.zeros((n_lanes,),jp.float32),jp.zeros((n_lanes,),jp.float32),
                  jp.zeros((n_lanes,29),jp.float32))
        fin_sub,_=jax.lax.scan(_sub_body,init_sub,None,length=decim)
        return fin_sub

    def _ctrl_scan(carry,tick_idx):
        (d_c,alive_c,sup_c,use_prone_c,alpha_c,eff_cmd_c,m1_obs_c,m1_hist_c,
         loco_obs_c,last_act_loco_c,phase_c,feet_air_c,w_prev,rng_c)=carry

        # Optional deterministic single or multi-knockdown impulses at scheduled ticks (in world XY velocity qvel[:, :2])
        p_hits=(p_ticks_arr==tick_idx)  # (K_push,)
        hit_any=jp.any(p_hits)
        do_push=alive_c&hit_any
        p_dxy_step=jp.sum(jp.where(p_hits[:,None,None],p_dxys_arr,0.),axis=0)
        qvel_pushed=d_c.qvel.at[:,:2].add(jp.where(do_push[:,None],p_dxy_step,0.))
        d_pre=jax.vmap(lambda d_l,qv_l,p_l:jax.lax.cond(
            p_l,lambda _:mjx.forward(mm,d_l.replace(qvel=qv_l)),lambda _:d_l,None))(d_c,qvel_pushed,do_push)

        # 1) Query frozen Supine/Side Specialist (BEST_U622 History) & optional Prone Specialist (Dual-Specialist Router)
        obs_n_sup=tr.humanup_m1_normalize(jp,m1_obs_c,nm_rec,nv_rec)
        sup_mean,_,_,_=humanup_m1_rma_apply(jax,jp,rec_params,obs_n_sup,history=True)
        sup_std=jp.broadcast_to(rec_params['std'],sup_mean.shape)
        if has_prone_spec:
            obs_n_prn=tr.humanup_m1_normalize(jp,m1_obs_c,nm_prone,nv_prone)
            prn_mean,_,_,_=humanup_m1_rma_apply(jax,jp,prone_rec_params,obs_n_prn,history=True)
            prn_std=jp.broadcast_to(prone_rec_params['std'],prn_mean.shape)
            rec_mean=jp.where(use_prone_c[:,None],prn_mean,sup_mean)
            rec_std=jp.where(use_prone_c[:,None],prn_std,sup_std)
        else:
            rec_mean=sup_mean
            rec_std=sup_std
        rng_c,sk_rec,sk_loco=jax.random.split(rng_c,3)
        eps_rec=jp.where(is_det[:,None],0.,jax.random.normal(sk_rec,rec_mean.shape,dtype=jp.float32))
        raw_rec_23=rec_mean+rec_std*eps_rec
        rec_clipped_23=jp.clip(raw_rec_23,-10.,10.)
        # HF5 U33+ source_target mapping: default_23 + 0.5 * clip(raw, -10, 10)
        rec_target_23=jp.asarray(binding['m1_default_23'],jp.float32)[None,:]+.5*rec_clipped_23

        # 2) Query frozen Locomotion actor (deterministic Brax tanh policy on 103D state obs)
        loco_act_29,_=loco_policy_fn(loco_obs_c,sk_loco)
        loco_act_29=jp.clip(loco_act_29,-1.,1.)
        rec_assist=((sup_c['mode']==HUMANUP_M1_S2_HANDOFF_MODE_BLEND)
                    |(sup_c['mode']==HUMANUP_M1_S2_HANDOFF_MODE_SETTLE)
                    |(sup_c['mode']==HUMANUP_M1_S2_HANDOFF_MODE_RAMP))
        loco_target_29=humanup_m1_s2_handoff_loco_target(
            jp,loco_act_29,qdef_29,jlim_29,clim_29,w_prev['root_z'],w_prev['up'],
            arm=arm_name,recovery_assist_active=rec_assist,action_scale=act_scale)

        # Measure instantaneous torque jump at start of control step vs previous applied torque
        tau_start_b,tau_rec_start,tau_loco_start=humanup_m1_s2_handoff_blended_torque(
            jp,alpha=alpha_c,q_29=d_pre.qpos[:,7:],qd_29=d_pre.qvel[:,6:],
            rec_target_23=rec_target_23,loco_target_29=loco_target_29,
            ids_23=ids_23,wrists_6=wrists_6,
            kp_rec_23=kp_rec_23,kd_rec_23=kd_rec_23,cap_rec_23=cap_rec_23,
            kp_loco_29=kp_loco_29,kd_loco_29=kd_loco_29,cap_loco_29=cap_loco_29,
            wrist_kp=w_kp,wrist_kd=w_kd)

        # 3) Advance 20 x 1 ms unified 29-DoF physics substeps
        (d_next,sub_stopped,sub_cnt,tf_any,gf_any,gg_min,ms_min,je_max,tau_peak,last_tau)=_step_physics_20(
            d_pre,alive_c,alpha_c,rec_target_23,loco_target_29)
        w_next=measure_b(d_next)
        step_tech=alive_c&(tf_any|w_next['tech_fault'])
        step_gross=alive_c&(gf_any|w_next['gross_fault'])

        # True deployment physical envelope (enforce_training_speed_abort=False removes artificial 2.5 m/s training kill switch
        # while keeping 100% strict tech_fault, 8mm gross_ground, gross_joint, and 10 m/s / [-0.25, 3.0]m gross_root gates!)
        in_rec_now=(sup_c['mode']==HUMANUP_M1_S2_HANDOFF_MODE_REC)
        if enforce_training_speed_abort:
            rec_spd_lim=jp.where(jp.asarray(has_push,bool)&(sup_c['rec_tick']<25),6.0,2.5)
            rec_env_fault=alive_c&in_rec_now&((w_next['root_speed']>rec_spd_lim)|(w_next['root_z']<0.)|(w_next['root_z']>1.30))
        else:
            rec_env_fault=alive_c&in_rec_now&((w_next['root_z']<-0.10)|(w_next['root_z']>1.45)|(w_next['root_speed']>8.0))
        loco_env_fault=alive_c&(~in_rec_now)&((w_next['root_z']<-0.10)|(w_next['root_z']>1.45)|(w_next['root_speed']>8.0))
        step_fatal=step_tech|step_gross|rec_env_fault|loco_env_fault
        alive_next=alive_c&(~step_fatal)

        waist_idx=int(binding['joint_names'].index('waist_pitch_joint'))
        # 4) Advance 5-phase proprioceptive supervisor (passing actual waist_pitch_rad for STAND_SETTLE!)
        sup_next,sup_ev=humanup_m1_s2_handoff_supervisor_step(
            jp,sup_c,root_z=w_next['root_z'],up=w_next['up'],
            left_load_bw=w_next['left_load']/bw,right_load_bw=w_next['right_load']/bw,
            other_load_bw=w_next['other_load']/bw,nonfoot_active=w_next['nonfoot_active'],
            lin_speed=w_next['root_speed'],ang_speed=w_next['ang_speed'],
            goal_cmd=goal_cmd,active_mask=alive_next,
            waist_pitch_rad=d_next.qpos[:,7+waist_idx],cfg=c_sup)
        alpha_next=sup_ev['alpha']
        eff_cmd_next=sup_ev['effective_cmd']
        keep_spec_next=((sup_next['mode']==HUMANUP_M1_S2_HANDOFF_MODE_REC)
                        |(sup_next['mode']==HUMANUP_M1_S2_HANDOFF_MODE_BLEND))
        use_prone_next=humanup_m1_s2_handoff_route_prone_specialist(
            jp,use_prone_c,enter_rec=sup_ev['enter_rec'],in_rec=keep_spec_next,
            grav_x=w_next['grav_local'][:,0],has_prone_specialist=has_prone_spec,
            threshold=prone_grav_x_threshold)

        # 5) Update BOTH observation buffers cleanly without cold-start discontinuity!
        # (a) Recovery 10x74 FIFO: when entering RECOVERY from LOCO/ABORT, zero stale history and re-seed FIFO (rec_tick==0)!
        raw_for_m1=jp.where((sup_c['mode']==HUMANUP_M1_S2_HANDOFF_MODE_REC)[:,None],raw_rec_23,jp.zeros_like(raw_rec_23))
        hist_in_m1=jp.where(sup_ev['enter_rec'][:,None,None],jp.zeros_like(m1_hist_c),m1_hist_c)
        m1_obs_next,m1_hist_next=build_m1_obs_b(d_next,w_next,raw_for_m1,hist_in_m1,sup_next['rec_tick'])

        # (b) Locomotion 103D obs + gait phase + warm last_act:
        # Release gait clock at alpha >= 0.35 inside BLEND so V1_TERRAIN can take stabilizing steps during BLEND & STAND_SETTLE!
        warm_act=humanup_m1_s2_handoff_warm_last_act(jp,d_next.qpos[:,7:],qdef_29,act_scale)
        in_rec_next=(sup_next['mode']==HUMANUP_M1_S2_HANDOFF_MODE_REC)
        in_blend_next=(sup_next['mode']==HUMANUP_M1_S2_HANDOFF_MODE_BLEND)
        next_last_act_loco=jp.where(in_rec_next[:,None],warm_act,
            jp.where(in_blend_next[:,None],((1.-alpha_next[:,None])*warm_act+alpha_next[:,None]*loco_act_29),
            loco_act_29)).astype(jp.float32)
        gait_rel_alpha=float(c_sup.get('blend_gait_release_alpha',0.35))
        hold_gait_clock=in_rec_next|(in_blend_next&(alpha_next<gait_rel_alpha))
        contact_b=jp.stack([w_next['left_contact'],w_next['right_contact']],axis=-1)
        feet_air_pre=(feet_air_c+dt_ctrl)
        loco_obs_next=build_loco_obs_b(d_next,w_next,eff_cmd_next,next_last_act_loco,
            jp.where(hold_gait_clock[:,None],phase0,phase_c),
            jp.where(in_rec_next[:,None],jp.zeros_like(feet_air_pre),feet_air_pre))
        p_adv=jp.fmod(phase_c+phase_dt+math.pi,2.*math.pi)-math.pi
        phase_next=jp.where(hold_gait_clock[:,None],phase0,p_adv)
        feet_air_next=jp.where(in_rec_next[:,None],jp.zeros_like(feet_air_c),feet_air_pre*(~contact_b).astype(jp.float32))

        trace_row=dict(
            active=alive_c,
            alive_after=alive_next,
            substeps=sub_cnt.astype(jp.int8),
            tech_fault=step_tech,
            gross_fault=step_gross,
            fatal=step_fatal,
            pushed=do_push,
            mode_pre=sup_c['mode'].astype(jp.int8),
            mode_post=sup_next['mode'].astype(jp.int8),
            use_prone_specialist=use_prone_c,
            alpha=alpha_c.astype(jp.float32),
            trig_fall=sup_ev['trig_fall'],
            trig_handoff=sup_ev['trig_handoff'],
            trig_abort=sup_ev['trig_abort'],
            done_blend=sup_ev['done_blend'],
            done_settle=sup_ev['done_settle'],
            done_ramp=sup_ev['done_ramp'],
            relapsed=sup_ev['relapsed'],
            root_x=d_next.qpos[:,0].astype(jp.float32),
            root_y=d_next.qpos[:,1].astype(jp.float32),
            root_z=w_next['root_z'].astype(jp.float32),
            head_z=w_next['head_z'].astype(jp.float32),
            up=w_next['up'].astype(jp.float32),
            vx_local=w_next['linvel'][:,0].astype(jp.float32),
            vy_local=w_next['linvel'][:,1].astype(jp.float32),
            grav_x=w_next['grav_local'][:,0].astype(jp.float32),
            grav_y=w_next['grav_local'][:,1].astype(jp.float32),
            yaw_rate=w_next['gyro'][:,2].astype(jp.float32),
            cmd_vx=eff_cmd_c[:,0].astype(jp.float32),
            root_speed=w_next['root_speed'].astype(jp.float32),
            left_load_bw=(w_next['left_load']/bw).astype(jp.float32),
            right_load_bw=(w_next['right_load']/bw).astype(jp.float32),
            other_load_bw=(w_next['other_load']/bw).astype(jp.float32),
            nonfoot_active=w_next['nonfoot_active'],
            slip=w_next['slip'].astype(jp.float32),
            waist_pitch_rad=d_next.qpos[:,7+waist_idx].astype(jp.float32),
            waist_tau_nm=last_tau[:,waist_idx].astype(jp.float32),
            peak_tau_nm=tau_peak.astype(jp.float32),
            tau_start_mismatch_nm=jp.max(jp.abs(tau_rec_start-tau_loco_start),axis=-1).astype(jp.float32),
            joint_excess_rad=je_max.astype(jp.float32),
            min_ground_gap_m=gg_min.astype(jp.float32),
            min_ms_gap_m=ms_min.astype(jp.float32))
        next_carry=(d_next,alive_next,sup_next,use_prone_next,alpha_next,eff_cmd_next,m1_obs_next,m1_hist_next,
                    loco_obs_next,next_last_act_loco,phase_next,feet_air_next,w_next,rng_c)
        return next_carry,trace_row

    init_carry=(d0,alive0,sup0,use_prone0,alpha0,eff_cmd0,m1_obs0,m1_hist0,
                loco_obs0,last_act_loco0,phase0,feet_air0,w0,rng_key)
    final_carry,traces=jax.lax.scan(_ctrl_scan,init_carry,jp.arange(int(horizon),dtype=jp.int32))
    return traces,final_carry[2],w0


def humanup_m1_s2_handoff_summarize_suite(np,traces,*,suite_name,arm_name,goal_vx_b,is_det_b,horizon,
        push_tick=None,push_ticks=None,pose_meta=None):
    """Score closed-loop unified 29-DoF episodes with strict fail-closed technical & physical accounting,
    yaw-invariant body-frame forward displacement, post-push landing posture classification
    (supine / side_lying / prone / push_absorbed), and multi-knockdown endurance accounting."""
    tr_np={k:np.asarray(v) for k,v in traces.items()}
    T,N=tr_np['active'].shape
    need(T==int(horizon),'M1_S2_HANDOFF_HORIZON_DRIFT')
    if push_ticks is not None:
        p_ticks_list=[int(x) for x in push_ticks]
    elif push_tick is not None:
        p_ticks_list=[int(push_tick)]
    else:
        p_ticks_list=[]
    exp_pushes=len(p_ticks_list)
    has_grav=('grav_x' in tr_np and 'grav_y' in tr_np)
    has_ry=('root_y' in tr_np)

    episodes=[]
    for i in range(N):
        act=tr_np['active'][:,i].astype(bool)
        alive_end=bool(tr_np['alive_after'][-1,i]) if T>0 else False
        surv=int(np.sum(act))
        tech=bool(np.any(tr_np['tech_fault'][:,i]))
        gross=bool(np.any(tr_np['gross_fault'][:,i]))
        fatal=bool(np.any(tr_np['fatal'][:,i]))
        trig_f_ticks=np.flatnonzero(act&tr_np['trig_fall'][:,i]).tolist()
        trig_h_ticks=np.flatnonzero(act&tr_np['trig_handoff'][:,i]).tolist()
        done_b_ticks=np.flatnonzero(act&tr_np['done_blend'][:,i]).tolist()
        done_s_ticks=(np.flatnonzero(act&tr_np['done_settle'][:,i]).tolist() if 'done_settle' in tr_np else [])
        done_r_ticks=np.flatnonzero(act&tr_np['done_ramp'][:,i]).tolist()
        raw_relapse_ticks=np.flatnonzero(act&tr_np['relapsed'][:,i]).tolist()
        # Distinguish scheduled external knockdown #2+ from spontaneous unprovoked relapses
        unprovoked_relapse_ticks=[
            int(rt_i) for rt_i in raw_relapse_ticks
            if not any(pt<=int(rt_i)<=pt+45 for pt in p_ticks_list)]
        induced_fall_ticks=[
            int(ft_i) for ft_i in trig_f_ticks
            if any(pt<=int(ft_i)<=pt+45 for pt in p_ticks_list)]

        handoff_hit=(len(trig_h_ticks)>0)
        first_h=(int(trig_h_ticks[0]) if handoff_hit else None)
        last_h=(int(trig_h_ticks[-1]) if handoff_hit else None)

        loco_post_mask=act&(tr_np['mode_pre'][:,i]==HUMANUP_M1_S2_HANDOFF_MODE_LOCO)
        if exp_pushes>0:
            loco_post_mask=loco_post_mask&(np.arange(T)>p_ticks_list[0]+10)
        if first_h is not None:
            loco_post_mask=act&(np.arange(T)>first_h)&(tr_np['mode_pre'][:,i]==HUMANUP_M1_S2_HANDOFF_MODE_LOCO)
        loco_post_ctrls=int(np.sum(loco_post_mask))
        loco_after_last_h_mask=(
            act&(np.arange(T)>last_h)&(tr_np['mode_pre'][:,i]==HUMANUP_M1_S2_HANDOFF_MODE_LOCO)
            if last_h is not None else np.zeros(T,bool))
        loco_after_last_h_ctrls=int(np.sum(loco_after_last_h_mask))

        # Classify post-knockdown landing posture (supine / side_lying / prone / push_absorbed)
        landing_posture=None
        if exp_pushes>0:
            if len(trig_f_ticks)==0:
                landing_posture=('push_absorbed_standing' if (alive_end and surv==T and not fatal) else 'pre_trigger_impact_abort')
            elif has_grav:
                tf0=int(trig_f_ticks[0])
                w_end=min(T,tf0+35)
                w_sl=act[tf0:w_end]
                if np.any(w_sl):
                    gx_m=float(np.mean(tr_np['grav_x'][tf0:w_end,i][w_sl]))
                    gy_m=float(np.mean(tr_np['grav_y'][tf0:w_end,i][w_sl]))
                    if abs(gy_m)>max(0.45,abs(gx_m)*1.15):
                        landing_posture='side_lying'
                    elif gx_m<=-0.15:
                        landing_posture='supine'
                    elif gx_m>=0.15:
                        landing_posture='prone'
                    else:
                        landing_posture='side_lying'

        # Blend transient metrics (first 50 controls = 1.0s after first handoff)
        blend_win_mask=(act&(np.arange(T)>=first_h)&(np.arange(T)<min(T,first_h+50))) if first_h is not None else np.zeros(T,bool)
        peak_blend_tau=(float(np.max(tr_np['peak_tau_nm'][blend_win_mask,i])) if np.any(blend_win_mask) else None)
        peak_blend_jexc=(float(np.max(tr_np['joint_excess_rad'][blend_win_mask,i])) if np.any(blend_win_mask) else None)
        wp_at_handoff=(float(np.degrees(tr_np['waist_pitch_rad'][first_h,i])) if first_h is not None else None)
        wp_after_blend=(float(np.degrees(tr_np['waist_pitch_rad'][done_b_ticks[0],i])) if len(done_b_ticks)>0 else None)
        wp_after_settle=(float(np.degrees(tr_np['waist_pitch_rad'][done_s_ticks[0],i])) if len(done_s_ticks)>0 else None)
        first_settle_ctrls=(int(done_s_ticks[0]-done_b_ticks[0]) if (len(done_s_ticks)>0 and len(done_b_ticks)>0 and done_s_ticks[0]>=done_b_ticks[0]) else None)

        # Steady-state locomotion tracking over post-ramp LOCO controls
        g_vx=float(goal_vx_b[i])
        if loco_post_ctrls>=25:
            vx_s=tr_np['vx_local'][loco_post_mask,i]
            vy_s=tr_np['vy_local'][loco_post_mask,i]
            yr_s=tr_np['yaw_rate'][loco_post_mask,i]
            vx_rmse=float(np.sqrt(np.mean((vx_s-g_vx)**2)))
            xy_rmse=float(np.sqrt(np.mean((vx_s-g_vx)**2+vy_s**2)))
            yaw_rmse=float(np.sqrt(np.mean(yr_s**2)))
            mean_vx=float(np.mean(vx_s))
            mean_slip=float(np.mean(tr_np['slip'][loco_post_mask,i]))
            idx_post=np.flatnonzero(loco_post_mask)
            dx_world=float(tr_np['root_x'][idx_post[-1],i]-tr_np['root_x'][idx_post[0],i])
            dy_world=(float(tr_np['root_y'][idx_post[-1],i]-tr_np['root_y'][idx_post[0],i]) if has_ry else 0.0)
            planar_dist=float(np.hypot(dx_world,dy_world))
            fwd_dist=float(np.sum(vx_s)*0.02)
            # Count alternating single-foot support switches during post-recovery walking
            ll=tr_np['left_load_bw'][loco_post_mask,i]>.10
            rl=tr_np['right_load_bw'][loco_post_mask,i]>.10
            excl=np.where(ll&(~rl),1,np.where(rl&(~ll),2,0))
            nz=excl[excl>0]
            foot_switches=int(np.sum(nz[1:]!=nz[:-1])) if len(nz)>1 else 0
        else:
            vx_rmse=None;xy_rmse=None;yaw_rmse=None;mean_vx=None;mean_slip=None
            dx_world=0.0;planar_dist=0.0;fwd_dist=0.0;foot_switches=0

        wp_end_loco=(float(np.degrees(np.mean(tr_np['waist_pitch_rad'][loco_post_mask,i][-50:])))
                     if loco_post_ctrls>=10 else None)
        full_surv=bool(alive_end and surv==T and not tech and not fatal)
        push_absorbed=bool(exp_pushes>0 and full_surv and len(trig_f_ticks)==0)
        if exp_pushes>=2:
            # Multi-knockdown endurance: every scheduled push must either be absorbed or recovered back to LOCO!
            recovered_all_falls=(len(trig_h_ticks)>=len(trig_f_ticks) and (len(trig_f_ticks)==0 or loco_after_last_h_ctrls>=100))
            non_relapse_full_survival=bool(full_surv and len(unprovoked_relapse_ticks)==0
                                           and len(trig_f_ticks)>=1 and recovered_all_falls)
            double_knockdown_recovered=bool(full_surv and len(unprovoked_relapse_ticks)==0
                                            and len(trig_f_ticks)>=exp_pushes and len(trig_h_ticks)>=exp_pushes
                                            and loco_after_last_h_ctrls>=100)
        elif exp_pushes==1:
            non_relapse_full_survival=bool(full_surv and handoff_hit and len(unprovoked_relapse_ticks)==0
                                           and loco_post_ctrls>=100 and len(trig_f_ticks)>0)
            double_knockdown_recovered=False
        else:
            non_relapse_full_survival=bool(full_surv and handoff_hit and len(unprovoked_relapse_ticks)==0
                                           and loco_post_ctrls>=100)
            double_knockdown_recovered=False
        # Self-healed closed-loop walk: even if a stumble triggered ABORT_TO_RECOVERY once, robot stood back up
        # and walked cleanly in LOCOMOTION at the end of the horizon (ending upright in LOCO with >=100 post-last-handoff ctrls)
        ended_in_loco=bool(surv>0 and int(tr_np['mode_post'][-1,i])==HUMANUP_M1_S2_HANDOFF_MODE_LOCO)
        self_healed_full_survival=bool(full_surv and handoff_hit and (not non_relapse_full_survival)
                                       and ended_in_loco and loco_after_last_h_ctrls>=100)
        prone_spec_ctrls=(int(np.sum(act&tr_np['use_prone_specialist'][:,i].astype(bool)))
                          if 'use_prone_specialist' in tr_np else 0)

        ep_rec=dict(
            lane=i,
            deterministic=bool(is_det_b[i]),
            goal_vx_mps=g_vx,
            survival_controls=surv,
            survived_full_horizon=full_surv,
            technical_fault=tech,
            gross_fault=gross,
            fatal=fatal,
            fall_triggered=(len(trig_f_ticks)>0),
            fall_trigger_count=len(trig_f_ticks),
            induced_fall_count=len(induced_fall_ticks),
            first_fall_trigger_tick=(int(trig_f_ticks[0]) if len(trig_f_ticks)>0 else None),
            landing_posture=landing_posture,
            push_absorbed_without_fall=push_absorbed,
            prone_specialist_routed=(prone_spec_ctrls>0),
            prone_specialist_controls=prone_spec_ctrls,
            handoff_triggered=handoff_hit,
            handoff_count=len(trig_h_ticks),
            first_handoff_tick=first_h,
            blend_completed=(len(done_b_ticks)>0),
            settle_completed=(len(done_s_ticks)>0),
            first_settle_controls=first_settle_ctrls,
            ramp_completed=(len(done_r_ticks)>0),
            relapse_count=len(unprovoked_relapse_ticks),
            raw_reentry_count=len(raw_relapse_ticks),
            post_handoff_loco_controls=loco_post_ctrls,
            post_last_handoff_loco_controls=loco_after_last_h_ctrls,
            non_relapse_full_survival=non_relapse_full_survival,
            self_healed_full_survival=self_healed_full_survival,
            any_closed_loop_walk_success=bool(non_relapse_full_survival or self_healed_full_survival),
            double_knockdown_recovered=double_knockdown_recovered,
            disturbance_survived_or_recovered=bool(non_relapse_full_survival or self_healed_full_survival or push_absorbed),
            waist_pitch_at_handoff_deg=wp_at_handoff,
            waist_pitch_after_blend_deg=wp_after_blend,
            waist_pitch_after_settle_deg=wp_after_settle,
            waist_pitch_steady_loco_deg=wp_end_loco,
            peak_blend_tau_nm=peak_blend_tau,
            peak_blend_joint_excess_rad=peak_blend_jexc,
            max_joint_excess_rad=(float(np.max(tr_np['joint_excess_rad'][act,i])) if surv>0 else 0.0),
            min_ground_gap_mm=(float(1000.*np.min(tr_np['min_ground_gap_m'][act,i])) if surv>0 else 0.0),
            min_mapped_self_gap_mm=(float(1000.*np.min(tr_np['min_ms_gap_m'][act,i])) if surv>0 else 0.0),
            steady_mean_vx_mps=mean_vx,
            steady_vx_rmse_mps=vx_rmse,
            steady_xy_rmse_mps=xy_rmse,
            steady_yaw_rmse_radps=yaw_rmse,
            steady_mean_slip_mps=mean_slip,
            post_handoff_dx_m=dx_world,
            post_handoff_planar_dist_m=planar_dist,
            post_handoff_forward_dist_m=fwd_dist,
            post_handoff_foot_switches=foot_switches)
        if pose_meta is not None and i<len(pose_meta):
            ep_rec['initial_pose_meta']=pose_meta[i]
        episodes.append(ep_rec)

    def _avg(vals):
        v=[float(x) for x in vals if x is not None and np.isfinite(x)]
        return float(sum(v)/len(v)) if v else None

    n_ep=len(episodes)
    posture_breakdown={}
    if exp_pushes>0:
        for p_cls in ('supine','side_lying','prone','push_absorbed_standing','pre_trigger_impact_abort'):
            sub=[e for e in episodes if e['landing_posture']==p_cls]
            if sub:
                posture_breakdown[p_cls]=dict(
                    total=len(sub),
                    recovered_to_walk=sum(1 for e in sub if e['non_relapse_full_survival']),
                    any_walk_success=sum(1 for e in sub if e['any_closed_loop_walk_success']),
                    survived_full=sum(1 for e in sub if e['survived_full_horizon']),
                    gross_fault=sum(1 for e in sub if e['gross_fault']))

    summary=dict(
        suite=suite_name,
        arm=arm_name,
        episodes_total=n_ep,
        expected_pushes_per_episode=exp_pushes,
        technical_fault_episodes=sum(1 for e in episodes if e['technical_fault']),
        gross_fault_episodes=sum(1 for e in episodes if e['gross_fault']),
        survived_full_horizon_count=sum(1 for e in episodes if e['survived_full_horizon']),
        fall_triggered_count=sum(1 for e in episodes if e['fall_triggered']),
        push_absorbed_without_fall_count=sum(1 for e in episodes if e['push_absorbed_without_fall']),
        prone_specialist_routed_count=sum(1 for e in episodes if e['prone_specialist_routed']),
        handoff_triggered_count=sum(1 for e in episodes if e['handoff_triggered']),
        blend_completed_count=sum(1 for e in episodes if e['blend_completed']),
        settle_completed_count=sum(1 for e in episodes if e['settle_completed']),
        relapsed_episode_count=sum(1 for e in episodes if e['relapse_count']>0),
        non_relapse_full_survival_count=sum(1 for e in episodes if e['non_relapse_full_survival']),
        non_relapse_full_survival_rate=float(sum(1 for e in episodes if e['non_relapse_full_survival'])/max(1,n_ep)),
        self_healed_full_survival_count=sum(1 for e in episodes if e['self_healed_full_survival']),
        any_closed_loop_walk_success_count=sum(1 for e in episodes if e['any_closed_loop_walk_success']),
        any_closed_loop_walk_success_rate=float(sum(1 for e in episodes if e['any_closed_loop_walk_success'])/max(1,n_ep)),
        disturbance_survived_or_recovered_count=sum(1 for e in episodes if e['disturbance_survived_or_recovered']),
        disturbance_survived_or_recovered_rate=float(sum(1 for e in episodes if e['disturbance_survived_or_recovered'])/max(1,n_ep)),
        double_knockdown_recovered_count=sum(1 for e in episodes if e['double_knockdown_recovered']),
        functional_walking_gait_count=sum(
            1 for e in episodes
            if e['non_relapse_full_survival'] and e['post_handoff_foot_switches']>=4
            and max(e['post_handoff_forward_dist_m'],e['post_handoff_planar_dist_m'],e['post_handoff_dx_m'])>=0.50),
        landing_posture_breakdown=posture_breakdown,
        mean_first_handoff_tick=_avg([e['first_handoff_tick'] for e in episodes]),
        mean_first_settle_controls=_avg([e['first_settle_controls'] for e in episodes]),
        mean_waist_pitch_at_handoff_deg=_avg([e['waist_pitch_at_handoff_deg'] for e in episodes]),
        mean_waist_pitch_after_blend_deg=_avg([e['waist_pitch_after_blend_deg'] for e in episodes]),
        mean_waist_pitch_after_settle_deg=_avg([e['waist_pitch_after_settle_deg'] for e in episodes]),
        mean_waist_pitch_steady_loco_deg=_avg([e['waist_pitch_steady_loco_deg'] for e in episodes]),
        max_blend_tau_nm=(max([e['peak_blend_tau_nm'] for e in episodes if e['peak_blend_tau_nm'] is not None],default=None)),
        max_blend_joint_excess_rad=(max([e['peak_blend_joint_excess_rad'] for e in episodes if e['peak_blend_joint_excess_rad'] is not None],default=None)),
        max_joint_excess_rad=max((e['max_joint_excess_rad'] for e in episodes),default=0.0),
        worst_ground_gap_mm=min((e['min_ground_gap_mm'] for e in episodes),default=0.0),
        worst_mapped_self_gap_mm=min((e['min_mapped_self_gap_mm'] for e in episodes),default=0.0),
        mean_steady_vx_mps=_avg([e['steady_mean_vx_mps'] for e in episodes if e['non_relapse_full_survival']]),
        mean_steady_xy_rmse_mps=_avg([e['steady_xy_rmse_mps'] for e in episodes if e['non_relapse_full_survival']]),
        mean_steady_yaw_rmse_radps=_avg([e['steady_yaw_rmse_radps'] for e in episodes if e['non_relapse_full_survival']]),
        mean_post_handoff_dx_m=_avg([e['post_handoff_dx_m'] for e in episodes if e['non_relapse_full_survival']]),
        mean_post_handoff_forward_dist_m=_avg([e['post_handoff_forward_dist_m'] for e in episodes if e['non_relapse_full_survival']]),
        mean_post_handoff_planar_dist_m=_avg([e['post_handoff_planar_dist_m'] for e in episodes if e['non_relapse_full_survival']]),
        mean_post_handoff_foot_switches=_avg([e['post_handoff_foot_switches'] for e in episodes if e['non_relapse_full_survival']]),
        episodes=episodes)
    return summary


def humanup_m1_s2_handoff_select_winner(arm_summaries):
    """Predeclared lexicographic scientific winner selection / deployment scorecard across evaluated arms:
      1. Zero technical faults across all evaluated suites (mandatory qualification);
      2. Higher total non-relapse full-horizon survival count (Suite 1 + Suite 2 [+ Suite 3 if present]);
      3. Higher functional alternating-foot walking gait count (>=4 foot switches & >=0.50m forward/planar progress);
      4. Lower mean steady-state XY velocity tracking RMSE;
      5. Lower peak blend joint excess."""
    qualified=[]
    table={}
    for arm,suites in arm_summaries.items():
        s1=suites['suite1_fallen_to_walk'];s2=suites['suite2_walk_knockdown_recovery_walk']
        s3=suites.get('suite3_double_knockdown_endurance')
        s_list=[s1,s2]+([s3] if s3 is not None else [])
        tech_total=int(sum(s['technical_fault_episodes'] for s in s_list))
        tot_ep=int(sum(s['episodes_total'] for s in s_list))
        non_relapse=int(sum(s['non_relapse_full_survival_count'] for s in s_list))
        func_gait=int(sum(s['functional_walking_gait_count'] for s in s_list))
        rmses=[s['mean_steady_xy_rmse_mps'] for s in s_list if s['mean_steady_xy_rmse_mps'] is not None]
        mean_rmse=(float(sum(rmses)/len(rmses)) if rmses else 999.0)
        jex=[s['max_blend_joint_excess_rad'] for s in s_list if s['max_blend_joint_excess_rad'] is not None]
        max_blend_jex=(float(max(jex)) if jex else 999.0)
        rec=dict(
            arm=arm,
            technical_ok=(tech_total==0),
            technical_fault_episodes=tech_total,
            total_episodes=tot_ep,
            non_relapse_full_survival_total=non_relapse,
            non_relapse_full_survival_rate=float(non_relapse/max(1,tot_ep)),
            functional_walking_gait_total=func_gait,
            suite1_non_relapse=int(s1['non_relapse_full_survival_count']),
            suite1_total=int(s1['episodes_total']),
            suite2_non_relapse=int(s2['non_relapse_full_survival_count']),
            suite2_disturbance_survived_or_recovered=int(s2.get('disturbance_survived_or_recovered_count',s2['non_relapse_full_survival_count'])),
            suite2_total=int(s2['episodes_total']),
            mean_steady_xy_rmse_mps=(None if mean_rmse>=998. else mean_rmse),
            max_blend_joint_excess_rad=(None if max_blend_jex>=998. else max_blend_jex))
        if s3 is not None:
            rec['suite3_non_relapse']=int(s3['non_relapse_full_survival_count'])
            rec['suite3_double_knockdown_recovered']=int(s3.get('double_knockdown_recovered_count',0))
            rec['suite3_total']=int(s3['episodes_total'])
        table[arm]=rec
        if tech_total==0 and non_relapse>0:
            qualified.append((non_relapse,func_gait,-round(mean_rmse,4),-round(max_blend_jex,4),arm))
    qualified.sort(reverse=True)
    winner=(qualified[0][-1] if qualified else None)
    return dict(
        recommended_locomotion_arm=winner,
        selection_rule='1_zero_tech_fault -> 2_total_non_relapse_survival -> 3_functional_alternating_gait_count -> 4_lower_steady_xy_rmse -> 5_lower_blend_joint_excess',
        all_arms_technical_clean=all(v['technical_ok'] for v in table.values()),
        arms=table)


if __name__=='__main__':
    main()
