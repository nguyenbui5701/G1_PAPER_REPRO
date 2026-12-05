"""Held R6B13 orchestration and source binding, not a native launcher."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import numpy as np
from . import r6b13_qualification as q

PREFIX='research/active_recovery/cap1/'
ROOT_BLOB='88285583a6cfb7cbb173d47dc9578c9e6562c6e5'
PINS=dict(q.PINS,**{'G1_RESEARCH_RULES.md':ROOT_BLOB})
PINS.update({PREFIX+k:v for k,v in {
    'production.py':'97014e14acf0569ea80a7c5b6cb7f68cb30e35ea',
    'adapters.py':'616184bc93f09943e48518491157a1778bc1b681',
    'r6b11_curriculum.py':'e1eebc30722715fca82947a610ac5313f413ba78',
    'r6b4_diagnostic.py':'2bc94ed575a6e3f9af1e42d19386aa9c573bbe63',
    'r6b10_native.py':'3a1648e7380d069fb8e2ee004292af9f028475ac',
    'r6b9_qualification.py':'86692e01059eaa1988a62f836fc1e148522e6403',
    'feasible_distribution.py':'237f46bbe15498814964376ce8eb6ec91fd4e7c9',
    'actor.py':'ea7aec575fcc2b20478150108a6f4aa2c2d91d58',
    'r6b12_binding.py':'50c8020c7644b7f33cd068fc290721bba347b833',
    'r6b12_native.py':'afc215854d52479633e242822e8c97b056e853bd',
    'r6b12_admission.py':'a77b557c768c58bd5d26da4fe49ea02b1484818b'}.items()})


def held_sources(root,head,*,source_head=None):
    """Read-only source qualification on exact target, no dispatch or native import."""
    root=Path(root).resolve()
    def git(*args):return subprocess.check_output(['git',*args],cwd=root,timeout=30)
    q.require(re.fullmatch('[0-9a-f]{40}',head) is not None and git('rev-parse','HEAD').decode().strip()==head
              and git('symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
              and not git('status','--porcelain','--untracked-files=no'),'SOURCE_HEAD')
    source=head if source_head is None else source_head
    for name,pin in PINS.items():
        p=root/name
        q.require(p.is_file() and not p.is_symlink() and p.resolve()==p,'SOURCE_PATH')
        raw=p.read_bytes()
        if name=='G1_RESEARCH_RULES.md' and source!=head:
            q.require(q.blob(git('show',source+':'+name))==pin and raw==git('show',head+':'+name),'SOURCE_ROOT')
        else:q.require(q.blob(raw)==pin and raw==git('show',head+':'+name),'SOURCE_PIN_'+name)
    rules=(root/'G1_RESEARCH_RULES.md').read_bytes()
    if source==head:q.require(not re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*
    # Source imports only after pin checks. No env construction or generated graph execution.
    from . import r6b11_curriculum as c
    on=c.project_scheduler((root/'m463_coverage_env.py').read_bytes())
    off=q.project_off_step(on)
    metric=q.bind_recovery((root/'m463_gate3_cp_eval.py').read_bytes())
    return dict(on=on,off=off,metric=metric,source_sha256={k:sha256(v.encode()).hexdigest()
                for k,v in (('on',on),('off',off))},runtime_authorized=False)


def paired_transport(original,feasible,metric):
    """Compare own-policy matched ON/OFF; do not equate divergent policy states."""
    for x in (original,feasible):
        q.require(x['on_anchor_sha']==x['off_anchor_sha'] and x['on_key_sha']==x['off_key_sha'],
                  'WITHIN_POLICY_PAIR')
    q.require(original['initial_sha']==feasible['initial_sha'] and original['on_key_sha']==feasible['on_key_sha'],
              'TRANSPORT_PAIR')
    o=q.paired_window(original['off'],original['on'],metric)
    f=q.paired_window(feasible['off'],feasible['on'],metric)
    matched=bool(original['stratum']==feasible['stratum'])
    return dict(original=o,feasible=f,event_stratum_matched=matched,
                descriptive_only=True,m30_preservation_verified=False,**q.DENIALS)


def guided_action(xp,distribution,raw,offset):
    """Use the admitted feasible postprocessor exactly once on shifted raw z.

    Caller must bind the pinned F distribution and preserve zero-offset identity.
    Search actions and shifted logits are not PPO samples.
    """
    q.require(raw.shape==offset.shape and raw.shape[-1]==29 and raw.dtype==offset.dtype==xp.float32,
              'GUIDED_ACTION_SCHEMA')
    shifted=raw+offset
    # Preserve signed zero and all bits in the zero-offset baseline.
    shifted=xp.where(offset==0,raw,shifted)
    action=distribution.postprocess(shifted)
    q.require(action.shape==raw.shape and action.dtype==xp.float32,'GUIDED_ACTION_OUTPUT')
    return action,shifted


def capture_physical(jax,env,before,after,action,layout,native_model,*,lc_replay,off,
                     failure_path=None,tick=-1,arm=-1,project_tick=None):
    """Supplement the exact primary row replay; no environment step here."""
    from . import r6b4_diagnostic as d
    producer=d.project_tick if project_tick is None else project_tick
    row,w,raw=producer(jax,before,after,action,layout,native_model,lc_replay=lc_replay,
                             failure_path=failure_path,tick=tick,arm=arm)
    live=~(row['terminal']|row['truncation'])
    frames=np.asarray(jax.device_get(jax.vmap(lambda data:q.physical_frame(jax.numpy,env,data))(after.data)))
    delta=np.stack([np.asarray(jax.device_get(after.info[k])) for k in ('h4_actual_dx','h4_actual_dy')],axis=-1)
    command=np.asarray(raw['command'])
    n=len(live)
    q.require(frames.shape==(n,5) and delta.shape==(n,2) and command.shape==(n,3)
              and frames.dtype==delta.dtype==command.dtype==np.float32
              and np.isfinite(frames[live]).all() and np.isfinite(delta).all()
              and np.isfinite(command).all(),'PHYSICAL_CAPTURE')
    actual=np.any(delta!=0,axis=1)
    q.require(not np.any(actual&~row['event']) and (not off or not actual.any()),'ACTUAL_PUSH')
    # Autoreset frames are masked, never physical terminal successors.
    frames=np.where(live[:,None],frames,np.float32(0))
    side=dict(frames=frames,command=command,scheduled=row['event'].copy(),delta=delta,
              live=live,off_sham=bool(off))
    if project_tick is not None:
        from .r6b12_binding import FIELDS
        q.require(set(FIELDS)<=set(raw),'CHAIN_WITNESS')
        side.update({k:np.asarray(raw[k]).copy() for k in FIELDS})
    return row,w,side


class Charge:
    """Reserve full padded branch cost before invocation; actual charge is future native witness."""
    def __init__(self,cap):
        q.require(type(cap) is int and cap>0,'CHARGE_CAP')
        self.cap=cap;self.used=0;self.rows=[];self.labels=set()

    def reserve(self,label,lanes,ticks):
        q.require(type(lanes) is int and lanes>0 and type(ticks) is int and ticks>0
                  and self.used+lanes*ticks<=self.cap and label not in self.labels,'CHARGE')
        self.used+=lanes*ticks;self.labels.add(label);self.rows.append((label,lanes,ticks))


def guided_search(evaluate,*,anchor_sha,discovery_key,confirm_key,seed,horizon,intervention,
                  rounds,candidates,elites,radius,initial_std,std_floor,linear_limit,yaw_limit,
                  charge,branch_lanes):
    """Held algorithm; evaluate must later bind actual native clone/keys/transport.

    No simulator imported here. Returns diagnostic receipts, never learning credit.
    Separate OFF reference per continuation-key set is the caller's charged duty.
    """
    q.require(horizon==250 and type(intervention) is int and 1<=intervention<horizon
              and type(rounds) is int and rounds>0 and type(candidates) is int and 2<=elites<=candidates
              and np.isfinite([radius,initial_std,std_floor]).all() and 0<std_floor<=initial_std<=radius
              and discovery_key!=confirm_key,'GUIDED_CONTRACT')
    mean=np.zeros((intervention,29),np.float32);std=np.full_like(mean,initial_std)
    zero=mean.copy();all_rows=[]
    limits=dict(linear_limit=linear_limit,yaw_limit=yaw_limit)
    def call(label,off,key):
        charge.reserve(anchor_sha+':'+label,branch_lanes,horizon)
        r=evaluate(off.copy(),key)
        q.require(r['anchor_sha']==anchor_sha and r['key_sha']==key
                  and r['offset_sha']==q.offset_pin(off),'GUIDED_RECEIPT')
        all_rows.append(dict(label=label,**r))
        return r
    baseline=call('discovery_base',zero,discovery_key)
    winner=None;winner_offset=None
    for j in range(rounds):
        x=q.offsets(seed+j,mean,std,count=candidates,radius=radius)
        receipts=[call(f'round{j}_candidate{i}',a,discovery_key) for i,a in enumerate(x)]
        for i,r in enumerate(receipts):
            if not q.strict_improvement(baseline['result'],r['result'],**limits):continue
            if winner is None or q.strict_improvement(winner['result'],r['result'],**limits):
                winner=r;winner_offset=x[i].copy()
        new=q.update_elites(x,[r['result'] for r in receipts],elites=elites,
                            radius=radius,std_floor=std_floor,**limits)
        if new is None:break
        mean,std=new['mean'],new['std']
    if winner is None:
        return dict(status='NO_SAFE_WINNER_HOLD',receipts=all_rows,**q.DENIALS)
    b=call('confirm_base',zero,confirm_key)
    s=call('confirm_sequence',winner_offset,confirm_key)
    f=call('confirm_first',q.first_action_only(winner_offset),confirm_key)
    result=q.confirmation(baseline,winner,b,s,f,winner_offset,**limits)
    return dict(status='DIAGNOSTIC_ONLY',receipts=all_rows,winner_offset=winner_offset,
                confirmation=result,**q.DENIALS)


def runtime(*args,**kwargs):
    raise RuntimeError('R6B13_NATIVE_BINDING_AND_AUTHORIZATION_HOLD')
,rules),'ACTIVE_MARKER')
    # Source imports only after pin checks. No env construction or generated graph execution.
    from . import r6b11_curriculum as c
    on=c.project_scheduler((root/'m463_coverage_env.py').read_bytes())
    off=q.project_off_step(on)
    metric=q.bind_recovery((root/'m463_gate3_cp_eval.py').read_bytes())
    return dict(on=on,off=off,metric=metric,source_sha256={k:sha256(v.encode()).hexdigest()
                for k,v in (('on',on),('off',off))},runtime_authorized=False)


def paired_transport(original,feasible,metric):
    """Compare own-policy matched ON/OFF; do not equate divergent policy states."""
    for x in (original,feasible):
        q.require(x['on_anchor_sha']==x['off_anchor_sha'] and x['on_key_sha']==x['off_key_sha'],
                  'WITHIN_POLICY_PAIR')
    q.require(original['initial_sha']==feasible['initial_sha'] and original['on_key_sha']==feasible['on_key_sha'],
              'TRANSPORT_PAIR')
    o=q.paired_window(original['off'],original['on'],metric)
    f=q.paired_window(feasible['off'],feasible['on'],metric)
    matched=bool(original['stratum']==feasible['stratum'])
    return dict(original=o,feasible=f,event_stratum_matched=matched,
                descriptive_only=True,m30_preservation_verified=False,**q.DENIALS)


def guided_action(xp,distribution,raw,offset):
    """Use the admitted feasible postprocessor exactly once on shifted raw z.

    Caller must bind the pinned F distribution and preserve zero-offset identity.
    Search actions and shifted logits are not PPO samples.
    """
    q.require(raw.shape==offset.shape and raw.shape[-1]==29 and raw.dtype==offset.dtype==xp.float32,
              'GUIDED_ACTION_SCHEMA')
    shifted=raw+offset
    # Preserve signed zero and all bits in the zero-offset baseline.
    shifted=xp.where(offset==0,raw,shifted)
    action=distribution.postprocess(shifted)
    q.require(action.shape==raw.shape and action.dtype==xp.float32,'GUIDED_ACTION_OUTPUT')
    return action,shifted


def capture_physical(jax,env,before,after,action,layout,native_model,*,lc_replay,off,
                     failure_path=None,tick=-1,arm=-1,project_tick=None):
    """Supplement the exact primary row replay; no environment step here."""
    from . import r6b4_diagnostic as d
    producer=d.project_tick if project_tick is None else project_tick
    row,w,raw=producer(jax,before,after,action,layout,native_model,lc_replay=lc_replay,
                             failure_path=failure_path,tick=tick,arm=arm)
    live=~(row['terminal']|row['truncation'])
    frames=np.asarray(jax.device_get(jax.vmap(lambda data:q.physical_frame(jax.numpy,env,data))(after.data)))
    delta=np.stack([np.asarray(jax.device_get(after.info[k])) for k in ('h4_actual_dx','h4_actual_dy')],axis=-1)
    command=np.asarray(raw['command'])
    n=len(live)
    q.require(frames.shape==(n,5) and delta.shape==(n,2) and command.shape==(n,3)
              and frames.dtype==delta.dtype==command.dtype==np.float32
              and np.isfinite(frames[live]).all() and np.isfinite(delta).all()
              and np.isfinite(command).all(),'PHYSICAL_CAPTURE')
    actual=np.any(delta!=0,axis=1)
    q.require(not np.any(actual&~row['event']) and (not off or not actual.any()),'ACTUAL_PUSH')
    # Autoreset frames are masked, never physical terminal successors.
    frames=np.where(live[:,None],frames,np.float32(0))
    side=dict(frames=frames,command=command,scheduled=row['event'].copy(),delta=delta,
              live=live,off_sham=bool(off))
    if project_tick is not None:
        from .r6b12_binding import FIELDS
        q.require(set(FIELDS)<=set(raw),'CHAIN_WITNESS')
        side.update({k:np.asarray(raw[k]).copy() for k in FIELDS})
    return row,w,side


class Charge:
    """Reserve full padded branch cost before invocation; actual charge is future native witness."""
    def __init__(self,cap):
        q.require(type(cap) is int and cap>0,'CHARGE_CAP')
        self.cap=cap;self.used=0;self.rows=[];self.labels=set()

    def reserve(self,label,lanes,ticks):
        q.require(type(lanes) is int and lanes>0 and type(ticks) is int and ticks>0
                  and self.used+lanes*ticks<=self.cap and label not in self.labels,'CHARGE')
        self.used+=lanes*ticks;self.labels.add(label);self.rows.append((label,lanes,ticks))


def guided_search(evaluate,*,anchor_sha,discovery_key,confirm_key,seed,horizon,intervention,
                  rounds,candidates,elites,radius,initial_std,std_floor,linear_limit,yaw_limit,
                  charge,branch_lanes):
    """Held algorithm; evaluate must later bind actual native clone/keys/transport.

    No simulator imported here. Returns diagnostic receipts, never learning credit.
    Separate OFF reference per continuation-key set is the caller's charged duty.
    """
    q.require(horizon==250 and type(intervention) is int and 1<=intervention<horizon
              and type(rounds) is int and rounds>0 and type(candidates) is int and 2<=elites<=candidates
              and np.isfinite([radius,initial_std,std_floor]).all() and 0<std_floor<=initial_std<=radius
              and discovery_key!=confirm_key,'GUIDED_CONTRACT')
    mean=np.zeros((intervention,29),np.float32);std=np.full_like(mean,initial_std)
    zero=mean.copy();all_rows=[]
    limits=dict(linear_limit=linear_limit,yaw_limit=yaw_limit)
    def call(label,off,key):
        charge.reserve(anchor_sha+':'+label,branch_lanes,horizon)
        r=evaluate(off.copy(),key)
        q.require(r['anchor_sha']==anchor_sha and r['key_sha']==key
                  and r['offset_sha']==q.offset_pin(off),'GUIDED_RECEIPT')
        all_rows.append(dict(label=label,**r))
        return r
    baseline=call('discovery_base',zero,discovery_key)
    winner=None;winner_offset=None
    for j in range(rounds):
        x=q.offsets(seed+j,mean,std,count=candidates,radius=radius)
        receipts=[call(f'round{j}_candidate{i}',a,discovery_key) for i,a in enumerate(x)]
        for i,r in enumerate(receipts):
            if not q.strict_improvement(baseline['result'],r['result'],**limits):continue
            if winner is None or q.strict_improvement(winner['result'],r['result'],**limits):
                winner=r;winner_offset=x[i].copy()
        new=q.update_elites(x,[r['result'] for r in receipts],elites=elites,
                            radius=radius,std_floor=std_floor,**limits)
        if new is None:break
        mean,std=new['mean'],new['std']
    if winner is None:
        return dict(status='NO_SAFE_WINNER_HOLD',receipts=all_rows,**q.DENIALS)
    b=call('confirm_base',zero,confirm_key)
    s=call('confirm_sequence',winner_offset,confirm_key)
    f=call('confirm_first',q.first_action_only(winner_offset),confirm_key)
    result=q.confirmation(baseline,winner,b,s,f,winner_offset,**limits)
    return dict(status='DIAGNOSTIC_ONLY',receipts=all_rows,winner_offset=winner_offset,
                confirmation=result,**q.DENIALS)


def runtime(*args,**kwargs):
    raise RuntimeError('R6B13_NATIVE_BINDING_AND_AUTHORIZATION_HOLD')
