"""Held R6B13 physical utility and CEM primitives. No simulator dispatch/fit."""
import ast
from hashlib import sha1, sha256
import numpy as np

KEYS=('vx','vy','yaw_rate','height','tilt_deg')
BANDS=np.array([.1,.1,.1,.05,5.],dtype=np.float64)
BAD=('joint','ctrl','force','foot','terminal')
BREAK=('boundary','timeout','truncation','changed','terminal')
PINS={'m463_gate3_cp_eval.py':'3ddedd2e87b84246811149c53a9b6f28c84cc05e',
      'm463_coverage_env.py':'fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b'}
DENIALS=dict(fit_authorized=False,training_authorized=False,learning_verified=False,
             promotion_authorized=False,production_release_ready=False,
             causal_effect_verified=False,ppo_replay_authorized=False)


def require(ok,reason):
    if not bool(ok):
        raise ValueError('R6B13_'+reason)


def blob(raw):
    return sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()


def bind_recovery(raw):
    """Extract only the frozen pure metric, never import the legacy evaluator."""
    require(blob(raw)==PINS['m463_gate3_cp_eval.py'],'EVALUATOR_PIN')
    found=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)
           and n.name=='matched_off_recovery']
    require(len(found)==1,'RECOVERY_FUNCTION')
    import math
    scope={'math':math}
    node=ast.Module(body=found,type_ignores=[])
    exec(compile(node,'<frozen recovery metric>','exec'),scope)
    return scope['matched_off_recovery']


def project_off_step(source):
    """Diagnostic sham: preserve scheduler/RNG metadata, suppress physical kick.

    OFF event flags denote scheduled sham, never actual exposure or PPO data.
    Separate graph/actual delta/command/fullstate qualification remains held.
    """
    anchor='    updated_qvel = state.data.qvel.at[:2].add(world_delta)\n'
    edit='    world_delta = jp.zeros_like(world_delta)\n'
    require(source.count(anchor)==1 and edit not in source,'OFF_ANCHOR')
    out=source.replace(anchor,edit+anchor,1)
    require(out.replace(edit,'',1)==source,'OFF_REVERSE')
    compile(out,'<held OFF scheduler>','exec')
    return out


def physical_frame(xp,env,data):
    """Same native quantities as frozen evaluator, not noisy actor observation."""
    vel=env.get_local_linvel(data,'pelvis')
    yaw=env.get_gyro(data,'pelvis')[2]
    gravity=env.get_gravity(data,'torso')[-1]
    return xp.stack((vel[0],vel[1],yaw,data.qpos[2],
                     xp.degrees(xp.arccos(xp.clip(gravity,-1.,1.)))))


def validate_window(w,horizon):
    require(set(w)=={'frames','command','episode','tick','scheduled','delta','lc_label',*BAD,*BREAK},'WINDOW_SCHEMA')
    n=len(w['frames'])
    require(0<n<=horizon and w['frames'].shape==(n,5) and w['command'].shape==(n,3)
            and w['delta'].shape==(n,2),'WINDOW_SHAPE')
    for k in ('frames','command','delta'):
        require(w[k].dtype==np.float32 and np.isfinite(w[k]).all(),'FIELD_'+k)
    for k in set(BAD+BREAK+('scheduled',)):
        require(w[k].shape==(n,) and w[k].dtype==np.bool_,'FLAG_'+k)
    for k in ('tick','episode'):
        require(w[k].shape==(n,) and w[k].dtype==np.int32,'INDEX_'+k)
    require(np.array_equal(np.diff(w['tick']),np.ones(n-1,np.int32)),'TICK_ORDER')
    require(w['lc_label'] in ('SAFE_SUCCESS','INCOMPLETE','UNKNOWN','UNSAFE','NOT_APPLICABLE'),'LC_LABEL')
    actual=np.any(w['delta']!=0,axis=1)
    require(not np.any(actual&~w['scheduled']),'UNSCHEDULED_IMPULSE')
    complete=(n==horizon and not any(w[k].any() for k in BREAK)
              and np.all(w['episode']==w['episode'][0]) and np.all(w['command']==w['command'][0]))
    safe=not any(w[k].any() for k in BAD)
    return bool(complete),bool(safe),actual


def paired_window(off,on,metric,*,horizon=250):
    """Single-push physical endpoint; strict LC label remains untouched.

    Inputs start with the actual event row, not the post-event decision row.
    Unsafe original transport can have physical recovery but no positive utility.
    """
    require(horizon in (100,250),'HORIZON')
    oc,os,oa=validate_window(off,horizon); nc,ns,na=validate_window(on,horizon)
    require(not oa.any() and off['lc_label']=='NOT_APPLICABLE','OFF_SHAM')
    require(on['lc_label']!='NOT_APPLICABLE' and na[0] and on['scheduled'][0]
            and off['scheduled'][0] and off['tick'][0]==on['tick'][0]
            and off['episode'][0]==on['episode'][0]
            and np.array_equal(off['command'][0],on['command'][0]),'PAIR_ORIGIN')
    # Later actual push or later scheduled sham makes a single-event comparison ambiguous.
    complete=oc and nc and not na[1:].any() and not off['scheduled'][1:].any() and not on['scheduled'][1:].any()
    res=dict(horizon=horizon,comparable=bool(complete),strict_safe=bool(ns),off_strict_safe=bool(os),
             physical_recovered=None,stable_tail=None,recovery_s=None,error=None,linear_rms=None,yaw_rms=None,
             off_linear_rms=None,off_yaw_rms=None,lc_label=on['lc_label'],**DENIALS)
    if not complete:return res
    a,b=off['frames'].astype(np.float64),on['frames'].astype(np.float64)
    if not np.array_equal(off['command'],on['command']):return dict(res,comparable=False)
    rows=lambda x:[dict(zip(KEYS,map(float,row))) for row in x]
    m=metric(rows(a),rows(b),window_steps=horizon,consecutive=10,dt_s=.02)
    require(m['n_common_steps']==horizon and m['window_steps']==horizon,'METRIC_WINDOW')
    error=np.abs(b-a)/BANDS
    cmd=on['command'].astype(np.float64)
    rms=lambda x:(float(np.sqrt(np.mean(np.sum((x[:,:2]-cmd[:,:2])**2,axis=1)))),
                  float(np.sqrt(np.mean((x[:,2]-cmd[:,2])**2))))
    lin,yaw=rms(b); olin,oyaw=rms(a)
    return dict(res,physical_recovered=bool(m['recovered']),stable_tail=bool(np.all(error[-10:]<=1)),
                recovery_s=m['recovery_s'],error=float(error.mean()),linear_rms=lin,yaw_rms=yaw,
                off_linear_rms=olin,off_yaw_rms=oyaw)


def utility_key(result,*,linear_limit,yaw_limit):
    """Explicit prospective absolute-command limits; no default new threshold."""
    require(np.isfinite([linear_limit,yaw_limit]).all() and min(linear_limit,yaw_limit)>=0,'TRACK_LIMIT')
    if result['horizon']!=250 or not all(result[k] is True for k in ('comparable','strict_safe','off_strict_safe','physical_recovered','stable_tail')):return None
    t,e,l,y=(result[k] for k in ('recovery_s','error','linear_rms','yaw_rms'))
    require(np.isfinite([t,e,l,y]).all() and 0<t<=5 and min(e,l,y)>=0,'UTILITY')
    if l>linear_limit or y>yaw_limit:return None
    return (t,e,l,y)


def strict_improvement(base,candidate,*,linear_limit,yaw_limit):
    # Invalid/censored baseline never serves as a favorable comparison.
    if base['comparable'] is not True:return False
    c=utility_key(candidate,linear_limit=linear_limit,yaw_limit=yaw_limit)
    b=utility_key(base,linear_limit=linear_limit,yaw_limit=yaw_limit)
    return c is not None and (b is None or c<b)


def offsets(seed,mean,std,*,count,radius):
    """Bounded raw Gaussian offsets; transport must be applied after addition."""
    require(type(seed) is int and seed>=0 and type(count) is int and count>=2
            and np.isfinite(radius) and radius>0,'SEARCH_CONTRACT')
    require(mean.shape==std.shape and mean.ndim==2 and mean.shape[1]==29
            and mean.shape[0]>0 and mean.dtype==std.dtype==np.float32
            and np.isfinite(mean).all() and np.isfinite(std).all()
            and np.all(std>0) and np.all(np.abs(mean)<=radius),'SEARCH_SHAPE')
    x=np.random.default_rng(seed).normal(mean,std,size=(count,*mean.shape))
    return np.clip(x,-radius,radius).astype(np.float32)


def update_elites(samples,results,*,elites,radius,std_floor,linear_limit,yaw_limit):
    require(samples.ndim==3 and samples.shape[-1]==29 and samples.dtype==np.float32
            and np.isfinite(samples).all() and np.all(np.abs(samples)<=radius)
            and len(results)==len(samples) and type(elites) is int and 1<elites<=len(samples)
            and np.isfinite([radius,std_floor]).all() and 0<std_floor<=radius,'ELITE_SCHEMA')
    keys=[utility_key(r,linear_limit=linear_limit,yaw_limit=yaw_limit) for r in results]
    ids=sorted((i for i,k in enumerate(keys) if k is not None),key=lambda i:(keys[i],i))
    if len(ids)<elites:return None
    chosen=samples[ids[:elites]].astype(np.float64)
    return dict(ids=ids[:elites],mean=chosen.mean(axis=0).astype(np.float32),
                std=np.maximum(chosen.std(axis=0),std_floor).astype(np.float32))


def first_action_only(sequence):
    require(sequence.ndim==2 and sequence.shape[1]==29 and len(sequence)>0
            and sequence.dtype==np.float32 and np.isfinite(sequence).all(),'SEQUENCE')
    result=np.zeros_like(sequence); result[0]=sequence[0]
    return result


def offset_pin(sequence):
    require(sequence.dtype==np.float32 and sequence.ndim==2 and sequence.shape[1]==29
            and np.isfinite(sequence).all(),'OFFSET_PIN')
    return sha256(sequence.astype('<f4',copy=False).tobytes()).hexdigest()


def confirmation(discovery_base,discovery,base,sequence,first,offset,*,linear_limit,yaw_limit):
    """Separate confirmation of full sequence and first action; no fit authority.

    Receipt identity fields must be produced by a later exact native binding.
    """
    records=(discovery_base,discovery,base,sequence,first)
    require(len({x['anchor_sha'] for x in records})==1 and
            discovery_base['key_sha']==discovery['key_sha'] and
            len({x['key_sha'] for x in records[2:]})==1 and
            discovery['key_sha']!=base['key_sha'],'CONFIRM_IDENTITY')
    for r in records:
        for k in ('anchor_sha','key_sha','offset_sha'):
            require(isinstance(r[k],str) and len(r[k])==64 and all(c in '0123456789abcdef' for c in r[k]),'CONFIRM_PIN')
    require(discovery['offset_sha']==sequence['offset_sha']==offset_pin(offset)
            and discovery_base['offset_sha']==base['offset_sha']==offset_pin(np.zeros_like(offset))
            and first['offset_sha']==offset_pin(first_action_only(offset)),'CONFIRM_OFFSET')
    limits=dict(linear_limit=linear_limit,yaw_limit=yaw_limit)
    found=strict_improvement(discovery_base['result'],discovery['result'],**limits)
    seq=found and strict_improvement(base['result'],sequence['result'],**limits)
    one=found and strict_improvement(base['result'],first['result'],**limits)
    return dict(sequence_improved=seq,first_action_improved=one,
                single_action_support=seq and one,**DENIALS)


def planned_charge(*,prefix_lanes,prefix_ticks,anchors,branch_lanes,horizon,rounds,candidates,off_lanes,off_windows):
    """Conservative cap: full padded lanes, baseline + search + three confirmation arms + duplicate."""
    vals=(prefix_lanes,prefix_ticks,anchors,branch_lanes,horizon,rounds,candidates,off_lanes,off_windows)
    require(all(type(v) is int and v>0 for v in vals) and horizon in (100,250),'BUDGET')
    prefix=2*prefix_lanes*prefix_ticks
    off=off_lanes*off_windows*horizon
    guided=anchors*branch_lanes*((1+rounds*candidates+3)*horizon+1)
    return dict(prefix=prefix,off=off,guided=guided,total=prefix+off+guided,
                runtime_authorized=False)


def runtime(*args,**kwargs):
    raise RuntimeError('R6B13_NATIVE_FIT_PPO_HOLD')
