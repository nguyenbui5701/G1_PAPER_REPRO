"""Held fixed-policy experience continuation; no runtime dispatch or fit.

Diagnostic chronology is not a committed PPO rollout or resumable fullstate.
The original production projection, counters, D01-D04 and gates stay frozen.
"""
import numpy as np

BLOCKS = 7
TICKS = 32
LANES = 8192
SCOPE = dict(blocks=BLOCKS, ticks=BLOCKS*TICKS, native_steps_max=BLOCKS*TICKS*LANES,
             reset_lanes=LANES, actual_resets=1, optimizer_updates=0,
             normalizer_updates=0, production_committed_rollouts=0, fit_steps=0)


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_R6B6_'+key)


def frozen_witness(xp, env_steps, adam, norm, head, head_adam, blocks):
    """Bind diagnostic clock separately; never forge advancement of M30."""
    from .rollout_binding import continuation_witness
    return ((blocks>=0)&(blocks<BLOCKS)&
            continuation_witness(xp,env_steps,adam,norm,head,head_adam,xp.zeros_like(blocks)))


def _support_precheck(old):
    """Only replace production counter predicates in an isolated projection."""
    counter='continuation_witness('
    replacement='_r6b6_frozen_witness('
    anchor='    return dict(valid=valid,lc_valid=lc_valid,wrapper_ok=wrapper_ok,identity_ok=identity_ok,\n'
    addition=('    following=sidecar._replace(scale=new_scale,rollouts=sidecar.rollouts+1,\n'
              '        census=c1,sparse_seen=seen_candidate)\n'
              '    return dict(diagnostic_sidecar=following,valid=valid,lc_valid=lc_valid,wrapper_ok=wrapper_ok,identity_ok=identity_ok,\n')
    require(old.count(counter)==2 and replacement not in old and old.count(anchor)==1,
            'PRECHECK_ANCHORS')
    out=old.replace(counter,replacement).replace(anchor,addition,1)
    require(out.replace(addition,anchor,1).replace(replacement,counter)==old,'PRECHECK_REVERSE')
    compile(out,'<R6B6 held support precheck>','exec')
    return out


def project_support_precheck(raw):
    from . import r5g2_scan as g, r6b5_qualification as previous
    previous.pin(g,previous.R5G2_BLOB)
    return _support_precheck(g.project_precheck(raw))


def _support_scan(old):
    cut='    return result\n'
    extra=('    result["diagnostic_next_env"]=state\n'
           '    result["diagnostic_next_key"]=new_key\n')
    require(old.count(cut)==1 and extra not in old,'SCAN_ANCHORS')
    out=old.replace(cut,extra+cut,1)
    require(out.replace(extra,'',1)==old,'SCAN_REVERSE')
    compile(out,'<R6B6 held support scan>','exec')
    return out


def project_support_scan(source):
    from . import r5g2_scan as g, r6b5_qualification as previous
    previous.pin(g,previous.R5G2_BLOB)
    return _support_scan(g.project_scan(source))


def replay_block(arrays, block, state):
    """Existing V4 reader ABI, diagnostic ONLY. No production receipt is written.

    Caller must pin each original block artifact and its own descriptor before
    this function. Block clock is 1..7, continuous across physical resets of
    individual episodes, without optimizer updates or host epoch resets.
    """
    from . import experience_store as store
    require(type(block) is int and 1<=block<=BLOCKS,'BLOCK')
    return store.replay(arrays,dict(committed_rollouts=1,sidecar_rollouts=block),state)


def support_summary(support):
    """Report existing per-split support floors, NEVER substitute for full D01."""
    from .core import lane_plan
    plan=lane_plan(); allowed=set(plan['sparse']); used=set(); counts={}
    groups=('train','validation','test')
    strata={}
    for split in groups:
        counts[split]={'ordinary':0,'recovery':0}
        strata[split]={name:dict(motion=[0]*6,learning=0,protected=0)
                       for name in ('ordinary','recovery')}
    learning=set(plan['learning'])
    for split,stratum,epoch,lane,episode,motion in support:
        require(split in groups and stratum in (0,1) and epoch==1 and lane in allowed
                and plan['split'][lane]==split and episode>=0 and 0<=motion<6,'SUPPORT_ID')
        key=(lane,stratum)
        require(key not in used,'SUPPORT_DUPLICATE')
        used.add(key);name=('ordinary','recovery')[stratum]
        counts[split][name]+=1
        strata[split][name]['motion'][motion]+=1
        strata[split][name]['learning' if lane in learning else 'protected']+=1
    floors=all(x['ordinary']>=256 and x['recovery']>=32 for x in counts.values())
    return dict(counts=counts,strata=strata,support_floors_met=floors,D01=False,diagnostic_only=True,
                fit_authorized=False,production_release_ready=False)


def credit_summary(tag, valid, selected, kind, age):
    """Read-only actual LC tag and selected recovery support, not advantage/skill."""
    shape=tag.shape
    require(len(shape)==2 and shape[1]==32 and tag.dtype==kind.dtype==age.dtype==np.int32
            and kind.shape==age.shape==valid.shape==shape and valid.dtype==np.bool_
            and selected.shape==(shape[0],) and selected.dtype==np.bool_, 'CREDIT_SCHEMA')
    require(np.all((tag>=0)&(tag<=4095)) and np.all((kind>=0)&(kind<=2))
            and np.all((age>=0)&(age<=100)), 'CREDIT_RANGE')
    eligible=(tag&1)!=0;safe=(tag&2)!=0
    positive=(tag&(8|32|128|256|1024))!=0
    unsafe=eligible&~safe
    require(not np.any(positive&~(eligible&safe)),'UNSAFE_POSITIVE_CREDIT')
    chosen=valid&selected[:,None]; rec=valid&(kind>0)&(age>=1)&(age<=100)
    n=lambda a:int(a.sum())
    return dict(eligible=n(eligible),safe=n(eligible&safe),unsafe=n(unsafe),positive=n(positive),
                selected_valid=n(chosen),selected_recovery=n(chosen&rec),
                selected_recovery_lanes=n(selected&rec.any(axis=1)),
                selected_positive=n(chosen&positive),selected_unsafe=n(chosen&unsafe),
                transfer_positive=n((tag&128)!=0),final_positive=n((tag&256)!=0),
                confirm_safe=n((tag&512)!=0),learning_verified=False)


def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_R6B6_EXECUTION_HOLD')


# Held R6B.6 continuation: one diagnostic namespace, no production receipt.
from hashlib import sha256
from pathlib import Path
import inspect
import json
import os
import re
import shutil

BASE = 'fac23f5f366b97b017227fe392af4fa2731b5d44'
PRIOR_RELEASE = 'fe3cccb0b855bc3606705526b125e2b5869ba417'
ROOT = 'G1_RESEARCH_RULES.md'
ROOT_BLOB = 'f9bec849242076191b0468e04d31f28e0a8c564d'
OLD = b'H4IARL_CAP1_R6B5_NATIVE_R1_GO: '
CLOSED = b'H4IARL_CAP1_R6B5_NATIVE_R1_CONSUMED: '
ID = 'H4IARL_CAP1_R6B6_SUPPORT_GO'
MARKER = ID.encode()+b': '
OUT = 'm463_runs/m470_h4_m42_cap_r6b6_support'
LAUNCHER = 'm463_iarl_cap1_r6b6_support_launcher.sh'
PARENT = '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'
NUMERIC = '481aa178d2713b43500e14b64db7c7fa5febd06ccd1ed31d5fb66f86eb955d6e'
GENERATED = '2fc9b2f33a80e9f30f15ded388f443d1a43129cd26a6963bcae9ea43257aadcb'
SOURCE_FILES = {'research/active_recovery/cap1/r6b6_qualification.py',
                'research/active_recovery/cap1/test_r6b6_qualification.py', LAUNCHER}
DOCS = {'docs/research_rules/'+n+'.md' for n in
        ('CURRENT_STATE','ACTIVE_EXPERIMENT','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX','M41_IARL_RAC')}
SCOPE = dict(SCOPE,constructor_calls=1,abstract_reset_traces=1,watchdog_seconds=3600)
MIB = 1024**2
DISK_CAP = 336*MIB
TRACE_FIELDS = ('boundary','assigned','nominal','event','repeat','terminal','timeout',
                'changed','unsafe','eligible','complete','completion_bad','motion',
                'actor_motion','assign_motion','age')
COUNTERS = dict(env_steps=25690112,adam=3920,normalizer=426770432.0,
                head=0,head_adam=0,epoch_started=1)
CHECKS = frozenset(('lc_valid','flags_ok','wrapper_ok','scale_ok','source_ok',
    'identity_ok','protected_ok','experience_ok','census_ok','epoch_ok','rollout_ok',
    'online_ok','action_ok','increment_ok','continuation_ok'))
DENIALS = dict(training_authorized=False,promotion_authorized=False,fit_authorized=False,
               production_release_ready=False,learning_verified=False,
               optimizer_updates=0,normalizer_updates=0,production_committed_rollouts=0)


def digest(raw):
    return sha256(raw).hexdigest()


def file_digest(path):
    from .r6b4_diagnostic import file_digest as read
    return read(path)


def exact(a,b):
    from .r6b5_qualification import exact as compare
    return compare(a,b)


def names(block):
    require(type(block) is int and 1<=block<=BLOCKS,'BLOCK_NUMBER')
    prefix=f'r6b6_block_{block:02d}'
    return tuple(prefix+s for s in ('_descriptor.json','_experience.npz','_trace.npz','_receipt.json'))


def caps():
    result={'attempt.json':65536,'transport.json':65536,
            'report.json':256*1024,'stop.json':256*1024}
    for b in range(1,BLOCKS+1):
        d,e,t,r=names(b)
        result.update({d:256*1024,e:48*MIB,t:4*MIB,r:256*1024})
    return result


def storage(out):
    out=Path(out);limits=caps()
    require(out.is_dir() and not out.is_symlink(),'STORAGE_DIR')
    total=0
    for path in out.iterdir():
        require(path.name in limits and path.is_file() and not path.is_symlink()
                and 0<path.stat().st_size<=limits[path.name],'STORAGE_FILE '+path.name)
        total+=path.stat().st_size
    require(total<=DISK_CAP and shutil.disk_usage(out).free>=2*1024**3,'STORAGE_TOTAL')
    return total


def read_json(path,cap=256*1024):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=cap,'JSON_FILE')
    raw=path.read_bytes()
    from .qualification_admission import canonical
    value=json.loads(raw)
    require(canonical(value)==raw,'JSON_CANONICAL')
    return value,digest(raw)


def pack_experience(payload,seen,state):
    """Original V4 compaction, without pretending this is a committed receipt."""
    from . import experience_store as store
    padded={k:np.concatenate((v[None],np.zeros((4,)+v.shape,v.dtype)),axis=0)
            for k,v in payload.items()}
    return store.compact(padded,dict(index=1,committed_rollouts=1),state[0],seen)


def online_summary(arrays,bits,tags):
    from . import experience_store as store,receipt
    raw,meta,_,flags=store.online_rows(arrays,0)
    require(bits.shape==(11,128) and bits.dtype==np.int32,'ONLINE_BITS')
    mask=receipt.online_masks(bits)
    planes=[flags[...,0]==1,np.all(raw[...,9:12]==raw[...,141:144],axis=-1)]
    planes.extend(flags[...,i]==0 for i in range(1,9))
    planes.append(mask)
    packed=np.stack([np.sum(p.astype(np.uint32)*np.left_shift(np.uint32(1),
        np.arange(32,dtype=np.uint32)),axis=1,dtype=np.uint32) for p in planes]).view(np.int32)
    require(np.array_equal(mask,store._flag(meta,'valid')) and np.array_equal(packed,bits),'ONLINE_REPLAY')
    return credit_summary(tags,mask,np.ones(128,bool),meta[...,7],meta[...,8])


def observation_edge(previous,arrays):
    """Exact dense and online temporal observations, including AutoReset returns."""
    from . import experience_store as store
    online,_,_,_=store.online_rows(arrays,0)
    dense=arrays['dense_raw'][0]
    for i,a in enumerate((dense,online)):
        require(exact(a[:,1:,:103],a[:,:-1,132:]),'WITHIN_BLOCK_OBS')
        if previous is not None:
            require(exact(previous[i],a[:,0,:103]),'CROSS_BLOCK_OBS')
    return tuple(a[:,-1,132:].copy() for a in (dense,online))


def initial_census():
    n=512
    return dict(phase=np.zeros(n,np.int32),motion=np.zeros(n,np.int32),
                last_age=np.full(n,-1,np.int32),event_age=np.full(n,-1,np.int32),
                prebad=np.zeros(n,bool),counts=np.zeros((n,6,9),np.int32))


def census_block(state,trace):
    """Independent NumPy replay of the existing learning-lane census outcomes.

    Only first-event L1 learning lanes (no repeat), no new recovery definition.
    Keep open assignments at the diagnostic boundary, never count them as success.
    """
    require(trace.shape==(32,512,len(TRACE_FIELDS)) and trace.dtype==np.int32,'TRACE_SCHEMA')
    require(np.all((trace[...,:12]==0)|(trace[...,:12]==1))
            and np.all((trace[...,12:15]>=0)&(trace[...,12:15]<6))
            and np.all((trace[...,15]>=0)&(trace[...,15]<640)),'TRACE_RANGE')
    s={k:v.copy() for k,v in state.items()}
    lane=np.arange(512)
    def add(mask,motion,category):
        s['counts'][lane,motion,category]+=mask.astype(np.int32)
    def finish(mask,status):
        m=mask&(s['phase']>0)
        add(m,s['motion'],status)
        s['phase'][m]=0
    for row in trace:
        b,a,nom,ev,repeat,terminal,timeout,changed,unsafe,eligible,complete,completion_bad=(
            row[:,i].astype(bool) for i in range(12))
        motion,actor,assigned,age=(row[:,i] for i in range(12,16))
        require(not np.any((a!=(b&~nom))|repeat|completion_bad
            |np.where(b,age!=0,age!=s['last_age']+1)|((s['last_age']<0)&~b)
            |(a&(assigned!=motion))),'CENSUS_CHRONOLOGY')
        finish(b&(s['phase']==1),5)
        finish(b&(s['phase']>1),4)
        add(a,motion,0);add(b&nom,motion,8)
        s['phase'][a]=1;s['motion'][a]=motion[a];s['prebad'][a]=False
        s['last_age']=age.copy()
        waiting=s['phase']==1
        changed=changed|(motion!=s['motion'])|(actor!=s['motion'])
        s['prebad']|=waiting&changed
        require(not np.any(ev&~waiting),'CENSUS_EVENT')
        reached=waiting&ev
        add(reached,s['motion'],6)
        s['event_age'][reached]=age[reached]
        add(waiting&~ev&terminal,s['motion'],7)
        finish(waiting&~ev&(terminal|timeout),5)
        s['phase'][reached]=2
        finish(reached&(unsafe|terminal),2)
        finish(reached&(s['prebad']|timeout),4)
        post=(s['phase']>=2)&~ev
        elapsed=age-s['event_age']
        require(not np.any((post&((elapsed<1)|(elapsed>100)))|
                           ((s['phase']==2)&post&(elapsed!=1))),'CENSUS_AGE')
        finish(post&(unsafe|terminal),2)
        finish(post&(changed|timeout),4)
        anchor=(s['phase']==2)&post
        finish(anchor&~eligible,4)
        s['phase'][anchor&eligible&(s['phase']==2)]=3
        active=(s['phase']==3)&post
        finish(active&complete&eligible,1)
        finish(active&(elapsed==100),3)
    require(int(s['counts'][...,0].sum())==int(s['counts'][...,1:6].sum())+
            int((s['phase']>0).sum()),'CENSUS_CONSERVATION')
    return s


def census_summary(s):
    a=s['counts']
    counts={k:int(a[...,i].sum()) for i,k in enumerate(('assigned','strict_success',
        'unsafe','incomplete','censored','not_reached','reached','preterminal','nominal'))}
    return dict(counts,open_waiting=int((s['phase']==1).sum()),
                open_recovery=int((s['phase']>=2).sum()),
                per_motion=a.sum(axis=0,dtype=np.int64).tolist())


def physical_capture(jp,data,derived,layout,postprocess):
    """Actual generated rows, compact source witness; no extra acting or loss."""
    from .core import lane_plan
    from . import census
    plan=lane_plan()
    raw=data.extras['policy_extras']['raw_action'];a=data.action
    x=data.extras['state_extras']
    if raw.shape!=a.shape or a.shape!=(8192,32,29) or raw.dtype!=jp.float32 or a.dtype!=jp.float32:
        raise ValueError('CAP1_R6B6_ACTION_SCHEMA')
    q,s,b,m=map(jp.asarray,layout)
    expected=postprocess(raw)
    req=q+s*a
    ok=jp.all(jp.isfinite(raw)&jp.isfinite(a)&(a==expected)&
              (jp.signbit(a)==jp.signbit(expected))&(jp.abs(a)<=1))
    ok=ok&jp.all((m==0)|((req>=b[:,0])&(req<=b[:,1])))
    ctrl=x['r12_ctrl_excess']
    ok=ok&jp.all(ctrl==0)
    tags=x['iarl_lc_credit_tag']
    if tags.shape!=(8192,32) or tags.dtype!=jp.int32:
        raise ValueError('CAP1_R6B6_CREDIT_SCHEMA')
    eligible=(tags&1)!=0;safe=(tags&2)!=0;positive=(tags&(8|32|128|256|1024))!=0
    ok=ok&jp.all((tags>=0)&(tags<=4095))&~jp.any(positive&~(eligible&safe))
    rows,rows_ok=census.project(data,derived,jp.asarray(plan['learning'],jp.int32))
    if tuple(rows._fields)!=TRACE_FIELDS:raise ValueError('CAP1_R6B6_CENSUS_FIELDS')
    trace=jp.stack([v.astype(jp.int32) for v in rows],axis=-1)
    ok=ok&rows_ok
    for v in rows:ok=ok&jp.all(jp.isfinite(v)&(v==v.astype(jp.int32)))
    return dict(ok=ok,trace=trace,online_tags=tags[jp.asarray(plan['online'],jp.int32)],
                ctrl_count=jp.sum(ctrl>0,dtype=jp.int32),
                unsafe_positive=jp.sum(positive&~(eligible&safe),dtype=jp.int32))


def project_native_scan(source):
    old=project_support_scan(source)
    cut='    return result\n'
    extra='    result["physical"]=cap1_physical(data,iarl_derived)\n'
    require(old.count(cut)==1 and extra not in old,'PHYSICAL_ANCHOR')
    out=old.replace(cut,extra+cut,1)
    require(out.replace(extra,'',1)==old,'PHYSICAL_REVERSE')
    compile(out,'<R6B6 native scan held>','exec')
    return out


def check_witness(w,block):
    require(w['status']=='ACTUAL_PRECHECK_CAPTURE' and set(w['checks'])==CHECKS
            and all(v is True for v in w['checks'].values())
            and len(w['details'])==181 and all(type(v) is int and v==0 for v in w['details'].values())
            and w['counters']==dict(COUNTERS,rollouts=block-1)
            and all(w[k] is True for k in ('valid','lc_valid','wrapper_ok','identity_ok'))
            and w['protected_rows']==245760 and w['learning_rows']==16384
            and w['lc_bad_rows']==w['replay_bad_rows']==0
            and w['optimizer_updates']==w['production_committed_rollouts']==0
            and w['training_authorized'] is False,'BLOCK_PRECHECK')


def key_value(value):
    a=np.asarray(value)
    require(a.shape==(2,) and a.dtype==np.uint32,'KEY_SCHEMA')
    return a.tolist()


def read_trace_npz(path,pin):
    import zipfile
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=4*MIB
            and file_digest(path)==pin,'TRACE_PIN')
    fields={'trace','online_tags','scale','counts','phase'}
    with zipfile.ZipFile(path) as z:
        info=z.infolist()
        require(len(info)==len(fields) and {v.filename for v in info}=={k+'.npy' for k in fields}
                and all(v.compress_type==zipfile.ZIP_STORED for v in info)
                and sum(v.file_size for v in info)<=4*MIB,'TRACE_ZIP')
    with np.load(path,allow_pickle=False) as a:
        result={k:a[k] for k in fields}
    require(file_digest(path)==pin,'TRACE_CHANGED')
    return result


def replay_saved_block(out,block,attempt,previous,state,cs,edge,scale,next_key,bindings):
    """Read immutable block descriptor and evidence, never trust a producer PASS."""
    from . import experience_store as store
    d,e,t,r=names(block);out=Path(out)
    desc,dp=read_json(out/d);rec,rp=read_json(out/r)
    require(desc['block']==rec['block']==block and desc['attempt_sha256']==rec['attempt_sha256']==attempt
            and desc['previous_receipt']==rec['previous_receipt']==previous
            and rec['descriptor_sha256']==dp and desc['bindings']==bindings
            and desc['native_steps']==262144 and desc['status']=='DIAGNOSTIC_BLOCK'
            and all(desc[k]==v and rec[k]==v for k,v in DENIALS.items()),'BLOCK_LINEAGE')
    w=desc['precheck'];check_witness(w,block)
    require(w['attempt_sha256']==attempt and w['release_head']==bindings['release_head']
            and w['generated_sha256']==bindings['generated']
            and w['source_projection_sha256']==bindings['scan']
            and w['precheck_sha256']==bindings['precheck'],'BLOCK_SOURCE')
    for k in ('key_before','key_after'):
        require(type(desc[k]) is list and len(desc[k])==2 and
                all(type(v) is int and 0<=v<2**32 for v in desc[k]),'KEY_VALUE')
    require(desc['key_before']!=desc['key_after']
            and (next_key is None or desc['key_before']==next_key),'KEY_CONTINUITY')
    require((out/e).is_file() and not (out/e).is_symlink()
            and 0<(out/e).stat().st_size<=48*MIB
            and file_digest(out/e)==rec['experience_sha256'],'EXPERIENCE_PIN')
    arrays=store._read_file(out/e,dp)
    require(file_digest(out/e)==rec['experience_sha256'],'EXPERIENCE_CHANGED')
    state,rep=replay_block(arrays,block,state)
    edge=observation_edge(edge,arrays)
    tr=read_trace_npz(out/t,rec['trace_sha256'])
    sc=tr['scale']
    require(sc.shape==(67,) and sc.dtype==np.float32 and np.isfinite(sc).all() and np.all(sc>=1e-6)
            and (scale is None or exact(sc,scale)),'CALIBRATION_CONTINUITY')
    bits=np.asarray(desc['online_bits'])
    require(bits.shape==(11,128) and bits.dtype.kind=='i'
            and np.all((bits>=-2**31)&(bits<2**31)),'BIT_RANGE')
    online=online_summary(arrays,bits.astype(np.int32),tr['online_tags'])
    require(online['selected_valid']==w['valid_rows'],'ONLINE_COUNT')
    cs=census_block(cs,tr['trace'])
    require(exact(cs['counts'],tr['counts']) and exact(cs['phase'],tr['phase']),'CENSUS_REPLAY')
    require(desc['ctrl_count']==desc['unsafe_positive']==0,'PHYSICAL_REPLAY')
    require(rep['online_raw'] and rec['seen_sha256']==digest(state[0].tobytes())
            and rec['summary']==dict(dense_rows=rep['dense_rows'],sparse_rows=rep['sparse_rows'],
                                     online=online,census=census_summary(cs)),'BLOCK_SUMMARY')
    return state,cs,edge,sc,desc['key_after'],rp,rep['support'],online


def read_prefix(out,attempt,bindings,blocks):
    from . import experience_store as store
    require(type(blocks) is int and 0<=blocks<=BLOCKS,'PREFIX_LENGTH')
    state=store._empty_state();cs=initial_census()
    edge=scale=next_key=previous=None;support=[];pins=[];online=[]
    for b in range(1,blocks+1):
        state,cs,edge,scale,next_key,previous,part,credit=replay_saved_block(
            out,b,attempt,previous,state,cs,edge,scale,next_key,bindings)
        support.extend(part);pins.append(previous);online.append(credit)
    summary=support_summary(support)
    return dict(blocks=blocks,block_receipt_sha256=pins,
        physical_transitions=blocks*262144,support=summary,census=census_summary(cs),
        online=online,scale_sha256=None if scale is None else digest(scale.tobytes()),
        diagnostic_collection_complete=blocks==BLOCKS,
        recovery_opportunity_observed=bool(census_summary(cs)['strict_success']>0),**DENIALS)


def write_block(out,block,attempt,previous,bindings,w,host,scale,key_before,key_after,state,cs,edge):
    from .qualification_admission import write_once
    from .r6b5_qualification import write_capture
    d,e,t,r=names(block);out=Path(out)
    check_witness(w,block)
    ph=host['physical']
    require(bool(ph['ok']) and int(ph['ctrl_count'])==int(ph['unsafe_positive'])==0,'PHYSICAL')
    arrays=pack_experience(host['payload'],host['seen'],state)
    next_state,rep=replay_block(arrays,block,state)
    require(np.array_equal(next_state[0],host['seen']),'SEEN_CARRY')
    online=online_summary(arrays,host['bits'],ph['online_tags'])
    require(online['selected_valid']==w['valid_rows'],'ONLINE_WRITE_COUNT')
    new_cs=census_block(cs,ph['trace'])
    require(exact(new_cs['counts'],host['counts']) and exact(new_cs['phase'],host['phase']),'NATIVE_CENSUS')
    observation_edge(edge,arrays)
    desc=dict(status='DIAGNOSTIC_BLOCK',block=block,attempt_sha256=attempt,
        previous_receipt=previous,bindings=bindings,native_steps=262144,precheck=w,
        online_bits=host['bits'].tolist(),key_before=key_value(key_before),
        key_after=key_value(key_after),ctrl_count=int(ph['ctrl_count']),
        unsafe_positive=int(ph['unsafe_positive']),**DENIALS)
    dp=write_once(out/d,desc)
    ep=write_capture(out/e,dict(arrays,receipt_sha=np.frombuffer(bytes.fromhex(dp),np.uint8)),48*MIB)
    tp=write_capture(out/t,dict(trace=ph['trace'],online_tags=ph['online_tags'],scale=scale,
        counts=host['counts'],phase=host['phase']),4*MIB)
    rp=write_once(out/r,dict(block=block,attempt_sha256=attempt,previous_receipt=previous,
        descriptor_sha256=dp,experience_sha256=ep,trace_sha256=tp,
        seen_sha256=digest(next_state[0].tobytes()),
        summary=dict(dense_rows=rep['dense_rows'],sparse_rows=rep['sparse_rows'],
                     online=online,census=census_summary(new_cs)),**DENIALS))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    storage(out)
    return rp


def native_qualification(root,ctx,source,ppo,original,payload,wrapped,initial,cfg):
    """Distinct authenticated typed bootstrap route; zero SGD/fit/normalizer."""
    from . import production as p,r5g2_scan as g,rollout_binding as rb,epoch_binding,census,experience,experience_store
    from . import r6b5_qualification as prev,r6b4_diagnostic as d
    from .qualification_admission import write_once
    from functools import partial
    import jax
    import jax.numpy as jp
    import optax
    from flax import serialization
    from brax.training import distribution
    from brax.training.agents.ppo import networks
    from mujoco_playground._src import wrapper
    from mujoco_playground import registry
    from paper_config import ENV
    from ..lc.integration import build_shadow_loss
    from m462_ppo_warmstart_run import sample_gpu
    require(p.r5f_require_context(root) is ctx and ctx['authorization']['id']==ID
            and ctx['authorization']['scope']==SCOPE and ctx['r5f_scope']==SCOPE
            and ctx['authorization']['numeric']==dict(band=.02,sha256=d.numeric_digest(.02))
            and ctx['authorization']['parent_sha256']==PARENT
            and ctx['r5f_typed_parent_verified'] is True and ctx['r5f_attempted'] is False
            and ctx.get('r6b5_payload') is payload and ctx['r5f_wrapper'] is wrapped
            and ctx['r5f_reset_state'] is initial and tuple(ctx['r5f_ids'])==tuple(range(LANES)),
            'NATIVE_CONTEXT')
    ctx['r5f_attempted']=True
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu'
            and jax.local_device_count()==jax.process_count()==1
            and (cfg['num_envs'],cfg['batch_size'],cfg['num_minibatches'],cfg['unroll_length'])==(8192,1024,8,32),
            'NATIVE_CONFIG')
    env=ctx['environment'];dr=wrapped.env.env
    rb.validate_training_wrapper(wrapped,env,wrapper.wrap_for_brax_training,
        registry.get_domain_randomizer(ENV),cfg['episode_length'],cfg['action_repeat'],8192)
    require(ctx['r5f_dr_model'] is dr._mjx_model_v and ctx['r5f_dr_axes'] is dr._in_axes,'DR_IDENTITY')
    layout,_=d.native_layout(env,dr)
    kw={k:cfg[k] for k in ('entropy_cost','discounting','reward_scaling','clipping_epsilon')}
    kw.update(gae_lambda=cfg.get('gae_lambda',.95),normalize_advantage=cfg.get('normalize_advantage',True),ppo_network=original)
    net,_,record=prev.bind_stack(original,partial(build_shadow_loss(),**kw),layout,distribution,networks,jp)
    require(d.transport_target_bound(layout,prev.restore_transport(record,layout))<=d.numeric_contract(.02)['target_delta_rad'],
            'TARGET_BOUND')
    transport=write_once(ctx['out']/'transport.json',record)
    frozen=digest(serialization.to_bytes(payload))
    head_opt=optax.adam(1e-4,b1=.9,b2=.999,eps=1e-8)
    side=rb.initial(head_opt)
    head0=jax.tree_util.tree_map(lambda a:np.asarray(jax.device_get(a)),side.head)
    rep=lambda x:jax.device_put_replicated(x,jax.local_devices()[:1])
    state,side,_=epoch_binding.enter_epoch(rep(initial),side,lambda _:False)
    side=rep(side);ts=rep(payload['training_state'])
    epoch_key,_=jax.random.split(payload['local_key']);key=jax.random.split(epoch_key,1)
    pre=project_support_precheck(inspect.getsource(rb.stage))
    scan=project_native_scan(source)
    bindings=dict(release_head=ctx['release_head'],generated=digest(source.encode()),
                  precheck=digest(pre.encode()),scan=digest(scan.encode()),transport=transport)
    require(all(bindings[k]==ctx['static_pins'][k] for k in ('generated','precheck','scan')),'PROJECTION_PIN')
    detail_pins={}
    for mod,name,acc,bad in g.DETAIL_TARGETS:
        m={'rollout_binding':rb,'census':census,'experience':experience}[mod]
        detail_pins[mod+'.'+name]=g.sha(g.detail_source(inspect.getsource(m),name,acc,bad).encode())
    precheck=g.bind(pre,dict(vars(rb),cap1_details=g.make_details(detail_pins),
                            _r6b6_frozen_witness=frozen_witness),'stage')
    scope=dict(vars(ppo),env=wrapped,make_policy=networks.make_inference_fn(net),unroll_length=32,
        batch_size=1024,num_minibatches=8,num_envs=8192,env_step_per_training_step=262144,
        cap1_precheck=precheck,cap1_postprocess=net.parametric_action_distribution.postprocess,
        cap1_physical=partial(physical_capture,jp,layout=layout,postprocess=net.parametric_action_distribution.postprocess))
    collect=g.bind(scan,scope,'cap1_collect_only')
    execute=jax.pmap(lambda carry:collect(carry,None),axis_name=ppo._PMAP_AXIS_NAME)
    raw_state=experience_store._empty_state();cs=initial_census()
    previous=edge=scale=next_key=None;ctx['charged_steps']=0
    for block in range(1,BLOCKS+1):
        p.r5f_check_gpu(sample_gpu())
        require(p.r5f_require_context(root) is ctx and ctx['charged_steps']==(block-1)*262144,'DISPATCH_SCOPE')
        before_key=np.asarray(jax.device_get(key))[0]
        # Charge the entire attempted block before native dispatch; a STOP is not a retry.
        ctx['charged_steps']+=262144
        print('CAP1_R6B6_BLOCK_BEGIN',block,flush=True)
        got=p.r5f_model_call(jax,env,dr,
            lambda:jax.block_until_ready(execute((ts,state,key,side))),f'R6B6 block {block}')
        following=got.pop('diagnostic_sidecar');new_state=got.pop('diagnostic_next_env');new_key=got.pop('diagnostic_next_key')
        p.r5f_check_gpu(sample_gpu())
        host=jax.tree_util.tree_map(lambda a:np.asarray(jax.device_get(a))[0],got)
        del got
        unrep=lambda x:jax.tree_util.tree_map(lambda a:np.asarray(jax.device_get(a))[0],x)
        next_side=unrep(following);new_scale=next_side.scale
        require(int(next_side.rollouts)==block and int(next_side.epoch_started)==1
                and exact(next_side.tiers,np.ones(6,np.int32))
                and jax.tree_util.tree_structure(next_side.head)==jax.tree_util.tree_structure(head0)
                and all(exact(a,b) for a,b in zip(jax.tree_util.tree_leaves(next_side.head),
                                                  jax.tree_util.tree_leaves(head0)))
                and exact(new_scale,host['scale']) and (scale is None or exact(new_scale,scale))
                and exact(next_side.sparse_seen,host['seen']) and not bool(next_side.census.bad),'SIDECAR')
        host.update(counts=next_side.census.counts,phase=next_side.census.phase)
        witness=g.precheck_evidence(host,ctx,bindings['generated'],bindings['scan'],bindings['precheck'])
        rp=write_block(ctx['out'],block,ctx['attempt_sha256'],previous,bindings,witness,host,
                       new_scale,before_key,np.asarray(jax.device_get(new_key))[0],raw_state,cs,edge)
        raw_state,cs,edge,scale,next_key,previous,_,_=replay_saved_block(ctx['out'],block,
            ctx['attempt_sha256'],previous,raw_state,cs,edge,scale,next_key,bindings)
        require(previous==rp,'RECEIPT_REPLAY')
        state,key,side=new_state,new_key,following
        del host,next_side,new_state,new_key,following
        print('CAP1_R6B6_BLOCK_ACCEPTED',block,rp,flush=True)
    final=read_prefix(ctx['out'],ctx['attempt_sha256'],bindings,BLOCKS)
    require(digest(serialization.to_bytes(payload))==frozen,'PARENT_MUTATED')
    return dict(status='FIXED_POLICY_DIAGNOSTIC_COMPLETE',scope=SCOPE.copy(),
        physical_transitions=SCOPE['native_steps_max'],bindings=bindings,experience=final,
        parent_sha256=PARENT,typed_payload_unchanged=True,migration_approved=False,**DENIALS)


def held_native_bootstrap():
    """Reuse exact prior typed full reset/monitor projection, new scoped callback."""
    from . import production as p,r6b5_qualification as prev
    prev.pin(p,prev.BOOTSTRAP_BLOB)
    prev.pin(prev,'d0a1141d79b19cf2b6f8dcdb1f67ca646c0033b9')
    source=prev.project_native_bootstrap(inspect.getsource(p.r5f_run))
    scope=dict(vars(p),r6b5_id=ID,r6b5_native=native_qualification,
               r6b5_storage=storage,r6b5_scope=SCOPE)
    exec(compile(source,'<R6B6 held typed bootstrap>','exec'),scope)
    return scope['r6b5_bootstrap']


# Exact prior evidence admission: rehash, never repeat accepted native work.
PRIOR_PINS = {
    'attempt.json':'2b506a293b9009245fcb55f6f4c2671a2ef4591e71c03ef3bd78781871debd36',
    'cap1_experience_01.npz':'24a281869d7f4657b55bbce97c937c4e22e34b0901084aa705ecba57cc2f7e93',
    'diagnostic_raw_descriptor.json':'b8a2862db5d533569bdaa6ddc546bcfc212af648bc8bf7d1cff9fceb6993c450',
    'r6b5_actual_precheck.json':'ce1cd36902705e1b924e3b5327e7814aba32fbc6774e53e0c7e0a53696c8bc3e',
    'r6b5_fresh_descriptor.json':'0c2a1926817ae0dd9e9d426c34a8c8e5d89e8e2e0b332765dd4712b2b2d63f95',
    'r6b5_fresh_minibatch.npz':'ed959489bbcf837545bbd9dac0dc3b632e8297a8b7ad121bf075ee0cee80b93f',
    'r6b5_nominal.npz':'4b1dfa4092a01c60a4939986e66dbac24395d895956125973d349a9319732274',
    'r6b5_nominal_report.json':'d08c183f0b6694be2038da06b80a3664954ed7f0f93b958d287617f67089f92e',
    'r6b5_selection.json':'29cf549404dd062ce8306f58df3db3447ae664581fc8b65aa72aafa392e30282',
    'report.json':'48ced971c6bd27a7b3d06e0e7aaf8fa2286a2a8c3e502adab4474cf78cbb3601'}
PRIOR_OUTER = {
    '_outer.log':'f694c400353e54ecea724d6fab503fe877c3d0df50e54a3f2ed8f5bca024c707',
    '_outer.receipt.json':'b956ffe53bf073a327d45556d4b22ff42181ee920b7baa0b6b8e47ac546222c6'}


def prior_evidence(root):
    from . import r6b5_qualification as prev
    base=Path(root)/prev.OUT
    require(base.is_dir() and not base.is_symlink(),'PRIOR_DIR')
    require({p.name for p in base.iterdir()}==set(PRIOR_PINS),'PRIOR_FILES')
    for name,pin in PRIOR_PINS.items():
        path=base/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and 0<path.stat().st_size<=prev.CAPTURE_CAPS[name]
                and file_digest(path)==pin,'PRIOR_PIN '+name)
    for suffix,pin in PRIOR_OUTER.items():
        path=Path(str(base)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and file_digest(path)==pin,'PRIOR_OUTER '+suffix)
    receipt=json.loads(Path(str(base)+'_outer.receipt.json').read_bytes())
    report=json.loads((base/'report.json').read_bytes())
    require(receipt['files']==dict(PRIOR_PINS,**{'stop.json':None,'r6b5_lc_failure.npz':None})
            and receipt['status']=='CAPTURE_COMPLETE' and receipt['outer_rc']==receipt['tee_rc']==0
            and receipt['release_head']==report['release_head']==PRIOR_RELEASE
            and receipt['outer_log_sha256']==PRIOR_OUTER['_outer.log']
            and report['physical_transitions']==269144
            and report['optimizer_updates']==report['normalizer_updates']==report['production_committed_rollouts']==0
            and report['typed_payload_unchanged'] is True and report['typed_parent_verified'] is True
            and receipt['training_authorized'] is report['training_authorized'] is False,'PRIOR_RECONCILE')
    return dict(release_head=PRIOR_RELEASE,pins=PRIOR_PINS.copy(),outer=PRIOR_OUTER.copy(),
                previous_native_steps=269144,repeated_native_steps=0,
                paired_r2=prev.prior_evidence(root))


def marker_payload(source_head,launcher_sha):
    from .r6b4_diagnostic import numeric_digest
    require(re.fullmatch('[0-9a-f]{40}',source_head) and re.fullmatch('[0-9a-f]{64}',launcher_sha)
            and numeric_digest(.02)==NUMERIC,'MARKER_PIN')
    return dict(id=ID,source_head=source_head,launcher_sha256=launcher_sha,parent_sha256=PARENT,
                output=OUT,scope=SCOPE.copy(),numeric=dict(band=.02,sha256=NUMERIC),
                training_authorized=False,promotion_authorized=False,fit_authorized=False)


def release_marker(old,new,source_head,launcher_sha):
    from ..lc.held import git_blob
    from .qualification_admission import canonical
    require(git_blob(old)==ROOT_BLOB,'ROOT_PIN')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old
            and MARKER not in old and old.endswith(b'\n'),'OLD_MARKER')
    auth=marker_payload(source_head,launcher_sha)
    expected=old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)+MARKER+canonical(auth)
    require(new==expected and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')],'ROOT_DELTA')
    return auth


def static_source(root,source_head,head):
    """Whole source inventory and generated projection, no native import."""
    import ast
    from . import production as p,r6b5_qualification as prev
    from .qualification_admission import git
    from ..lc.held import git_blob
    require(git(root,'merge-base',BASE,source_head).decode().strip()==BASE
            and git(root,'rev-parse',source_head+':'+ROOT).decode().strip()==ROOT_BLOB,'SOURCE_BASE')
    changed={}
    for line in git(root,'diff','--name-status','--no-renames',BASE,source_head).decode().splitlines():
        part=line.split('\t')
        require(len(part)==2 and part[0] in ('A','M') and part[1] in SOURCE_FILES|DOCS,'SOURCE_DELTA')
        changed[part[1]]=part[0]
    require(SOURCE_FILES<=set(changed) and changed[LAUNCHER]=='A','SOURCE_INVENTORY')
    for name in SOURCE_FILES|{ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and path.read_bytes()==git(root,'show',head+':'+name),'SOURCE_BYTES')
        if name.endswith('.py'):compile(path.read_bytes(),name,'exec')
    prev.pin(p,prev.BOOTSTRAP_BLOB)
    raw=p.production_dependency_source(root)
    generated,_=p.production_generated_source(raw)
    require(digest(generated.encode())==GENERATED,'GENERATED_SOURCE')
    rb=(root/'research/active_recovery/cap1/rollout_binding.py').read_bytes()
    require(git_blob(rb)==prev.CALLBACK_BLOB,'PRECHECK_SOURCE')
    tree=ast.parse(rb)
    stage=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage']
    require(len(stage)==1,'PRECHECK_AST')
    lines=rb.decode().splitlines(keepends=True)
    pre=project_support_precheck(''.join(lines[stage[0].lineno-1:stage[0].end_lineno]))
    scan=project_native_scan(generated)
    bootstrap=prev.project_native_bootstrap(inspect.getsource(p.r5f_run))
    return dict(generated=GENERATED,precheck=digest(pre.encode()),scan=digest(scan.encode()),
                bootstrap=digest(bootstrap.encode()),source_head=source_head,source_delta=sorted(changed))


def admit(root,head,*,held=False):
    from .qualification_admission import git
    from . import production as p
    root=Path(root).resolve()
    require(re.fullmatch('[0-9a-f]{40}',head) and git(root,'rev-parse','HEAD').decode().strip()==head
            and git(root,'symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
            and not git(root,'status','--porcelain','--untracked-files=no')
            and not git(root,'ls-files','--others','--exclude-standard','--','research/active_recovery'),
            'HEAD')
    if held:
        source=head;auth=None
    else:
        p.r5f_r2e_flag(os.environ)
        parents=git(root,'rev-list','--parents','-n','1',head).decode().split()
        require(len(parents)==2 and parents[0]==head,'RELEASE_PARENT')
        source=parents[1]
        require(git(root,'diff','--name-only',source,head).decode().splitlines()==[ROOT],'ROOT_ONLY')
        auth=release_marker(git(root,'show',source+':'+ROOT),(root/ROOT).read_bytes(),
                            source,file_digest(root/LAUNCHER))
    pins=static_source(root,source,head)
    return auth,dict(pins=pins,prior=prior_evidence(root))


def read_final(out):
    """Independent host-only complete reader; rejects orphan/STOP outputs."""
    out=Path(out);attempt,ap=read_json(out/'attempt.json',65536)
    report,rp=read_json(out/'report.json')
    require(out.is_dir() and not out.is_symlink(),'FINAL_PATH')
    expected={'attempt.json','transport.json','report.json'}
    for b in range(1,BLOCKS+1):expected.update(names(b))
    require({p.name for p in out.iterdir()}==expected,'FINAL_INVENTORY')
    auth=attempt['authorization'];bindings=report['bindings']
    require(report['status']=='FIXED_POLICY_DIAGNOSTIC_COMPLETE'
            and report['attempt_sha256']==ap and report['authorization']==auth
            and report['release_head']==attempt['release_head']==bindings['release_head']
            and auth['id']==ID and auth['scope']==report['scope']==SCOPE
            and auth['parent_sha256']==report['parent_sha256']==report['typed_parent_sha256']==PARENT
            and auth['numeric']==dict(band=.02,sha256=NUMERIC)
            and auth['training_authorized'] is auth['promotion_authorized'] is auth['fit_authorized'] is False
            and report['migration_approved'] is False
            and report['typed_payload_unchanged'] is report['typed_parent_verified'] is True
            and report['abstract_reset_traces']==report['constructor_calls']==1
            and report['physical_transitions']==SCOPE['native_steps_max']
            and all(report[k]==v for k,v in DENIALS.items()),'FINAL_SCHEMA')
    require(bindings['generated']==GENERATED and all(bindings[k]==report['source']['pins'][k]
            for k in ('generated','precheck','scan')),'FINAL_BINDINGS')
    record,tp=read_json(out/'transport.json',65536)
    require(tp==bindings['transport'] and record['band']==.02,'TRANSPORT_PIN')
    gpu=report['gpu']['sampled']
    require(gpu['samples']>0 and gpu['total_mib']==12288 and not gpu['sampler_errors']
            and 0<=gpu['peak_used_mib']<.95*12288,'GPU')
    result=read_prefix(out,ap,bindings,BLOCKS)
    require(result==report['experience'],'FINAL_REPLAY')
    require(sum(p.stat().st_size for p in out.iterdir())<=DISK_CAP,'FINAL_DISK')
    return dict(report_sha256=rp,experience=result,training_authorized=False)


def diagnostic_learning_inputs(out):
    """Read-only data admission for a future separate fit, not D01 or permission.

    No state/actor/normalizer/head loading here. Actual typed latent and a distinct
    prospective diagnostic fit contract must be independently authorized.
    """
    from . import experience_store as store,probe
    from .core import lane_plan
    out=Path(out);final=read_final(out)
    require(final['experience']['support']['support_floors_met'],'DIAGNOSTIC_SUPPORT_HOLD')
    raw=[];meta=[];scale=None
    for b in range(1,BLOCKS+1):
        d,e,t,r=names(b)
        _,dp=read_json(out/d);rec,_=read_json(out/r)
        require(file_digest(out/e)==rec['experience_sha256'],'INPUT_PIN')
        arrays=store._read_file(out/e,dp)
        require(file_digest(out/e)==rec['experience_sha256'],'INPUT_CHANGED')
        raw.append(arrays['sparse_raw']);meta.append(arrays['sparse_meta'])
        sc=read_trace_npz(out/t,rec['trace_sha256'])['scale']
        require(scale is None or exact(scale,sc),'INPUT_SCALE')
        scale=sc
    raw=np.concatenate(raw);meta=np.concatenate(meta);plan=lane_plan()
    split=np.asarray([plan['split'][int(l)] for l in meta[:,0]])
    learn=set(plan['learning'])
    role=np.asarray([int(l) in learn for l in meta[:,0]],bool)
    _,_,counts,ok=probe.support(meta,split,role)
    require(ok and counts==final['experience']['support']['counts'],'SUPPORT_RECONCILE')
    probe.target(raw,scale)
    return raw,meta,split,role,scale,dict(report_sha256=final['report_sha256'],
        diagnostic_predictor_support=True,D01=False,fit_authorized=False,production_release_ready=False,
        recovery_opportunity_observed=final['experience']['recovery_opportunity_observed'])


def main(argv=None):
    import argparse
    from . import production as p,qualification_admission as qa,edge_admission
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    parser.add_argument('--source-preflight',action='store_true')
    for name in ('checkpoint','restore-report','reward-report'):
        parser.add_argument('--'+name,type=Path)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in
        (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
        and t.ssrpc_static_no_native(),'ENTRY')
    auth,evidence=admit(root,args.expected_head,held=args.source_preflight)
    bootstrap=held_native_bootstrap()
    require(t.ssrpc_static_no_native(),'PREFLIGHT_NATIVE')
    if args.source_preflight:
        print('CAP1_R6B6_SOURCE_PREFLIGHT '+json.dumps(dict(evidence,**DENIALS),sort_keys=True),flush=True)
        return
    require(auth is not None and all(getattr(args,k) is not None for k in ('checkpoint','restore_report','reward_report')),'INPUT_PATHS')
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists() and not out.is_symlink()
            and shutil.disk_usage(out.parent).free>=2*1024**3+(336+17)*MIB,'RESERVATION')
    out.mkdir(exist_ok=False)
    attempt=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid()))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=attempt,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
        training_authorized=False,run_attempted=False,constructor_attempted=False,reset_attempted=False,
        r5f_attempted=False,r5f_scope=SCOPE.copy(),r5f_revision='G1',r5f_typed_parent_verified=False,
        environment=None,env_type=None,config=None,static_pins=evidence['pins'],charged_steps=0)
    p._R5F_CONTEXT=ctx
    try:
        result=bootstrap(root,args,ctx,evidence)
        require(ctx['charged_steps']==SCOPE['native_steps_max'] and p.r5f_require_context(root) is ctx,'RESULT_SCOPE')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=attempt)
        pin=qa.write_once(out/'report.json',result)
        storage(out)
        require(read_final(out)['report_sha256']==pin,'RESULT_REPLAY')
        print('CAP1_R6B6_SUPPORT_RESULT '+pin,flush=True)
    except BaseException as exc:
        qa.write_once(out/'stop.json',dict(status='STOP',release_head=args.expected_head,
            attempt_sha256=attempt,charged_steps_upper_bound=ctx['charged_steps'],error=repr(exc)[:2048],**DENIALS))
        raise
    finally:p._R5F_CONTEXT=None
