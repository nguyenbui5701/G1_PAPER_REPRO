"""Held R4-B5 typed transport and independent recovery replay.
No simulator, JAX, policy load, marker or runtime entrypoint.
A valid archive is not proof of native origin or authority to calibrate.
"""
import hashlib
import os
import stat
from pathlib import Path
import numpy as np

ROW_CAP=5120
ARCHIVE_CAP=1536*1024**2
DISK_RESERVE=2*1024**3
# All rows are little-endian, unaligned, fixed size. Model arrays live separately.
FLAGS=('valid','sync','terminal','timeout','refresh','changed','ext_censored',
       'control','joint','force','collision','iarl_safe','pre_valid','pre_live',
       'pre_coherent','risk_valid')
ROW=np.dtype([
    ('request','<f4',(29,)),('ctrl','<f4',(29,)),('force','<f4',(29,)),
    ('moment','<f4',(29,35)),('gravcomp','<f4',(35,)),('applied','<f4',(35,)),
    ('joint','<f4',(29,)),('pre_sample','<f4',(20,)),('pre_quat','<f4',(4,)),
    ('post_sample','<f4',(20,)),('velocity','<f4',(3,)),
    ('pre_commands','<f4',(3,3)),('post_commands','<f4',(3,3)),
    ('tilt','<f4'),('track_l','<f4'),('track_a','<f4'),('risk','<f4'),
    ('magnitude','<f4'),('age','<u2'),('due','<i2'),('pre_step','<i4'),('post_step','<i4'),
    ('ordinal','u1'),('direction','i1'),('phase_target','u1'),('pre_contact','u1'),
    ('flags','u1',(len(FLAGS),))],align=False)
assert ROW.itemsize<=ROW_CAP


def req(ok,why):
    if not bool(ok): raise ValueError('SCPHC_R4B5_JOURNAL_'+why)


def validate_rows(rows,cap):
    req(type(rows) is np.ndarray and rows.dtype==ROW and rows.ndim==1 and
        type(cap) is int and 0<len(rows)<=cap<=500,'SCHEMA')
    req(np.array_equal(rows['age'],np.arange(len(rows))),'CLOCK')
    req(np.all(rows['flags']<=1) and np.all(rows['phase_target']<=2) and
        np.all(rows['pre_contact']<=3),'FLAGS')
    for name in ROW.names:
        if rows[name].dtype.kind=='f':req(np.isfinite(rows[name]).all(),'FINITE_'+name)
    return rows


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_group(folder,index,rows,cap):
    """Exclusive raw binary file; caller must durably commit the manifest later.
    No overwrite or retry. A partially created file is retained as STOP evidence.
    """
    import shutil
    validate_rows(rows,cap)
    req(type(index) is int and 0<=index<480,'INDEX')
    folder=Path(folder)
    req(folder.is_dir() and not folder.is_symlink(),'FOLDER')
    raw=rows.tobytes(order='C');name='group_%03d.bin'%index
    req(shutil.disk_usage(folder).free>=DISK_RESERVE+len(raw),'DISK')
    fd=os.open(folder/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(index=index,name=name,rows=len(rows),bytes=len(raw),sha256=digest(raw))


def read_group(folder,receipt,index,cap):
    """Read bounded exact bytes, no pickle, no producer summary or claimed labels."""
    req(type(index) is int and 0<=index<480 and type(cap) is int and 0<cap<=500,'INDEX')
    req(type(receipt) is dict and set(receipt)=={'index','name','rows','bytes','sha256'},'RECEIPT')
    n=receipt['rows'];name='group_%03d.bin'%index
    req(type(receipt['index']) is int and receipt['index']==index and receipt['name']==name and
        type(n) is int and 0<n<=cap and type(receipt['bytes']) is int and
        receipt['bytes']==n*ROW.itemsize,'RECEIPT_DOMAIN')
    folder=Path(folder);req(folder.is_dir() and not folder.is_symlink(),'FOLDER')
    fd=os.open(folder/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno());req(stat.S_ISREG(st.st_mode) and st.st_size==receipt['bytes'],'SIZE')
        raw=f.read(receipt['bytes']+1)
    req(len(raw)==receipt['bytes'] and digest(raw)==receipt['sha256'],'DIGEST')
    return validate_rows(np.frombuffer(raw,dtype=ROW).copy(),cap)


def stable_risk_reference(packed,quat,command,pre_valid):
    """Reader-only reference; keep V1 validity and native scheduler unchanged."""
    from . import hard30_extended as ext, config as c
    old,valid=ext.risk_pre(np,packed,quat,command,np.asarray(pre_valid))
    loaded=packed[:2]>=np.float32(c.LOAD)
    if not bool(valid) or int(loaded.sum())!=1:
        return old,valid,old
    # All inputs are retained float32. Promote BEFORE subtracting world positions.
    p=packed.astype(np.float64);w,x,y,z=quat.astype(np.float64)
    u,v=command[:2].astype(np.float64)
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    a,b=np.cos(yaw),np.sin(yaw)
    shift=np.array([a*u-b*v,b*u+a*v])/np.sqrt(float(np.float32(c.OMEGA2)))
    rect=p[2:18].reshape(2,8)[0 if loaded[0] else 1]
    q=(p[18:20]-rect[:2])-shift
    delta=np.maximum(np.abs(rect[2:6].reshape(2,2)@q)-rect[6:],0.)
    ds=float(delta@delta);scale=float(np.float32(.10))
    risk=np.float32(ds/(ds+scale*scale))
    req(np.isfinite(risk) and 0<=risk<=1,'STABLE_RISK_DOMAIN')
    return risk,valid,old


def check_risk_reference(x,command,flags,*,adaptive_boundary=False,stable_reference=False):
    from . import hard30_extended as ext
    if stable_reference:
        risk,valid,old=stable_risk_reference(x['pre_sample'],x['pre_quat'],command,flags['pre_valid'])
    else:
        risk,valid=ext.risk_pre(np,x['pre_sample'],x['pre_quat'],command,np.asarray(flags['pre_valid']))
        old=risk
    native=float(x['risk']);diff=abs(float(risk)-native)
    req(bool(valid)==flags['risk_valid'] and 0<=native<=1 and
        (diff<=2e-6 if flags['risk_valid'] else native==0),
        'RISK_REPLAY age=%d native=%.10g reference=%.10g old=%.10g diff=%.10g valid=%s/%s'%
        (int(x['age']),native,float(risk),float(old),diff,flags['risk_valid'],bool(valid)))
    if adaptive_boundary and bool(valid):
        threshold=np.float32(.6)
        req((risk>=threshold)==(x['risk']>=threshold)==(old>=threshold),'RISK_BOUNDARY')
    return risk,valid


def replay_recovery(rows,key,model,*,stable_reference=False):
    """Recompute historical strict result and effort from retained typed rows.
    Schedule eligibility is independently recomputed; physical push-injection
    and source/model provenance MUST be bound by a separate native admission.
    This function is descriptive only; it cannot authorize a mastery numerator.
    """
    from . import scphc_r4b5 as b5, scphc_r4b as b3, hard30_extended as ext
    d=b5.descriptor(key);validate_rows(rows,d['cap'])
    _,_,profile,motion,_,_=key
    limit=len(d['directions']);due=d['due'];count=0;last=-1
    pre=[];post=[];outcome='pending';request_ticks=demand_ticks=unknown_ticks=0
    masks=np.zeros(256,np.int64);pre_invalid_ticks=0
    command=np.asarray(ext.COMMANDS[motion],np.float32)
    phase=int(rows[0]['phase_target']);req(np.all(rows['phase_target']==phase),'PHASE_DRIFT')
    # The previous post-state is the next pre-state: no AutoReset between rows.
    req(np.array_equal(rows['pre_sample'][1:].view(np.uint32),rows['post_sample'][:-1].view(np.uint32)),'SAMPLE_CHAIN')
    req(np.array_equal(rows['pre_commands'][1:].view(np.uint32),rows['post_commands'][:-1].view(np.uint32)),'COMMAND_CHAIN')
    demands=[];usable_ticks=[];final_event=-1
    for x in rows:
        req(outcome=='pending','AFTER_CLOSE')
        age=int(x['age']);flags=dict(zip(FLAGS,map(bool,x['flags'])))
        req(int(x['due'])==due and int(x['pre_step'])==age,'SOURCE_CLOCK')
        pre_sync=bool(np.all(x['pre_commands']==command)) and age<500
        post_sync=bool(np.all(x['post_commands']==command))
        req(flags['pre_coherent']==pre_sync and flags['sync']==(pre_sync and post_sync),'COMMAND_SYNC')
        req(flags['pre_live'],'PRESTATE')
        req(flags['changed']==bool(np.any(x['pre_commands'][0]!=x['post_commands'][0])),'CHANGED_BIND')
        req(flags['refresh']==(int(x['pre_step'])>=500),'REFRESH_BIND')
        # The admitted wrapper length is strictly greater than the 500-tick horizon.
        req(not flags['timeout'],'TIMEOUT_IMPOSSIBLE')
        req(int(x['post_step'])==(0 if flags['terminal'] or flags['refresh'] else age+1),'POST_CLOCK')
        pre_invalid_ticks+=not flags['pre_valid']
        risk,risk_valid=check_risk_reference(x,command,flags,
            adaptive_boundary=profile==5 and count>0 and due>=0 and due<=age<due+8,
            stable_reference=stable_reference)
        side=d['directions'][min(count,limit-1)]
        contact=int(x['pre_contact']);n_contact=(contact&1)+((contact>>1)&1)
        matched=(contact==(1 if side==2 else 2)) if count>0 else (phase==0 or phase==n_contact)
        event=due>=0 and bool(ext.ready(np,profile,age,due,count,matched,flags['pre_live'],pre_sync,risk,risk_valid))
        expire=due>=0 and not event and age>=due+8
        req(int(x['ordinal'])==(count+1 if event else 0),'ORDINAL')
        req(int(x['direction'])==(side if event else -1),'DIRECTION')
        req(x['magnitude']==np.float32(d['magnitudes'][count] if event else 0),'DOSE')
        if event:
            count+=1;last=age
            if count==limit:final_event=age
        censor=flags['timeout'] or flags['refresh'] or not flags['sync'] or (flags['terminal'] and count==0)
        fail=not censor and flags['terminal'] and count>0
        req(flags['ext_censored']==(censor or (not fail and expire)),'EXPIRY')
        row={k:flags[k] for k in b3.FLAGS+b3.REASONS[:4]+('iarl_safe',)}
        row.update(age=age,left_load=float(x['post_sample'][0]),right_load=float(x['post_sample'][1]),
                   tilt=float(x['tilt']),track_l=float(x['track_l']),track_a=float(x['track_a']))
        a=b3.row_attribution(row)
        # Actual retained control/joint/force vectors independently reproduce flags.
        for name,values,bounds,limited in (
            ('control',x['ctrl'],model['actuator_ctrlrange'],model['actuator_ctrllimited']),
            ('joint',x['joint'],model['jnt_range'][1:],model['jnt_limited'][1:]),
            ('force',x['force'],model['actuator_forcerange'],model['actuator_forcelimited'])):
            req(flags[name]==bool(np.any(np.asarray(limited,dtype=bool)&((values<bounds[:,0])|(values>bounds[:,1])))),'RANGE_'+name)
        effort=b5.replay_bound_unit_effort(model,**{k:x[k] for k in ('request','ctrl','force','moment','gravcomp','applied')})
        request_ticks+=any(effort['request_excess']);demand_ticks+=any(effort['unit_demand_excess'])
        unknown_ticks+=not effort['all_actuated_joint_limits_known']
        demands.append(effort['exact_unit_demand'][6:]);usable_ticks.append(a['usable'])
        rec=dict(row=row,motion=motion,command=command.tolist(),velocity=x['velocity'].tolist())
        if a['usable']:
            b3.motion_row(rec,motion);masks[a['mask']]+=1
        # Retain a terminal/invalid/censored closing row in the baseline window.
        if count==0 and 190<=age<=199:pre.append(rec)
        if count==limit and 91<=age-last<=100:
            post.append(dict(rec,row=dict(row,age=age-last)))
        if a['status']=='invalid':outcome='invalid'
        elif a['status']=='terminal':outcome='terminal' if count else 'nonexposed'
        elif a['status']=='censored' or expire:outcome='censored' if count else 'nonexposed'
        elif count==limit and age-last==100:
            outcome=b3.window_attribution([z['row'] for z in post],'post')['r3_tail_label']
            req(outcome is not None,'TAIL')
        if outcome!='pending':due=-1
        elif event:due=age+d['gaps'][count-1] if count<limit else -1
    baseline=b3.window_attribution([z['row'] for z in pre],'pre')
    tail=b3.window_attribution([z['row'] for z in post],'post')
    comparison=b3.motion_comparison(pre,post,motion) if baseline['complete'] and tail['complete'] else None
    physical=physical_windows(rows,model,np.asarray(demands,np.float32),np.asarray(usable_ticks,bool),final_event)
    return dict(key=key,rows=len(rows),push_count=count,outcome=outcome,baseline=baseline,tail=tail,physical=physical,
                motion=comparison,reason_hist=masks.tolist(),request_ticks=request_ticks,
                demand_ticks=demand_ticks,unknown_limit_ticks=unknown_ticks,pre_invalid_ticks=pre_invalid_ticks,mastery=None,
                native_provenance_verified=False,calibration_authorized=False,numerical_approved=False)


def read_inventory(folder,receipts,excluded_seeds,model):
    """Full ordered plan inventory; no source or registry authenticity claim."""
    from . import scphc_r4b5 as b5
    contract=b5.held_contract(excluded_seeds)
    req(type(receipts) is list and len(receipts)==contract['groups'],'GROUP_COUNT')
    expected={f'group_{i:03d}.bin' for i in range(len(receipts))}
    req({p.name for p in Path(folder).glob('group_*.bin')}==expected,'INVENTORY')
    total=0;size=0;results=[]
    for i,(receipt,d) in enumerate(zip(receipts,contract['plan'])):
        rows=read_group(folder,receipt,i,d['cap'])
        total+=len(rows);size+=rows.nbytes
        req(total<=contract['schedule_cap'] and total<=contract['physical_cap'] and size<=ARCHIVE_CAP,'TOTAL_CAP')
        result=replay_recovery(rows,d['key'],model)
        req(result['outcome']!='pending','PENDING_GROUP')
        results.append(result)
    return dict(status='REPLAY_COMPLETE_HELD',groups=len(results),rows=total,bytes=size,
                results=results,native_provenance_verified=False,seed_registry_verified=False,
                calibration_authorized=False,numerical_approved=False,promotion_authorized=False)


# Event evidence lives outside the fixed-size row. No extra native step.
EVENT_TOL=2e-6  # Existing native injection tolerance, not a new safety limit.

def verify_event_rows(rows,events):
    """Bind every actual event to its exact row and full pre/injected qvel.
    Does not by itself prove the origin of either retained array.
    """
    req(type(events) is list and len(events)<=3,'EVENT_COUNT')
    idx=np.flatnonzero(rows['ordinal'])
    req(len(idx)==len(events),'EVENT_INVENTORY')
    for i,(k,e) in enumerate(zip(idx,events),1):
        r=rows[k]
        req(type(e) is dict and set(e)=={'age','ordinal','before','injected'},'EVENT_SCHEMA')
        req(type(e['age']) is int and type(e['ordinal']) is int and
            e['age']==int(r['age']) and e['ordinal']==int(r['ordinal'])==i,'EVENT_ID')
        def vector(name):
            v=e[name]
            req(type(v) is list and len(v)==35 and all(type(x) is float for x in v),'EVENT_VECTOR')
            a=np.asarray(v,np.float32)
            req(np.isfinite(a).all() and a.astype(np.float64).tolist()==v,'EVENT_FLOAT32')
            return a
        before,after=vector('before'),vector('injected')
        req(np.array_equal(before[2:].view(np.uint32),after[2:].view(np.uint32)),'EVENT_OTHER_DOF')
        side=int(r['direction']);req(side in (2,3),'EVENT_SIDE')
        q=r['pre_quat'].astype(np.float64);w,x,y,z=q
        req(abs(float(q@q)-1)<=.001,'EVENT_QUAT')
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        mag=float(r['magnitude']);req(0<mag<.6,'EVENT_MAG')
        want=np.array([-np.sin(yaw),np.cos(yaw)])*mag*(1 if side==2 else -1)
        delta=after[:2].astype(np.float64)-before[:2].astype(np.float64)
        req(np.all(np.abs(delta-want)<=EVENT_TOL),'EVENT_DELTA')
    return len(events)


def canonical_json(value):
    import json
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def write_sidecar(folder,name,value,cap):
    """Commit immutable metadata and directory entry before manifest reference."""
    import shutil
    req(type(name) is str and Path(name).name==name and name.endswith('.json'),'SIDE_NAME')
    req(type(cap) is int and 0<cap<=16*1024**2,'SIDE_CAP')
    folder=Path(folder);req(folder.is_dir() and not folder.is_symlink(),'FOLDER')
    raw=canonical_json(value);req(0<len(raw)<=cap,'SIDE_SIZE')
    req(shutil.disk_usage(folder).free>=DISK_RESERVE+len(raw),'DISK')
    fd=os.open(folder/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    fd=os.open(folder,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dict(name=name,bytes=len(raw),sha256=digest(raw))


def read_sidecar(folder,receipt,name,cap):
    import json
    req(type(name) is str and Path(name).name==name and name.endswith('.json'),'SIDE_NAME')
    req(type(receipt) is dict and set(receipt)=={'name','bytes','sha256'} and receipt['name']==name and
        type(receipt['bytes']) is int and 0<receipt['bytes']<=cap<=16*1024**2,'SIDE_RECEIPT')
    folder=Path(folder);req(folder.is_dir() and not folder.is_symlink(),'FOLDER')
    fd=os.open(folder/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        st=os.fstat(f.fileno());req(stat.S_ISREG(st.st_mode) and st.st_size==receipt['bytes'],'SIDE_SIZE')
        raw=f.read(receipt['bytes']+1)
    req(len(raw)==receipt['bytes'] and digest(raw)==receipt['sha256'],'SIDE_DIGEST')
    value=json.loads(raw);req(canonical_json(value)==raw,'SIDE_CANONICAL')
    return value


def group_evidence(rows,receipt,key,model_sha,events,phase_rng):
    req(type(key) is tuple and len(key)==6 and all(type(x) is int for x in key),'GROUP_KEY')
    req(type(model_sha) is str and len(model_sha)==64 and all(c in '0123456789abcdef' for c in model_sha),'MODEL_SHA')
    req(type(phase_rng) is list and len(phase_rng)==2 and all(type(x) is int and 0<=x<2**32 for x in phase_rng),'PHASE_RNG')
    req(receipt['rows']==len(rows) and receipt['sha256']==digest(rows.tobytes()),'GROUP_DIGEST')
    verify_event_rows(rows,events)
    return dict(key=list(key),row_sha256=receipt['sha256'],model_sha256=model_sha,
                phase_target=int(rows[0]['phase_target']),phase_rng=phase_rng,events=events)


def read_bound_group(folder,receipt,sidecar,index,key,cap,model_sha):
    rows=read_group(folder,receipt,index,cap)
    evidence=read_sidecar(folder,sidecar,'events_%03d.json'%index,32768)
    req(type(evidence) is dict and set(evidence)=={'key','row_sha256','model_sha256','phase_target','phase_rng','events'},'GROUP_SCHEMA')
    req(evidence==group_evidence(rows,receipt,key,model_sha,evidence['events'],evidence['phase_rng']),'GROUP_BIND')
    req(np.all(rows['phase_target']==evidence['phase_target']),'PHASE_DRIFT')
    return rows,evidence


MODEL_FLOATS={'actuator_gear':(29,6),'actuator_ctrlrange':(29,2),'actuator_forcerange':(29,2),
              'jnt_actfrcrange':(30,2),'jnt_range':(30,2)}
MODEL_INTS={'actuator_joint_ids':(29,),'actuator_trntype':(29,),'jnt_type':(30,),
            'jnt_dofadr':(30,),'jnt_qposadr':(30,),'dof_jntid':(35,),
            'actuator_ctrllimited':(29,),'actuator_forcelimited':(29,),
            'jnt_actfrclimited':(30,),'jnt_actgravcomp':(30,),'jnt_limited':(30,)}
MODEL_BITS=('actuator_ctrllimited','actuator_forcelimited','jnt_actfrclimited','jnt_actgravcomp','jnt_limited')

def model_record(model,names):
    """Canonical typed static model sidecar. No silent float64-to-float32 cast."""
    req(set(model)==set(MODEL_FLOATS)|set(MODEL_INTS)|{'disableflags','ngravcomp'},'MODEL_KEYS')
    req(type(names) is dict and set(names)=={'actuators','joints'},'MODEL_NAMES')
    for k,n in (('actuators',29),('joints',30)):
        v=names[k];req(type(v) is list and len(v)==n and len(set(v))==n and
                       all(type(x) is str and 0<len(x)<=256 for x in v),'MODEL_NAMES')
    fields={}
    for k,shape in {**MODEL_FLOATS,**MODEL_INTS}.items():
        a=np.asarray(model[k]);req(a.shape==shape,'MODEL_SHAPE_'+k)
        if k in MODEL_FLOATS:
            req(a.dtype==np.float32 and np.isfinite(a).all(),'MODEL_FLOAT_'+k);a=a.astype('<f4',copy=False)
        else:
            req(a.dtype.kind in 'biu' and np.all((a>=0)&(a<=2**31-1)),'MODEL_INT_'+k)
            if k in MODEL_BITS:req(np.all(a<=1),'MODEL_FLAG_'+k)
            a=a.astype('<i4')
        fields[k]=a.tobytes().hex()
    for k in ('disableflags','ngravcomp'):req(type(model[k]) is int and model[k]>=0,'MODEL_SCALAR')
    req(model['disableflags']<2**16 and model['ngravcomp']<=2**31-1,'MODEL_SCALAR')
    req(np.array_equal(model['jnt_qposadr'],[0]+list(range(7,36))) and
        np.array_equal(model['actuator_joint_ids'],np.arange(1,30)),'MODEL_R11_MAPPING')
    return dict(fields=fields,names=names,disableflags=model['disableflags'],ngravcomp=model['ngravcomp'])


def decode_model(record):
    req(type(record) is dict and set(record)=={'fields','names','disableflags','ngravcomp'},'MODEL_RECORD')
    fields=record['fields'];req(type(fields) is dict and set(fields)==set(MODEL_FLOATS)|set(MODEL_INTS),'MODEL_FIELDS')
    m={}
    for k,shape in {**MODEL_FLOATS,**MODEL_INTS}.items():
        raw=fields[k];req(type(raw) is str and len(raw)==8*int(np.prod(shape)),'MODEL_BYTES')
        m[k]=np.frombuffer(bytes.fromhex(raw),dtype='<f4' if k in MODEL_FLOATS else '<i4').reshape(shape).copy()
    m.update(disableflags=record['disableflags'],ngravcomp=record['ngravcomp'])
    req(model_record(m,record['names'])==record,'MODEL_CANONICAL')
    return m


def validate_effort_model(model):
    """Use the existing exact effort contract on a neutral synthetic row.
    Verifies supported unit transmission, DOF map and limit ordering before resets;
    not evidence of any actual physical solve. A nonzero-clamped zero is valid.
    """
    from . import scphc_r4b5 as b5
    ids=np.asarray(model['actuator_joint_ids']);moment=np.zeros((29,35),np.float32)
    moment[np.arange(29),ids+5]=1
    ctrl_bounds=model['actuator_ctrlrange'];ctrl_limited=model['actuator_ctrllimited'].astype(bool)
    force_bounds=model['actuator_forcerange'];force_limited=model['actuator_forcelimited'].astype(bool)
    ctrl=np.where(ctrl_limited,np.clip(np.zeros(29,np.float32),ctrl_bounds[:,0],ctrl_bounds[:,1]),np.float32(0))
    force=np.where(force_limited,np.clip(np.zeros(29,np.float32),force_bounds[:,0],force_bounds[:,1]),np.float32(0))
    demand=np.zeros(35,np.float32);demand[ids+5]=force
    jids=model['dof_jntid'];lim=model['jnt_actfrclimited'][jids].astype(bool);bounds=model['jnt_actfrcrange'][jids]
    applied=np.where(lim,np.clip(demand,bounds[:,0],bounds[:,1]),demand)
    return b5.replay_bound_unit_effort(model,request=ctrl,ctrl=ctrl,force=force,moment=moment,gravcomp=np.zeros(35,np.float32),applied=applied)


def bind_native_outcome(label,actual):
    """E2 survival closure vs strict recovery. Invalid evidence cannot pass."""
    from . import hard30_extended as ext
    expected={'safe':ext.SUCCESS,'live_unsafe':ext.SUCCESS,'live_other':ext.SUCCESS,
              'terminal':ext.FAILED,'nonexposed':ext.CENSORED,'censored':ext.CENSORED}
    req(type(actual) is int and label in expected and actual==expected[label],'NATIVE_REPLAY_OUTCOME')
    return True


def _threefry(key,x0,x1):
    """Scalar unsigned-32 Threefry2x32, independent of JAX/XLA."""
    mask=(1<<32)-1;k0,k1=key;ks=(k0,k1,k0^k1^0x1BD11BDA)
    a=(x0+k0)&mask;b=(x1+k1)&mask
    for block in range(5):
        for r in ((13,15,26,6) if block%2==0 else (17,29,16,24)):
            a=(a+b)&mask;b=(((b<<r)|(b>>(32-r)))&mask)^a
        a=(a+ks[(block+1)%3])&mask;b=(b+ks[(block+2)%3]+block+1)&mask
    return a,b


def _split_key(key,n,partitionable):
    if partitionable:return [_threefry(key,0,i) for i in range(n)]
    pairs=[_threefry(key,i,i+n) for i in range(n)]
    words=[p[0] for p in pairs]+[p[1] for p in pairs]
    return list(zip(words[::2],words[1::2]))


def phase_from_reset(reset_rng,partitionable):
    """Pinned JAX 0.4.35 split(...,8)[3], then randint(0,3,int32).
    Both Threefry modes explicit; no JAX imports in reader.
    Full seed-to-reset derivation is bound separately by bind_reset_seed().
    """
    req(type(partitionable) is bool and type(reset_rng) is list and len(reset_rng)==2 and
        all(type(x) is int and 0<=x<2**32 for x in reset_rng),'PHASE_RESET_RNG')
    phase=_split_key(reset_rng,8,partitionable)[3]
    k1,k2=_split_key(phase,2,partitionable)
    def bits(key):
        a,b=_threefry(key,0,0)
        return a^b if partitionable else a
    # For span 3, 2**32 mod 3 == 1.
    return list(phase),(bits(k1)%3+bits(k2)%3)%3


def bind_phase(reset_rng,partitionable,evidence):
    key,target=phase_from_reset(reset_rng,partitionable)
    req(evidence['phase_rng']==key and evidence['phase_target']==target,'PHASE_REPLAY')
    return True


def bind_reset_seed(seed,reset_rng,partitionable):
    """Pinned Joystick.reset: 7 split calls, then _get_obs: 5 split calls.
    Coverage/IARL/episode reset and descriptor bridge do not consume RNG.
    """
    req(type(seed) is int and 0<=seed<2**32 and type(partitionable) is bool,'RESET_SEED')
    key=(0,seed)
    for _ in range(12):key=_split_key(key,2,partitionable)[0]
    req(reset_rng==list(key),'RESET_SEED_REPLAY')
    return True


def physical_windows(rows,model,demand,usable,final_event):
    """Descriptive observed-range severity, duration and reserve. No new gate.
    Distinguish requested position, stored force, reconstructed demand and
    measured generalized applied effort. Unlimited axes report None, not zero.
    Durations are contiguous *control ticks*, not MJX substep saturation.
    """
    axes=(('request',rows['request'],model['actuator_ctrlrange'],model['actuator_ctrllimited']),
          ('joint_position',rows['joint'],model['jnt_range'][1:],model['jnt_limited'][1:]),
          ('actuator_force',rows['force'],model['actuator_forcerange'],model['actuator_forcelimited']),
          ('joint_demand',demand,model['jnt_actfrcrange'][1:],model['jnt_actfrclimited'][1:]),
          ('joint_applied',rows['applied'][:,6:],model['jnt_actfrcrange'][1:],model['jnt_actfrclimited'][1:]))
    age=rows['age'].astype(np.int32)
    selections={'all_usable':usable,'baseline':usable&(age>=190)&(age<=199),
                'tail':usable&(final_event>=0)&(age>=final_event+91)&(age<=final_event+100)}
    result={}
    for window,mask in selections.items():
        summary=dict(usable_ticks=int(mask.sum()),ranges={})
        for name,values,bounds,limited in axes:
            x=values.astype(np.float64);b=np.asarray(bounds,np.float64);known=np.asarray(limited,bool)
            req(x.shape==(len(rows),29) and b.shape==(29,2) and known.shape==(29,) and np.all(~known|(b[:,0]<=b[:,1])),'WINDOW_RANGE')
            margin=np.minimum(x-b[:,0],b[:,1]-x);over=np.maximum(-margin,0.)
            excess=mask[:,None]&known&(over>0);at_bound=mask[:,None]&known&(margin==0)
            run=np.zeros(29,np.int32);longest=run.copy()
            for flags in excess:
                run=np.where(flags,run+1,0);longest=np.maximum(longest,run)
            def vector(v):return [v[k].item() if known[k] and mask.any() else None for k in range(29)]
            summary['ranges'][name]=dict(excess_ticks=vector(excess.sum(0)),longest_excess_ticks=vector(longest),
                at_bound_ticks=vector(at_bound.sum(0)),max_excess=vector(np.max(np.where(mask[:,None],over,0.),axis=0)),
                min_signed_margin=vector(np.min(np.where(mask[:,None],margin,np.inf),axis=0)))
        result[window]=summary
    return dict(windows=result,hardware_reserve_verified=False,thresholds_approved=False,
                duration_unit='control_ticks_0.02s',force_epoch='last_forward_solve',joint_position_epoch='post_integration')
