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


def replay_recovery(rows,key,model):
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
        if not flags['terminal'] and not flags['refresh']:
            req(int(x['post_step'])==age+1,'POST_CLOCK')
        pre_invalid_ticks+=not flags['pre_valid']
        risk,risk_valid=ext.risk_pre(np,x['pre_sample'],x['pre_quat'],command,np.asarray(flags['pre_valid']))
        req(bool(risk_valid)==flags['risk_valid'] and 0<=x['risk']<=1 and
            (flags['risk_valid'] or x['risk']==0),'RISK_REPLAY')
        # Reject ambiguous adaptive risk at the decision boundary rather than
        # manufacture a categorical event from numerically divergent replay.
        if profile==5 and count>0 and due<=age<due+8 and due>=0 and bool(risk_valid):
            req((risk>=np.float32(.6))==(x['risk']>=np.float32(.6)),'RISK_BOUNDARY')
        side=d['directions'][min(count,limit-1)]
        contact=int(x['pre_contact']);n_contact=(contact&1)+((contact>>1)&1)
        matched=(contact==(1 if side==2 else 2)) if count>0 else (phase==0 or phase==n_contact)
        event=due>=0 and bool(ext.ready(np,profile,age,due,count,matched,flags['pre_live'],pre_sync,risk,risk_valid))
        expire=due>=0 and not event and age>=due+8
        req(int(x['ordinal'])==(count+1 if event else 0),'ORDINAL')
        req(int(x['direction'])==(side if event else -1),'DIRECTION')
        req(x['magnitude']==np.float32(d['magnitudes'][count] if event else 0),'DOSE')
        if event:count+=1;last=age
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
        rec=dict(row=row,motion=motion,command=command.tolist(),velocity=x['velocity'].tolist())
        if a['usable']:
            b3.motion_row(rec,motion);masks[a['mask']]+=1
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
    return dict(key=key,rows=len(rows),push_count=count,outcome=outcome,baseline=baseline,tail=tail,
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
