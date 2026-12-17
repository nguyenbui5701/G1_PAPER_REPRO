"""B5-R2: CPU native reference experiment, zero SGD, no production mutation."""
import hashlib, io, json, sys, tarfile, shutil
from pathlib import Path
import numpy as np

B4='edc16f00bb4eae59511a21b844f0ae9322a38464a357fab0b91eb52b69a68008'
HEAD='aca8c41800e611476094d0d831d0e0c2eef0e674'
PRIOR='iarl_v1_b5_dev_q7UmnHiQ'
PRIOR_ARCHIVE_SHA='882b2495b8fa96f2dfe7d6b9ba59ad04b144183155a3891712539ed560af5e73'
TOL=1e-6
PHYSICAL_FIELDS=('height','up','left_foot_bw','right_foot_bw','left_shin_bw','right_shin_bw','other_bw','other_active','root_speed','joint_speed','forbidden_gap','min_ground_gap')
MODES=('hold','feedback')

def require(ok,label):
    if not ok: raise RuntimeError(label)

def digest(b): return hashlib.sha256(b).hexdigest()

def dump(p,obj):
    with p.open('x') as f: json.dump(obj,f,sort_keys=True,allow_nan=False,indent=2)

def read(p,sha,size=None):
    require(p.is_file() and not p.is_symlink(),'MISSING_OR_LINK:'+str(p))
    raw=p.read_bytes();require(digest(raw)==sha and (size is None or len(raw)==size),'HASH:'+str(p));return raw

def masks(p):
    b=(p[:,2:4].min(axis=1)>=.10)&(p[:,2:4].sum(axis=1)>.50)
    u=b&(p[:,4:6].max(axis=1)<=.01)
    s=u&(p[:,0]>=.38)&(p[:,0]<.65)&(p[:,1]>=.80)&(p[:,8]<=.5)&(p[:,9]<=2.)&(p[:,6]<=.01)&(p[:,7]==0)&(p[:,10]>.005)&(p[:,11]>=-.08)
    return b,u,s

def longest(mask):
    best=run=0
    for v in mask:
        run=run+1 if v else 0;best=max(best,run)
    return best

def choose(attempts,arrays):
    ranks=[]
    for row in attempts:
        p=arrays[row['name']]['physical'];b,u,s=masks(p)
        ranks.append(dict(**row,rank=[longest(s),int(u.sum()),int(b.sum()),float(p[:,2:4].min(axis=1).max()),len(p)]))
    chosen=[]
    for i in range(4):
        z=[x for x in ranks if x['bridge']==i];require(len(z)==24,'PRIOR_POSE_COVERAGE')
        chosen.extend(sorted(z,key=lambda x:(x['rank'],x['name']),reverse=True)[:2])
    return chosen

def excess(x,ranges,limited):
    x=np.asarray(x);r=np.asarray(ranges);lim=np.asarray(limited,bool)
    require(x.shape==lim.shape and r.shape==(len(x),2),'LIMIT_ABI')
    return np.where(lim,np.maximum(np.maximum(r[:,0]-x,x-r[:,1]),0.),0.)

def faults(q,v,c,f,jr,jl,cr,cl,fr,fl):
    if not all(np.isfinite(x).all() for x in (q,v,c,f)):
        return ['NONFINITE_STATE'],np.full((3,29),np.nan)
    a=np.stack((excess(q[7:],jr,jl),excess(c,cr,cl),excess(f,fr,fl)))
    labels=('ACTUAL_JOINT_LIMIT','CONTROL_TARGET_LIMIT','ACTUATOR_FORCE_LIMIT')
    return [name for name,val in zip(labels,a) if np.max(val)>TOL],a

def desired(anchor,goal,moving,tick,duration,lead):
    def smooth(x): x=np.clip(x,0.,1.);return x*x*(3.-2.*x)
    out=anchor+smooth(tick/duration)*(goal-anchor)
    out[moving]=anchor[moving]+smooth(tick/(duration*lead))*(goal[moving]-anchor[moving]);return out

def transition(phase,clock,locked,physical,previous):
    """Causal measured-contact phase; no clock-only transition to capture."""
    p=physical;feet=p[2:4];shins=p[4:6]
    contact_ready=min(feet)>=.04 and max(feet)>=.10 and sum(feet)>.50
    capture=min(feet)>=.10 and sum(feet)>.50 and max(shins)<=.01 and .38<=p[0]<.65 and p[1]>=.80
    if phase<2 and capture: return 2,clock,previous.copy()
    if phase==2: return phase,clock,locked
    if contact_ready: phase=1
    # Only slow reference progression once second-foot engagement is measured.
    speed=1. if phase==0 or p[8]<=.5 else .5
    return phase,clock+speed,locked

def correction(jac,error,velocity,joint_vel):
    """Damped relative-CoM least squares; bounded PD target increment."""
    require(jac.shape[0]==2 and jac.shape[1]==len(joint_vel),'COM_JAC_ABI')
    require(all(np.isfinite(x).all() for x in (jac,error,velocity,joint_vel)),'COM_NONFINITE')
    task=np.clip(.35*error-.10*velocity,-.04,.04)
    delta=jac.T@np.linalg.solve(jac@jac.T+.04**2*np.eye(2),task)
    return np.clip(delta-.012*joint_vel,-.025,.025)

def prior_data(path):
    raw=read(path,PRIOR_ARCHIVE_SHA)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
        files={}
        for m in t:
            if m.isdir(): continue
            require(m.isfile() and m.name.startswith(PRIOR+'/') and '/' not in m.name[len(PRIOR)+1:],'PRIOR_ARCHIVE_MEMBER')
            name=m.name.split('/')[-1];require(name not in files,'PRIOR_DUPLICATE');files[name]=t.extractfile(m).read()
    require(len(files)==180,'PRIOR_FILE_COUNT')
    plan=files['development_plan.txt'];approval=files['owner_approval.txt'].decode().strip()
    require(digest(plan)==approval=='53212ab3bf669df92a1d892fbec54fc54d632d476d4ebc8f3fb8ca5346eb7546','PRIOR_APPROVAL')
    require(digest(files['b5_development.py'])=='6b7ea571b097ac81a7cef7b9adeff838dac4eaca05a2bb6b0a334a5911b236cb','PRIOR_SOURCE')
    sel=json.loads(files['checkpoint_selection.json']);ev=json.loads(files['development_evaluation.json']);ref=json.loads(files['reference_report.json'])
    require(sel['eligible']==['B_R5'] and sel['selected']=='B_R5' and len(ev['rows'])==120 and ev['zero_sgd'] is True,'PRIOR_SELECTION')
    require(len(ref['attempts'])==96 and not ref['accepted'],'PRIOR_REFERENCE')
    arrays={}
    for row in ref['attempts']:
        name=row['name'];require(name not in arrays,'PRIOR_REFERENCE_DUPLICATE')
        with np.load(io.BytesIO(files[name+'.npz']),allow_pickle=False) as z: a={k:z[k] for k in z.files}
        n=row['controls'];require(n>1 and a['physical'].shape==(n-1,12) and a['qpos'].shape==(n,36) and a['targets'].shape==(n,29) and a['qvel'].shape==(n,35) and a['actuator_force'].shape==(n,29) and all(np.isfinite(v).all() for v in a.values()),'PRIOR_TRACE_ABI')
        require(np.array_equal(a['targets'][0],a['start_ctrl']) and np.max(np.abs(np.diff(a['targets'],axis=0)))<=.100001,'PRIOR_TRACE_TARGET')
        arrays[name]=a
    return files,sel,ref,arrays

def model_limits(m):
    jr=np.array(m.jnt_range[1:]);cr=np.array(m.actuator_ctrlrange);fr=np.array(m.actuator_forcerange)
    jl=np.array(m.jnt_limited[1:],bool);cl=np.array(m.actuator_ctrllimited,bool);fl=np.array(m.actuator_forcelimited,bool)
    require(jr.shape==cr.shape==fr.shape==(29,2) and jl.shape==cl.shape==fl.shape==(29,),'MODEL_LIMIT_ABI')
    return jr,jl,cr,cl,fr,fl

def witness(mj,m,d,feet,shins,floor,site,bw):
    loads=np.zeros(4);other=0.;gap=0.;active=False
    for ci,c in enumerate(d.contact):
        if floor not in (c.geom1,c.geom2):continue
        g=c.geom2 if c.geom1==floor else c.geom1;f=np.zeros(6);mj.mj_contactForce(m,d,ci,f);gap=min(gap,float(c.dist))
        if g in feet+shins:loads[(feet+shins).index(g)]+=f[0]/bw
        else:other+=f[0]/bw;active|=c.efc_address>=0
    forbidden=min(mj.mj_geomDistance(m,d,a,b,1.,None) for a,b in ((feet[0],feet[1]),(feet[0],shins[1]),(feet[1],shins[0])))
    return np.array([d.qpos[2],d.site_xmat[site].reshape(3,3)[2,2],*loads,other,float(active),np.linalg.norm(d.qvel[:6]),np.max(abs(d.qvel[6:])),forbidden,gap],float)

def contact_fault(p):
    if not np.isfinite(p).all():return 'NONFINITE_CONTACT'
    if p[7] or p[6]>.01 or p[11]<-.08 or p[10]<=.005:return 'CONTACT_GUARD'
    return None

def balance(mj,m,d,feet,leg_dofs,loads):
    # Relative COM to load-weighted foot centers, evaluated in world XY.
    # Feedback is a heuristic reference, not a certified support polygon or WBC.
    jc=np.zeros((3,m.nv));mj.mj_jacSubtreeCom(m,d,jc,0)
    weights=np.maximum(loads,0.);weights=weights/max(weights.sum(),1e-9)
    weights=.5*weights+.25 # smoothly favor both feet after contact
    jf=np.zeros((3,m.nv));center=np.zeros(3)
    for w,g in zip(weights,feet):
        j=np.zeros((3,m.nv));mj.mj_jacGeom(m,d,j,None,g);jf+=w*j;center+=w*d.geom_xpos[g]
    relative=jc-jf;error=center[:2]-d.subtree_com[0,:2];velocity=relative[:2]@d.qvel
    delta=correction(relative[:2,leg_dofs],error,velocity,d.qvel[leg_dofs])
    return delta,error,velocity

def run_attempt(mj,m,tr,bridge,crouch,row,mode,lim,work):
    i,j,duration,lead=(row[k] for k in ('bridge','crouch','duration','lead'));jr,jl,cr,cl,fr,fl=lim
    lo=np.maximum(jr[:,0],cr[:,0]);hi=np.minimum(jr[:,1],cr[:,1]);require(np.all(lo<hi),'TARGET_INTERSECTION')
    floor=m.geom('floor').id;feet=[m.geom(s+'_foot').id for s in ('left','right')];shins=[m.geom(s+'_shin').id for s in ('left','right')];site=m.site('imu_in_pelvis').id
    bw=m.body_mass.sum()*abs(m.opt.gravity[2]);require(bw>0,'BODYWEIGHT')
    sub=round(.02/m.opt.timestep);require(abs(sub*m.opt.timestep-.02)<1e-10,'CONTROL_CLOCK')
    parts=('hip_pitch','hip_roll','knee','ankle_pitch','ankle_roll')
    joints=[m.joint(s+'_'+p+'_joint') for s in ('left','right') for p in parts]
    leg=np.array([int(x.qposadr[0])-7 for x in joints]);dofs=np.array([int(x.dofadr[0]) for x in joints]);require(len(set(leg))==10 and np.all((leg>=0)&(leg<29)) and np.array_equal(dofs,leg+6),'LEG_ABI')
    moving=np.array([int(m.joint(('right' if bridge['bridge_side'][i]==0 else 'left')+'_'+p+'_joint').qposadr[0])-7 for p in ('hip_pitch','knee','ankle_pitch')])
    d=mj.MjData(m);d.qpos[:]=bridge['qpos'][i];d.qvel[:]=bridge['qvel'][i];anchor=bridge['ctrl'][i].astype(float);d.ctrl[:]=anchor;mj.mj_forward(m,d)
    initial_q=d.qpos.copy();initial_v=d.qvel.copy();initial_p=witness(mj,m,d,feet,shins,floor,site,bw)
    p=initial_p;phase=0;clock=0.;locked=anchor.copy();streak=0;reason='TIMEOUT';records=[];fault_names=[];fault_substep=None
    faults0,_=faults(d.qpos,d.qvel,d.ctrl,d.actuator_force,*lim);require(not faults0 and not contact_fault(p),'INITIAL_PHYSICAL_LIMIT')
    warnings0=np.array([w.number for w in d.warning],dtype=np.int64);require(not warnings0.any(),'INITIAL_MUJOCO_WARNING')
    for t in range(duration+75):
        if t:phase,clock,locked=transition(phase,clock,locked,p,d.ctrl)
        raw=locked.copy() if phase==2 else desired(anchor,crouch['ctrl'][j],moving,clock,duration,lead)
        delta=np.zeros(29);err=np.zeros(2);vel=np.zeros(2)
        if mode=='feedback' and phase>=1 and min(p[2:4])>=.04 and sum(p[2:4])>.50:
            dd,err,vel=balance(mj,m,d,feet,dofs,p[2:4]);delta[leg]=dd;raw+=delta
        previous=d.ctrl.copy();target=tr.b3_bridge_limit_target(np,raw,anchor,previous,d.qpos[7:],d.qvel[6:],jr,cr,t)
        require(np.isfinite(target).all() and np.max(abs(target-previous))<=.100001 and np.all(target>=lo-TOL) and np.all(target<=hi+TOL),'TARGET_GUARD')
        d.ctrl[:]=target;fault_names=[];fault_substep=None;force_step=d.actuator_force.copy();a=np.zeros((3,29));executed=0;sub_q=np.full((sub,36),np.nan);sub_v=np.full((sub,35),np.nan);sub_force=np.full((sub,29),np.nan)
        for s in range(sub):
            mj.mj_step(m,d);executed=s+1;force_step=d.actuator_force.copy()
            sub_q[s]=d.qpos;sub_v[s]=d.qvel;sub_force[s]=force_step
            fault_names,a=faults(d.qpos,d.qvel,d.ctrl,force_step,*lim)
            if np.any(np.array([w.number for w in d.warning],dtype=np.int64)!=warnings0):fault_names.append('MUJOCO_WARNING')
            if fault_names:fault_substep=executed;break
        # Preserve terminal operands before forward. Refresh contact if state is finite.
        q_step=d.qpos.copy();v_step=d.qvel.copy();ctrl_step=d.ctrl.copy()
        p=np.full(12,np.nan);post_fault=[];a_post=np.full((3,29),np.nan)
        if all(np.isfinite(x).all() for x in (d.qpos,d.qvel,d.ctrl)) and 'MUJOCO_WARNING' not in fault_names:
            mj.mj_forward(m,d);p=witness(mj,m,d,feet,shins,floor,site,bw)
            post_fault,a_post=faults(d.qpos,d.qvel,d.ctrl,d.actuator_force,*lim)
            if np.any(np.array([w.number for w in d.warning],dtype=np.int64)!=warnings0):post_fault.append('MUJOCO_WARNING')
        cf=contact_fault(p) if np.isfinite(p).all() else 'CONTACT_WITNESS_UNAVAILABLE'
        if cf:post_fault.append(cf)
        if not fault_names and post_fault:fault_substep=executed
        fault_names=list(dict.fromkeys(fault_names+post_fault))
        records.append(dict(physical=p.copy(),targets=d.ctrl.copy(),qpos=d.qpos.copy(),qvel=d.qvel.copy(),qpos_step=q_step,qvel_step=v_step,ctrl_step=ctrl_step,actuator_force_step=force_step,actuator_force_forward=d.actuator_force.copy(),excess_step=a,excess_forward=a_post,phase=phase,clock=clock,correction=delta,com_error=err,com_velocity=vel,substeps=executed,sub_qpos=sub_q,sub_qvel=sub_v,sub_force=sub_force,warnings=np.array([w.number for w in d.warning],dtype=np.int64).copy(),fault=bool(fault_names)))
        if fault_names:reason=fault_names[0];break
        stable=bool(masks(p[None,:])[2][0]);streak=streak+1 if stable else 0
        if streak>=25:reason='CROUCH_25_CONTROLS';break
    name='r2_'+row['name']+'_'+mode;path=work/(name+'.npz')
    np.savez_compressed(path,**{k:np.stack([r[k] for r in records]) for k in records[0]},start_qpos=initial_q,start_qvel=initial_v,start_ctrl=anchor,start_physical=initial_p)
    p_all=np.stack([r['physical'] for r in records]);valid=np.array([not r['fault'] for r in records]);b,u,s=masks(p_all);s&=valid;b&=valid;u&=valid
    return dict(name=name,prior_name=row['name'],bridge=i,crouch=j,duration=duration,lead=lead,mode=mode,reason=reason,faults=fault_names,fault_substep=fault_substep,controls=len(records),physics_substeps=sum(r['substeps'] for r in records),bilateral_controls=int(b.sum()),unloaded_controls=int(u.sum()),stable_streak=longest(s),accepted=reason=='CROUCH_25_CONTROLS',trace_sha256=digest(path.read_bytes()),trace_bytes=path.stat().st_size)

def verify_attempt(path,rec,lim):
    """Independent saved-array reader: verify physical success and actual limit coverage."""
    require(digest(path.read_bytes())==rec['trace_sha256'] and path.stat().st_size==rec['trace_bytes'],'TRACE_PIN')
    with np.load(path,allow_pickle=False) as z:
        n=rec['controls'];q=z['sub_qpos'];v=z['sub_qvel'];f=z['sub_force'];c=z['targets'];p=z['physical'];fault=z['fault'].astype(bool);counts=z['substeps']
        require(q.ndim==3 and q.shape[0]==n and q.shape[2]==36 and v.shape==q.shape[:2]+(35,) and f.shape==q.shape[:2]+(29,) and c.shape==(n,29) and p.shape==(n,12) and counts.shape==fault.shape==(n,),'READBACK_ABI')
        sub=q.shape[1];require(np.all((counts>=1)&(counts<=sub)) and np.all(counts[~fault]==sub) and counts.sum()==rec['physics_substeps'] and not fault[:-1].any(),'READBACK_CLOCK')
        require(np.array_equal(c[0],z['start_ctrl']) and (n==1 or np.max(abs(np.diff(c,axis=0)))<=.100001),'READBACK_TARGET_SLEW')
        total=0;checked=0
        for k,num in enumerate(counts):
            require(np.isnan(q[k,num:]).all() and np.isnan(v[k,num:]).all() and np.isnan(f[k,num:]).all(),'READBACK_PADDING')
            for j in range(num):
                bad,a=faults(q[k,j],v[k,j],c[k],f[k,j],*lim);checked+=1
                if bad:
                    total+=1;require(fault[k] and k==n-1 and j==num-1,'UNREPORTED_SUBSTEP_FAULT')
            last_bad,last_ex=faults(q[k,num-1],v[k,num-1],c[k],f[k,num-1],*lim)
            require(np.array_equal(last_ex,z['excess_step'][k],equal_nan=True),'READBACK_SUBSTEP_EXCESS')
            require(np.array_equal(q[k,num-1],z['qpos_step'][k],equal_nan=True) and np.array_equal(v[k,num-1],z['qvel_step'][k],equal_nan=True),'READBACK_TERMINAL_OPERANDS')
            if not fault[k]:
                bad,a=faults(z['qpos'][k],z['qvel'][k],c[k],z['actuator_force_forward'][k],*lim)
                require(not bad and not contact_fault(p[k]) and np.array_equal(a,z['excess_forward'][k]),'UNREPORTED_FORWARD_FAULT')
        b,u,s=masks(p);b&=~fault;u&=~fault;s&=~fault
        require(longest(s)==rec['stable_streak'] and int(b.sum())==rec['bilateral_controls'] and int(u.sum())==rec['unloaded_controls'],'READBACK_PROGRESS')
        require(rec['accepted']==(not fault.any() and longest(s)>=25) and (not rec['accepted'] or rec['reason']=='CROUCH_25_CONTROLS'),'READBACK_ACCEPTANCE')
        return dict(name=rec['name'],checked_substeps=checked,limit_fault_substeps=total,stable_streak=longest(s),accepted=rec['accepted'],verified=True)


def main(work,archive):
    from research.active_recovery import terrain_runtime as rt, terrain_recovery as tr
    import mujoco as mj
    require(mj.__version__=='3.2.7','MUJOCO_VERSION');require(shutil.disk_usage(rt.STORAGE).free>=rt.FREE_RESERVE,'DISK_RESERVE')
    files,sel,ref,arrays=prior_data(archive);chosen=choose(ref['attempts'],arrays)
    dump(work/'prior_reuse.json',dict(archive_sha256=PRIOR_ARCHIVE_SHA,selection=sel,chosen=chosen,reference_attempts_reused=96,development_episodes_reused=120,new_development_episodes=0,ppo_authorized=False))
    plan=rt.make_b4_plan();slot=rt.STORAGE/('iarl_v1_terrain_once_'+B4)
    old=json.loads(read(slot/'plan.json',B4,46659));require({k:v for k,v in old.items() if k not in ('source','tree','launcher')}=={k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'B4_PLAN_DRIFT')
    report=json.loads(read(slot/'training.json','d9c91fb9288519ba3c21209a9f90c9d3630d24e2c8bc13b54f079a2b1f291a8b',19755));require([x['steps'] for x in report['checkpoints']]==[1310720,2621440,3932160,5242880],'B4_CHECKPOINTS')
    for row in report['checkpoints']:
        for k in ('policy','fullstate'):
            pin=row[k];require(Path(pin['name']).name==pin['name'],'CHECKPOINT_PATH');read(slot/pin['name'],pin['sha256'],pin['bytes'])
        require(json.loads((slot/('checkpoint_%09d.json'%row['steps'])).read_bytes())==row,'CHECKPOINT_RECEIPT')
    prior=Path(plan['b3_retained_banks']['slot']);pins=plan['b3_retained_banks']['banks'];bridge=rt.b3_read_bank(prior,plan,'bridge_train.json',pins['bridge_train.json']);crouch=rt.read_bank(plan,'train_bank.json')
    for row in ref['attempts']:
        a=arrays[row['name']];i=row['bridge'];require(np.array_equal(a['start_qpos'],bridge['qpos'][i]) and np.array_equal(a['start_qvel'],bridge['qvel'][i]) and np.array_equal(a['start_ctrl'],bridge['ctrl'][i]),'PRIOR_START_BANK_BINDING')
    rt.record(work/'development.claim.json',dict(scope='B5_R2_ZERO_SGD'))
    api=rt.prepare_native(plan);env=rt.environment_factory(api,plan,work,'development.claim.json',fallen_bank=bridge)(evaluation=(0.,.2),recovery_mode='kneel',bounded_nominal=True);m=env.mj_model
    require(env._recovery_contact_receipt['model_sha256']==rt.RECOVERY_PRIOR_MODEL and (m.nq,m.nv,m.nu)==(36,35,29),'MODEL_ABI');lim=model_limits(m)
    jr,jl,cr,cl,fr,fl=lim
    dump(work/'model_limits.json',dict(zip(('joint_range','joint_limited','ctrl_range','ctrl_limited','force_range','force_limited'),[v.tolist() for v in lim])))
    # Offline attribution on every old terminal row, no new rollout.
    attribution=[]
    for row in ref['attempts']:
        a=arrays[row['name']];names,ex=faults(a['qpos'][-1],a['qvel'][-1],a['targets'][-1],a['actuator_force'][-1],*lim)
        old_ex=excess(a['qpos'][-1,7:],np.stack((np.maximum(jr[:,0],cr[:,0]),np.minimum(jr[:,1],cr[:,1])),axis=1),np.ones(29,bool))
        attribution.append(dict(name=row['name'],faults=names,actual_joint_indices=np.flatnonzero(ex[0]>TOL).tolist(),actual_joint_excess=ex[0].tolist(),ctrl_excess=ex[1].tolist(),force_excess=ex[2].tolist(),old_intersection_excess=old_ex.tolist(),old_intersection_only=bool(old_ex.max()>TOL and not names)))
    dump(work/'prior_terminal_attribution.json',attribution)
    attempts=[];readbacks=[]
    for row in chosen:
        pair=[]
        for mode in MODES:
            rec=run_attempt(mj,m,tr,bridge,crouch,row,mode,lim,work);pair.append(rec);attempts.append(rec)
            dump(work/(rec['name']+'.json'),rec);readback=verify_attempt(work/(rec['name']+'.npz'),rec,lim);readbacks.append(readback);dump(work/(rec['name']+'_readback.json'),readback);print('B5_R2_REFERENCE',rec,flush=True)
        with np.load(work/(pair[0]['name']+'.npz'),allow_pickle=False) as a,np.load(work/(pair[1]['name']+'.npz'),allow_pickle=False) as b:
            require(all(np.array_equal(a[k],b[k]) for k in ('start_qpos','start_qvel','start_ctrl','start_physical')),'MATCHED_INITIAL_STATE')
    coverage={mode:sorted({r['bridge'] for r in attempts if r['mode']==mode and r['accepted']}) for mode in MODES}
    dump(work/'independent_readback.json',readbacks)
    dump(work/'reference_report.json',dict(schema='IARL_V1_B5_R2_REFERENCE_1',attempts=attempts,coverage=coverage,reference_qualification=len(coverage['feedback'])==4,checkpoint_retention=False,ppo_authorized=False,zero_sgd=True,physical_fields=list(PHYSICAL_FIELDS),substep_limit_tolerance=TOL,scientific_acceptance=False))
    print('B5_R2_COMPLETE_ZERO_SGD',coverage,flush=True)
    require(len(coverage['feedback'])==4,'REFERENCE_COVERAGE_INCOMPLETE')

if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
