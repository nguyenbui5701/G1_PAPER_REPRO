"""B5-R3 bounded native shooting and reverse curriculum, development only.
No model edits, no PPO, no hardware execution. Candidate rollouts are not experience.
"""
import copy, io, json, sys, tarfile, shutil
from pathlib import Path
import numpy as np
import b5r2_reference as r2
R2_SHA='c8ddc228346bfb7f287277749ec985e2825b955ccab020d974ff9b1188bd90ec'
R2_DIR='iarl_v1_b5_r2_AP2FK4v5'
LEVELS=(.25,.50)
MAX_CONTROLS=120
LOOKAHEAD=2
MAX_CANDIDATES=12
TOL=r2.TOL
require=r2.require

def archive_r2(path):
    raw=r2.read(path,R2_SHA); files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
        for m in t:
            if m.isdir():continue
            require(m.isfile() and m.name.startswith(R2_DIR+'/') and '/' not in m.name[len(R2_DIR)+1:],'R2_MEMBER')
            name=m.name.split('/')[-1];require(name not in files,'R2_DUPLICATE');files[name]=t.extractfile(m).read()
    require(len(files)==63,'R2_FILE_COUNT')
    require(r2.digest(files['development_plan.txt'])==files['owner_approval.txt'].decode().strip(),'R2_APPROVAL')
    require(r2.digest(files['b5r2_reference.py'])=='77ba868b48d0bdf760887cfc843402709566686bd557bbee5b18e6add19ca5a1','R2_SOURCE')
    report=json.loads(files['reference_report.json']);require(len(report['attempts'])==16 and not report['reference_qualification'] and report['zero_sgd'] and not report['ppo_authorized'],'R2_STOP')
    limdict=json.loads(files['model_limits.json']);lim=tuple(np.asarray(limdict[k],dtype=bool if k.endswith('limited') else float) for k in ('joint_range','joint_limited','ctrl_range','ctrl_limited','force_range','force_limited'))
    traces={}
    for row in report['attempts']:
        name=row['name'];raw=files[name+'.npz'];require(len(raw)==row['trace_bytes'] and r2.digest(raw)==row['trace_sha256'],'R2_TRACE_PIN')
        with np.load(io.BytesIO(raw),allow_pickle=False) as z: traces[name]={k:z[k] for k in z.files}
    return files,report,lim,traces

def outward_margin(q,v,jr,ids):
    q=np.asarray(q)[ids];v=np.asarray(v)[ids];ranges=jr[ids]
    side=np.where(v>=0,1.,-1.)
    distance=np.where(side>0,ranges[:,1]-q,q-ranges[:,0])
    return distance,np.abs(v),side

def observed_brake(q,v,qnext,vnext,jr,ids,dt):
    dist,speed,side=outward_margin(q,v,jr,ids)
    decel=(speed-side*np.asarray(vnext)[ids])/dt
    # Observed deceleration, not a bound on future contact dynamics.
    stop=np.full_like(speed,np.inf);stop[speed<=1e-10]=0.
    np.divide(speed**2,2*decel,out=stop,where=(speed>1e-10)&(decel>1e-9))
    return dist-stop,decel

def offline(r1,r2rep,traces,lim,ids,dt):
    jr=lim[0];r1_counts=np.zeros(29,int);r2_counts=np.zeros(29,int);rows=[]
    for name,a in r1.items():
        bad,_=r2.faults(a['qpos'][-1],a['qvel'][-1],a['targets'][-1],a['actuator_force'][-1],*lim);require('ACTUAL_JOINT_LIMIT' in bad,'R1_FAULT_DRIFT')
        r1_counts+=r2.excess(a['qpos'][-1,7:],jr,lim[1])>TOL
    for rec in r2rep['attempts']:
        a=traces[rec['name']];q=np.concatenate([a['sub_qpos'][i,:n] for i,n in enumerate(a['substeps'])]);v=np.concatenate([a['sub_qvel'][i,:n] for i,n in enumerate(a['substeps'])]);f=np.concatenate([a['sub_force'][i,:n] for i,n in enumerate(a['substeps'])]);require(len(q)==rec['physics_substeps'],'R2_CLOCK')
        bads=[]
        for i,n in enumerate(a['substeps']):
            for j in range(n):
                bad,_=r2.faults(a['sub_qpos'][i,j],a['sub_qvel'][i,j],a['targets'][i],a['sub_force'][i,j],*lim)
                if bad:bads.append((i,j,bad))
        require(len(bads)==1 and bads[0][:2]==(len(a['substeps'])-1,int(a['substeps'][-1])-1) and 'ACTUAL_JOINT_LIMIT' in bads[0][2],'R2_FAULT_DRIFT')
        ex=r2.excess(q[-1,7:],jr,lim[1]);r2_counts+=ex>TOL
        qq=np.vstack([a['start_qpos'],q]);vv=np.vstack([a['start_qvel'],v]);marg=[];decs=[]
        for j in range(len(q)):
            ma,de=observed_brake(qq[j,7:],vv[j,6:],qq[j+1,7:],vv[j+1,6:],jr,ids,dt);marg.append(ma);decs.append(de)
        ma=np.asarray(marg);de=np.asarray(decs)
        rows.append(dict(name=rec['name'],substeps=len(q),terminal_indices=np.flatnonzero(ex>TOL).tolist(),positive_braking_samples=(de>0).sum(axis=0).tolist(),negative_or_unobserved_stop_margin=(ma<0).sum(axis=0).tolist(),min_observed_deceleration=de.min(axis=0).tolist(),max_observed_deceleration=de.max(axis=0).tolist()))
    return dict(r1_counts=r1_counts.tolist(),r2_counts=r2_counts.tolist(),focus_indices=ids.tolist(),r2_rows=rows,substeps=sum(x['substeps'] for x in rows),interpretation='finite differences of actual substep velocities; no guaranteed braking bound')

def progress(q,crouch,bridge,leg):
    delta=(bridge-crouch)[leg];den=float(delta@delta);require(den>1e-8,'REVERSE_AXIS');return float((q-crouch)[leg]@delta/den)

def stable(p):return bool(r2.masks(np.asarray(p)[None,:])[2][0])

def near_ready(p,level,q,crouch,bridge,leg,margin):
    return (abs(progress(q,crouch,bridge,leg)-level)<=.10 and p[0]>=.30 and p[0]<.65 and p[1]>=.70 and p[2:6].sum()>.50 and p[2:4].max()>=.10 and p[8]<=.5 and p[9]<=2. and margin>=.02 and r2.contact_fault(p) is None)

class Native:
    def __init__(self,mj,m,tr,lim):
        self.mj,self.m,self.tr,self.lim=mj,m,tr,lim
        self.jr,self.jl,self.cr,self.cl,self.fr,self.fl=lim;self.lo=np.maximum(self.jr[:,0],self.cr[:,0]);self.hi=np.minimum(self.jr[:,1],self.cr[:,1]);require(np.all(self.lo<self.hi),'TARGET_RANGE')
        self.dt=float(m.opt.timestep);self.sub=round(.02/self.dt);require(abs(self.sub*self.dt-.02)<1e-10,'CLOCK')
        self.feet=[m.geom(s+'_foot').id for s in ('left','right')];self.shins=[m.geom(s+'_shin').id for s in ('left','right')];self.floor=m.geom('floor').id;self.site=m.site('imu_in_pelvis').id;self.bw=float(m.body_mass.sum()*abs(m.opt.gravity[2]))
        self.names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(1,m.njnt)]
        require(len(self.names)==29,'JOINT_NAMES');self.ids=np.array([self.names.index(k) for k in ('left_ankle_roll_joint','right_ankle_roll_joint','waist_pitch_joint')]);require(np.array_equal(self.ids,[5,11,14]),'FOCUS_ABI')
        self.leg=np.array([self.names.index(s+'_'+p+'_joint') for s in ('left','right') for p in ('hip_pitch','hip_roll','knee','ankle_pitch','ankle_roll')]);self.hip=np.array([self.names.index(s+'_hip_roll_joint') for s in ('left','right')]);self.act=tr.b3_static_actuator_abi(mj,m)
        self.spec=mj.mjtState.mjSTATE_INTEGRATION;self.nstate=mj.mj_stateSize(m,self.spec);self.probes=0;self.committed=0;self.probe_substeps=0;self.actual_substeps=0
    def state(self,d):
        a=np.empty(self.nstate);self.mj.mj_getState(self.m,d,a,self.spec);return a
    def clone(self,d):
        x=copy.copy(d);require(x is not d and not np.shares_memory(x.qpos,d.qpos) and np.array_equal(self.state(x),self.state(d)),'NATIVE_CLONE');return x
    def phys(self,d):return r2.witness(self.mj,self.m,d,self.feet,self.shins,self.floor,self.site,self.bw)
    def seed(self,bank,i):
        d=self.mj.MjData(self.m);d.qpos[:]=bank['qpos'][i];d.qvel[:]=bank['qvel'][i];d.ctrl[:]=bank['ctrl'][i];self.mj.mj_forward(self.m,d);require(not r2.faults(d.qpos,d.qvel,d.ctrl,d.actuator_force,*self.lim)[0] and not r2.contact_fault(self.phys(d)) and not any(w.number for w in d.warning),'START_INVALID');return d
    def static(self,d):
        x=self.clone(d);x.qacc[:]=0.;self.mj.mj_inverse(self.m,x)
        tau=x.qfrc_inverse[6:].copy();return self.tr.b3_static_target(np,tau,*self.act,x.actuator_length,x.actuator_velocity,self.lo,self.hi)
    def margin(self,d):return float(np.min(np.minimum(d.qpos[7:][self.ids]-self.jr[self.ids,0],self.jr[self.ids,1]-d.qpos[7:][self.ids])))
    def one(self,d,target):
        d.ctrl[:]=target;data=[];reason=None
        for _ in range(self.sub):
            self.mj.mj_step(self.m,d);data.append(np.r_[d.qpos,d.qvel,d.actuator_force]);bad,_=r2.faults(d.qpos,d.qvel,d.ctrl,d.actuator_force,*self.lim)
            if bad or any(w.number for w in d.warning):reason=bad[0] if bad else 'MUJOCO_WARNING';break
        p=None;force=None
        if reason is None:
            self.mj.mj_forward(self.m,d);p=self.phys(d);force=d.actuator_force.copy();bad,_=r2.faults(d.qpos,d.qvel,d.ctrl,force,*self.lim)
            reason=(bad[0] if bad else 'MUJOCO_WARNING' if any(w.number for w in d.warning) else r2.contact_fault(p))
        return dict(raw=np.stack(data),physical=p,force=force,reason=reason)
    def candidates(self,d,desired,anchor,first):
        prev=d.ctrl.copy();q=d.qpos[7:];v=d.qvel[6:]
        if first:return [prev]
        # Candidate controls stay under existing R4 guard. Shooting chooses among
        # reference progression, inverse-static equilibrium, and coordinated lateral changes.
        static=self.static(d);base=[desired,prev,.5*(prev+desired),static,.5*(static+desired)]
        for sign in (-1.,1.):
            for size in (.025,.05):
                a=desired.copy();a[self.ids[:2]]+=sign*size;a[self.hip]-=sign*size*.6;base.append(a)
        a=desired.copy();a[self.ids]=q[self.ids]-.08*v[self.ids];base.append(a)
        a=static.copy();a[self.ids]=q[self.ids]-.08*v[self.ids];base.append(a)
        out=[]
        for raw in base:
            t=self.tr.b3_bridge_limit_target(np,raw,anchor,prev,q,v,self.jr,self.cr,1)
            require(np.isfinite(t).all() and np.max(abs(t-prev))<=.100001 and np.all(t>=self.lo-TOL) and np.all(t<=self.hi+TOL),'CANDIDATE_TARGET')
            if not any(np.array_equal(t,x) for x in out):out.append(t)
        require(0<len(out)<=MAX_CANDIDATES,'CANDIDATE_CAP');return out
    def score(self,d,p,goal,goal_height,lowering,brake):
        q=d.qpos[7:];err=float(np.mean(((q[self.leg]-goal[self.leg])/(self.hi-self.lo)[self.leg])**2));margin=self.margin(d)
        penalty=float(np.mean(np.maximum(.05-np.minimum(q[self.ids]-self.jr[self.ids,0],self.jr[self.ids,1]-q[self.ids]),0.)**2))
        bm=np.where(np.isfinite(brake),np.maximum(-brake,0.),.20);risk=float(np.mean(np.minimum(bm,.20)**2))
        support=max(0.,.50-p[2:6].sum());foot=0. if lowering else max(0.,.10-min(p[2:4]))+max(0.,max(p[4:6])-.01)
        return 12*err+4*(p[0]-goal_height)**2+.15*(1.-p[1])+.08*p[8]**2+.002*p[9]**2+35*penalty+3*risk+2*support**2+.7*foot**2
    def step(self,d,desired,goal,goal_height,anchor,first,lowering):
        state0=self.state(d);best=None;summary=[]
        for i,t in enumerate(self.candidates(d,desired,anchor,first)):
            x=self.clone(d);first_state=None;first_row=None;reason=None;cost=0.;all_margins=[]
            for h in range(LOOKAHEAD):
                oldq=x.qpos.copy();oldv=x.qvel.copy();row=self.one(x,t);self.probes+=1;self.probe_substeps+=len(row['raw']);reason=row['reason']
                if reason:break
                brake,_=observed_brake(oldq[7:],oldv[6:],x.qpos[7:],x.qvel[6:],self.jr,self.ids,.02)
                all_margins.append(self.margin(x));cost+=self.score(x,row['physical'],goal,goal_height,lowering,brake)
                if h==0:first_state=self.state(x);first_row=row
            summary.append(dict(index=i,target=t.tolist(),reason=reason,score=None if reason else float(cost),minimum_focus_margin=min(all_margins) if all_margins else None))
            if reason is None and (best is None or cost<best[0]):best=(cost,i,t,first_state,first_row)
        require(np.array_equal(state0,self.state(d)),'PROBE_MUTATED_PARENT')
        if best is None:return None,summary
        _,i,t,expected,probe=best;actual=self.one(d,t);self.committed+=1;self.actual_substeps+=len(actual['raw'])
        require(actual['reason'] is None and np.array_equal(expected,self.state(d)) and np.array_equal(probe['raw'],actual['raw']) and np.array_equal(probe['physical'],actual['physical']) and np.array_equal(probe['force'],actual['force']),'NATIVE_REPLAY_MISMATCH')
        return dict(target=t.copy(),physical=actual['physical'],sub=actual['raw'],force=actual['force'],qpos=d.qpos.copy(),qvel=d.qvel.copy(),state=self.state(d),choice=i,time=float(d.time)),summary

def execute(native,d,bridge,crouch,bi,ci,level,work,name):
    # The committed data object is never reset between lowering and recovery.
    bq=bridge['qpos'][bi,7:].astype(float);cq=crouch['qpos'][ci,7:].astype(float)
    bc=bridge['ctrl'][bi].astype(float);cc=crouch['ctrl'][ci].astype(float)
    bz=float(bridge['qpos'][bi,2]);cz=float(crouch['qpos'][ci,2]);anchor=d.ctrl.copy();initial=native.state(d);initq=d.qpos.copy();initv=d.qvel.copy();initp=native.phys(d)
    records=[];attempts=[];reverse_index=-1;reverse_state=None;reason='TIMEOUT';accepted=False
    phases=[('lower',level),('recover',0.)] if level is not None else [('recover',0.)]
    for phase,goallevel in phases:
        start=d.ctrl.copy();goal=cc+goallevel*(bc-cc);qgoal=cq+goallevel*(bq-cq);height=cz+goallevel*(bz-cz);streak=0;done=False
        for tick in range(MAX_CONTROLS):
            s=min(tick/60.,1.);s=s*s*(3-2*s);desired=start+s*(goal-start)
            rec,probes=native.step(d,desired,qgoal,height,anchor,len(records)==0,phase=='lower')
            attempts.append(dict(phase=phase,tick=tick,selected=None if rec is None else rec['choice'],candidates=probes))
            if rec is None:reason='NO_FEASIBLE_NATIVE_TARGET';break
            rec['phase']=0 if phase=='lower' else 1;records.append(rec)
            if phase=='lower':ok=near_ready(rec['physical'],goallevel,rec['qpos'][7:],cq,bq,native.leg,native.margin(d));threshold=5
            else:ok=stable(rec['physical']);threshold=25
            streak=streak+1 if ok else 0
            if streak>=threshold:
                done=True
                if phase=='lower':reverse_index=len(records)-1;reverse_state=rec['state'].copy()
                else:accepted=True;reason='CROUCH_25_CONTROLS'
                break
        if not done:break
    path=work/(name+'.npz');arrays={k:np.stack([r[k] for r in records]) for k in ('target','physical','sub','force','qpos','qvel','state','choice','time','phase')} if records else {}
    np.savez_compressed(path,**arrays,initial_state=initial,initial_qpos=initq,initial_qvel=initv,initial_ctrl=anchor,initial_physical=initp,reverse_state=np.empty(0) if reverse_state is None else reverse_state)
    r2.dump(work/(name+'_search.json'),attempts)
    report=dict(name=name,bridge=bi,crouch=ci,level=level,controls=len(records),reverse_index=reverse_index,accepted=accepted,reason=reason,trace_bytes=path.stat().st_size,trace_sha256=r2.digest(path.read_bytes()))
    r2.dump(work/(name+'.json'),report);return report

def readback(path,rec,lim,sub,leg,focus,crouch,bridge):
    require(r2.digest(path.read_bytes())==rec['trace_sha256'] and path.stat().st_size==rec['trace_bytes'],'TRACE_PIN')
    with np.load(path,allow_pickle=False) as z:
        n=rec['controls'];require(n<=MAX_CONTROLS*(2 if rec['level'] is not None else 1),'ACTUAL_BUDGET')
        if not n:require(not rec['accepted'] and rec['reverse_index']==-1,'EMPTY_ACCEPTANCE');return 0
        q=z['qpos'];v=z['qvel'];c=z['target'];p=z['physical'];raw=z['sub'];phase=z['phase'];force=z['force'];times=z['time'];states=z['state'];ri=rec['reverse_index']
        require(q.shape==(n,36) and v.shape==(n,35) and c.shape==(n,29) and p.shape==(n,12) and raw.shape==(n,sub,100) and force.shape==(n,29) and states.shape[0]==n and all(np.isfinite(x).all() for x in (q,v,c,p,raw,force,times,states)),'TRACE_ABI')
        require(np.array_equal(c[0],z['initial_ctrl']) and np.max(np.abs(np.diff(np.vstack([z['initial_ctrl'],c]),axis=0)))<=.100001,'TRACE_SLEW')
        require(np.allclose(times,.02*np.arange(1,n+1),rtol=0,atol=1e-9),'TRACE_CLOCK')
        require(np.array_equal(q,raw[:,-1,:36]) and np.array_equal(v,raw[:,-1,36:71]),'TRACE_TERMINAL')
        for i in range(n):
            for a in raw[i]:require(not r2.faults(a[:36],a[36:71],c[i],a[71:],*lim)[0],'TRACE_SUBSTEP_LIMIT')
            require(not r2.faults(q[i],v[i],c[i],force[i],*lim)[0] and r2.contact_fault(p[i]) is None,'TRACE_CONTACT_LIMIT')
        bq=bridge['qpos'][rec['bridge'],7:];cq=crouch['qpos'][rec['crouch'],7:];jr=lim[0]
        if rec['level'] is None:require(ri==-1 and np.all(phase==1),'DIRECT_PHASE')
        elif ri>=0:
            require(4<=ri<n and np.all(phase[:ri+1]==0) and np.all(phase[ri+1:]==1) and np.array_equal(z['reverse_state'],states[ri]),'REVERSE_PHASE')
            for i in range(ri-4,ri+1):
                margin=float(np.min(np.minimum(q[i,7:][focus]-jr[focus,0],jr[focus,1]-q[i,7:][focus])))
                require(near_ready(p[i],rec['level'],q[i,7:],cq,bq,leg,margin),'REVERSE_WITNESS')
        else:require(np.all(phase==0) and not rec['accepted'],'REVERSE_MISSING')
        success=n>=25 and np.all(phase[-25:]==1) and all(stable(x) for x in p[-25:]);require(bool(rec['accepted'])==bool(success),'ACCEPTANCE_READBACK')
        return n*sub

def main(work,a1,a2):
    from research.active_recovery import terrain_runtime as rt,terrain_recovery as tr
    import mujoco as mj
    require(mj.__version__=='3.2.7','MUJOCO_VERSION');require(shutil.disk_usage(rt.STORAGE).free>=rt.FREE_RESERVE,'DISK_RESERVE')
    f1,selection,ref,r1=r2.prior_data(a1);f2,report,oldlim,traces=archive_r2(a2)
    plan=rt.make_b4_plan();slot=rt.STORAGE/('iarl_v1_terrain_once_'+r2.B4)
    old=json.loads(r2.read(slot/'plan.json',r2.B4,46659));require({k:v for k,v in old.items() if k not in ('source','tree','launcher')}=={k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'B4_PLAN_DRIFT')
    training=json.loads(r2.read(slot/'training.json','d9c91fb9288519ba3c21209a9f90c9d3630d24e2c8bc13b54f079a2b1f291a8b',19755))
    require([x['steps'] for x in training['checkpoints']]==[1310720,2621440,3932160,5242880],'B4_CHECKPOINTS')
    for row in training['checkpoints']:
        require(json.loads((slot/('checkpoint_%09d.json'%row['steps'])).read_bytes())==row,'CHECKPOINT_RECEIPT')
        for k in ('policy','fullstate'):
            pin=row[k];require(Path(pin['name']).name==pin['name'],'CHECKPOINT_PATH');r2.read(slot/pin['name'],pin['sha256'],pin['bytes'])
    prior=Path(plan['b3_retained_banks']['slot']);pins=plan['b3_retained_banks']['banks'];bridge=rt.b3_read_bank(prior,plan,'bridge_train.json',pins['bridge_train.json']);crouch=rt.read_bank(plan,'train_bank.json')
    for row in ref['attempts']:
        a=r1[row['name']];i=row['bridge'];require(all(np.array_equal(a['start_'+k],bridge[k][i]) for k in ('qpos','qvel','ctrl')),'R1_START_BINDING')
    for row in report['attempts']:
        a=traces[row['name']];i=row['bridge'];require(all(np.array_equal(a['start_'+k],bridge[k][i]) for k in ('qpos','qvel','ctrl')),'R2_START_BINDING')
    rt.record(work/'development.claim.json',dict(scope='B5_R3_ZERO_SGD'));api=rt.prepare_native(plan);env=rt.environment_factory(api,plan,work,'development.claim.json',fallen_bank=bridge)(evaluation=(0.,.2),recovery_mode='kneel',bounded_nominal=True);m=env.mj_model
    require(env._recovery_contact_receipt['model_sha256']==rt.RECOVERY_PRIOR_MODEL,'MODEL_DRIFT');lim=r2.model_limits(m);require(all(np.array_equal(a,b) for a,b in zip(lim,oldlim)),'LIMIT_DRIFT')
    native=Native(mj,m,tr,lim);r2.dump(work/'model_limits.json',dict(joint_names=native.names,focus_indices=native.ids.tolist(),control_substeps=native.sub,physics_dt=native.dt,limits=[x.tolist() for x in lim]))
    r2.dump(work/'retained_attribution.json',offline(r1,report,traces,lim,native.ids,native.dt))
    chosen=r2.choose(ref['attempts'],r1)[::2];require([x['bridge'] for x in chosen]==list(range(4)),'ROUTE_SELECTION');r2.dump(work/'routes.json',chosen)
    rows=[];verified=0;bank=[]
    for row in chosen:
        bi,ci=row['bridge'],row['crouch']
        for level in (*LEVELS,None):
            name=f'bridge{bi}_direct' if level is None else f'bridge{bi}_reverse_{level:.2f}'
            d=native.seed(bridge,bi) if level is None else native.seed(crouch,ci)
            rec=execute(native,d,bridge,crouch,bi,ci,level,work,name);rows.append(rec)
            verified+=readback(work/(name+'.npz'),rec,lim,native.sub,native.leg,native.ids,crouch,bridge)
            if rec['accepted'] and level is not None:
                with np.load(work/(name+'.npz'),allow_pickle=False) as z:
                    i=rec['reverse_index'];bank.append(dict(name=name,level=level,bridge=bi,trace_sha256=rec['trace_sha256'],index=i,qpos=z['qpos'][i].tolist(),qvel=z['qvel'][i].tolist(),ctrl=z['target'][i].tolist(),native_state=z['reverse_state'].tolist()))
            require(shutil.disk_usage(rt.STORAGE).free>=rt.FREE_RESERVE and sum(p.stat().st_size for p in work.rglob('*') if p.is_file())<=rt.OUTPUT_CAP,'OUTPUT_RESOURCE_CAP')
            print('B5_R3_ROUTE',rec,flush=True)
    require(native.committed<=2400 and native.probes<=2400*MAX_CANDIDATES*LOOKAHEAD and verified==native.actual_substeps,'BUDGET_READBACK')
    direct=sorted(r['bridge'] for r in rows if r['level'] is None and r['accepted']);levels={str(l):sorted(r['bridge'] for r in rows if r['level']==l and r['accepted']) for l in LEVELS}
    r2.dump(work/'intermediate_candidates.json',dict(states=bank,scope='CPU candidates only; not MJX reset admitted; no success from reset'))
    r2.dump(work/'reference_report.json',dict(rows=rows,direct_coverage=direct,reverse_coverage=levels,actual_controls=native.committed,actual_substeps=native.actual_substeps,lookahead_controls=native.probes,lookahead_substeps=native.probe_substeps,verified_substeps=verified,checkpoint_selected=selection['selected'],checkpoint_admission_for_B4=False,zero_sgd=True,mjx_parity=False,ppo_authorized=False,scientific_acceptance=False))
    require(len(direct)==4 and all(len(x)==4 for x in levels.values()),'REFERENCE_COVERAGE_INCOMPLETE')
    print('B5_R3_CPU_REFERENCE_COMPLETE_MJX_PARITY_PENDING',flush=True)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
