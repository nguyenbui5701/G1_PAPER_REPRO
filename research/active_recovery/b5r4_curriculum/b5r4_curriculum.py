"""B5-R4: retained-state counterfactual, physically settled curriculum and conditional PPO.
Isolated process-local adapters; no historical or tracked repository writes.
"""
import io, inspect, json, sys, tarfile, shutil, math
from pathlib import Path
import numpy as np
import b5r2_reference as r2
import b5r3_dynamic as r3
require=r2.require
R3_SHA='71d772f2840d75319b921b294df4b35d5cb2086004c2526e7f0cca2458290943'
R3_DIR='iarl_v1_b5_r3_QAvjPO3q'
BANK_CAP=64 # per stratum, 16 attempts per paired bridge
SETTLE=40 # 0.8 s
STREAK=5
PROBE_CAP=2000
MARGIN=.05
TRAIN_SEED=2602181
EVAL_SEED=2602191

def archive(path):
    raw=r2.read(path,R3_SHA);f={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
        for m in t:
            if m.isdir():continue
            require(m.isfile() and m.name.startswith(R3_DIR+'/') and '/' not in m.name[len(R3_DIR)+1:],'R3_MEMBER')
            name=m.name.split('/')[-1];require(name not in f,'R3_DUPLICATE');f[name]=t.extractfile(m).read()
    require(len(f)==52,'R3_INVENTORY');require(r2.digest(f['development_plan.txt'])==f['owner_approval.txt'].decode().strip(),'R3_APPROVAL')
    require(r2.digest(f['b5r3_dynamic.py'])=='d3a50c79026c6e53cf68127902cab7791714b3a4ba00fcb8eaa0ed8d22cd68df','R3_SOURCE')
    rep=json.loads(f['reference_report.json']);require(rep['zero_sgd'] and not rep['ppo_authorized'] and rep['checkpoint_selected']=='B_R5' and len(rep['rows'])==12,'R3_SCOPE')
    traces={};journals={}
    for row in rep['rows']:
        n=row['name'];b=f[n+'.npz'];require(len(b)==row['trace_bytes'] and r2.digest(b)==row['trace_sha256'],'R3_TRACE')
        with np.load(io.BytesIO(b),allow_pickle=False) as z:traces[n]={k:z[k] for k in z.files}
        j=json.loads(f[n+'_search.json']);require(len(j)==row['controls']+1 and j[-1]['selected'] is None and not row['accepted'],'R3_STOP_JOURNAL');journals[n]=j
    return f,rep,traces,journals

def replace_once(s,a,b):
    require(s.count(a)==1,'ADAPTER_ANCHOR:'+a[:100]);return s.replace(a,b,1)

def sampler(jax,xp,k3,k4):
    group=xp.asarray([0,1,1,2],dtype=xp.int32)[jax.random.randint(k4,(),0,4)]
    return 4*group+jax.random.randint(k3,(),0,4)

def sampler_easy(jax,xp,k3,k4):
    group=(jax.random.randint(k4,(),0,4)>0).astype(xp.int32)
    return 4*group+jax.random.randint(k3,(),0,4)

def project_sources(old,smoke,has_bridge):
    if has_bridge:
        new=replace_once(old,"postures==['crouch']*4+['kneel']*8","postures==['crouch']*8+['kneel']*4")
        smoke=replace_once(smoke,'np.any(kneel&~bridge)','np.any(seeded&~kneel&(ix>=4)&(ix<8)) and not np.any(kneel&~bridge)')
        smoke=replace_once(smoke,'bilateral=int((kneel&~bridge).sum()),','bilateral=int((kneel&~bridge).sum()), near_crouch=int((seeded&~kneel&(ix>=4)&(ix<8)).sum()),')
    else:
        new=replace_once(old,"postures==['crouch']*4+['kneel']*8","postures==['crouch']*8")
        new=replace_once(new,'np.array_equal(bridge_sides,[-1]*8+[0,1,0,1])','np.array_equal(bridge_sides,[-1]*8)')
        smoke=replace_once(smoke,'np.any(bridge&(ix%2==0)) and np.any(bridge&(ix%2==1)) and\n             np.any(kneel&~bridge)','not np.any(bridge) and not np.any(kneel) and np.any(seeded&(ix>=4)&(ix<8))')
        smoke=replace_once(smoke,'np.any(kneel) and np.any(seeded&~kneel)','not np.any(kneel) and np.any(seeded&~kneel)')
        smoke=replace_once(smoke,'np.any(continuing&kneel)','np.any(continuing&seeded)')
        smoke=replace_once(smoke,'bilateral=int((kneel&~bridge).sum()),','bilateral=int((kneel&~bridge).sum()), near_crouch=int((seeded&~kneel&(ix>=4)&(ix<8)).sum()),')
    return new,smoke

def project_adapters(rt,tr,bank,slot,work):
    # Exact original ABI except bank composition and sampling. No change in step/reward/physics.
    has_bridge=len(bank['qpos'])==12
    new,smoke=project_sources(inspect.getsource(tr.build_native_environment),inspect.getsource(rt.b_native_smoke),has_bridge)
    scope=dict(vars(tr),b3_sample_bank_index=sampler if has_bridge else sampler_easy)
    exec(compile(new,'<B5-R4 bank ABI>','exec'),scope)
    sc=dict(vars(rt));exec(compile(smoke,'<B5-R4 smoke>','exec'),sc)
    # Only the actual trainer's mixed bank loader is replaced; heldout loaders untouched.
    def mixed(plan,*,slot=None):
        require(slot==work and plan.get('b5r4_contract') is not None,'R4_MIX_SCOPE');return bank
    require(slot==work,'R4_SLOT')
    (work/'projected_bank_abi.py').write_text(new)
    (work/'projected_smoke.py').write_text(smoke)
    tr.build_native_environment=scope['build_native_environment'];rt.b_native_smoke=sc['b_native_smoke'];rt.b_mixed_bank=mixed
    return dict(bank_abi_sha256=r2.digest(new.encode()),smoke_sha256=r2.digest(smoke.encode()),has_bridge=has_bridge)

def restore(native,s):
    d=native.mj.MjData(native.m);native.mj.mj_setState(native.m,d,s,native.spec);native.mj.mj_forward(native.m,d)
    # Forward populates derived arrays, then restore integration-only warmstart.
    native.mj.mj_setState(native.m,d,s,native.spec)
    require(np.array_equal(native.state(d),s),'R3_STATE_RESTORE');return d

def probe(native,d,t):
    require(native.probes<PROBE_CAP,'COUNTERFACTUAL_CAP');native.probes+=1
    x=native.clone(d);row=native.one(x,t);native.probe_substeps+=len(row['raw'])
    return x,row

def counterfactual(native,rep,traces,journals,bridge,crouch,work):
    # Paired constant versus adaptive second target on retained terminal states.
    rows=[]
    for rec in rep['rows']:
        name=rec['name'];z=traces[name];d=restore(native,z['state'][-1]);initial=native.state(d)
        require(np.array_equal(d.qpos,z['qpos'][-1]) and np.array_equal(d.qvel,z['qvel'][-1]) and np.array_equal(d.ctrl,z['target'][-1]),'R3_OPERAND_BINDING')
        bi,ci=rec['bridge'],rec['crouch'];anchor=z['initial_ctrl'];goal=crouch['ctrl'][ci].astype(float)
        if rec['level'] is not None:goal=goal+rec['level']*(bridge['ctrl'][bi]-goal)
        firsts=[np.asarray(c['target']) for c in journals[name][-1]['candidates']];checks=[];adaptive=[]
        for i,t in enumerate(firsts):
            x,a=probe(native,d,t);constant=None;seq=[]
            if not a['reason']:
                _,b=probe(native,x,t);constant=b['reason']
                # Recompute targets from the actual first-control end state.
                for u in native.candidates(x,goal,anchor,False):
                    if np.array_equal(t,u):continue
                    y,c=probe(native,x,u)
                    seq.append(dict(target=u.tolist(),reason=c['reason'],terminal_qpos=y.qpos.tolist(),terminal_qvel=y.qvel.tolist(),terminal_force=y.actuator_force.tolist(),physical=None if c['physical'] is None else c['physical'].tolist()))
                    if not c['reason']:adaptive.append((i,len(seq)-1))
            checks.append(dict(first=t.tolist(),first_reason=a['reason'],constant_second_reason=constant,adaptive=seq))
        require(np.array_equal(initial,native.state(d)),'COUNTERFACTUAL_MUTATED_STATE')
        baseline_match=all((c['first_reason'] or c['constant_second_reason'])==old['reason'] for c,old in zip(checks,journals[name][-1]['candidates']))
        rows.append(dict(name=name,constant_baseline_reason_match=baseline_match,constant_feasible=sum(c['first_reason'] is None and c['constant_second_reason'] is None for c in checks),adaptive_feasible=len(adaptive),checks=checks))
    r2.dump(work/'counterfactual.json',dict(rows=rows,probes=native.probes,substeps=native.probe_substeps,scope='two-control counterfactual; not full recovery; not a bank or PPO gate'))
    return rows

def pose_margin(native,d):
    return float(min(np.min(d.qpos[7:]-native.lo),np.min(native.hi-d.qpos[7:]),np.min(d.ctrl-native.lo),np.min(native.hi-d.ctrl)))

def bank_ok(native,d,p,kind,side,qc,qb,level):
    if not np.isfinite(p).all() or r2.contact_fault(p) or p[8]>.5 or p[9]>2. or pose_margin(native,d)<MARGIN or p[2:6].sum()<=.5:return False
    prog=r3.progress(d.qpos[7:],qc,qb,native.leg)
    if kind=='near_crouch':return .12<=prog<=.55 and .38<=p[0]<.65 and p[1]>=.8 and min(p[2:4])>.01 and max(p[4:6])<=.005 and p[4:7].sum()<=.01
    return .35<=prog<=.90 and .20<=p[0]<.55 and p[1]>=.7 and int(native.tr.b3_bridge_side(np,p[2:4],p[4:6],1.))==side

def align_seed(native,d,kind):
    mj,m=native.mj,native.m;mj.mj_kinematics(m,d)
    low=min(float(d.geom_xpos[g,2]-np.abs(d.geom_xmat[g].reshape(3,3)[2])@m.geom_size[g]) for g in native.feet)
    if kind=='near_bridge':
        low=min(low,*[float(d.geom_xpos[g,2]-m.geom_size[g,0]-abs(d.geom_xmat[g].reshape(3,3)[2,2])*m.geom_size[g,1]) for g in native.shins])
    d.qpos[2]+=.002-low;mj.mj_forward(m,d)

def fit_crouch(native,d):
    """Bounded seed-only equilibrium fit for two-foot contact; native settling decides."""
    from scipy.optimize import least_squares
    mj,m=native.mj,native.m;q0=d.qpos.copy();idx=native.leg+7;n=len(idx)
    low=np.r_[q0[2]-.022,[-.08,-.08],np.maximum(native.lo[idx-7]+.06,q0[idx]-.12)]
    high=np.r_[q0[2]+.018,[.08,.08],np.minimum(native.hi[idx-7]-.06,q0[idx]+.12)]
    require(np.all(low<high),'R4_CROUCH_FIT_BOUNDS')
    x0=np.clip(np.r_[q0[2],0.,0.,q0[idx]],low,high);calls=0
    def residual(x):
        nonlocal calls
        calls+=1;d.qpos[:]=q0;d.qpos[2]=x[0];d.qpos[idx]=x[3:]
        cr,sr=np.cos(x[1]/2),np.sin(x[1]/2);cp,sp=np.cos(x[2]/2),np.sin(x[2]/2)
        mj.mju_mulQuat(d.qpos[3:7],q0[3:7],np.array([cr*cp,sr*cp,cr*sp,-sr*sp]))
        d.qvel[:]=0.;d.qacc[:]=0.;d.qacc_warmstart[:]=0.;d.ctrl[:]=d.qpos[7:];mj.mj_inverse(m,d)
        tau=d.qfrc_inverse.copy();p=native.phys(d)
        d.ctrl[:]=native.tr.b3_static_target(np,tau[6:],*native.act,d.actuator_length,d.actuator_velocity,native.lo,native.hi)
        mj.mj_fwdActuation(m,d);err=tau-d.qfrc_actuator
        normals=np.stack([d.geom_xmat[g].reshape(3,3)[:,2] for g in native.feet])
        r=np.r_[4*err[:3]/native.bw,4*err[3:6]/(.25*native.bw),err[6:]/10.,2*(p[2:4]-.5),4*p[4:7],normals[:,:2].ravel()/.15,np.maximum(.95-normals[:,2],0)/.1,.12*(x-x0)/np.r_[.025,.08,.08,np.full(n,.12)]]
        require(np.isfinite(r).all(),'R4_CROUCH_FIT_NONFINITE');return r
    r0=residual(x0);fit=least_squares(residual,x0,bounds=(low,high),max_nfev=20,ftol=1e-5,xtol=1e-5,gtol=1e-5);r=residual(fit.x)
    d.qacc_warmstart[:]=0.;mj.mj_forward(m,d)
    return dict(static_calls=calls,static_nfev=int(fit.nfev),initial_cost=float(.5*r0@r0),final_cost=float(.5*r@r))

def seed_candidate(native,crouch,bridge,ci,bi,kind,attempt):
    mj,m=native.mj,native.m;d=mj.MjData(m)
    levels=(.18,.28,.38,.48) if kind=='near_crouch' else (.48,.60,.72,.84)
    l=levels[attempt%4];qc=crouch['qpos'][ci].astype(float);qb=bridge['qpos'][bi].astype(float)
    if qc[3:7]@qb[3:7]<0:qb[3:7]*=-1
    d.qpos[:]=(1-l)*qc+l*qb;d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7]);d.qpos[:2]=0.
    if kind=='near_crouch' and attempt//4>=2:
        # A second family keeps bilateral foot orientation while deepening knee bend.
        d.qpos[:]=qc;d.qpos[:2]=0.
        bend=max(.10,l*float(np.mean(qb[[10,16]]-qc[[10,16]])))
        for offset in (0,6):
            d.qpos[7+offset]-=.5*bend;d.qpos[10+offset]+=bend;d.qpos[11+offset]-=.5*bend
    # Deterministic seed-only variations; no external force, no teleport after settling begins.
    d.qpos[7:][native.hip]+=(0.,-.035,.035,.065)[attempt//4]*np.array([1.,-1.])
    d.qpos[7:]=np.clip(d.qpos[7:],native.lo+.06,native.hi-.06);d.ctrl[:]=d.qpos[7:];align_seed(native,d,kind)
    if kind=='near_bridge':
        fit=native.tr.b3_static_bridge_seed(mj,m,d,native.lo,native.hi,native.feet,native.shins,bi%2,native.act)
    else:
        # Use the existing affine inverse-static target rather than modifying PD.
        fit=fit_crouch(native,d)
    return d,l,fit

def settle(native,d,kind,side,qc,qb,l):
    rows=[];streak=0;reason=None
    # All physical substeps retained; contact witness at control boundary.
    for i in range(SETTLE):
        row=native.one(d,d.ctrl.copy());rows.append(row)
        if row['reason']:reason=row['reason'];break
        ok=bank_ok(native,d,row['physical'],kind,side,qc,qb,l);streak=streak+1 if ok else 0
    return rows,reason,reason is None and len(rows)==SETTLE and streak>=STREAK

def build_bank(native,crouch,bridge,chosen,kind,work):
    result=[];journal=[]
    for route in chosen:
        accepted_here=0
        bi,ci=route['bridge'],route['crouch'];qc=crouch['qpos'][ci,7:];qb=bridge['qpos'][bi,7:]
        for attempt in range(BANK_CAP//4):
            name=f'{kind}_{bi}_{attempt:02d}'
            try:d,l,fit=seed_candidate(native,crouch,bridge,ci,bi,kind,attempt)
            except (ValueError,RuntimeError) as e:
                journal.append(dict(name=name,reason='SEED_FIT:'+str(e),accepted=False));continue
            init=native.state(d);rows,reason,ok=settle(native,d,kind,bi%2,qc,qb,l)
            physical=[r['physical'] for r in rows if r['physical'] is not None];prog=r3.progress(d.qpos[7:],qc,qb,native.leg)
            rec=dict(name=name,bridge=bi,crouch=ci,level=l,progress=prog,margin=pose_margin(native,d),reason=reason,accepted=bool(ok),substeps=sum(len(r['raw']) for r in rows),physical=None if not physical else physical[-1].tolist(),fit=fit)
            # Even rejected seeds have raw actual substep evidence and target.
            path=work/(name+'.npz');np.savez_compressed(path,initial=init,terminal=native.state(d),raw=np.concatenate([r['raw'] for r in rows]),physical=np.asarray(physical),target=d.ctrl.copy(),qpos=d.qpos.copy(),qvel=d.qvel.copy())
            rec['trace_sha256']=r2.digest(path.read_bytes());journal.append(rec)
            if not ok:continue
            q=d.qpos.copy();q[:2]=0.;q=q.astype(np.float32);v=d.qvel.astype(np.float32);c=d.ctrl.astype(np.float32)
            # Read back the exact float32 reset state and recheck actual contact, not just the FP64 seed.
            bank=dict(qpos=q[None],qvel=v[None],ctrl=c[None])
            try:reset=native.seed(bank,0)
            except RuntimeError as e:
                rec['accepted']=False;rec['reason']='FP32_RESET:'+str(e);continue
            if not bank_ok(native,reset,native.phys(reset),kind,bi%2,qc,qb,l):rec['accepted']=False;rec['reason']='FP32_RESET';continue
            # Independently verify each recorded committed substep.
            with np.load(path,allow_pickle=False) as z:
                require(r2.digest(path.read_bytes())==rec['trace_sha256'] and len(z['raw'])==SETTLE*native.sub,'BANK_TRACE')
                for a in z['raw']:require(not r2.faults(a[:36],a[36:71],z['target'],a[71:],*native.lim)[0],'BANK_SUBSTEP')
            result.append(dict(qpos=q,qvel=v,ctrl=c,bridge=bi,crouch=ci,trace=name,progress=prog,physical=native.phys(reset).tolist()));accepted_here+=1
            if accepted_here>=2:break
    r2.dump(work/(kind+'_search.json'),journal)
    # Prefer coverage of all 4 paired seeds. If needed, select up to 2 distinct
    # states per pair. Bridge selection is exactly balanced left/right.
    selected=select_bank(result,kind)
    r2.dump(work/(kind+'_selection.json'),dict(accepted=len(selected)==4,physical_candidates=len(result),selected=[x['trace'] for x in selected],source_pairs=sorted(set(x['bridge'] for x in selected))))
    if len(selected)!=4:return None
    return dict(qpos=np.stack([r['qpos'] for r in selected]),qvel=np.stack([r['qvel'] for r in selected]),ctrl=np.stack([r['ctrl'] for r in selected]),posture=['crouch' if kind=='near_crouch' else 'kneel']*4,bridge_side=[-1]*4 if kind=='near_crouch' else [0,1,0,1],witness=[{k:v for k,v in r.items() if k not in ('qpos','qvel','ctrl')} for r in selected])

def select_bank(result,kind):
    ordered=[];seen=set()
    for roundidx in (0,1):
        for bi in range(4):
            candidates=[x for x in result if x['bridge']==bi]
            if len(candidates)<=roundidx:continue
            row=candidates[roundidx];key=row['qpos'].tobytes()
            if key not in seen:ordered.append(row);seen.add(key)
    if kind=='near_crouch':return ordered[:4] if len(set(x['bridge'] for x in ordered[:4]))>=2 else []
    left=[x for x in ordered if x['bridge']%2==0];right=[x for x in ordered if x['bridge']%2==1]
    return [left[0],right[0],left[1],right[1]] if len(left)>=2 and len(right)>=2 else []

def combine(crouch,near,bridge):
    sources=(crouch,near) if bridge is None else (crouch,near,bridge)
    bank={k:np.concatenate([x[k] for x in sources],axis=0) for k in ('qpos','qvel','ctrl')};bank.update(posture=['crouch']*8+([] if bridge is None else ['kneel']*4),bridge_side=[-1]*8+([] if bridge is None else [0,1,0,1]));require(len({q.tobytes() for q in bank['qpos']})==len(bank['qpos']),'BANK_DUPLICATE');return bank

def policy_probe(api,rt,plan,work,native,bank,kind,parent):
    jax,jp=api['jax'],api['jp'];mode='crouch' if kind=='near_crouch' else 'kneel'
    env=rt.environment_factory(api,plan,work,'worker.json',fallen_bank=bank)(evaluation=(0.,.2),recovery_mode=mode,bounded_nominal=True)
    pool=jax.random.split(jax.random.PRNGKey(TRAIN_SEED+17),256)
    def index(key):
        for _ in range(4):key,_=jax.random.split(key)
        _,k2=jax.random.split(jax.random.fold_in(key,2601603));return jax.random.randint(k2,(),0,4)
    ids=np.asarray(jax.vmap(index)(pool));keys=pool[np.asarray([np.flatnonzero(ids==i)[0] for i in range(4)])]
    init=jax.jit(jax.vmap(env.reset))(keys);jax.block_until_ready(init)
    idx=np.asarray(init.info['terrain_seed_index']);require(np.array_equal(idx,np.arange(4)),'MJX_RESET_INDEX')
    q,v,c=map(np.asarray,(init.data.qpos,init.data.qvel,init.data.ctrl));m=init.metrics
    require(np.all(np.asarray(m['terrain_valid'])==1) and np.allclose(q[:,2:],bank['qpos'][:,2:],rtol=0,atol=1e-6) and np.allclose(v,bank['qvel'],rtol=0,atol=1e-6) and np.allclose(c,bank['ctrl'],rtol=0,atol=1e-6),'MJX_RESET_PARITY')
    require(np.all(np.asarray(m['terrain_joint_excess'])<=1e-6) and np.all(np.asarray(m['terrain_ctrl_excess'])<=1e-6),'MJX_RESET_LIMIT')
    if mode=='kneel':rt.b3_native_bridge_loads(np,m,idx)
    else:require(np.all(np.asarray(m['terrain_ground_normal_n'])>.5*np.asarray(m['terrain_bodyweight_n'])) and np.all(np.asarray(m['terrain_nonfoot_normal_n'])<=.01*np.asarray(m['terrain_bodyweight_n'])),'MJX_CROUCH_CONTACT')
    policy=api['networks'].make_inference_fn(api['nets'])((parent[0],parent[1].policy),deterministic=True)
    def one(s):
        action,_=policy(s.obs,jax.random.PRNGKey(0));return env.step(s,action),action
    after,action=jax.jit(jax.vmap(one))(init);jax.block_until_ready(after)
    aq,av,ac=map(np.asarray,(after.data.qpos,after.data.qvel,after.data.ctrl));rows=[]
    for i in range(4):
        d=native.seed(dict(qpos=q,qvel=v,ctrl=c),i);row=native.one(d,ac[i]);p=row['physical'];
        diff=float(np.max(abs(d.qpos[7:]-aq[i,7:])));vel=float(np.max(abs(d.qvel[6:]-av[i,6:])))
        rows.append(dict(index=i,reason=row['reason'],cpu_joint_delta_rad=diff,cpu_joint_velocity_delta_radps=vel,physical=None if p is None else p.tolist(),actual_cpu_substeps=len(row['raw']),cpu_raw=row['raw'].tolist(),cpu_qpos=d.qpos.tolist(),cpu_qvel=d.qvel.tolist(),mjx_qpos=aq[i].tolist(),mjx_qvel=av[i].tolist(),target=ac[i].tolist()))
    valid=bool(np.isfinite(np.asarray(action)).all() and np.all(np.asarray(after.metrics['terrain_valid'])==1) and np.all(np.asarray(after.metrics['terrain_ctrl_excess'])<=1e-6) and np.all(np.asarray(after.metrics['terrain_joint_excess'])<=1e-6) and not np.any(np.asarray(after.done)) and not np.any(np.asarray(after.info['getup_command_protocol_fault'])) and all(r['reason'] is None and r['cpu_joint_delta_rad']<=.03 and r['cpu_joint_velocity_delta_radps']<=2. for r in rows))
    r2.dump(work/(kind+'_policy_probe.json'),dict(accepted=valid,reset_qpos=q.tolist(),reset_qvel=v.tolist(),reset_ctrl=c.tolist(),action=np.asarray(action).tolist(),rows=rows,engineering_tolerances=dict(qpos_rad=.03,qvel_radps=2.),scope='matched nominal reset and first B-R5 policy control; not full dynamics equivalence'))
    require(valid,'MJX_POLICY_ADMISSION_'+kind);jax.clear_caches()

def main(work,a1,a2,a3):
    from research.active_recovery import terrain_runtime as rt,terrain_recovery as tr
    import mujoco as mj
    require(mj.__version__=='3.2.7','MUJOCO_VERSION');require(shutil.disk_usage(rt.STORAGE).free>=rt.FREE_RESERVE,'DISK_RESERVE')
    f,rep,traces,journals=archive(a3);_,selection,ref,r1=r2.prior_data(a1);_,r2rep,oldlim,oldtr=r3.archive_r2(a2)
    require(selection['selected']=='B_R5','PARENT_SELECTION')
    plan=rt.make_b4_plan();oldslot=rt.STORAGE/('iarl_v1_terrain_once_'+r2.B4)
    historical=json.loads(r2.read(oldslot/'plan.json',r2.B4,46659));require({k:v for k,v in historical.items() if k not in ('source','tree','launcher')}=={k:v for k,v in plan.items() if k not in ('source','tree','launcher')},'B4_PLAN_DRIFT')
    require(plan['recovery_parent']==plan['b2_retained_screening']['selected']['row'],'B_R5_PARENT')
    training=json.loads(r2.read(oldslot/'training.json','d9c91fb9288519ba3c21209a9f90c9d3630d24e2c8bc13b54f079a2b1f291a8b',19755))
    for row in training['checkpoints']:
        for k in ('policy','fullstate'):
            p=row[k];require(Path(p['name']).name==p['name'],'CHECKPOINT_PATH');r2.read(oldslot/p['name'],p['sha256'],p['bytes'])
    prior=Path(plan['b3_retained_banks']['slot']);pins=plan['b3_retained_banks']['banks'];bridge=rt.b3_read_bank(prior,plan,'bridge_train.json',pins['bridge_train.json']);crouch=rt.read_bank(plan,'train_bank.json')
    rt.record(work/'worker.json',dict(scope='B5_R4_CONDITIONAL_PPO',owner_approval=(work/'owner_approval.txt').read_text().strip()))
    api=rt.prepare_native(plan);parent=rt.load_recovery_parent(api,plan)
    env=rt.environment_factory(api,plan,work,'worker.json',fallen_bank=bridge)(evaluation=(0.,.2),recovery_mode='kneel',bounded_nominal=True)
    require(env._recovery_contact_receipt['model_sha256']==rt.RECOVERY_PRIOR_MODEL,'MODEL_DRIFT');lim=r2.model_limits(env.mj_model);require(all(np.array_equal(a,b) for a,b in zip(lim,oldlim)),'LIMIT_DRIFT')
    native=r3.Native(mj,env.mj_model,tr,lim)
    # R3 archive whole-file pin + explicit raw operand and limit reader, no replay of 536 controls.
    for row in rep['rows']:
        z=traces[row['name']];require(z['sub'].shape==(row['controls'],native.sub,100),'R3_SUBSTEP_ABI')
        for i,sub in enumerate(z['sub']):
            for a in sub:require(not r2.faults(a[:36],a[36:71],z['target'][i],a[71:],*lim)[0],'R3_SUBSTEP_LIMIT')
    counterfactual(native,rep,traces,journals,bridge,crouch,work)
    chosen=json.loads(f['routes.json']);require([r['bridge'] for r in chosen]==list(range(4)),'R3_ROUTES')
    near=build_bank(native,crouch,bridge,chosen,'near_crouch',work);nb=build_bank(native,crouch,bridge,chosen,'near_bridge',work)
    require(near is not None,'MISSING_PHYSICAL_NEAR_CROUCH')
    # Heldout remains untouched, exact disjoint state check (not used for candidate selection).
    held=[rt.read_bank(plan,'eval_bank.json'),rt.b_bank(plan,'kneel_eval.json'),rt.b3_read_bank(prior,plan,'bridge_eval.json',pins['bridge_eval.json'])]
    for name,x in [('near_crouch',near),('near_bridge',nb)]:
        if x is None:continue
        require(not any(np.array_equal(a,b) for a in x['qpos'] for h in held for b in h['qpos']),'HELDOUT_OVERLAP')
        r2.dump(work/(name+'_bank.json'),{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in x.items()})
    policy_probe(api,rt,plan,work,native,near,'near_crouch',parent)
    fallback=None
    if nb is None:fallback='MISSING_PHYSICAL_NEAR_BRIDGE'
    else:
        try:policy_probe(api,rt,plan,work,native,nb,'near_bridge',parent)
        except RuntimeError as e:
            if str(e) not in ('MJX_POLICY_ADMISSION_near_bridge','MJX_RESET_PARITY','MJX_RESET_LIMIT','MJX_RESET_INDEX','B3_NATIVE_BRIDGE_LOADS'):raise
            fallback=str(e);nb=None;api['jax'].clear_caches()
    bank=combine(crouch,near,nb)
    require(not any(np.array_equal(a,b) for a in bank['qpos'] for h in held for b in h['qpos']),'HELDOUT_OVERLAP')
    r2.dump(work/'mixed_bank.json',{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in bank.items()})
    r2.dump(work/'curriculum_decision.json',dict(mode='easy_only' if nb is None else 'two_level',fallback_reason=fallback,near_crouch_fraction=.375 if nb is None else .25,near_bridge_fraction=0 if nb is None else .125,locomotion_fraction=.5))
    # Reuse pinned B4 prerequisite; label it historical, not new bank admission.
    active=rt.b4_admission(api,work,plan)
    active=dict(active,operation='B5_R4_BOUNDED_CURRICULUM_PPO',train_seed=TRAIN_SEED,eval_seed=EVAL_SEED,policies=['B_R5','B5_R4_R20'],curriculum_stage='B5_R4_EASY_ONLY_FIXED_MIX' if nb is None else 'B5_R4_TWO_LEVEL_FIXED_MIX',b_training_mix=dict(crouch=.125,near_crouch=.375 if nb is None else .25,near_bridge=0 if nb is None else .125,flat_nominal=.25,uphill=.125,downhill=.125),b5r4_contract=dict(bank='4 or 8 new physical poses',max_bank_attempts=128,training_steps=5242880,scientific_promotion=False))
    require(active['task']['envs']==8192 and active['task']['unroll']==32 and active['task']['proposed_steps_per_stage']==5242880 and active['expected_adam_updates']==800 and active['eval_episodes']==96,'PPO_BUDGET')
    adapter=project_adapters(rt,tr,bank,work,work)
    r2.dump(work/'b5r4_admission.json',dict(accepted=True,bank_receipts={k:rt.receipt(work/(k+'_bank.json')) for k in ('near_crouch','near_bridge','mixed') if (work/(k+'_bank.json')).exists()},probe_receipts={k:rt.receipt(work/(k+'_policy_probe.json')) for k in ('near_crouch','near_bridge') if (work/(k+'_policy_probe.json')).exists()},adapter=adapter,active_plan=active,zero_sgd_so_far=True,scope='new curriculum admission; B4 historical evidence unchanged; mixed randomized smoke still required'))
    del env,native;api['jax'].clear_caches()
    # Existing trainer uses fresh Adam, exact parent policy/value/normalizer, mixed smoke before training.
    rt.train_recovery(api,work,active)
    print('B5_R4_PPO_AND_EVALUATION_COMPLETE_REVIEW_REQUIRED',flush=True)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
