"""B3-CONTACT-R1: bounded CPU contact-trajectory feasibility, never PPO.

Only a new diagnostic target stream is applied to the original CP3 model.
FK/ID reference samples are not simulated states or curriculum resets. Physics
witnesses come only from uninterrupted forward integration of retained starts.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import shutil
import numpy as np

from . import terrain_recovery as tr
from . import terrain_runtime as rt
from .stage_b_consolidated import archive_members, SEARCH_RESULT_DIGEST, SEARCH_RESULT_SOURCE, SEARCH_RESULT_OUTER_SHA, SEARCH_RESULT_INNER, SEARCH_RESULT_INNER_SHA, LOADED_R2_NULL

SCHEMA='B3_CONTACT_CPU_R1'
CONFIRM='iarl_v1_b2_final_confirm_check_kjVVDLTY'
CONFIRM_SHA='fc607ccc65e5f2af928e5652612e239adbe7689f63d7475d9256a11f962a76c1'
SEARCH_SLOT='b3_loaded_b2_search_'+SEARCH_RESULT_DIGEST
SEARCH_OUTER='iarl_v1_b2_search_outer_check_PQI1XFGo.tar.gz'
SEARCH_PINS={
 'plan.json':(7982,SEARCH_RESULT_DIGEST),
 'complete.json':(569,'85171e4c896fe0fc8f7eb425cf84dbb6e5622699511572e3c3107dc1bb62f199'),
 'directional_report.json':(2709,'d8389e7bb31599c936608a69dec0700b472c776490618f28833b751c4d73ec33'),
 'directional_reset.npz':(59201,'3d90b78e713dfc010a513dc204c84c443a6f2d94af0a69e5f61e0167219e3cef'),
 'b2_train.json':(44894,'00c2b9508fb2ac3ccc5a53a218596e1c1e156680c1e1f7dceb0c810ea8d2bf15'),
 'parent_binding.json':(385,'138921a23e6691cb5ee1ff999d57e8558c7c2e390d7ffb4199750e4381c6d91d')}
DISCOVERY=(0,4,8,12)
REPLICATE=(1,5,9,13)
KNOTS=(0,20,40,55,70,90,110)
HORIZON=135
DT=.02
SUBSTEPS=10
MAX_FK_CALLS=1800 # per knot, including finite differences; 6*4 knots
MAX_NFEV=65
# Four discovery lanes, two anchor null and two direct candidate repeats;
# conditional same-pose reset repeats get two frozen direct target rollouts.
MAX_CONTROLS=(4*4+4*2)*HORIZON
GATES=dict(joint_rad=1e-6,force_nm=.01,contact_penetration_m=.003,
           support_bw=.5,other_bw=.01,stance_slip_m=.005,friction_ratio=1.001,forbidden_gap_m=0.,
           transfer_m=.001,transfer_bw=.02,shin_gap_m=.001,
           shin_unload_bw=.01,foot_bw=.10,release_dwell=3,bilateral_dwell=10,
           terminal_dwell=10,terminal_lin_mps=.10,terminal_ang_radps=.5)
GEOMETRY=dict(stance_drift_m=.015,stance_tilt=.10,stance_gap_m=.006,shin_contact_drift_m=.025,penetration_m=.003,
              lift_gap_m=.01,land_xy_m=.025,land_gap_m=.006,forbidden_gap_m=0.)
PLAYGROUND_PIN='9bcbe736177472ba35d60773e3030a36e37962b7'


def need(ok,label):
    if not ok:raise RuntimeError('B3_CONTACT_'+label)


def pin(raw):return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read_search(storage):
    """Exact consumed result, preferred retained slot or authenticated archive."""
    storage=Path(storage);slot=storage/SEARCH_SLOT
    if slot.is_dir():
        need(not slot.is_symlink(),'RETAINED_SYMLINK')
        files={k:rt.read_pinned(slot/k,dict(bytes=n,sha256=h)) for k,(n,h) in SEARCH_PINS.items()}
    else:
        inner=storage/SEARCH_RESULT_INNER
        if inner.is_file() and not inner.is_symlink():
            need(inner.stat().st_size<128*1024**2,'INNER_SIZE')
            raw=inner.read_bytes()
        else:
            outer=storage/SEARCH_OUTER
            need(outer.is_file() and not outer.is_symlink() and outer.stat().st_size<128*1024**2,'OUTER_MISSING')
            blob=outer.read_bytes();need(pin(blob)['sha256']==SEARCH_RESULT_OUTER_SHA,'OUTER_PIN')
            with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:
                m=t.getmember(SEARCH_RESULT_INNER);need(m.isfile() and m.size<128*1024**2,'INNER_MEMBER')
                raw=t.extractfile(m).read()
        need(pin(raw)['sha256']==SEARCH_RESULT_INNER_SHA,'INNER_PIN')
        files={}
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
            for m in t:
                prefix=SEARCH_SLOT+'/'
                if not m.name.startswith(prefix):continue
                k=m.name[len(prefix):]
                if k not in SEARCH_PINS:continue
                need(m.isfile() and k not in files and m.size==SEARCH_PINS[k][0],'MEMBER')
                files[k]=t.extractfile(m).read()
    need(set(files)==set(SEARCH_PINS) and all(pin(v)==dict(bytes=SEARCH_PINS[k][0],sha256=SEARCH_PINS[k][1])
         for k,v in files.items()),'SEARCH_PINS')
    p,e,r,b=(json.loads(files[k]) for k in ('plan.json','complete.json','directional_report.json','parent_binding.json'))
    need(p['source']==SEARCH_RESULT_SOURCE and p['model']==b['model']==tr.CP3_PD_SHA and
         p['parent']==b['policy'] and e['report']==pin(files['directional_report.json']) and
         e['status']==r['recommended']=='HOLD_SEARCH_NO_WITNESS' and
         r['search']['discovery_null']==[False,False] and e['counts']==dict(search_initial=1280,search_refine=1280,validation=0)
         and e['optimizer_updates']==e['new_training_steps']==r['optimizer_updates']==0 and not e['training_authorized'],'SEARCH_SCOPE')
    with np.load(io.BytesIO(files['directional_reset.npz']),allow_pickle=False) as packed:
        z={k:packed[k] for k in packed.files}
    need(all(np.isfinite(v).all() for v in z.values()) and z['initial_qpos'].shape==(16,36)
         and z['initial_qvel'].shape==(16,35) and z['initial_ctrl'].shape==(16,29)
         and np.array_equal(z['initial_ctrl'],z['initial_anchor']) and
         np.array_equal(z['initial_seed_index'],np.repeat(np.arange(16,20),4))
         and np.array_equal(z['initial_plant'],np.repeat([0,1,0,1],4)),'RESET_ABI')
    bank=json.loads(files['b2_train.json'])
    need(bank['posture']==['crouch']*16 and bank['b2_handoff_mask']==[False]*8+[True]*8,'BANK_SCOPE')
    qbank=np.asarray(bank['qpos'],float)
    need(qbank.shape==(16,36) and np.isfinite(qbank).all(),'BANK_ABI')
    return files,p,z,bank


def context(storage):
    files,p,z,bank=read_search(storage)
    a=archive_members(Path(storage)/(CONFIRM+'.tar.gz'),CONFIRM_SHA,CONFIRM,
       ('confirmation_plan.json','parent_review.json','complete.json','pd_model_receipt.json'))
    plan,parent,end,pd=(json.loads(a[k]) for k in ('confirmation_plan.json','parent_review.json','complete.json','pd_model_receipt.json'))
    need(end['status']=='B2_CP3_CONFIRM_HOLD_REVIEW' and end['selected']==parent['selected']=='CP3'
         and pd==parent['pd_model'] and pd['model_sha256']==p['model']==tr.CP3_PD_SHA
         and parent['checkpoint']['policy']==p['parent'] and bank['model_sha256']==pd['pd_reference_model_sha256']
         and plan['redesign_banks']['b2_train.json']==pin(files['b2_train.json']),'CP3_ANCESTRY')
    return plan,pd,p,z,np.asarray(bank['qpos'],float)


def bootstrap():
    """CPU-only variant: same pinned interpreter/Playground, no GPU init."""
    from importlib.machinery import PathFinder
    root=rt.ROOT;base=root.parent;venv=base/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/.venv_m37_jax0435_mjx327'
    play=base/'G1_M3_7_G1_MJX_GPU_ONE_STEP_V1/source/mujoco_playground_2025'
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
         and 'jax' not in sys.modules and Path(sys.executable)==venv/'bin/python'
         and Path(sys.prefix).resolve()==venv.resolve(),'CPU_BOOTSTRAP')
    expected=[base/'G1_M3_11E_PPO_CLOUDPICKLE_OVERLAY_V1/overlays/cloudpickle_20261107_111524_3962615',
        base/'G1_M3_11D_PPO_GYM_ISOLATED_REPAIR_V1/overlays/wheels_20261107_111000_3952924',
        base/'G1_M3_11C_PPO_MANIFEST_REPAIR_V1/overlays/wheels_20261107_110316_3940764',play,root]
    need([Path(x).resolve() for x in os.environ.get('PYTHONPATH','').split(os.pathsep)]==
         [x.resolve() for x in expected] and all(x.is_dir() for x in expected),'BOOT_PATHS')
    def git_play(*args):return subprocess.check_output(['git','-C',str(play),*args],timeout=30).decode().strip()
    need(git_play('rev-parse','HEAD')==PLAYGROUND_PIN and not git_play('status','--porcelain'),'PLAYGROUND_PIN')
    mods={}
    for name in ('mujoco','numpy','scipy','mujoco_playground','jax'):
        s=PathFinder.find_spec(name);need(s and s.origin,'MODULE_'+name)
        f=Path(s.origin).resolve()
        need(f.is_file() and f.is_relative_to((play if name=='mujoco_playground' else venv).resolve()),'ORIGIN_'+name)
        mods[name]=dict(path=str(f),**rt.receipt(f))
    return dict(python=str(sys.executable),playground=PLAYGROUND_PIN,modules=mods,cpu_only=True)


def make_plan(ctx,boot,launcher):
    _,pd,prior,_,_=ctx
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'LAUNCHER_PIN')
    files=('research/active_recovery/stage_b_contact.py','research/active_recovery/stage_b_consolidated.py',
           'research/active_recovery/terrain_recovery.py','research/active_recovery/terrain_runtime.py')
    return dict(schema=SCHEMA,source=rt.git('rev-parse','HEAD'),source_pins={f:rt.receipt(rt.ROOT/f) for f in files},
        launcher_sha256=launcher,bootstrap=boot,prior_search=SEARCH_RESULT_DIGEST,search_pins={k:list(v) for k,v in SEARCH_PINS.items()},
        parent=prior['parent'],confirmation_sha256=CONFIRM_SHA,model=pd['model_sha256'],discovery=list(DISCOVERY),
        repeat=list(REPLICATE),knots=list(KNOTS),controls=HORIZON,dt=DT,substeps=SUBSTEPS,
        max_controls=MAX_CONTROLS,max_substeps=MAX_CONTROLS*SUBSTEPS,max_fk_calls_per_knot=MAX_FK_CALLS,max_nfev=MAX_NFEV,
        gates=GATES,geometry_gates=GEOMETRY,null_caps=LOADED_R2_NULL,
        scope='CPU MuJoCo diagnostic from archived qpos/qvel/ctrl; reference FK/ID not physics; no Actor run or mapping intervention',
        training_authorized=False,optimizer_updates=0,heldout_used=False)


def load_model(plan,pd):
    from types import SimpleNamespace
    nv=plan['nvcc'];sys.path.insert(0,str(Path(nv['path']).parent))
    import nvcc_compat
    need(rt.receipt(nvcc_compat.__file__)=={k:nv[k] for k in ('bytes','sha256')},'NVCC_PIN')
    nvcc_compat.apply()
    import mujoco
    from mujoco_playground._src.locomotion.g1 import base
    from mujoco_playground._src.locomotion.g1.joystick import default_config
    cfg=default_config()
    need(mujoco.__version__=='3.2.7' and cfg.sim_dt==.002 and not cfg.restricted_joint_range,'MODEL_CONFIG')
    scene=Path(base.consts.ROOT_PATH)/'xmls'/'scene_mjx_feetonly_flat_terrain.xml'
    original=mujoco.MjModel.from_xml_string(scene.read_text(),assets=base.get_assets())
    original.opt.timestep=cfg.sim_dt
    env=SimpleNamespace(xml_path=scene,mj_model=original)
    receipt=tr.configure_recovery_contact(env,to_mjx=False,redesign_gain=2,cp3_pd=pd)
    need(receipt==pd,'MODEL_RECEIPT')
    return mujoco,env._mj_model


def smooth(s):return s*s*s*(10+s*(-15+6*s))


def run_start(z,i):
    return tuple(np.asarray(z[k][i],float).copy() for k in ('initial_qpos','initial_qvel','initial_ctrl'))


def first_dwell(mask,n,start=0):
    for i in range(start,len(mask)-n+1):
        if np.all(mask[i:i+n]):return i+n-1
    return None


def physical_gate(trace,plant):
    """Ordered actual contact witnesses, all prefixes physically clean."""
    q=trace['qpos'];v=trace['qvel'];load=trace['loads'];gap=trace['gap'];foot=trace['foot'];com=trace['com']
    f=1-plant
    support=load[:,:4].sum(1)
    slip=np.linalg.norm(foot[:,plant,:2]-foot[0,plant,:2],axis=-1)
    fixed=np.linalg.norm(com[:,:2]-foot[0,plant,:2],axis=-1)
    live=np.linalg.norm(com[:,:2]-foot[:,plant,:2],axis=-1)
    clean=np.logical_and.accumulate(trace['clean']&(support>=GATES['support_bw'])&(slip<=GATES['stance_slip_m']))
    shift=clean&(fixed[0]-fixed>=GATES['transfer_m'])&(live[0]-live>=GATES['transfer_m'])&(
        load[:,plant]-load[0,plant]>=GATES['transfer_bw'])&(load[0,2+f]-load[:,2+f]>=GATES['transfer_bw'])
    a=first_dwell(shift,GATES['release_dwell'])
    clear=clean&(gap[:,f]>GATES['shin_gap_m'])&(load[:,2+f]<=GATES['shin_unload_bw'])&(
        load[:,plant]>=GATES['foot_bw'])&(load[:,f]<=GATES['shin_unload_bw'])
    b=None if a is None else first_dwell(clear,GATES['release_dwell'],a+1)
    bilateral=clean&(np.min(load[:,:2],axis=1)>=GATES['foot_bw'])&(
        np.sum(load[:,2:4],axis=1)<=GATES['shin_unload_bw'])&(np.min(gap,axis=1)>GATES['shin_gap_m'])
    c=None if b is None else first_dwell(bilateral,GATES['bilateral_dwell'],b+1)
    stable=bilateral&(np.linalg.norm(v[:,:3],axis=1)<=GATES['terminal_lin_mps'])&(
        np.linalg.norm(v[:,3:6],axis=1)<=GATES['terminal_ang_radps'])
    sub_slip=float(np.max(np.linalg.norm(trace['sub_foot'][:,plant,:2]-foot[0,plant,:2],axis=-1))) if 'sub_foot' in trace else float(slip.max())
    passed=bool(c is not None and len(q)==HORIZON+1 and clean[-1] and sub_slip<=GATES['stance_slip_m'] and np.all(stable[-GATES['terminal_dwell']:]))
    return dict(transfer_control=a,clearance_control=b,bilateral_control=c,terminal_stable=bool(
        len(q)>=GATES['terminal_dwell'] and np.all(stable[-GATES['terminal_dwell']:])),passed=passed,
        controls=len(q)-1,clean_prefix_controls=int(clean.sum())-int(clean[0]),
        max_fixed_approach_m=float(np.max(fixed[0]-fixed)),max_live_approach_m=float(np.max(live[0]-live)),
        max_free_shin_gap_m=float(np.max(gap[:,f])),max_slip_m=float(max(slip.max(),sub_slip)),end_loads_bw=load[-1].tolist())


def null_gate(a,b):
    if len(a['qpos'])!=len(b['qpos']):return dict(passed=False,reason='trace_length')
    pairs={'qpos':'qpos','qvel':'qvel','com':'com','loads_bw':'loads'}
    spread={k:float(np.max(abs(a[v]-b[v]))) for k,v in pairs.items()}
    return dict(passed=all(spread[k]<=LOADED_R2_NULL[k] for k in spread) and np.array_equal(a['clean'],b['clean']),
                max_abs=spread)


class ContactModel:
    def __init__(self,mj,m):
        self.mj=mj;self.m=m
        self.feet=np.array([m.geom(s+'_foot').id for s in ('left','right')])
        self.shins=np.array([m.geom(s+'_shin').id for s in ('left','right')])
        self.floor=m.geom('floor').id;self.site=m.site('imu_in_pelvis').id
        self.ground=np.unique(np.concatenate((m.pair_geom1[m.pair_geom2==self.floor],m.pair_geom2[m.pair_geom1==self.floor])))
        need(m.opt.timestep==.002 and np.allclose(m.opt.gravity[:2],0) and
             np.allclose(m.geom_quat[self.floor],[1,0,0,0]),'FLAT_MODEL')
        self.plane=float(m.geom_pos[self.floor,2])
        self.lo=np.maximum(m.jnt_range[1:,0],m.actuator_ctrlrange[:,0]);self.hi=np.minimum(m.jnt_range[1:,1],m.actuator_ctrlrange[:,1])
        self.gear,self.gain,self.bias=tr.b3_static_actuator_abi(mj,m)
        need(np.all(self.gear==1) and np.all(self.gain>0) and np.all(m.jnt_actfrclimited[1:]),'ACTUATOR_LIMITS')
        self.force=m.jnt_actfrcrange[1:].copy();self.bw=float(m.body_mass.sum()*abs(m.opt.gravity[2]))
        self.forbidden={tuple(sorted((self.feet[0],self.feet[1]))),
             tuple(sorted((self.feet[0],self.shins[1]))),tuple(sorted((self.feet[1],self.shins[0])))}
        self.kinds={int(mj.mjtGeom.mjGEOM_BOX),int(mj.mjtGeom.mjGEOM_CAPSULE),int(mj.mjtGeom.mjGEOM_SPHERE),
                    int(mj.mjtGeom.mjGEOM_CYLINDER),int(mj.mjtGeom.mjGEOM_ELLIPSOID)}
        need(all(int(m.geom_type[g]) in self.kinds for g in self.ground),'GROUND_PRIMITIVES')

    def data(self,q,v=None,u=None):
        d=self.mj.MjData(self.m);d.qpos[:]=q
        if v is not None:d.qvel[:]=v
        if u is not None:d.ctrl[:]=u
        return d

    def gap(self,d,ids):
        ids=np.asarray(ids);R=d.geom_xmat[ids].reshape(-1,3,3);size=self.m.geom_size[ids]
        typ=self.m.geom_type[ids];enums=self.mj.mjtGeom
        extent=np.where(typ==int(enums.mjGEOM_BOX),np.sum(abs(R[:,2,:])*size,axis=1),
                  np.where(typ==int(enums.mjGEOM_CAPSULE),size[:,0]+abs(R[:,2,2])*size[:,1],
                  np.where(typ==int(enums.mjGEOM_CYLINDER),size[:,0]*np.sqrt(np.maximum(1.-R[:,2,2]**2,0.))+abs(R[:,2,2])*size[:,1],
                  np.where(typ==int(enums.mjGEOM_ELLIPSOID),np.linalg.norm(R[:,2,:]*size,axis=1),size[:,0]))))
        return d.geom_xpos[ids,2]-self.plane-extent

    def forbidden_gap(self,d):
        return float(min(self.mj.mj_geomDistance(self.m,d,int(a),int(b),1.,None) for a,b in self.forbidden))

    def fk(self,d,q):
        d.qpos[:]=q;self.mj.mj_kinematics(self.m,d);self.mj.mj_comPos(self.m,d)
        shin_axis=d.geom_xmat[self.shins].reshape(2,3,3)[:,:,2]
        shin_xy=d.geom_xpos[self.shins,:2]-shin_axis[:,:2]*self.m.geom_size[self.shins,1,None]*np.tanh(shin_axis[:,2,None]/.08)
        return dict(foot=d.geom_xpos[self.feet].copy(),rot=d.geom_xmat[self.feet].reshape(2,3,3).copy(),shin_xy=shin_xy,
            fg=self.gap(d,self.feet),sg=self.gap(d,self.shins),other=self.gap(d,self.ground),
            com=d.subtree_com[0].copy(),root=q[2],forbidden_gap=self.forbidden_gap(d))

    def measure(self,d):
        loads=np.zeros(5);forbidden=False;other=False;friction=0.
        for i in range(d.ncon):
            c=d.contact[i];a,b=int(c.geom1),int(c.geom2)
            if c.efc_address<0:continue
            forbidden |= tuple(sorted((a,b))) in self.forbidden
            if self.floor not in (a,b):continue
            g=b if a==self.floor else a
            w=np.zeros(6);self.mj.mj_contactForce(self.m,d,i,w)
            need(np.isfinite(w).all(),'CONTACT_FORCE_NONFINITE')
            ids=np.r_[self.feet,self.shins];ix=np.flatnonzero(ids==g);k=int(ix[0]) if len(ix) else 4
            loads[k]+=max(0.,w[0]);other |= k==4 and c.dist<=c.includemargin
            # Conservative pyramidal-friction utilization, not a command.
            if w[0]>1e-6:friction=max(friction,float(np.sum(abs(w[1:3])/np.maximum(c.friction[:2],1e-9))/w[0]))
        allgap=self.gap(d,self.ground);forbidden_gap=self.forbidden_gap(d);j=d.qpos[7:];u=d.ctrl;act=d.qfrc_actuator[6:]
        jex=float(np.maximum(np.maximum(self.m.jnt_range[1:,0]-j,j-self.m.jnt_range[1:,1]),0).max())
        uex=float(np.maximum(np.maximum(self.lo-u,u-self.hi),0).max())
        fex=float(np.maximum(np.maximum(self.force[:,0]-act,act-self.force[:,1]),0).max())
        finite=all(np.isfinite(x).all() for x in (d.qpos,d.qvel,u,act,allgap,loads,d.subtree_com))
        warnings=int(sum(int(w.number) for w in d.warning))
        clean=finite and forbidden_gap>=GATES['forbidden_gap_m'] and not warnings and not forbidden and not other and loads[4]/self.bw<=GATES['other_bw'] and (
            float(allgap.min())>=-GATES['contact_penetration_m'] and jex<=GATES['joint_rad'] and
            uex<=GATES['joint_rad'] and fex<=GATES['force_nm'] and friction<=GATES['friction_ratio'])
        return dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=u.copy(),actuator=act.copy(),
            loads=loads/self.bw,foot=d.geom_xpos[self.feet].copy(),gap=self.gap(d,self.shins),
            foot_gap=self.gap(d,self.feet),com=d.subtree_com[0].copy(),joint_excess=jex,ctrl_excess=uex,
            force_excess=fex,ground_gap=float(allgap.min()),other_active=other,forbidden=forbidden,
            friction_ratio=friction,forbidden_gap=forbidden_gap,warnings=warnings,clean=bool(clean))

    def initial(self,state):
        d=self.data(*state);self.mj.mj_forward(self.m,d);return d,self.measure(d)


def yaw_frame(R):
    x=np.array([R[0,0],R[1,0]]);x=x/max(np.linalg.norm(x),1e-12)
    return np.array([[x[0],-x[1]],[x[1],x[0]]])


def contact_reference(cm,state,plant,bank):
    """Contact-aware FK knots with hard readback of the full interpolated path.
    Arms remain at reset angles; optimized variables are base twist and 15
    lower-body/waist joints. Guides only set geometry, never simulator resets.
    """
    from scipy.optimize import least_squares
    q0=state[0].copy();d=cm.data(q0);p=plant;f=1-p
    start=cm.fk(d,q0);ix=range(8,12) if p==0 else range(12,16)
    guide_idx=min(ix,key=lambda i:np.linalg.norm(bank[i,7:22]-q0[7:22]))
    guide=bank[guide_idx].copy();g=cm.fk(d,guide);start_yaw=yaw_frame(start['rot'][p]);guide_yaw=yaw_frame(g['rot'][p])
    landing=start['foot'][p,:2]+start_yaw@guide_yaw.T@(g['foot'][f,:2]-g['foot'][p,:2])
    desired_yaw=start_yaw@guide_yaw.T@yaw_frame(g['rot'][f])
    stance=start['foot'][p];target_rot=start['rot'][p]
    other_ids=np.array([j for j,gid in enumerate(cm.ground) if gid not in np.r_[cm.feet,cm.shins]])
    low=np.r_[q0[:2]-.35,.22,[-.40]*3,cm.lo[:15]+.002]
    high=np.r_[q0[:2]+.35,.68,[.40]*3,cm.hi[:15]-.002]
    need(np.all(low<high),'FK_BOUNDS')
    x=np.clip(np.r_[q0[:3],np.zeros(3),q0[7:22]],low,high)
    knots=[q0.copy()];rows=[];calls=0
    def pose(x):
        q=q0.copy();q[:3]=x[:3]
        # Integrate orientation on the quaternion manifold; other qpos unchanged.
        delta=np.zeros(35);delta[3:6]=x[3:6];cm.mj.mj_integratePos(cm.m,q,delta,1.)
        q[7:22]=x[6:];return q
    for t in KNOTS[1:]:
        if t<=40:
            shift=.70*t/40;sw=0.;land=0.;shin=max(-.001,min(0.,start['sg'][f]));foot_gap=max(0.,start['fg'][f])
        elif t<=70:
            shift=.70+.30*(t-40)/30;sw=.60*(t-40)/30;land=0.;shin=.025*(t-40)/30;foot_gap=max(.025,start['fg'][f]*(1-sw))
        else:
            shift=1.;sw=.60+.40*(t-70)/40;land=(t-70)/40;shin=.025;foot_gap=.025*(1-land)
        com_goal=(1-shift)*start['com'][:2]+shift*stance[:2]+.50*land*(landing-stance[:2])
        foot_xy=(1-sw)*start['foot'][f,:2]+sw*landing
        joint_goal=(1-sw)*q0[7:22]+sw*guide[7:22]
        current_calls=0
        def residual(y):
            nonlocal current_calls,calls
            current_calls+=1;calls+=1
            if current_calls>MAX_FK_CALLS:raise RuntimeError('B3_CONTACT_FK_CALL_CAP')
            h=cm.fk(d,pose(y));R=h['rot']
            r=[(h['foot'][p,:2]-stance[:2])/.003,(h['fg'][p]+.0003)/.002,
               (R[p]-target_rot).ravel()/.035,(h['com'][:2]-com_goal)/.012,
               (h['sg'][f]-shin)/.008 if t<=40 else max(0.,shin-h['sg'][f])/.006,
               max(0.,.006-h['sg'][p])/.006,
               (h['foot'][f,:2]-foot_xy)/(.07 if t<=40 else .015),
               (h['fg'][f]-foot_gap)/(.035 if t<=40 else .008),
               np.maximum(-.001-h['other'][other_ids],0.)/.003,
               np.maximum(-.001-h['fg'],0.)/.003,np.maximum(-.001-h['sg'],0.)/.003,
               max(0.,.005-h['forbidden_gap'])/.005,
               .20*(y[6:]-joint_goal),.12*(y-x)]
            if t<=40:r += [(h['shin_xy'][f]-start['shin_xy'][f])/.020]
            if land>0:r += [land*(R[f][:2,0]-desired_yaw[:,0])/.10,land*(R[f][:,2]-[0,0,1])/.10]
            return np.concatenate([np.atleast_1d(a).ravel() for a in r])
        fit=least_squares(residual,x,bounds=(low,high),max_nfev=MAX_NFEV,ftol=1e-5,xtol=1e-5,gtol=1e-5)
        x=fit.x;knots.append(pose(x));rows.append(dict(t=t,calls=current_calls,cost=float(fit.cost),status=int(fit.status)))
    qs=[]
    for t in range(HORIZON+1):
        if t>=KNOTS[-1]:qs.append(knots[-1].copy());continue
        j=int(np.searchsorted(KNOTS,t,side='right')-1)
        u=smooth((t-KNOTS[j])/(KNOTS[j+1]-KNOTS[j]));v=np.zeros(35);q=knots[j].copy()
        cm.mj.mj_differentiatePos(cm.m,v,1.,q,knots[j+1]);cm.mj.mj_integratePos(cm.m,q,v,u);qs.append(q)
    qs=np.asarray(qs);metrics=[cm.fk(d,q) for q in qs]
    drift=max(np.linalg.norm(h['foot'][p,:2]-stance[:2]) for h in metrics)
    tilt=max(np.linalg.norm(h['rot'][p][:,2]-target_rot[:,2]) for h in metrics)
    min_gap=min(float(h['other'].min()) for h in metrics)
    land_error=float(np.linalg.norm(metrics[-1]['foot'][f,:2]-landing))
    stance_gap=max(abs(float(h['fg'][p])) for h in metrics)
    shin_drift=max(np.linalg.norm(h['shin_xy'][f]-start['shin_xy'][f]) for h in metrics[:41])
    checks=dict(stance_drift=bool(drift<=GEOMETRY['stance_drift_m']),stance_tilt=bool(tilt<=GEOMETRY['stance_tilt']),
        stance_gap=bool(stance_gap<=GEOMETRY['stance_gap_m']),shin_contact_drift=bool(shin_drift<=GEOMETRY['shin_contact_drift_m']),
        nonpenetration=bool(min_gap>=-GEOMETRY['penetration_m']),
        forbidden_clear=bool(min(h['forbidden_gap'] for h in metrics)>=GEOMETRY['forbidden_gap_m']),
        shift_contact=bool(abs(metrics[40]['sg'][f])<=.005 and np.linalg.norm(metrics[40]['com'][:2]-stance[:2])<
                        np.linalg.norm(start['com'][:2]-stance[:2])),
        lift=bool(metrics[70]['sg'][f]>=GEOMETRY['lift_gap_m'] and metrics[70]['fg'][f]>=GEOMETRY['lift_gap_m']),
        landing=bool(land_error<=GEOMETRY['land_xy_m'] and abs(metrics[-1]['fg'][f])<=GEOMETRY['land_gap_m'] and
                     metrics[-1]['sg'][f]>=GEOMETRY['lift_gap_m'] and metrics[-1]['rot'][f][2,2]>=.95))
    report=dict(guide_index=int(guide_idx),fit=rows,fk_calls=calls,checks=checks,passed=all(checks.values()),
        max_stance_drift_m=float(drift),max_stance_tilt=float(tilt),max_stance_gap_m=float(stance_gap),
        max_shift_shin_contact_drift_m=float(shin_drift),min_gap_m=min_gap,landing_error_m=land_error,
        lift_gap_m=float(metrics[70]['sg'][f]),lift_foot_gap_m=float(metrics[70]['fg'][f]))
    return qs,report


def inverse_targets(cm,qs,anchor):
    """Native inverse dynamics requested qacc, no applied wrench; invert
    existing PD gains. Record infeasible root wrench and torque/target clipping.
    A reference with nonzero residual remains only a proposal."""
    m=cm.m;v=np.zeros((len(qs),35))
    for i in range(1,len(qs)):cm.mj.mj_differentiatePos(m,v[i],DT,qs[i-1],qs[i])
    a=np.diff(v,axis=0,prepend=v[:1])/DT
    raw=[];root=[];force=[];d=cm.data(qs[0]);targets=[];prev=anchor.copy()
    for i in range(HORIZON):
        d.qpos[:]=qs[i+1];d.qvel[:]=v[i+1];d.ctrl[:]=qs[i+1,7:]
        cm.mj.mj_forward(m,d);d.qacc[:]=a[i+1];cm.mj.mj_inverse(m,d)
        tau=d.qfrc_inverse[6:].copy();u=(tau/cm.gear-cm.bias[:,0]-cm.bias[:,1]*d.actuator_length-cm.bias[:,2]*d.actuator_velocity)/cm.gain
        need(np.isfinite(u).all() and np.isfinite(d.qfrc_inverse).all(),'ID_NONFINITE')
        raw.append(u);root.append(d.qfrc_inverse[:6].copy());force.append(tau)
        # Direct diagnostic targets: original intersection, wrist +/- .5
        # envelope, and original hard .10 rad/control; first anchor exact.
        lo=cm.lo.copy();hi=cm.hi.copy()
        lo[[20,27]]=np.maximum(lo[[20,27]],anchor[[20,27]]-.5);hi[[20,27]]=np.minimum(hi[[20,27]],anchor[[20,27]]+.5)
        target=np.clip(prev+np.clip(np.clip(u,lo,hi)-prev,-.10,.10),lo,hi)
        if i==0:target=anchor.copy()
        targets.append(target);prev=target.copy()
    raw=np.array(raw);root=np.array(root);force=np.array(force);targets=np.array(targets)
    err=np.maximum(np.maximum(cm.force[:,0]-force,force-cm.force[:,1]),0.)
    return targets,dict(reference_qpos=qs,reference_qvel=v,reference_qacc=a,raw_target=raw,
        inverse_root_wrench=root,inverse_joint_torque=force,targets=targets),dict(
        peak_root_force_bw=float(np.max(np.linalg.norm(root[:,:3],axis=1))/cm.bw),
        peak_root_moment_nm=float(np.max(np.linalg.norm(root[:,3:],axis=1))),
        requested_force_excess_nm=float(err.max()),max_target_clip_rad=float(abs(raw-targets).max()))


def mapping_audit(cm,d,requested,anchor,t):
    """Only early low-height points where center and span are known exactly.
    Algebraic envelope at the same physical state; not a second rollout."""
    if d.qpos[2]>.53:return None
    row=cm.measure(d)
    def mapping(action):
        return tr.b3_support_transfer_target(np,anchor,anchor,d.ctrl,action,d.qpos[7:],d.qvel[6:],
            cm.m.jnt_range[1:],cm.m.actuator_ctrlrange,d.qpos[2],1.,t,
            row['loads'][:2]*cm.bw,row['loads'][2:4]*cm.bw,cm.bw,d.qvel[:3],d.qvel[3:6],exploration=True)
    lo=mapping(-np.ones(29));hi=mapping(np.ones(29))
    need(np.all(lo<=hi+1e-9),'MAPPING_INTERVAL')
    return float(np.maximum(np.maximum(lo-requested,requested-hi),0).max())


def forward(cm,state,targets,*,audit=False):
    """Only ctrl writes after initialization; no teleport, resets, external force.
    Refresh native forward quantities at every substep to align pose/loads.
    Store endpoint rows and aggregate substep clean flags and worst violations."""
    d,row=cm.initial(state);rows=[row];outside=[];substeps=0;sub=[];map_rows=[]
    if not row['clean']:return {k:np.asarray([v]) for k,v in row.items()},dict(controls=0,substeps=0,completed_controls=0,mapping_rows=0,mapping_peak=None)
    for t,target in enumerate(targets):
        need(np.all(target>=cm.lo-1e-9) and np.all(target<=cm.hi+1e-9) and np.max(abs(target-d.ctrl))<=.100001,'TARGET_BOUNDS')
        if audit:
            u=mapping_audit(cm,d,target,state[2],t)
            if u is not None:outside.append(u)
            map_rows.append((t,u is not None,0. if u is None else u))
        d.ctrl[:]=target;clean=True;worst={}
        for _ in range(SUBSTEPS):
            before_time=float(d.time);cm.mj.mj_step(cm.m,d);substeps+=1
            step_force=d.qfrc_actuator[6:].copy()
            need(abs(float(d.time)-before_time-.002)<=1e-9 and np.isfinite(step_force).all(),'STEP_CLOCK_OR_FORCE')
            step_excess=float(np.maximum(np.maximum(cm.force[:,0]-step_force,step_force-cm.force[:,1]),0.).max())
            cm.mj.mj_forward(cm.m,d)
            need(np.all(d.qfrc_applied==0) and np.all(d.xfrc_applied==0),'EXTERNAL_FORCE')
            row=cm.measure(d)
            if not all(np.isfinite(v).all() for v in row.values()):raise RuntimeError('B3_CONTACT_FORWARD_NONFINITE')
            row['force_excess']=max(row['force_excess'],step_excess)
            row['clean']=bool(row['clean'] and step_excess<=GATES['force_nm'])
            clean &= row['clean'];sub.append(dict(row,control=t+1,step_actuator=step_force,time=float(d.time)))
            for k in ('joint_excess','ctrl_excess','force_excess','friction_ratio','warnings','other_active','forbidden'):
                worst[k]=max(worst.get(k,0),row[k])
            worst['ground_gap']=min(worst.get('ground_gap',0.),row['ground_gap'])
            worst['forbidden_gap']=min(worst.get('forbidden_gap',1.),row['forbidden_gap'])
            if not clean:break
        row.update(worst);row['clean']=bool(clean);rows.append(row)
        if not clean:break
    keys=rows[0].keys();trace={k:np.array([r[k] for r in rows]) for k in keys}
    if sub:trace.update({'sub_'+k:np.asarray([r[k] for r in sub]) for k in sub[0]})
    if map_rows:trace['mapping_audit']=np.asarray(map_rows,float)
    return trace,dict(controls=len(rows)-1,substeps=substeps,completed_controls=substeps//SUBSTEPS,mapping_rows=len(outside),
        mapping_peak=max(outside) if outside else None,mapping_outside_rows=int(sum(x>1e-5 for x in outside)))


def save_npz(slot,name,arrays):
    need(all(np.isfinite(v).all() for v in arrays.values()),'NPZ_FINITE')
    blob=io.BytesIO();np.savez_compressed(blob,**arrays)
    return rt.write(slot/name,blob.getvalue())


def execute(ctx,slot):
    plan,pd,_,z,bank=ctx;mj,m=load_model(plan,pd);cm=ContactModel(mj,m)
    rows=[];pins={};counts={'controls':0,'substeps':0,'fk_calls':0};successful=[]
    rt.record(slot/'model.json',pd)
    def rollout(i,label,state,targets,audit=False):
        trace,stats=forward(cm,state,targets,audit=audit)
        name=f'lane{i}_{label}.npz';pins[name]=save_npz(slot,name,trace)
        counts['controls']+=stats['controls'];counts['substeps']+=stats['substeps']
        need(counts['controls']<=MAX_CONTROLS and counts['substeps']<=MAX_CONTROLS*SUBSTEPS,'BUDGET')
        return trace,stats
    for i,j in zip(DISCOVERY,REPLICATE):
        state=run_start(z,i);plant=int(z['initial_plant'][i]);_,initial=cm.initial(state)
        row=dict(lane=i,repeat_lane=j,pose=i//4+1,plant=plant,initial_loads_bw=initial['loads'].tolist(),
            initial_clean=initial['clean'],initial_admitted=False,passed=False)
        rows.append(row)
        ld=initial['loads'];f=1-plant
        row['initial_admitted']=bool(initial['clean'] and ld[plant]>=.1 and ld[2+f]>.01 and
             ld[f]<.1 and ld[2+plant]<=.01 and ld[:4].sum()>=.5)
        if not row['initial_admitted']:
            row['status']='HOLD_CPU_START';rt.record(slot/f'lane{i}_decision.json',row);print('CONTACT_LANE',i,row['status'],flush=True);continue
        hold=np.tile(state[2],(HORIZON,1))
        h1,hs=rollout(i,'hold_1',state,hold);h2,hs2=rollout(i,'hold_2',state,hold)
        row['hold_null']=null_gate(h1,h2);row['hold_stats']=[hs,hs2];row['hold_gate']=physical_gate(h1,plant)
        if not row['hold_null']['passed']:
            row['status']='HOLD_CPU_NULL';rt.record(slot/f'lane{i}_decision.json',row);continue
        qs,geometry=contact_reference(cm,state,plant,bank);row['geometry']=geometry
        counts['fk_calls']+=geometry['fk_calls'];pins[f'lane{i}_geometry.npz']=save_npz(slot,f'lane{i}_geometry.npz',dict(reference_qpos=qs))
        if not geometry['passed']:
            row['status']='HOLD_GEOMETRY';rt.record(slot/f'lane{i}_decision.json',row);print('CONTACT_LANE',i,row['status'],geometry['checks'],flush=True);continue
        targets,ref,inv=inverse_targets(cm,qs,state[2]);row['inverse']=inv
        pins[f'lane{i}_inverse.npz']=save_npz(slot,f'lane{i}_inverse.npz',ref)
        p1,ps=rollout(i,'direct_1',state,targets,True);p2,ps2=rollout(i,'direct_2',state,targets)
        row['direct_stats']=[ps,ps2];row['direct_null']=null_gate(p1,p2)
        row['direct_gate']=[physical_gate(p1,plant),physical_gate(p2,plant)]
        if row['direct_null']['passed'] and all(g['passed'] for g in row['direct_gate']):
            other=run_start(z,j);_,init=cm.initial(other)
            if init['clean'] and np.array_equal(other[2],state[2]):
                r1,s1=rollout(j,'repeat_1',other,targets);r2,s2=rollout(j,'repeat_2',other,targets)
                row['repeat_stats']=[s1,s2];row['repeat_null']=null_gate(r1,r2)
                row['repeat_gate']=[physical_gate(r1,plant),physical_gate(r2,plant)]
                row['passed']=row['repeat_null']['passed'] and all(g['passed'] for g in row['repeat_gate'])
        row['status']='CPU_CONTACT_REFERENCE_WITNESS' if row['passed'] else 'HOLD_FORWARD_TRANSFER'
        if row['passed']:successful.append(plant)
        rt.record(slot/f'lane{i}_decision.json',row);print('CONTACT_LANE',i,row['status'],flush=True)
    status='REVIEW_CPU_CONTACT_REFERENCE' if set(successful)=={0,1} and {2,4}<={r['pose'] for r in rows if r['passed']} else 'HOLD_CPU_CONTACT_REFERENCE'
    # Curriculum interface is evidence-only: stage indices into reproduced
    # continuous trajectories. No new bank rows or resets are installed.
    curriculum=[]
    for r in rows:
        if not r['passed']:continue
        for lane,label,gate in ((r['lane'],'direct_1',r['direct_gate'][0]),(r['repeat_lane'],'repeat_1',r['repeat_gate'][0])):
            name=f'lane{lane}_{label}.npz'
            curriculum.append(dict(lane=lane,plant=r['plant'],trace=name,pin=pins[name],
                phases={k:gate[k] for k in ('transfer_control','clearance_control','bilateral_control')},
                final_control=HORIZON,scope='physically integrated CPU trace anchors only; no reset bank authority'))
    curriculum_pin=rt.record(slot/'curriculum_candidates.json',dict(status=status,candidates=curriculum,
        teacher_frozen=False,training_authorized=False,reset_bank_installed=False))
    result=dict(status=status,rows=rows,raw=pins,counts=counts,curriculum=curriculum_pin,training_authorized=False,
        optimizer_updates=0,new_training_steps=0,native_mjx_controls=0,
        scope='CPU feasibility only; no policy rollout, no standing, no training admission, no hardware claim')
    receipt=rt.record(slot/'contact_report.json',result)
    rt.record(slot/'complete.json',dict(status=status,report=receipt,counts=counts,optimizer_updates=0,training_authorized=False))
    print('B3_CONTACT_STATUS='+status+' ZERO_SGD',flush=True)


def main(argv):
    need(argv==['--plan'] or (len(argv)==2 and argv[0]=='--check' and len(argv[1])==64),'CLI')
    need(Path.cwd()==rt.ROOT and rt.git('branch','--show-current')==rt.BRANCH and
         rt.git('rev-parse','HEAD')==rt.git('rev-parse','refs/remotes/origin/'+rt.BRANCH) and
         not rt.git('status','--porcelain','--untracked-files=no'),'SOURCE')
    boot=bootstrap();ctx=context(rt.STORAGE)
    spec=make_plan(ctx,boot,os.environ.get('IARL_CONTACT_LAUNCHER_SHA256',''))
    raw=rt.canonical(spec);key=hashlib.sha256(raw).hexdigest()
    if argv==['--plan']:
        print('B3_CONTACT_PLAN='+raw.decode().strip(),flush=True);print('B3_CONTACT_PLAN_SHA256='+key,flush=True);return
    need(argv[1]==key,'PLAN_DRIFT')
    need(shutil.disk_usage(rt.STORAGE).free>=2*1024**3,'DISK_RESERVE')
    slot=rt.STORAGE/('b3_contact_cpu_r1_'+key);slot.mkdir(mode=0o700)
    rt.write(slot/'plan.json',raw);print('B3_CONTACT_SLOT='+str(slot),flush=True)
    execute(ctx,slot)


# R2 is separately digest-bound; R1 remains unchanged and consumed.
R2_SCHEMA='B3_CONTACT_CPU_R2'
R1_SOURCE='8373251417faf2916756fb363507de2c30e95ac9'
R1_DIGEST='957d568f14131d03c4f5df203f8d75607e9404f6e22b1c5c6addb7382dcafe6a'
R1_SLOT='b3_contact_cpu_r1_'+R1_DIGEST
R1_OUTER='iarl_v1_b3_contact_outer_check_ALqF1Qk9.tar.gz'
R1_OUTER_SHA='2966ccfd9edc5b1efadc31da05081d57162e57a257ff6cba42ce35146e772ecd'
R1_INNER='iarl_v1_b3_contact_cpu_check_0k88ldey.tar.gz'
R1_INNER_SHA='4e06cf2e9ead22505bb7e398bf53fa583815faada81a021ae1dd23f373d4ff12'
R1_PINS={
    'plan.json':(4189,R1_DIGEST),
    'contact_report.json':(9226,'12449be26f98594cf272a3c7c5294e6725217f740741b94523fc0b9634385c0a'),
    'complete.json':(249,'b1f5fb05e0225dd0d43d69f8f4a22fc27a261794ecdf1a693faa36381f523999'),
    'model.json':(17404,'126ed869a73d80c816742ca445a30173742977584ff6053518ebff6eb02b2297'),
    'curriculum_candidates.json':(136,'a8370bbb13d2f593b2c326d1e23a93adad10c598187c04bd1be769c206b4d107')}
def r2_read_r1(storage):
    """Exact R1 result incl all raw pins; no hold rollout, even if truncated."""
    storage=Path(storage).resolve();slot=storage/R1_SLOT
    def as_pin(pair):return dict(bytes=pair[0],sha256=pair[1])
    if slot.is_dir():
        need(not slot.is_symlink(),'R2_R1_SYMLINK')
        files={k:rt.read_pinned(slot/k,as_pin(v)) for k,v in R1_PINS.items()}
        rawpins=json.loads(files['contact_report.json'])['raw']
        need(set(rawpins)=={f'lane{i}_{tag}.npz' for i in DISCOVERY for tag in ('geometry','hold_1','hold_2')},'R2_R1_RAW_ABI')
        files.update({k:rt.read_pinned(slot/k,v) for k,v in rawpins.items()})
    else:
        inner=storage/R1_INNER
        if inner.is_file() and not inner.is_symlink():
            need(inner.stat().st_size<128*1024**2,'R2_R1_INNER_SIZE')
            raw=inner.read_bytes()
        else:
            outer=storage/R1_OUTER
            need(outer.is_file() and not outer.is_symlink() and outer.stat().st_size<128*1024**2,'R2_R1_MISSING')
            blob=outer.read_bytes();need(pin(blob)['sha256']==R1_OUTER_SHA,'R2_R1_OUTER_PIN')
            with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:
                m=t.getmember(R1_INNER);need(m.isfile() and m.size<128*1024**2,'R2_R1_INNER_MEMBER')
                raw=t.extractfile(m).read()
        need(pin(raw)['sha256']==R1_INNER_SHA,'R2_R1_INNER_PIN')
        files={}
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
            for m in t:
                if not m.name.startswith(R1_SLOT+'/'):continue
                k=m.name[len(R1_SLOT)+1:]
                if k not in R1_PINS and k not in {f'lane{i}_{tag}.npz' for i in DISCOVERY for tag in ('geometry','hold_1','hold_2')}:continue
                need(m.isfile() and k not in files and m.size<32*1024**2,'R2_R1_MEMBER')
                files[k]=t.extractfile(m).read()
    need(all(k in files and pin(files[k])==as_pin(v) for k,v in R1_PINS.items()),'R2_R1_PINS')
    p,r,e,pd=(json.loads(files[k]) for k in ('plan.json','contact_report.json','complete.json','model.json'))
    rawpins=r['raw']
    need(set(rawpins)=={f'lane{i}_{tag}.npz' for i in DISCOVERY for tag in ('geometry','hold_1','hold_2')}
         and set(files)==set(R1_PINS)|set(rawpins) and all(pin(files[k])==v for k,v in rawpins.items()),'R2_R1_RAW_PINS')
    need(p['schema']==SCHEMA and p['source']==R1_SOURCE and p['model']==pd['model_sha256']==tr.CP3_PD_SHA
         and p['prior_search']==SEARCH_RESULT_DIGEST and e['report']==pin(files['contact_report.json'])
         and e['status']==r['status']=='HOLD_CPU_CONTACT_REFERENCE' and e['counts']==r['counts']==dict(controls=464,substeps=4610,fk_calls=20441)
         and e['optimizer_updates']==r['optimizer_updates']==r['new_training_steps']==r['native_mjx_controls']==0
         and not e['training_authorized'] and not r['training_authorized'] and r['curriculum']==pin(files['curriculum_candidates.json'])
         and not json.loads(files['curriculum_candidates.json'])['candidates'],'R2_R1_SCOPE')
    def npz(name):
        with np.load(io.BytesIO(files[name]),allow_pickle=False) as z:
            out={k:z[k] for k in z.files}
        need(all(np.isfinite(v).all() for v in out.values()),'R2_R1_FINITE')
        return out
    data={}
    need([row['lane'] for row in r['rows']]==list(DISCOVERY),'R2_R1_LANES')
    for row in r['rows']:
        i=row['lane'];q=npz(f'lane{i}_geometry.npz')['reference_qpos']
        h1,h2=(npz(f'lane{i}_hold_{j}.npz') for j in (1,2))
        need(q.shape==(HORIZON+1,36) and row['initial_admitted'] and row['status']=='HOLD_GEOMETRY'
             and not row['geometry']['checks']['nonpenetration'] and row['hold_null']==null_gate(h1,h2)
             and row['hold_null']['passed'] and not row['passed'] and np.array_equal(q[0,np.r_[0:3,7:36]],h1['qpos'][0,np.r_[0:3,7:36]])
             and np.allclose(q[0,3:7],h1['qpos'][0,3:7]/np.linalg.norm(h1['qpos'][0,3:7]),rtol=0,atol=2e-15)
             and not h1['clean'][-1] and h1['joint_excess'][-1]>GATES['joint_rad'],'R2_R1_ROW')
        data[i]=(q,h1,row)
    return p,pd,data


# Online native response controller. A local response model is a proposal,
# never a rigid-contact surrogate or proof of physical feasibility.
R2_HORIZON=60
R2_MAX_RUNS=12 # 4 starts, conditional identical replay + translated repeat
R2_MAX_MAIN=R2_HORIZON*R2_MAX_RUNS
R2_MAX_PREVIEW=2*R2_MAX_MAIN
R2_MAX_FORWARD=30*R2_MAX_MAIN # 1 native forward baseline + 29 probes
R2_EPS=.003
R2_TRUST=.10
R2_PREDICT=(.02,.04)
R2_SOLVER_NFEV=30


def r2_validate_starts(z,data):
    for i,(q,h,row) in data.items():
        state=run_start(z,i)
        for k,v in zip(('qpos','qvel','ctrl'),state):
            need(np.array_equal(h[k][0],v),'R2_SEARCH_START_'+k)
        need(row['plant']==int(z['initial_plant'][i]),'R2_PLANT')


def r2_bounds(cm,prev,anchor):
    lo=np.maximum(cm.lo,prev-R2_TRUST);hi=np.minimum(cm.hi,prev+R2_TRUST)
    wrists=[20,27]
    lo[wrists]=np.maximum(lo[wrists],anchor[wrists]-.5)
    hi[wrists]=np.minimum(hi[wrists],anchor[wrists]+.5)
    need(np.all(lo<=hi) and np.all(prev>=lo-1e-9) and np.all(prev<=hi+1e-9),'R2_TARGET_BOUNDS')
    return lo,hi


def r2_snapshot(cm,d):
    mj=cm.mj;sig=int(mj.mjtState.mjSTATE_INTEGRATION)
    x=np.empty(mj.mj_stateSize(cm.m,sig))
    mj.mj_getState(cm.m,d,x,sig)
    need(np.isfinite(x).all(),'R2_STATE_NONFINITE')
    return sig,x


def r2_restore(cm,d,snapshot):
    sig,x=snapshot
    cm.mj.mj_resetData(cm.m,d)
    cm.mj.mj_setState(cm.m,d,x,sig)
    need(np.array_equal(r2_snapshot(cm,d)[1],x),'R2_STATE_CLONE')


def r2_readback(cm,d):
    r=cm.measure(d)
    r['ground_gaps']=cm.gap(d,cm.ground)
    r['joint_margin_low']=d.qpos[7:]-cm.m.jnt_range[1:,0]
    r['joint_margin_high']=cm.m.jnt_range[1:,1]-d.qpos[7:]
    r['time']=float(d.time)
    need(all(np.isfinite(x).all() for x in r.values()),'R2_READBACK_NONFINITE')
    return r


def r2_safe(row,origin,plant):
    return bool(row['clean'] and row['loads'][:4].sum()>=GATES['support_bw'] and
                np.linalg.norm(row['foot'][plant,:2]-origin['foot'][plant,:2])<=GATES['stance_slip_m'])


def r2_interval(cm,d,target,origin,plant):
    """A single native control, stop exactly on first bad substep.
    Main and speculative preview use identical integration/forward readback."""
    d.ctrl[:]=target;rows=[]
    for _ in range(SUBSTEPS):
        before=float(d.time);cm.mj.mj_step(cm.m,d)
        stepforce=d.qfrc_actuator[6:].copy()
        need(abs(float(d.time)-before-.002)<=1e-9 and np.isfinite(stepforce).all(),'R2_STEP_CLOCK')
        excess=float(np.maximum(np.maximum(cm.force[:,0]-stepforce,stepforce-cm.force[:,1]),0).max())
        cm.mj.mj_forward(cm.m,d)
        need(np.all(d.qfrc_applied==0) and np.all(d.xfrc_applied==0),'R2_EXTERNAL_FORCE')
        row=r2_readback(cm,d);row['step_actuator']=stepforce
        row['force_excess']=max(row['force_excess'],excess)
        row['clean']=bool(row['clean'] and excess<=GATES['force_nm'])
        row['clean']=r2_safe(row,origin,plant)
        rows.append(row)
        if not row['clean']:break
    return rows


def r2_trace(rows,subs):
    out={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    if subs:
        out.update({'sub_'+k:np.asarray([r[k] for r in subs]) for k in subs[0]})
    return out


def r2_feature_model(cm,d,scratch,fkdata,snapshot,target):
    """Same-state real CPU solver evaluation and constant-acceleration FK
    forecasts. These short predictions are ONLY optimization features.
    Actual acceptance requires a native 2ms-substep preview and replay."""
    r2_restore(cm,scratch,snapshot)
    scratch.ctrl[:]=target
    cm.mj.mj_forward(cm.m,scratch)
    row=r2_readback(cm,scratch)
    acc=scratch.qacc.copy()
    need(np.isfinite(acc).all() and row['warnings']==0,'R2_ACCEL_NONFINITE_OR_WARNING')
    prediction=[]
    for dt in R2_PREDICT:
        q=d.qpos.copy()
        cm.mj.mj_integratePos(cm.m,q,d.qvel+.5*dt*acc,dt)
        h=cm.fk(fkdata,q)
        prediction.append(dict(q=q[7:].copy(),com=h['com'],foot=h['foot'],rot=h['rot'],
            fg=h['fg'],sg=h['sg'],ground=h['other'],forbidden=h['forbidden_gap']))
    return row,acc,prediction


def r2_features(cm,origin,current,plant,phase,result):
    """Frozen row ordering, specified objective and soft predictive barriers.
    Equal/low/high residual units are normalized physically, not learned.
    Native gates remain hard even if the approximation is optimistic."""
    row,acc,forecast=result;p=plant;f=1-p
    values=[];goals=[];scales=[];types=[]
    def add(val,goal,scale,kind=0):
        val=np.atleast_1d(val).ravel()
        for dest,x in ((values,val),(goals,goal),(scales,scale),(types,kind)):
            dest.extend(np.broadcast_to(x,val.shape).tolist())
    start=origin['loads']
    # At the current state, contact solver loads respond to new ctrl; target
    # transfer only as a soft objective because their topology can change.
    gain=.05 if phase==0 else .10
    add(row['loads'][p],min(.90,start[p]+gain),.05,-1)
    add(row['loads'][2+f],max(.0,start[2+f]-.05) if phase==0 else .005,.05,1)
    add(row['loads'][:4].sum(),GATES['support_bw'],.05,-1)
    add(row['loads'][4],0.,.01,1)
    offset=origin['foot'][p,:2]-current['com'][:2]
    speed=offset*min(4.,.18/max(np.linalg.norm(offset),1e-9))
    for dt,h in zip(R2_PREDICT,forecast):
        # 40 ms forecast is a closing-gap/viability guide, not a rigid
        # contact or exact simulator claim. First-turn transfer prioritizes
        # CoM and stance, then actual measured transfer unlocks shin lift.
        add(h['com'][:2],current['com'][:2]+dt*speed,.0025*(dt/.02))
        add(h['com'][2],current['com'][2]+dt*(.05 if phase==0 else .10),.005*(dt/.02))
        add(h['foot'][p,:2],origin['foot'][p,:2],.0015)
        add(h['fg'][p],-.0004,.0015)
        add(h['rot'][p][:,2],(0.,0.,1.),.06)
        if phase==0:
            add(h['sg'][f],-.0003,.002)
            add(h['fg'][f],-.0025,.002,-1)
        else:
            add(h['sg'][f],max(.004,current['gap'][f]+dt*.08),.002,-1)
            add(h['fg'][f],.003,.002,-1)
        add(h['ground'],-.0025,.0008,-1)
        add(h['forbidden'],.001,.001,-1)
        # Position limit braking margin. Never alter actual joint ranges.
        add(h['q'],cm.m.jnt_range[1:,0]+.0015,.004,-1)
        add(h['q'],cm.m.jnt_range[1:,1]-.0015,.004,1)
    # Damping in free-base angular velocity, plus regularization of all
    # actuated accelerations (arms are available, not fixed in the controller).
    add(current['qvel'][3:6]+.02*acc[3:6],0.,.5)
    add(acc[6:],0.,150.)
    return tuple(np.asarray(x,float) for x in (values,goals,scales,types))


def r2_solve_linear(base,jac,lo,hi,goals,scales,kinds):
    """Box-constrained convex piecewise quadratic least squares in ctrl deltas.
    +/- kinds: upper/lower inequality, 0 equality. Frozen joints removed."""
    from scipy.optimize import least_squares
    active=np.flatnonzero(hi-lo>1e-10)
    z=np.clip(np.zeros(len(lo)),lo,hi);J=jac[:,active]/scales[:,None]
    b=(base-goals)/scales
    def residual(x):
        error=b+J@x
        error=np.where(kinds<0,np.minimum(error,0.),np.where(kinds>0,np.maximum(error,0.),error))
        return np.r_[error,x/.08]
    def deriv(x):
        error=b+J@x
        enabled=(kinds==0)|((kinds<0)&(error<0))|((kinds>0)&(error>0))
        return np.vstack((J*enabled[:,None],np.eye(len(x))/.08))
    before=float(np.linalg.norm(residual(z[active]))**2)
    if len(active):
        result=least_squares(residual,z[active],jac=deriv,bounds=(lo[active],hi[active]),
            method='dogbox',max_nfev=R2_SOLVER_NFEV,ftol=1e-6,xtol=1e-6,gtol=1e-6)
        z[active]=result.x;nfev=int(result.nfev);success=bool(result.success)
    else:nfev=0;success=True
    after=float(np.linalg.norm(residual(z[active]))**2)
    need(np.isfinite(z).all() and np.isfinite([before,after]).all() and
         np.all(z>=lo-1e-10) and np.all(z<=hi+1e-10),'R2_OPTIMIZER_RESULT')
    return z,dict(nfev=nfev,solver_success=success,linear_cost_before=before,linear_cost_after=after)


def r2_proposal(cm,d,scratch,fkdata,snapshot,origin,plant,phase,anchor):
    prev=d.ctrl.copy();lo,hi=r2_bounds(cm,prev,anchor);current=r2_readback(cm,d)
    args=(cm,d,scratch,fkdata,snapshot)
    base,goals,scales,kinds=r2_features(cm,origin,current,plant,phase,r2_feature_model(*args,prev))
    jac=np.zeros((len(base),29));steps=np.zeros(29);calls=1
    for j in range(29):
        # Use maximum available one-sided perturbation within the trust box.
        plus=min(R2_EPS,hi[j]-prev[j]);minus=min(R2_EPS,prev[j]-lo[j])
        step=plus if plus>=minus else -minus
        if abs(step)<1e-8:continue
        u=prev.copy();u[j]+=step
        feat,goal,scale,kind=r2_features(cm,origin,current,plant,phase,r2_feature_model(*args,u))
        need(np.array_equal(goals,goal) and np.array_equal(scales,scale) and np.array_equal(kinds,kind),'R2_FEATURE_ABI')
        jac[:,j]=(feat-base)/step;steps[j]=step;calls+=1
    need(np.isfinite(jac).all(),'R2_JACOBIAN')
    delta,info=r2_solve_linear(base,jac,lo-prev,hi-prev,goals,scales,kinds)
    return np.clip(prev+delta,lo,hi),dict(info,forward_calls=calls,
        max_delta_rad=float(abs(delta).max()),linear_rank=int(np.linalg.matrix_rank(jac)),
        phase=phase),dict(baseline=base,jacobian=jac,goals=goals,scales=scales,kinds=kinds,probe_steps=steps,delta=delta)


def r2_phase(trace,plant):
    """Use original ordered R1 witnesses; truncated traces cannot pass R1."""
    gate=physical_gate(trace,plant)
    # In R2 the clearance dwell must also retain the absolute CoM approach
    # and stance load gain. R1 gate remains unmodified for legacy readers.
    load=trace['loads'];com=trace['com'];foot=trace['foot'];f=1-plant
    fixed=np.linalg.norm(com[:,:2]-foot[0,plant,:2],axis=1)
    live=np.linalg.norm(com[:,:2]-foot[:,plant,:2],axis=1)
    clean=np.logical_and.accumulate(trace['clean']&(load[:,:4].sum(1)>=GATES['support_bw'])&
        (np.linalg.norm(foot[:,plant,:2]-foot[0,plant,:2],axis=1)<=GATES['stance_slip_m']))
    maintain=clean&(fixed[0]-fixed>=GATES['transfer_m'])&(live[0]-live>=GATES['transfer_m'])&(
        load[:,plant]-load[0,plant]>=GATES['transfer_bw'])
    clear=maintain&(trace['gap'][:,f]>GATES['shin_gap_m'])&(load[:,2+f]<=GATES['shin_unload_bw'])&(
        load[:,f]<=GATES['shin_unload_bw'])&(load[:,plant]>=GATES['foot_bw'])
    a=gate['transfer_control']
    b=None if a is None else first_dwell(clear,GATES['release_dwell'],a+1)
    gate['maintained_clearance_control']=b
    return (2 if b is not None else 1 if a is not None else 0),gate


def r2_merit(row,origin,p,phase):
    """Endpoint objective used only to choose between two safe previews."""
    f=1-p
    fixed=np.linalg.norm(row['com'][:2]-origin['foot'][p,:2])
    live=np.linalg.norm(row['com'][:2]-row['foot'][p,:2])
    # Absolute approach (not simply better than an outward-drifting hold),
    # load transfer, and actual clearance when the measured phase unlocks it.
    distance=np.linalg.norm(origin['com'][:2]-origin['foot'][p,:2])
    score=(2*distance-fixed-live)/.005
    score+=(row['loads'][p]-origin['loads'][p]+origin['loads'][2+f]-row['loads'][2+f])/.05
    if phase:score+=min(row['gap'][f],.015)/.003
    return float(score)


def r2_run(cm,state,plant,*,reference_initial=None):
    d,first=cm.initial(state);origin=r2_readback(cm,d)
    if reference_initial is not None:
        for k in ('qpos','qvel','ctrl','com','loads','gap','foot','foot_gap'):
            need(np.array_equal(origin[k],reference_initial[k]),'R2_CPU_START_PARITY_'+k)
    p=plant;f=1-p;ld=origin['loads']
    admitted=r2_safe(origin,origin,p) and ld[p]>=.1 and ld[2+f]>.01 and ld[f]<.1 and ld[2+p]<=.01
    rows=[origin];subs=[];previews=[];decisions=[];linear=[]
    counts=dict(main_controls=0,main_substeps=0,preview_controls=0,preview_substeps=0,linear_forward=0)
    scratch=cm.mj.MjData(cm.m);fkdata=cm.mj.MjData(cm.m)
    status='HOLD_START' if not admitted else 'HOLD_HORIZON';phase=0
    for t in range(R2_HORIZON if admitted else 0):
        snapshot=r2_snapshot(cm,d);prev=d.ctrl.copy()
        if t==0:target=state[2].copy();info=dict(phase=0,forward_calls=0,first_anchor=True)
        else:
            target,info,raw=r2_proposal(cm,d,scratch,fkdata,snapshot,origin,p,phase,state[2])
            linear.append(dict(raw,control=t+1));counts['linear_forward']+=info['forward_calls']
        accepted=None;best=-np.inf;current_merit=r2_merit(rows[-1],origin,p,phase)
        decision=dict(info,control=t+1,previews=[],current_merit=current_merit)
        # Deterministic bounded backtracking, not another exploratory sweep.
        # First anchor is exact; no duplicate preview if targets identical.
        for attempt,u in enumerate((target,prev+.5*(target-prev)) if t and not np.array_equal(target,prev) else (target,)):
            lo,hi=r2_bounds(cm,prev,state[2])
            need(np.all(u>=lo-1e-9) and np.all(u<=hi+1e-9),'R2_APPLIED_BOUNDS')
            r2_restore(cm,scratch,snapshot)
            pred=r2_interval(cm,scratch,u,origin,p)
            counts['preview_controls']+=1;counts['preview_substeps']+=len(pred)
            previews.extend(dict(row,control=t+1,attempt=attempt) for row in pred)
            good=len(pred)==SUBSTEPS and all(r['clean'] for r in pred)
            decision['previews'].append(dict(attempt=attempt,passed=good,substeps=len(pred),
                min_ground_gap_m=float(min(r['ground_gap'] for r in pred)),
                peak_joint_excess_rad=float(max(r['joint_excess'] for r in pred))))
            merit=r2_merit(pred[-1],origin,p,phase)
            decision['previews'][-1]['merit']=merit
            if good and merit>best:
                best=merit;accepted=(u,pred,r2_snapshot(cm,scratch));decision['selected_attempt']=attempt
            if good and merit>=current_merit:break
        decisions.append(decision)
        need(np.array_equal(snapshot[1],r2_snapshot(cm,d)[1]),'R2_MAIN_STATE_CHANGED')
        if accepted is None:status='HOLD_NATIVE_PREVIEW';break
        u,pred,final=accepted
        # Only *main* data forms the witness. No copy/reset/state injection.
        real=r2_interval(cm,d,u,origin,p)
        counts['main_controls']+=1;counts['main_substeps']+=len(real)
        subs.extend(dict(row,control=t+1) for row in real)
        rows.append({k:real[-1][k] for k in origin})
        # Exact main/preview parity; if it fails, candidate is NOT evidence.
        parity=len(real)==len(pred) and all(np.array_equal(a[k],b[k]) for a,b in zip(real,pred) for k in a)
        parity=parity and np.array_equal(r2_snapshot(cm,d)[1],final[1])
        decision['main_preview_exact']=bool(parity)
        if not parity or not all(r['clean'] for r in real):
            rows[-1]['clean']=False;status='HOLD_MAIN_PREVIEW_PARITY';break
        trace=r2_trace(rows,subs);phase,gate=r2_phase(trace,p)
        if phase==2:status='REVIEW_TRANSFER_CLEARANCE';break
    trace=r2_trace(rows,subs);phase,gate=r2_phase(trace,p)
    if status=='HOLD_MAIN_PREVIEW_PARITY':phase=0
    if 'sub_foot' in trace and gate['max_slip_m']>GATES['stance_slip_m']:phase=0
    return trace,previews,linear,dict(status=status,phase=phase,gate=gate,counts=counts,decisions=decisions)


def r2_plan(ctx,boot,launcher,r1):
    prior,pd,data=r1
    spec=make_plan(ctx,boot,launcher)
    need(boot==prior['bootstrap'],'R2_BOOTSTRAP_DRIFT')
    need(all(spec['source_pins'][k]==v for k,v in prior['source_pins'].items()
             if k!='research/active_recovery/stage_b_contact.py'),'R2_FROZEN_SOURCE')
    spec.update(schema=R2_SCHEMA,prior_contact=R1_DIGEST,r1_source=R1_SOURCE,
        r1_pins={k:list(v) for k,v in R1_PINS.items()},controls=R2_HORIZON,
        max_controls=R2_MAX_MAIN+R2_MAX_PREVIEW,max_substeps=(R2_MAX_MAIN+R2_MAX_PREVIEW)*SUBSTEPS,
        max_main=R2_MAX_MAIN,max_preview=R2_MAX_PREVIEW,max_native_linear_forward=R2_MAX_FORWARD,
        max_fk_forecasts=2*R2_MAX_FORWARD,fd_rad=R2_EPS,trust_rad=R2_TRUST,
        prediction_seconds=list(R2_PREDICT),max_solver_nfev=R2_SOLVER_NFEV,
        scope='CPU closed-loop native solver response, short-horizon transfer/clearance only; no policy, mapping change or standing claim')
    for k in ('knots','max_fk_calls_per_knot','max_nfev'):spec.pop(k)
    return spec


def r2_execute(ctx,r1,slot):
    plan,pd,_,z,_=ctx;_,oldpd,data=r1
    need(pd==oldpd,'R2_MODEL_ANCESTRY')
    r2_validate_starts(z,data)
    mj,m=load_model(plan,pd);cm=ContactModel(mj,m)
    rows=[];pins={};counts=dict(main_controls=0,main_substeps=0,preview_controls=0,preview_substeps=0,linear_forward=0)
    pins['model.json']=rt.record(slot/'model.json',pd)
    pins['geometry_abi.json']=rt.record(slot/'geometry_abi.json',dict(ground_ids=cm.ground.tolist(),
        ground_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,int(i)) for i in cm.ground],
        joint_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(1,m.njnt)]))
    def run(i,label,ref=None):
        trace,pre,linear,report=r2_run(cm,run_start(z,i),int(z['initial_plant'][i]),reference_initial=ref)
        for key,val in report['counts'].items():counts[key]+=val
        need(counts['main_controls']<=R2_MAX_MAIN and counts['preview_controls']<=R2_MAX_PREVIEW
             and counts['main_substeps']<=R2_MAX_MAIN*SUBSTEPS and counts['preview_substeps']<=R2_MAX_PREVIEW*SUBSTEPS
             and counts['linear_forward']<=R2_MAX_FORWARD,'R2_BUDGET')
        name=f'lane{i}_{label}'
        pins[name+'.npz']=save_npz(slot,name+'.npz',trace)
        if pre:pins[name+'_preview.npz']=save_npz(slot,name+'_preview.npz',r2_trace(pre,[]))
        if linear:pins[name+'_linear.npz']=save_npz(slot,name+'_linear.npz',{k:np.asarray([r[k] for r in linear]) for k in linear[0]})
        report['decision_pin']=rt.record(slot/(name+'_decisions.json'),report.pop('decisions'))
        pins[name+'_decisions.json']=report['decision_pin']
        return trace,report
    for i,j in zip(DISCOVERY,REPLICATE):
        _,h,old=data[i];ref={k:v[0] for k,v in h.items() if not k.startswith('sub_')}
        tr1,a=run(i,'online',ref)
        row=dict(lane=i,repeat_lane=j,pose=i//4+1,plant=int(z['initial_plant'][i]),
            r1_hold=old['hold_gate'],r1_geometry=old['geometry'],online=a,replicated_phase=0)
        if a['phase'] and a['status']!='HOLD_MAIN_PREVIEW_PARITY':
            tr2,b=run(i,'replay',ref)
            row.update(replay=b,replay_null=null_gate(tr1,tr2))
            if row['replay_null']['passed'] and b['phase']>=a['phase'] and b['status']!='HOLD_MAIN_PREVIEW_PARITY':
                _,c=run(j,'translated')
                row['translated']=c;row['replicated_phase']=min(a['phase'],b['phase'],c['phase'])
        rows.append(row);pins[f'lane{i}_decision.json']=rt.record(slot/f'lane{i}_decision.json',row)
        print('CONTACT_R2_LANE',i,a['status'],'phase',a['phase'],'replicated',row['replicated_phase'],flush=True)
    replicated={r['pose'] for r in rows if r['replicated_phase']==2}
    status='REVIEW_CPU_TRANSFER_CLEARANCE' if {2,4}<=replicated and bool(replicated&{1,3}) else 'HOLD_CPU_TRANSFER_CLEARANCE'
    result=dict(status=status,rows=rows,raw=pins,counts=counts,training_authorized=False,
        optimizer_updates=0,new_training_steps=0,native_mjx_controls=0,full_recovery=False,
        curriculum_installed=False,scope='CPU contact transfer/clearance only, no policy or standing proof')
    receipt=rt.record(slot/'contact_report.json',result)
    rt.record(slot/'complete.json',dict(status=status,report=receipt,counts=counts,optimizer_updates=0,training_authorized=False))
    print('B3_CONTACT_R2_STATUS='+status+' ZERO_SGD',flush=True)


def r2_main(argv):
    need(argv==['--plan-r2'] or (len(argv)==2 and argv[0]=='--check-r2' and len(argv[1])==64),'R2_CLI')
    need(Path.cwd()==rt.ROOT and rt.git('branch','--show-current')==rt.BRANCH and
         rt.git('rev-parse','HEAD')==rt.git('rev-parse','refs/remotes/origin/'+rt.BRANCH) and
         not rt.git('status','--porcelain','--untracked-files=no'),'R2_SOURCE')
    boot=bootstrap();ctx=context(rt.STORAGE);r1=r2_read_r1(rt.STORAGE)
    need(ctx[1]==r1[1],'R2_MODEL_ANCESTRY');r2_validate_starts(ctx[3],r1[2])
    spec=r2_plan(ctx,boot,os.environ.get('IARL_CONTACT_LAUNCHER_SHA256',''),r1)
    raw=rt.canonical(spec);key=hashlib.sha256(raw).hexdigest()
    if argv==['--plan-r2']:
        print('B3_CONTACT_R2_PLAN='+raw.decode().strip(),flush=True)
        print('B3_CONTACT_R2_PLAN_SHA256='+key,flush=True);return
    need(argv[1]==key,'R2_PLAN_DRIFT')
    need(shutil.disk_usage(rt.STORAGE).free>=2*1024**3,'R2_DISK_RESERVE')
    slot=rt.STORAGE/('b3_contact_cpu_r2_'+key);slot.mkdir(mode=0o700)
    rt.write(slot/'plan.json',raw);print('B3_CONTACT_R2_SLOT='+str(slot),flush=True)
    r2_execute(ctx,r1,slot)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1] in ('--plan-r2','--check-r2'):r2_main(sys.argv[1:])
    else:main(sys.argv[1:])
