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


if __name__=='__main__':main(sys.argv[1:])
