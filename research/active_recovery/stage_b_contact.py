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


def load_model_imports(plan,*,apply_nvcc=True,log_nvcc=False):
    # Shared CPU model import path. The pinned shim is needed even for CPU:
    # Playground imports Flax/JAX, whose import probes the CUDA namespace.
    nv=plan['nvcc'];sys.path.insert(0,str(Path(nv['path']).parent))
    import nvcc_compat
    need(rt.receipt(nvcc_compat.__file__)=={k:nv[k] for k in ('bytes','sha256')},'NVCC_PIN')
    if apply_nvcc:
        receipt=nvcc_compat.apply()
        if log_nvcc:print('NVCC',receipt,flush=True)
    import mujoco
    from mujoco_playground._src.locomotion.g1 import base
    from mujoco_playground._src.locomotion.g1.joystick import default_config
    cfg=default_config()
    need(mujoco.__version__=='3.2.7' and cfg.sim_dt==.002 and not cfg.restricted_joint_range,'MODEL_CONFIG')
    return mujoco,base,cfg


def load_model(plan,pd,*,apply_nvcc=True,r3_hip_geometry=None,m1_spec=None,m1_stage1_hf_map=False,m1_stage1_hf_profile=None):
    from types import SimpleNamespace
    mujoco,base,cfg=load_model_imports(plan,apply_nvcc=apply_nvcc)
    scene=Path(base.consts.ROOT_PATH)/'xmls'/'scene_mjx_feetonly_flat_terrain.xml'
    original=mujoco.MjModel.from_xml_string(scene.read_text(),assets=base.get_assets())
    original.opt.timestep=cfg.sim_dt
    env=SimpleNamespace(xml_path=scene,mj_model=original)
    receipt=tr.configure_recovery_contact(env,to_mjx=False,redesign_gain=2,cp3_pd=pd,
                                         **({} if r3_hip_geometry is None else {'r3_hip_geometry':r3_hip_geometry}),
                                         **({} if m1_spec is None else {'m1_spec':m1_spec,'m1_stage1_hf_map':bool(m1_stage1_hf_map),
                                             'm1_stage1_hf_profile':m1_stage1_hf_profile}))
    need(receipt==pd,'MODEL_RECEIPT')
    if r3_hip_geometry is not None:return mujoco,env._mj_model,env._humanup_r3_receipt
    if m1_spec is not None:return mujoco,env._mj_model,env._humanup_m1_receipt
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
    if getattr(cm,'r4',None) is not None:
        r.update(r4_contact_kinematics(cm,d))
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
        if getattr(cm,'r4',None) is not None:
            row['legacy_clean']=r2_safe(row,origin,plant)
            row['clean']=r4_safe(row,origin,plant,cm.r4)
        else:row['clean']=r2_safe(row,origin,plant)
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


# R3 diagnostic only. Native integration replaces the constant-acceleration
# surrogate; retain R2's original implementation and physical gates.
R3_SCHEMA='B3_CONTACT_CPU_R3'
R3_OUTER='iarl_v1_b3_contact_r2_outer_check_qeAPaWtz.tar.gz'
R3_R2_SOURCE='b209bb6a0bf48aecbd688abb665dbecc208ac523'
R3_R2_BLOB='1ed9b724d41faabe4c3045af0feb28aa4a949a58'
R3_BRAKE_SECONDS=.04
R3_EPS_RETRY=.012
R3_LEX_TOL=1e-7
R3_RESPONSE_FLOOR=1e-8 # normalized feature change, not a physical gate
R3_MAX_PREVIEW=3*R2_MAX_MAIN
R3_MAX_LINEAR=60*R2_MAX_MAIN # baseline + identical null + 29 + optional 29
R3_MAX_LINEAR_SUBSTEPS=R3_MAX_LINEAR*SUBSTEPS


def r5_support_metrics(current,rows,p,phase):
    """Same-state actual substeps. Soft viability targets, not new hard gates.
    Stance support is relaxed only when the peer foot is already loaded at
    the decision state, not for predicted touchdown or shin contact.
    """
    f=1-p
    peer=float(current['loads'][f]) if phase>=2 and current['foot_contact_count'][f]>0 else 0.
    mix=float(np.clip((peer-.10)/.25,0.,1.))
    stance_target=.55-.25*mix
    # Brake before the 20mm touchdown zone. Prospective descent envelope:
    # v^2 <= v_touch^2 + 2*a*remaining_distance, with a modest velocity cap.
    # Use the same current-state goal for all common-prefix probes.
    clearance=max(0.,float(current['foot_gap'][f])-.020)
    down_cap=min(.55,float(np.sqrt(.06**2+2*.8*clearance)))
    gaps=np.asarray([current['foot_gap'][f]]+[r['foot_gap'][f] for r in rows])
    down=np.maximum(0.,-np.diff(gaps)/.002)
    loads=np.asarray([r['loads'] for r in rows])
    shin=np.asarray([r['gap'] for r in rows])
    return dict(stance_target_bw=stance_target,stance_min_bw=float(loads[:,p].min()),
        feet_min_bw=float(loads[:,:2].sum(1).min()),feet_target_bw=.70,
        stance_shin_min_gap_m=float(shin[:,p].min()),stance_shin_target_gap_m=.002,
        shin_peak_bw=float(loads[:,2:4].sum(1).max()),shin_target_bw=.01,
        descent_peak_mps=float(down.max()),descent_cap_mps=down_cap,
        peer_current_bw=peer,foot_gap_end_m=float(gaps[-1]))


def r3_features(origin,current,plant,phase,rows,limits,r4=None):
    """Common actual substep prefix; all features are upper-bound residuals.
    CoM direction is measured both in fixed and moving stance frames, in
    world axes, not inferred from pelvis/root velocity. Speed is the final
    actual 2ms finite difference of distance. The braking envelope is
    deliberately anticipatory, a linear proposal, not a hard native gate."""
    p=plant;f=1-p
    a=np.asarray([r['qpos'][7:] for r in rows]);v=np.asarray(rows[-1]['qvel'][6:])
    end=rows[-1];prev=rows[-2] if len(rows)>1 else current
    lo,hi=limits
    values=[];goals=[];scales=[];groups=[]
    def add(val,goal,scale,group):
        val=np.atleast_1d(val).ravel()
        for dst,x in ((values,val),(goals,goal),(scales,scale),(groups,group)):
            dst.extend(np.broadcast_to(x,val.shape).tolist())
    # P0: actual range margin and anticipatory stopping margin. Infeasible
    # linear constraints are prioritized via slack, never safety waivers.
    add(a.max(0),hi-.0015,.002,0);add(-a.min(0),-lo-.0015,.002,0)
    brake=a[-1]+(r4['brake_seconds'] if r4 else R3_BRAKE_SECONDS)*v
    add(brake,hi-.0015,.004,0);add(-brake,-lo-.0015,.004,0)
    add(-min(r['ground_gap'] for r in rows),GATES['contact_penetration_m'],.001,0)
    add(-min(r['forbidden_gap'] for r in rows),0.,.001,0)
    add(max(np.linalg.norm(r['foot'][p,:2]-origin['foot'][p,:2]) for r in rows),r4['center_cap'] if r4 else GATES['stance_slip_m'],.001,0)
    add(-min(r['loads'][:4].sum() for r in rows),-GATES['support_bw'],.05,0)
    # P1: first brake outward momentum, then seek inward velocity. Inward
    # velocity is capped separately (avoid pursuing an unbounded speed).
    def dist(r,live):
        foot=r['foot'][p,:2] if live else origin['foot'][p,:2]
        return float(np.linalg.norm(r['com'][:2]-foot))
    dt=float(end['time']-prev['time'])
    need(abs(dt-.002)<1e-9,'R3_FEATURE_CLOCK')
    for live in (False,True):
        d0=dist(current,live);de=dist(end,live)
        speed=(de-dist(prev,live))/dt
        desired=min(.12,3*d0)
        add(speed,-desired,.05,1)
        add(-speed,.18,.05,1)
        add(de-d0,0.,.001,1)
    # P2: only optimize load after locking each P0/P1 residual.
    add(-end['loads'][p],-min(.90,origin['loads'][p]+.05),.05,2)
    add(end['loads'][2+f],max(0.,origin['loads'][2+f]-.05),.05,2)
    # P3: no shin lift objective until actual ordered transfer, still
    # maintained at the current state (not a sticky historical flag).
    maintained=all(dist(origin,live)-dist(current,live)>=GATES['transfer_m'] for live in (False,True))
    maintained=maintained and current['loads'][p]-origin['loads'][p]>=GATES['transfer_bw']
    lift=bool(phase and maintained)
    add(-end['gap'][f],-.004,.002,3 if lift else -1)
    add(end['loads'][2+f],GATES['shin_unload_bw'],.05,3 if lift else -1)
    if r4:
        # Same number/order of residuals at every phase. Inactive rows are
        # excluded, never silently promoted when a probe changes topology.
        if r4['center_cap']>GATES['stance_slip_m']:
            add(max(r['point_slip_mps'][p] for r in rows),R4_POINT_SLIP,.02,0)
        else:add(0.,R4_POINT_SLIP,.02,-1)
        # Keep touchdown speed bounded when the free foot approaches the floor.
        near=current['foot_gap'][f]<.020
        vz=(end['foot_gap'][f]-prev['foot_gap'][f])/dt
        add(-vz,.06,.04,0 if near else -1)
        # After release, steer toward a support segment that expands only as
        # the second foot actually accepts load; don't chase old foot center.
        if phase>=2:
            groups=[-1 if x==1 or x==2 or x==3 else x for x in groups]
        mix=.5*np.clip(current['loads'][f]/.10,0.,1.)
        goal=(1-mix)*current['foot'][p,:2]+mix*current['foot'][f,:2]
        d0=np.linalg.norm(current['com'][:2]-goal);de=np.linalg.norm(end['com'][:2]-goal)
        speed=(de-np.linalg.norm(prev['com'][:2]-goal))/dt
        add(speed,-min(.10,2*d0) if d0>.015 else .02,.05,1 if phase>=2 else -1)
        add(-speed,.18,.05,1 if phase>=2 else -1)
        add(de-d0,0.,.002,1 if phase>=2 else -1)
        # Rate-bounded foot lowering; approach landing location from the
        # same-side CP3 geometry guide (not a state injection).
        landing_err=np.linalg.norm(end['foot'][f,:2]-r4['landing_xy'])
        old_err=np.linalg.norm(current['foot'][f,:2]-r4['landing_xy'])
        add(landing_err,max(.025,old_err-.002),.005,2 if phase==2 else -1)
        lower_step=.0008 if near else .004
        if r4.get('r5'):
            lower_step=min(lower_step,.7*.020*r5_support_metrics(current,rows,p,phase)['descent_cap_mps'])
        gapgoal=max(.002,current['foot_gap'][f]-lower_step)
        add(end['foot_gap'][f],gapgoal,.004,2 if phase==2 else -1)
        add(1-end['foot_rot'][f,2,2],.05,.08,2 if phase>=2 else -1)
        add(-end['loads'][f],-.10,.05,2 if phase>=2 and near else -1)
        add(-min(end['loads'][:2]),-.10,.05,2 if phase>=3 else -1)
        add(sum(end['loads'][2:4]),.01,.05,2 if phase>=2 else -1)
        add(-min(end['gap']),-.001,.003,2 if phase>=3 else -1)
        add(np.linalg.norm(end['qvel'][3:6]),.5,.5,1 if phase>=2 else -1)
        # Keep pelvis rise subordinate to actual dual-foot support.
        add(-end['qpos'][2],-min(r4['guide'][2],current['qpos'][2]+.002),.01,3 if phase>=3 else -1)
        add(np.linalg.norm(end['qpos'][7:22]-r4['guide'][7:22])/np.sqrt(15),.20,.10,3 if phase>=3 else -1)
        add(1-end['pelvis_up'],.10,.1,3 if phase>=3 else -1)
        if r4.get('r5'):
            sm=r5_support_metrics(current,rows,p,phase)
            # Always protect the loaded foot; after release, combined FOOT
            # support and shin recontact become high-priority viability rows.
            # Do not require peer touchdown before it is physically available.
            add(-sm['stance_min_bw'],-sm['stance_target_bw'],.05,0)
            add(-sm['feet_min_bw'],-sm['feet_target_bw'],.05,0 if phase>=2 else -1)
            add(-sm['stance_shin_min_gap_m'],-sm['stance_shin_target_gap_m'],.002,0 if phase>=1 else -1)
            add(sm['shin_peak_bw'],sm['shin_target_bw'],.05,0 if phase>=2 else -1)
            add(sm['descent_peak_mps'],sm['descent_cap_mps'],.05,0)
    return tuple(np.asarray(x,float) for x in (values,goals,scales,groups))


def r3_solve_linear(base,jac,lo,hi,goals,scales,groups):
    """Lexicographic LP with independently certified per-tier incumbents.

    HiGHS' success flag does not certify our tighter bound/lock ABI.
    Retry one questionable solve with explicit tolerances; never loosen
    any original row lock, and return a lane-local HOLD when uncertified.
    """
    from scipy.optimize import linprog
    J=jac/scales[:,None];b=(base-goals)/scales;n=len(lo)
    z=np.clip(np.zeros(n),lo,hi);A=[];B=[];stages=[];attempts=[]
    need(np.isfinite(J).all() and np.isfinite(b).all(),'R3_LP_FINITE')
    bounds=list(zip(lo,hi))
    def excess(x):
        if x is None or not np.isfinite(x).all():return None,None
        bound=float(max(0.,np.max(lo-x),np.max(x-hi)))
        lock=float(max(0.,np.max(np.asarray(A)@x-np.asarray(B)))) if A else 0.
        return bound,lock
    def certified(x):
        be,le=excess(x)
        return be is not None and be<=1e-8 and le<=1e-7
    def solve(c,matrix,rhs,box,level,*,final=False):
        settings=[{'presolve':False}] if final else [{}]
        settings.append({'presolve':False,'primal_feasibility_tolerance':1e-9,
                         'dual_feasibility_tolerance':1e-9})
        for options in settings:
            res=linprog(c,A_ub=matrix,b_ub=rhs,bounds=box,method='highs',options=options)
            x=None if res.x is None else np.asarray(res.x,float)
            be,le=excess(None if x is None else x[:n])
            matrix_excess=None if x is None or not np.isfinite(x).all() else float(max(0.,np.max(matrix@x-rhs)))
            ok=bool(res.success and x is not None and certified(x[:n]) and matrix_excess is not None and matrix_excess<=1e-7)
            if ok:
                # Clip only the already-certified sub-10nrad bound residue,
                # then recheck the original (unscaled) lock and LP rows.
                x=x.copy();x[:n]=np.clip(x[:n],lo,hi)
                ok=bool(certified(x[:n]) and np.max(matrix@x-rhs)<=1e-7 and np.all(x[n:]>=-1e-8))
            attempts.append(dict(level=level,options=options,success=bool(res.success),certified=ok,
                status=int(res.status),message=str(res.message),bound_excess_rad=be,
                lock_excess=le,lp_row_excess=matrix_excess))
            if ok:return x,res
        return None,res
    for level in range(4):
        ix=np.flatnonzero(groups==level)
        if not len(ix):continue
        mat=np.c_[J[ix],-np.ones(len(ix))]
        if A:mat=np.vstack([np.c_[np.asarray(A),np.zeros(len(A))],mat])
        rhs=np.r_[B,-b[ix]]
        x,res=solve(np.r_[np.zeros(n),1.],mat,rhs,bounds+[(0,None)],level)
        if x is None:
            return z,dict(solver_success=False,failed_level=level,solver_status=int(res.status),
                solver_message=str(res.message),stages=stages,solver_attempts=attempts)
        z=x[:n];r=b[ix]+J[ix]@z
        A.extend(J[ix]);B.extend(np.maximum(r,0.)-b[ix]+R3_LEX_TOL)
        stages.append(dict(level=level,max_violation=float(np.maximum(r,0).max()),
            sum_violation=float(np.maximum(r,0).sum())))
        if not certified(z):
            return z,dict(solver_success=False,failed_level=level,solver_status=int(res.status),
                solver_message='LOCK_CERTIFICATE_FAILED_AFTER_APPEND',stages=stages,solver_attempts=attempts)
    if not A:return z,dict(solver_success=False,failed_level=-1,solver_message='NO_ACTIVE_TIER',stages=stages,solver_attempts=attempts)
    eye=np.eye(n);mat=np.vstack([np.c_[np.asarray(A),np.zeros((len(A),n))],
        np.c_[eye,-eye],np.c_[-eye,-eye]])
    x,res=solve(np.r_[np.zeros(n),np.ones(n)],mat,np.r_[B,np.zeros(2*n)],bounds+[(0,None)]*n,4,final=True)
    used=bool(x is not None and np.linalg.norm(x[:n],ord=1)<=np.linalg.norm(z,ord=1)+1e-8)
    if used:z=x[:n]
    be,le=excess(z)
    return z,dict(solver_success=certified(z),stages=stages,tie_break_used=used,
        tie_break_status=int(res.status),tie_break_message=str(res.message),
        max_lock_excess=le,max_bound_excess_rad=be,solver_attempts=attempts)


def r3_proposal(cm,d,scratch,snapshot,origin,plant,phase,anchor):
    prev=d.ctrl.copy();lo,hi=r2_bounds(cm,prev,anchor);current=r2_readback(cm,d)
    limits=cm.m.jnt_range[1:].T
    cfg=getattr(cm,'r4',None)
    controls=0;substeps=0
    def evaluate(u):
        nonlocal controls,substeps
        r2_restore(cm,scratch,snapshot);rows=r2_interval(cm,scratch,u,origin,plant)
        controls+=1;substeps+=len(rows)
        return rows,r2_snapshot(cm,scratch)[1]
    base,base_state=evaluate(prev);null,null_state=evaluate(prev)
    exact=len(base)==len(null) and all(np.array_equal(a[k],b[k]) for a,b in zip(base,null) for k in a)
    exact=exact and np.array_equal(base_state,null_state)
    info=dict(phase=phase,linear_null_exact=bool(exact),response_trials=[])
    def finish(target,raw,reason=None):
        return target,dict(info,linear_controls=controls,linear_substeps=substeps,
                           forward_calls=substeps,response_hold=reason),raw
    if not exact:return finish(prev,None,'HOLD_LINEAR_NULL')
    for eps in (R2_EPS,R3_EPS_RETRY):
        probes=[];steps=np.zeros(29)
        for j in range(29):
            plus=min(eps,hi[j]-prev[j]);minus=min(eps,prev[j]-lo[j])
            step=plus if plus>=minus else -minus
            if abs(step)<1e-8:continue
            u=prev.copy();u[j]+=step
            samples,_=evaluate(u);probes.append((j,samples));steps[j]=step
        # A probe that hits a physical gate early is NEVER integrated past
        # its first failed substep. Compare a shared actual time prefix.
        common=min([len(base)]+[len(x) for _,x in probes])
        vals,goals,scales,groups=r3_features(origin,current,plant,phase,base[:common],limits,cfg)
        J=np.zeros((len(vals),29));durations=np.zeros(29,dtype=int)
        actuator_delta=np.zeros((29,29));velocity_delta=np.zeros((29,35));com_delta=np.zeros((29,3))
        probe_clean=np.zeros(29,bool)
        for j,samples in probes:
            fv,fg,fs,gg=r3_features(origin,current,plant,phase,samples[:common],limits,cfg)
            need(np.array_equal(fg,goals) and np.array_equal(fs,scales) and np.array_equal(gg,groups),'R3_FEATURE_ABI')
            J[:,j]=(fv-vals)/steps[j];durations[j]=len(samples)
            actuator_delta[j]=samples[common-1]['actuator']-base[common-1]['actuator']
            velocity_delta[j]=samples[common-1]['qvel']-base[common-1]['qvel']
            com_delta[j]=samples[common-1]['com']-base[common-1]['com']
            probe_clean[j]=len(samples)==SUBSTEPS and all(r['clean'] for r in samples)
        active=groups>=0
        # Check actual perturbation signal in normalized units. An all-zero
        # matrix is NOT evidence that the actuators have no authority.
        responses=abs(J*steps/scales[:,None])
        response=float(np.max(responses[active]))
        com_response=float(np.max(responses[groups==1]))
        info['response_trials'].append(dict(fd_rad=eps,common_substeps=common,
            response_norm=response,com_response_norm=com_response,actuator_delta_nm=float(abs(actuator_delta).max())))
        info.update(fd_rad=eps,common_substeps=common,linear_rank=int(np.linalg.matrix_rank(J[active]/scales[active,None])),
                    response_norm=response,com_response_norm=com_response,baseline_substeps=len(base))
        raw=dict(baseline=vals,jacobian=J,goals=goals,scales=scales,kinds=groups,
                 probe_steps=steps,probe_substeps=durations,delta=np.zeros(29),common_substeps=common,
                 probe_actuator_delta=actuator_delta,probe_qvel_delta=velocity_delta,probe_com_delta=com_delta,
                 probe_clean=probe_clean,delta_lo=lo-prev,delta_hi=hi-prev)
        if response>R3_RESPONSE_FLOOR and com_response>R3_RESPONSE_FLOOR:break
    if response<=R3_RESPONSE_FLOOR:return finish(prev,raw,'HOLD_RESPONSE_UNOBSERVABLE')
    # When CoM has no observable response even with the wider probe, do
    # not let a lower-tier load objective stand in for controllability.
    solve_groups=groups.copy()
    if com_response<=R3_RESPONSE_FLOOR:solve_groups[solve_groups>1]=-1
    info['lower_tiers_disabled']=bool(com_response<=R3_RESPONSE_FLOOR)
    delta,solver=r3_solve_linear(vals,J,lo-prev,hi-prev,goals,scales,solve_groups)
    info.update(solver,max_delta_rad=float(abs(delta).max()))
    raw['delta']=delta
    if not solver['solver_success']:return finish(prev,raw,'HOLD_HIERARCHICAL_SOLVER')
    return finish(np.clip(prev+delta,lo,hi),raw)


def r3_preview_key(origin,current,p,phase,rows,limits,r4=None):
    b,g,s,levels=r3_features(origin,current,p,phase,rows,limits,r4)
    e=np.maximum((b-g)/s,0.)
    # Actual physics gates are evaluated separately. Use deterministic
    # lexicographic max then sum per tier; no cross-tier trade.
    key=[]
    for k in range(4):
        x=e[levels==k]
        key.extend((float(x.max()),float(x.sum())) if len(x) else (0.,0.))
    return tuple(key),e,levels


def r3_better(candidate,incumbent):
    # Lexicographic tiers, with per-row protections on all higher tiers.
    # A real viability improvement may justify a temporary outward CoM;
    # load improvement alone must never purchase a worse CoM metric.
    key,e,levels=candidate;old,oe,_=incumbent
    for level in range(4):
        ix=levels==level
        if not np.any(ix):continue
        a=np.asarray(key[2*level:2*level+2]);b=np.asarray(old[2*level:2*level+2])
        if np.any(e[ix]>oe[ix]+R3_LEX_TOL):return False
        if np.any(a<b-R3_LEX_TOL):return True
    return False


# Time-indexed readback fields only. NPZ archives also contain scalar and
# vector fork metadata; those are not initial-control samples.
R2_START_FIELDS=('qpos','qvel','ctrl','com','loads','gap','foot','foot_gap')


def r2_run(cm,state,plant,*,reference_initial=None,r3=False,retained=None,initial_data=None):
    if initial_data is None:d,first=cm.initial(state)
    else:
        d=initial_data
        need(all(np.array_equal(x,y) for x,y in zip(state,(d.qpos,d.qvel,d.ctrl))),'R42_SETTLED_STATE')
    origin=r2_readback(cm,d)
    if reference_initial is not None:
        for k in R2_START_FIELDS:
            need(np.array_equal(origin[k],reference_initial[k]),'R2_CPU_START_PARITY_'+k)
    cfg=getattr(cm,'r4',None)
    if cfg:
        origin['legacy_clean']=r2_safe(origin,origin,plant)
        need((retained is not None or cfg['prefix']==0) and r3,'R4_RETAINED_REQUIRED')
    p=plant;f=1-p;ld=origin['loads']
    admitted=r2_safe(origin,origin,p) and ld[p]>=.1 and ld[2+f]>.01 and ld[f]<.1 and ld[2+p]<=.01
    rows=[origin];subs=[];previews=[];decisions=[];linear=[];fork=None;archived_fork=None
    counts=dict(main_controls=0,main_substeps=0,preview_controls=0,preview_substeps=0,linear_forward=0)
    scratch=cm.mj.MjData(cm.m);fkdata=cm.mj.MjData(cm.m)
    if r3:counts.update(linear_controls=0,linear_substeps=0)
    status='HOLD_START' if not admitted else 'HOLD_HORIZON';phase=0
    for t in range((cfg['horizon'] if cfg else R2_HORIZON) if admitted else 0):
        snapshot=r2_snapshot(cm,d);prev=d.ctrl.copy()
        replaying=bool(cfg and t<cfg['prefix'])
        trial=cfg.get('r43_trial') if cfg else None
        forced=trial is not None and t==cfg['prefix']
        if trial is not None and t==int(retained['fork_control']):
            need(snapshot[0]==int(retained['fork_state_signature']) and
                 np.array_equal(snapshot[1],retained['fork_state']),'R43_ARCHIVED_FULLSTATE')
            archived_fork=snapshot
        if cfg and t==cfg['prefix']:fork=snapshot
        if forced:
            # One authenticated archived native action only. Resume the original
            # R4-R2 proposal and hierarchy unchanged on the next control.
            target=trial['preview']['ctrl'][0].copy()
            info=dict(phase=phase,forward_calls=0,r43_forced_attempt=trial['attempt'])
        elif replaying:
            target=retained['ctrl'][t+1].copy()
            info=dict(phase=phase,forward_calls=0,retained_prefix=True)
        elif t==0:target=state[2].copy();info=dict(phase=0,forward_calls=0,first_anchor=True)
        else:
            if r3:
                target,info,raw=r3_proposal(cm,d,scratch,snapshot,origin,p,phase,state[2])
                counts['linear_controls']+=info['linear_controls'];counts['linear_substeps']+=info['linear_substeps']
            else:target,info,raw=r2_proposal(cm,d,scratch,fkdata,snapshot,origin,p,phase,state[2])
            if raw is not None:linear.append(dict(raw,control=t+1))
            counts['linear_forward']+=info['forward_calls']
            if r3 and info['response_hold']:
                need(np.array_equal(snapshot[1],r2_snapshot(cm,d)[1]),'R3_MAIN_STATE_CHANGED')
                decisions.append(dict(info,control=t+1,previews=[]));status=info['response_hold'];break
        accepted=None;best=-np.inf;current_merit=r2_merit(rows[-1],origin,p,phase)
        decision=dict(info,control=t+1,previews=[],current_merit=current_merit)
        # Deterministic bounded backtracking, not another exploratory sweep.
        # First anchor is exact; no duplicate preview if targets identical.
        if replaying or forced:candidates=[target];best_key=None
        elif r3:
            # Same-time anchor hold is always the first actual comparator
            # (unless this is the mandated first anchor control).
            candidates=[prev] if t else [target]
            for u in (target,prev+.5*(target-prev)) if t else ():
                if not any(np.array_equal(u,x) for x in candidates):candidates.append(u)
            best_key=None
        else:candidates=(target,prev+.5*(target-prev)) if t and not np.array_equal(target,prev) else (target,)
        for attempt,u in enumerate(candidates):
            lo,hi=r2_bounds(cm,prev,state[2])
            need(np.all(u>=lo-1e-9) and np.all(u<=hi+1e-9),'R2_APPLIED_BOUNDS')
            r2_restore(cm,scratch,snapshot)
            pred=r2_interval(cm,scratch,u,origin,p)
            counts['preview_controls']+=1;counts['preview_substeps']+=len(pred)
            previews.extend(dict(row,control=t+1,attempt=attempt) for row in pred)
            good=len(pred)==SUBSTEPS and all(r['clean'] for r in pred)
            if forced:
                need(good and all(np.array_equal(v,np.asarray([r[k] for r in pred]))
                     for k,v in trial['preview'].items()),'R43_ARCHIVED_ACTION_PARITY')
                decision['r43_archived_preview_exact']=True
            decision['previews'].append(dict(attempt=attempt,passed=good,substeps=len(pred),
                min_ground_gap_m=float(min(r['ground_gap'] for r in pred)),
                peak_joint_excess_rad=float(max(r['joint_excess'] for r in pred))))
            merit=r2_merit(pred[-1],origin,p,phase)
            decision['previews'][-1]['merit']=merit
            if cfg:
                decision['previews'][-1].update(legacy_passed=len(pred)==SUBSTEPS and all(r['legacy_clean'] for r in pred),
                    min_support_bw=float(min(r['loads'][:4].sum() for r in pred)),
                    mean_support_bw=float(np.mean([r['loads'][:4].sum() for r in pred])),
                    support_impulse_bw_s=float(.002*sum(r['loads'][:4].sum() for r in pred)),
                    legacy_first_bad_substep=next((j+1 for j,r in enumerate(pred) if not r['legacy_clean']),None),
                    point_slip_peak_mps=float(max(r['point_slip_mps'][p] for r in pred)))
            if cfg and cfg.get('r5') and not replaying:
                decision['previews'][-1]['r5_support']=r5_support_metrics(rows[-1],pred,p,phase)
            if r3:
                if good:
                    score=r3_preview_key(origin,rows[-1],p,phase,pred,cm.m.jnt_range[1:].T,
                        dict(cfg,r5=False) if replaying and cfg.get('r5') else cfg)
                    decision['previews'][-1].update(hierarchy=list(score[0]),residuals=score[1].tolist())
                    if best_key is None or r3_better(score,best_key):
                        best_key=score;accepted=(u,pred,r2_snapshot(cm,scratch));decision['selected_attempt']=attempt
            else:
                if good and merit>best:
                    best=merit;accepted=(u,pred,r2_snapshot(cm,scratch));decision['selected_attempt']=attempt
                if good and merit>=current_merit:break
        decisions.append(decision)
        need(np.array_equal(snapshot[1],r2_snapshot(cm,d)[1]),'R2_MAIN_STATE_CHANGED')
        if accepted is None:status='HOLD_NATIVE_PREVIEW';break
        u,pred,final=accepted
        if cfg:
            decision['mapping_envelope_excess_rad']=mapping_audit(cm,d,u,state[2],t)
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
        if replaying:
            # Exact archived main substep parity on EVERY previously logged
            # field, including force, time, contact and actuator. New telemetry
            # is observational only; never restore qpos/qvel from the archive.
            for k in retained:
                if k.startswith('sub_') and k!='sub_control':
                    field=k[4:];a=retained[k][t*SUBSTEPS:(t+1)*SUBSTEPS]
                    need(np.array_equal(a,np.asarray([r[field] for r in real])),'R4_PREFIX_'+field)
            decision['retained_prefix_exact']=True
        trace=r2_trace(rows,subs)
        phase,gate=r4_phase(trace,p,cfg) if cfg else r2_phase(trace,p)
        if cfg:decision['phase_after']=phase
        if (cfg and phase==4) or (not cfg and phase==2):
            status='REVIEW_NEAR_CROUCH_GEOMETRY' if cfg else 'REVIEW_TRANSFER_CLEARANCE';break
    trace=r2_trace(rows,subs)
    phase,gate=r4_phase(trace,p,cfg) if cfg else r2_phase(trace,p)
    observed_phase=phase
    if status=='HOLD_MAIN_PREVIEW_PARITY' or (r3 and status in ('HOLD_LINEAR_NULL','HOLD_RESPONSE_UNOBSERVABLE','HOLD_HIERARCHICAL_SOLVER')):phase=0
    if cfg and fork is not None:
        trace['fork_state']=fork[1]
        trace['fork_state_signature']=np.asarray(fork[0])
        trace['fork_control']=np.asarray(cfg['prefix'])
    if archived_fork is not None:
        trace['archived_fork_state']=archived_fork[1]
        trace['archived_fork_signature']=np.asarray(archived_fork[0])
        trace['archived_fork_control']=np.asarray(int(retained['fork_control']))
    if not cfg and 'sub_foot' in trace and gate['max_slip_m']>GATES['stance_slip_m']:phase=0
    return trace,previews,linear,dict(status=status,phase=phase,gate=gate,counts=counts,decisions=decisions,**({'observed_phase':observed_phase} if cfg else {}))


def r3_attribution(trace,p):
    """Equal-time physical summaries, not matched post-intervention states."""
    f=1-p
    fixed=np.linalg.norm(trace['com'][:,:2]-trace['foot'][0,p,:2],axis=1)
    live=np.linalg.norm(trace['com'][:,:2]-trace['foot'][:,p,:2],axis=1)
    fixed=fixed-fixed[0];live=live-live[0]
    approach=(np.diff(fixed)<0)&(np.diff(live)<0)
    # Only observed intervals; zero controls cannot be a success.
    return dict(fixed_recession_m=fixed.tolist(),live_recession_m=live.tolist(),
        stance_bw=trace['loads'][:,p].tolist(),free_shin_bw=trace['loads'][:,2+f].tolist(),
        free_shin_gap_m=trace['gap'][:,f].tolist(),approach_controls=int(approach.sum()),
        first_approach_control=int(np.flatnonzero(approach)[0]+1) if approach.any() else None,
        peak_recession_m=float(max(fixed.max(),live.max())))


def r3_read_r2(storage,r1):
    """Read the owner R2 outer archive in place, never run R2 again.

    The original archive is not available to SA at source review. The exact
    archive hash and independently reconstructed counts are bound into the
    new Owner plan; the reader rejects false/partial/mismatched receipts.
    """
    path=Path(storage)/R3_OUTER
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<128*1024**2,'R3_R2_OUTER')
    outer=path.read_bytes()
    def members(blob):
        out={}
        with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as t:
            for m in t:
                if m.isdir():continue
                pp=Path(m.name)
                need(m.isfile() and not pp.is_absolute() and '..' not in pp.parts and m.name not in out
                     and m.size<64*1024**2 and sum(map(len,out.values()))+m.size<256*1024**2,'R3_R2_MEMBER')
                out[m.name]=t.extractfile(m).read()
        return out
    first=members(outer);prefix=path.name[:-7]+'/'
    need(first.get(prefix+'outer_status.txt')==b'worker_rc=0\ntee_rc=0\n'
         and bool(first.get(prefix+'console.log')) and prefix+'outer_error.txt' not in first,'R3_R2_OUTER_STATUS')
    inners=[n for n in first if n.startswith('iarl_v1_b3_contact_r2_cpu_check_') and n.endswith('.tar.gz') and '/' not in n]
    need(len(inners)==1,'R3_R2_INNER')
    inner=members(first[inners[0]])
    plans=[n for n in inner if n.startswith('b3_contact_cpu_r2_') and n.endswith('/plan.json')]
    need(len(plans)==1,'R3_R2_PLAN')
    slot=plans[0].split('/')[0];files={n[len(slot)+1:]:v for n,v in inner.items() if n.startswith(slot+'/')}
    plan,report,end=(json.loads(files[k]) for k in ('plan.json','contact_report.json','complete.json'))
    need(slot=='b3_contact_cpu_r2_'+pin(files['plan.json'])['sha256'] and plan['schema']==R2_SCHEMA
         and plan['prior_contact']==R1_DIGEST and plan['model']==tr.CP3_PD_SHA
         and plan['parent']==r1[0]['parent'] and plan['bootstrap']==r1[0]['bootstrap']
         and plan['source']==R3_R2_SOURCE
         and rt.git('rev-parse',plan['source']+':research/active_recovery/stage_b_contact.py')==R3_R2_BLOB
         and end['report']==pin(files['contact_report.json'])
         and report['status']==end['status']=='HOLD_CPU_TRANSFER_CLEARANCE'
         and end['optimizer_updates']==report['optimizer_updates']==report['native_mjx_controls']==report['new_training_steps']==0
         and not report['training_authorized'] and not end['training_authorized']
         and not report['full_recovery'] and not report['curriculum_installed'],'R3_R2_SCOPE')
    expected=dict(main_controls=124,main_substeps=1240,preview_controls=238,preview_substeps=2336,linear_forward=3720)
    need(report['counts']==end['counts']==expected,'R3_R2_COUNTS')
    raw=report['raw']
    expected_raw={'model.json','geometry_abi.json'}|{f'lane{i}_{tag}' for i in DISCOVERY for tag in (
        'online.npz','online_preview.npz','online_linear.npz','online_decisions.json','decision.json')}
    need(set(raw)==expected_raw and len(raw)==22 and all(Path(k).name==k and k in files and pin(files[k])==v for k,v in raw.items()),'R3_R2_RAW')
    def npz(name):
        with np.load(io.BytesIO(files[name]),allow_pickle=False) as z:out={k:z[k] for k in z.files}
        need(all(np.isfinite(x).all() for x in out.values()),'R3_R2_FINITE')
        return out
    aggregate={k:0 for k in expected};zeros=[];parity=0;trajectories={}
    need([row['lane'] for row in report['rows']]==list(DISCOVERY),'R3_R2_LANES')
    for row in report['rows']:
        i=row['lane'];base=f'lane{i}_online'
        trace,preview,linear=(npz(base+x+'.npz') for x in ('','_preview','_linear'))
        decisions=json.loads(files[base+'_decisions.json'])
        c=row['online']['counts'];phase,gate=r2_phase(trace,row['plant'])
        need(phase==row['online']['phase']==row['replicated_phase']==0 and gate==row['online']['gate']
             and row['online']['status']=='HOLD_NATIVE_PREVIEW'
             and row['online']['decision_pin']==pin(files[base+'_decisions.json'])
             and c['main_controls']==len(trace['qpos'])-1
             and c['main_substeps']==len(trace['sub_qpos'])==c['main_controls']*SUBSTEPS
             and c['preview_substeps']==len(preview['qpos'])
             and c['preview_controls']==sum(len(d['previews']) for d in decisions)
             and c['linear_forward']==sum(d['forward_calls'] for d in decisions)
             and np.all(trace['clean']) and np.all(trace['sub_clean']),'R3_R2_TRACE')
        for k in ('qpos','qvel','ctrl','com','loads','foot','gap','foot_gap'):
            h=r1[2][i][1];need(np.array_equal(trace[k][0],h[k][0]) and np.array_equal(trace[k][1],h[k][1]),'R3_R2_ANCHOR_'+k)
        jac=linear['jacobian'];need(jac.ndim==3 and jac.shape[1:]==(230,29),'R3_R2_JAC_ABI')
        zeros.extend([i//4+1,int(t)] for t in linear['control'][np.all(jac==0,axis=(1,2))])
        for d in decisions:
            if d.get('main_preview_exact') is not True:continue
            t=d['control']
            a=trace['sub_control']==t;b=(preview['control']==t)&(preview['attempt']==d['selected_attempt'])
            need(int(a.sum())==int(b.sum())==SUBSTEPS and all(
                 np.array_equal(trace['sub_'+k][a],preview[k][b]) for k in preview if k not in ('control','attempt')),'R3_R2_PARITY_READBACK')
            parity+=1
        trajectories[str(i)]=r3_attribution(trace,row['plant'])
        for k,v in c.items():aggregate[k]+=v
    need(aggregate==expected and parity==124 and zeros==[[3,20],[3,33],[4,11],[4,14],[4,24],[4,46]],'R3_R2_REVIEW_MISMATCH')
    return dict(outer=pin(outer),inner=pin(first[inners[0]]),plan=pin(files['plan.json']),
                report=pin(files['contact_report.json']),source=plan['source'],counts=aggregate,
                zero_jacobian_controls=zeros,main_preview_exact=parity,raw_pins=22,trajectories=trajectories)


def r2_plan(ctx,boot,launcher,r1,*,r3_receipt=None):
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
    if r3_receipt is not None:
        spec.update(schema=R3_SCHEMA,prior_r2=r3_receipt,max_preview=R3_MAX_PREVIEW,
            max_controls=R2_MAX_MAIN+R3_MAX_PREVIEW,max_substeps=(R2_MAX_MAIN+R3_MAX_PREVIEW)*SUBSTEPS,
            max_linear_controls=R3_MAX_LINEAR,max_linear_substeps=R3_MAX_LINEAR_SUBSTEPS,
            max_native_linear_forward=R3_MAX_LINEAR_SUBSTEPS,max_fk_forecasts=0,
            prediction_seconds=[DT],brake_seconds=R3_BRAKE_SECONDS,fd_retry_rad=R3_EPS_RETRY,
            lex_tol=R3_LEX_TOL,response_floor=R3_RESPONSE_FLOOR,
            tie_break='highs_no_presolve_or_certified_hierarchy_incumbent',
            hierarchy=['joint_contact_viability','fixed_live_com_velocity_and_distance','stance_load','maintained_shin_release'],
            scope='CPU-only same-full-state native substep response; no Actor, mapping, training or standing claim')
        spec.pop('max_solver_nfev')
    return spec


def r2_execute(ctx,r1,slot,*,r3_receipt=None):
    plan,pd,_,z,_=ctx;_,oldpd,data=r1
    need(pd==oldpd,'R2_MODEL_ANCESTRY')
    r2_validate_starts(z,data)
    mj,m=load_model(plan,pd);cm=ContactModel(mj,m)
    rows=[];pins={};counts=dict(main_controls=0,main_substeps=0,preview_controls=0,preview_substeps=0,linear_forward=0)
    r3=r3_receipt is not None
    if r3:
        counts.update(linear_controls=0,linear_substeps=0)
        pins['prior_r2.json']=rt.record(slot/'prior_r2.json',r3_receipt)
    pins['model.json']=rt.record(slot/'model.json',pd)
    pins['geometry_abi.json']=rt.record(slot/'geometry_abi.json',dict(ground_ids=cm.ground.tolist(),
        ground_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,int(i)) for i in cm.ground],
        joint_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(1,m.njnt)]))
    def run(i,label,ref=None):
        trace,pre,linear,report=r2_run(cm,run_start(z,i),int(z['initial_plant'][i]),reference_initial=ref,r3=r3)
        for key,val in report['counts'].items():counts[key]+=val
        pcap=R3_MAX_PREVIEW if r3 else R2_MAX_PREVIEW
        need(counts['main_controls']<=R2_MAX_MAIN and counts['preview_controls']<=pcap
             and counts['main_substeps']<=R2_MAX_MAIN*SUBSTEPS and counts['preview_substeps']<=pcap*SUBSTEPS
             and counts['linear_forward']<=(R3_MAX_LINEAR_SUBSTEPS if r3 else R2_MAX_FORWARD),'R2_BUDGET')
        if r3:need(counts['linear_controls']<=R3_MAX_LINEAR and counts['linear_substeps']==counts['linear_forward'],'R3_LINEAR_BUDGET')
        name=f'lane{i}_{label}'
        pins[name+'.npz']=save_npz(slot,name+'.npz',trace)
        if pre:pins[name+'_preview.npz']=save_npz(slot,name+'_preview.npz',r2_trace(pre,[]))
        if linear:pins[name+'_linear.npz']=save_npz(slot,name+'_linear.npz',{k:np.asarray([r[k] for r in linear]) for k in linear[0]})
        if r3:
            report['attribution']=r3_attribution(trace,int(z['initial_plant'][i]))
            if label=='online':
                previous=r3_receipt['trajectories'][str(i)]
                n=min(len(previous['fixed_recession_m']),len(trace['qpos']))
                report['r2_equal_time']=dict(control=n-1,
                    fixed_recession_delta_m=report['attribution']['fixed_recession_m'][n-1]-previous['fixed_recession_m'][n-1],
                    live_recession_delta_m=report['attribution']['live_recession_m'][n-1]-previous['live_recession_m'][n-1])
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
        print('CONTACT_R3_LANE' if r3 else 'CONTACT_R2_LANE',i,a['status'],'phase',a['phase'],'replicated',row['replicated_phase'],flush=True)
    replicated={r['pose'] for r in rows if r['replicated_phase']==2}
    status='REVIEW_CPU_TRANSFER_CLEARANCE' if {2,4}<=replicated and bool(replicated&{1,3}) else 'HOLD_CPU_TRANSFER_CLEARANCE'
    result=dict(status=status,rows=rows,raw=pins,counts=counts,training_authorized=False,
        optimizer_updates=0,new_training_steps=0,native_mjx_controls=0,full_recovery=False,
        curriculum_installed=False,scope='CPU contact transfer/clearance only, no policy or standing proof')
    receipt=rt.record(slot/'contact_report.json',result)
    rt.record(slot/'complete.json',dict(status=status,report=receipt,counts=counts,optimizer_updates=0,training_authorized=False))
    print(('B3_CONTACT_R3_STATUS=' if r3 else 'B3_CONTACT_R2_STATUS=')+status+' ZERO_SGD',flush=True)


def r2_main(argv):
    r3=bool(argv and argv[0] in ('--plan-r3','--check-r3'))
    rev='r3' if r3 else 'r2';tag=rev.upper()
    need(argv==['--plan-'+rev] or (len(argv)==2 and argv[0]=='--check-'+rev and len(argv[1])==64),'R2_CLI')
    need(Path.cwd()==rt.ROOT and rt.git('branch','--show-current')==rt.BRANCH and
         rt.git('rev-parse','HEAD')==rt.git('rev-parse','refs/remotes/origin/'+rt.BRANCH) and
         not rt.git('status','--porcelain','--untracked-files=no'),'R2_SOURCE')
    boot=bootstrap();ctx=context(rt.STORAGE);r1=r2_read_r1(rt.STORAGE)
    need(ctx[1]==r1[1],'R2_MODEL_ANCESTRY');r2_validate_starts(ctx[3],r1[2])
    receipt=r3_read_r2(rt.STORAGE,r1) if r3 else None
    spec=r2_plan(ctx,boot,os.environ.get('IARL_CONTACT_LAUNCHER_SHA256',''),r1,r3_receipt=receipt)
    raw=rt.canonical(spec);key=hashlib.sha256(raw).hexdigest()
    if argv==['--plan-'+rev]:
        print('B3_CONTACT_'+tag+'_PLAN='+raw.decode().strip(),flush=True)
        print('B3_CONTACT_'+tag+'_PLAN_SHA256='+key,flush=True);return
    need(argv[1]==key,'R2_PLAN_DRIFT')
    need(shutil.disk_usage(rt.STORAGE).free>=2*1024**3,'R2_DISK_RESERVE')
    slot=rt.STORAGE/('b3_contact_cpu_'+rev+'_'+key);slot.mkdir(mode=0o700)
    rt.write(slot/'plan.json',raw);print('B3_CONTACT_'+tag+'_SLOT='+str(slot),flush=True)
    r2_execute(ctx,r1,slot,r3_receipt=receipt)


# R4: retained-prefix continuation; diagnostic gates only, no production changes.
R4_SCHEMA='B3_CONTACT_CPU_R4'
R4_OUTER='iarl_v1_b3_contact_r3_outer_check_aXJEzVeb.tar.gz'
R4_OUTER_SHA='039f02624d753365f90e53a11e99f8bc2a37df525df48788c393a11d005bb183'
R4_SOURCE='8b2d5374dd4c5464a9993ca4352569a0bcf8a4e7'
R4_PREFIX={0:1,4:12,8:15,12:12}
R4_HORIZON=135
R4_POINT_SLIP=.05 # m/s, prospective diagnostic, not physical certification
R4_CENTER_CAP=.010 # only pose 3, old 5mm gate retained as shadow
R4_MAX_MAIN=R4_HORIZON+sum(R4_PREFIX[i]+45 for i in (0,8,12))
R4_MAX_PREVIEW=3*R4_MAX_MAIN
R4_MAX_LINEAR=60*R4_MAX_MAIN


def r4_contact_kinematics(cm,d):
    """Actual ground contact point kinematics, normal-force-weighted CoP proxy.
    Contact position is current world-space point; J(q) qdot is rigid body
    point velocity, not geom-center velocity. No extra forward/step.
    """
    slip=np.zeros(2);force=np.zeros(2);cop=np.zeros((2,2));n=np.zeros(2,int)
    jac=np.zeros((3,cm.m.nv));jr=np.zeros_like(jac)
    for i in range(d.ncon):
        c=d.contact[i];a,b=int(c.geom1),int(c.geom2)
        if c.efc_address<0 or cm.floor not in (a,b):continue
        g=b if a==cm.floor else a
        match=np.flatnonzero(cm.feet==g)
        if not len(match):continue
        k=int(match[0]);w=np.zeros(6);cm.mj.mj_contactForce(cm.m,d,i,w)
        if w[0]<=1e-6:continue
        # Plane is horizontal, stationary. Tangential world XY velocity.
        cm.mj.mj_jac(cm.m,d,jac,jr,c.pos,int(cm.m.geom_bodyid[g]))
        v=jac@d.qvel
        slip[k]=max(slip[k],np.linalg.norm(v[:2]))
        force[k]+=w[0];cop[k]+=w[0]*c.pos[:2];n[k]+=1
    cop=np.divide(cop,force[:,None],out=np.zeros_like(cop),where=force[:,None]>0)
    return dict(point_slip_mps=slip,foot_contact_count=n,foot_cop_xy=cop,
                foot_rot=d.geom_xmat[cm.feet].reshape(2,3,3).copy(),
                shin_rot=d.geom_xmat[cm.shins].reshape(2,3,3).copy(),
                pelvis_up=float(1-2*(d.qpos[4]**2+d.qpos[5]**2)))


def r4_safe(row,origin,p,cfg):
    # Never waive joint/force/penetration/forbidden/friction/instant support.
    if not row['clean'] or row['loads'][:4].sum()<GATES['support_bw']:return False
    drift=np.linalg.norm(row['foot'][p,:2]-origin['foot'][p,:2])
    if drift<=GATES['stance_slip_m']:return True
    return bool(drift<=cfg['center_cap'] and row['loads'][p]>=GATES['foot_bw']
                and row['foot_contact_count'][p]>0 and row['point_slip_mps'][p]<=R4_POINT_SLIP)


def r4_phase(trace,p,cfg):
    """Ordered, live phase tracking with independently retained legacy gates."""
    f=1-p;load=trace['loads'];gap=trace['gap'];q=trace['qpos'];v=trace['qvel']
    clean=np.logical_and.accumulate(trace['clean'])
    fixed=np.linalg.norm(trace['com'][:,:2]-trace['foot'][0,p,:2],axis=1)
    live=np.linalg.norm(trace['com'][:,:2]-trace['foot'][:,p,:2],axis=1)
    shift=clean&(fixed[0]-fixed>=GATES['transfer_m'])&(live[0]-live>=GATES['transfer_m'])&(
        load[:,p]-load[0,p]>=GATES['transfer_bw'])&(load[0,2+f]-load[:,2+f]>=GATES['transfer_bw'])
    a=first_dwell(shift,3)
    # Permit shin release while already accepting load on the free FOOT.
    # This is a new phase witness, not a rewrite of historical R3 clearance.
    release=clean&(gap[:,f]>.001)&(load[:,2+f]<=.01)&(load[:,p]>=.10)&(
        (load[:,p]-load[0,p]>=.02)|(load[:,f]>=.10))&(fixed[0]-fixed>=.001)&(live[0]-live>=.001)
    b=None if a is None else first_dwell(release,3,a+1)
    bilateral=clean&(np.min(load[:,:2],axis=1)>=.10)&(np.sum(load[:,2:4],axis=1)<=.01)&(np.min(gap,axis=1)>.001)
    c=None if b is None else first_dwell(bilateral,10,b+1)
    # Geometric proximity to the actual CP3 training guide; not policy basin proof.
    error=np.linalg.norm(q[:,7:22]-cfg['guide'][7:22],axis=1)/np.sqrt(15)
    stable=bilateral&(abs(q[:,2]-cfg['guide'][2])<=.04)&(error<=.20)&(
        trace['pelvis_up']>=.90)&(np.linalg.norm(v[:,:3],axis=1)<=.10)&(np.linalg.norm(v[:,3:6],axis=1)<=.50)
    if 'sub_loads' in trace:
        sc=trace['sub_control'];sl=trace['sub_loads'];sg=trace['sub_gap']
        sb=(np.min(sl[:,:2],axis=1)>=.10)&(np.sum(sl[:,2:4],axis=1)<=.01)&(np.min(sg,axis=1)>.001)&trace['sub_clean']
        # Stable bilateral witness requires the actual 2 ms samples, not
        # endpoints alone. Transfer/release remain ordered control samples.
        for t in range(1,len(q)):
            mask=sc==t
            if mask.sum()!=SUBSTEPS or not np.all(sb[mask]):
                bilateral[t]=False;stable[t]=False
        c=None if b is None else first_dwell(bilateral,10,b+1)
    d=None if c is None else first_dwell(stable,10,c+1)
    phase=0 if a is None else 1 if b is None else 2
    if c is not None and np.all(bilateral[-10:]):phase=3
    if d is not None and np.all(stable[-10:]):phase=4
    old=r2_phase(trace,p)[1]
    return phase,dict(transfer_control=a,release_control=b,bilateral_control=c,near_crouch_control=d,
        guide_height_m=float(cfg['guide'][2]),final_height_m=float(q[-1,2]),final_joint_rms_rad=float(error[-1]),
        legacy_gate=old,legacy_clean_substeps=int(np.sum(trace.get('sub_legacy_clean',[]))),
        peak_point_slip_mps=float(np.max(trace.get('sub_point_slip_mps',trace['point_slip_mps'])[:,p])),
        final_support_bw=float(load[-1,:4].sum()),passed=bool(phase==4 and clean[-1]))


def r4_read_r3(storage):
    """Exact independently audited corrected R3 archive; no extraction/retry."""
    path=Path(storage)/R4_OUTER
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<128*1024**2,'R4_R3_OUTER')
    blob=path.read_bytes();need(pin(blob)['sha256']==R4_OUTER_SHA,'R4_R3_OUTER_PIN')
    def read(raw):
        out={}
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
            for m in t:
                if m.isdir():continue
                pp=Path(m.name)
                need(m.isfile() and not pp.is_absolute() and '..' not in pp.parts and m.name not in out
                     and m.size<64*1024**2,'R4_MEMBER')
                out[m.name]=t.extractfile(m).read()
        return out
    outer=read(blob)
    need(outer[path.name[:-7]+'/outer_status.txt']==b'worker_rc=0\ntee_rc=0\n','R4_R3_EXIT')
    inners=[k for k in outer if k.endswith('.tar.gz') and '/' not in k]
    need(len(inners)==1,'R4_R3_INNER')
    inner=read(outer[inners[0]])
    slots=[k.split('/')[0] for k in inner if k.startswith('b3_contact_cpu_r3_') and k.endswith('/plan.json')]
    need(len(slots)==1,'R4_R3_SLOT')
    files={k[len(slots[0])+1:]:v for k,v in inner.items() if k.startswith(slots[0]+'/')}
    plan,report,end=(json.loads(files[k]) for k in ('plan.json','contact_report.json','complete.json'))
    need(plan['source']==R4_SOURCE and plan['schema']==R3_SCHEMA and plan['model']==tr.CP3_PD_SHA
         and pin(files['plan.json'])['sha256']=='1ae1d2469cee773b5ad170fdefa8b4d0780eea2bcedf54cb2ea8ca244fef79ec'
         and end['report']==pin(files['contact_report.json']) and report['counts']==end['counts']
         and report['status']==end['status']=='HOLD_CPU_TRANSFER_CLEARANCE'
         and report['optimizer_updates']==report['native_mjx_controls']==report['new_training_steps']==0
         and not report['training_authorized'],'R4_R3_SCOPE')
    need(len(report['raw'])==47 and all(pin(files[k])==v for k,v in report['raw'].items()),'R4_R3_RAW')
    traces={}
    for k in report['raw']:
        if k.endswith('.npz'):
            with np.load(io.BytesIO(files[k]),allow_pickle=False) as z:
                result={i:z[i] for i in z.files}
            need(all(np.isfinite(x).all() for x in result.values()),'R4_R3_FINITE')
            for lane in DISCOVERY:
                if k==f'lane{lane}_online.npz':traces[lane]=result
    need(set(traces)==set(DISCOVERY) and [len(traces[i]['qpos'])-1 for i in DISCOVERY]==[7,12,15,14]
         and all(np.all(x['sub_clean']) for x in traces.values()),'R4_R3_PREFIX')
    return dict(outer=pin(blob),plan=pin(files['plan.json']),report=pin(files['contact_report.json']),
                model=json.loads(files['model.json']),bootstrap=plan['bootstrap'],parent=plan['parent'],
                source_pins=plan['source_pins']),traces


# Two independently settled diagnostic poses (one per stance side); no
# modification of the historical reset bank or production environment.
R42_SCHEMA='B3_CONTACT_CPU_R4_R2'
R42_SOURCE='3d994f7db33e0f01046032f02efb44452f920491'
R42_FAILED_OUTER='iarl_v1_b3_contact_r4_outer_check_vXqswE3D.tar.gz'
R42_FAILED_SHA='e5769fa3f8d67dec81923c81daead51b97b2954d3bc8ce7e0249e62f26269a05'
R42_NATURAL_ATTEMPTS=3
R42_SETTLE_CONTROLS=40
R42_MAX_SETTLE=2*R42_NATURAL_ATTEMPTS*R42_SETTLE_CONTROLS
R42_NATURAL_HORIZON=135
R42_MAX_MAIN=R4_MAX_MAIN+2*R42_NATURAL_HORIZON
R42_MAX_PREVIEW=3*R42_MAX_MAIN
R42_MAX_LINEAR=60*R42_MAX_MAIN


def r42_natural_admission(row,g,p):
    f=1-p;q=row['qpos'];v=row['qvel'];loads=row['loads']
    return dict(
        physical=bool(row['clean'] and .85<=loads[:4].sum()<=1.15 and loads[p]>=.25 and
            loads[2+f]>=.10 and loads[f]<.10 and loads[2+p]<=.01),
        posture=bool(.30<=q[2]<=.53 and row['pelvis_up']>=.90 and row['foot_rot'][p,2,2]>=.95),
        no_split=bool(np.max(abs(q[7+np.array([1,2,7,8])]))<=.45 and .25<=g['step_m']<=.70 and
            .08<=g['width_m']<=.40),
        rear_shin=bool(g['rear_shin_vertical']<=.30 and -.003<=row['foot_gap'][f]<=.10 and
            1.15<=q[7+6*f+3]<=2.10),
        quiet=bool(np.linalg.norm(v[:3])<=.10 and np.linalg.norm(v[3:6])<=.30 and np.max(abs(v[6:]))<=.50))


def r42_natural_starts(cm,slot,pins):
    """Existing FK+inverse-static seed fit, then native contact settling.
    Save rejected seed summaries and all actual settling rows. Never inject a
    generated pose into a running recovery or modify the old reset bank.
    """
    out={};reports=[];settle_controls=0
    cm.r4={'center_cap':GATES['stance_slip_m']}
    for p in (0,1):
        rng=np.random.default_rng(26121970+p)
        for attempt in range(R42_NATURAL_ATTEMPTS):
            label=f'natural_{p}_{attempt}'
            q=cm.m.keyframe('knees_bent').qpos.copy()
            q[cm.m.joint('waist_pitch_joint').qposadr[0]]+=.12
            for side in ('left','right'):
                q[cm.m.joint(side+'_shoulder_pitch_joint').qposadr[0]]-=.50
            d=cm.data(q);row=dict(plant=p,attempt=attempt,accepted=False,settle_controls=0)
            try:
                row['fk']=tr.b3_balanced_bridge_seed(cm.mj,cm.m,d,q,cm.lo,cm.hi,cm.feet,cm.shins,p,rng,natural=True)
                # Contact-plane projection is seed geometry ONLY, before
                # inverse-static fit and actual settling.
                d.qpos[2]+=.002-min(cm.gap(d,cm.feet)[p],cm.gap(d,cm.shins)[1-p])
                row['static']=tr.b3_static_bridge_seed(cm.mj,cm.m,d,cm.lo,cm.hi,cm.feet,cm.shins,p,
                    (cm.gear,cm.gain,cm.bias),natural=True)
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                row['reason']='SEED_FIT_REJECT:'+str(exc);reports.append(row);continue
            start=r2_readback(cm,d);start['legacy_clean']=r2_safe(start,start,p)
            controls=[start];subs=[];checks=[]
            anchor=d.ctrl.copy()
            for t in range(R42_SETTLE_CONTROLS):
                # At most 5mm per control during settling; total drift
                # independently limited to 20mm before candidate admission.
                if not controls[-1]['clean']:break
                real=r2_interval(cm,d,anchor,controls[-1],p)
                settle_controls+=1;row['settle_controls']+=1
                subs.extend(dict(r,control=t+1) for r in real)
                controls.append({k:real[-1][k] for k in start})
                g=tr.b3_natural_bridge_geometry(cm.m,d,cm.feet,cm.shins,p)
                checks.append(r42_natural_admission(controls[-1],g,p))
                if len(real)!=SUBSTEPS or not all(r['clean'] for r in real):break
            trace=r2_trace(controls,subs);row['geometry']=tr.b3_natural_bridge_geometry(cm.m,d,cm.feet,cm.shins,p)
            row['checks']=checks[-1] if checks else r42_natural_admission(start,row['geometry'],p)
            row['max_stance_drift_m']=float(max(np.linalg.norm(r['foot'][p,:2]-start['foot'][p,:2]) for r in [start]+subs))
            row['min_joint_margin_rad']=float(min(np.min(controls[-1]['joint_margin_low']),np.min(controls[-1]['joint_margin_high'])))
            row['accepted']=bool(row['settle_controls']==R42_SETTLE_CONTROLS and len(subs)==R42_SETTLE_CONTROLS*SUBSTEPS
                and all(r['clean'] for r in subs) and len(checks)>=10 and all(all(c.values()) for c in checks[-10:])
                and row['max_stance_drift_m']<=.02 and row['min_joint_margin_rad']>=.05)
            if row['accepted']:
                sig,x=r2_snapshot(cm,d)
                trace['settled_state']=x;trace['settled_signature']=np.asarray(sig)
                out[16+p]=d
            pins[label+'.npz']=save_npz(slot,label+'.npz',trace)
            row['trace']=label+'.npz';reports.append(row)
            print('B3_CONTACT_R42_NATURAL',p,attempt,row['accepted'],row['checks'],flush=True)
            if row['accepted']:break
    need(settle_controls<=R42_MAX_SETTLE,'R42_SETTLE_BUDGET')
    return out,reports,settle_controls


# R5: four original poses only, early matched forks from actual R4-R2 run.
R5_SCHEMA='B3_CONTACT_CPU_R5'
R5_SOURCE='09235d9a6e0535943aa0627c11be7e2f09ba6aad'
R5_OUTER='iarl_v1_b3_contact_r4_r2_outer_check_lSgFhY01.tar.gz'
R5_OUTER_SHA='ecf16ede3ac9963fb02c8cd419960c0e4a213815e029250b8c86a461daca0aa5'
R5_PLAN_SHA='4eca2c4dcf16ffb3239d3ad08f036210997c039960c48e588390affa4f76c024'
R5_PREFIX={0:1,4:12,8:7,12:8}
R5_HORIZONS={i:135 for i in DISCOVERY}
R5_MAX_MAIN=sum(R5_HORIZONS.values())


def r5_read_r42(storage,*,touchdown=False):
    """Verify completed R4-R2, but do not admit or simulate natural starts."""
    path=Path(storage)/R5_OUTER
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<128*1024**2,'R5_R42_OUTER')
    blob=path.read_bytes();need(pin(blob)['sha256']==R5_OUTER_SHA,'R5_R42_OUTER_PIN')
    def members(raw):
        out={};size=0
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
            for m in t:
                if m.isdir():continue
                pp=Path(m.name);size+=m.size
                need(m.isfile() and not pp.is_absolute() and '..' not in pp.parts and m.name not in out
                     and m.size<64*1024**2 and size<256*1024**2,'R5_MEMBER')
                out[m.name]=t.extractfile(m).read()
        return out
    outer=members(blob)
    need(outer.get(path.name[:-7]+'/outer_status.txt')==b'worker_rc=0\ntee_rc=0\n','R5_R42_EXIT')
    inner=[k for k in outer if k.endswith('.tar.gz') and '/' not in k]
    need(len(inner)==1,'R5_R42_INNER')
    files=members(outer[inner[0]])
    slot='b3_contact_cpu_r4_r2_'+R5_PLAN_SHA
    files={k[len(slot)+1:]:v for k,v in files.items() if k.startswith(slot+'/')}
    plan,report,end=(json.loads(files[k]) for k in ('plan.json','contact_report.json','complete.json'))
    need(pin(files['plan.json'])['sha256']==R5_PLAN_SHA and plan['schema']==R42_SCHEMA and plan['source']==R5_SOURCE
         and plan['model']==tr.CP3_PD_SHA and plan['prior_r3']['outer']['sha256']==R4_OUTER_SHA
         and end['report']==pin(files['contact_report.json']) and report['counts']==end['counts']
         and report['status']==end['status']=='HOLD_CPU_CONTINUATION'
         and report['natural_admitted_lanes']==[] and report['natural_settle_controls']==200
         and report['optimizer_updates']==report['native_mjx_controls']==report['new_training_steps']==end['optimizer_updates']==0
         and not report['training_authorized'] and not end['training_authorized']
         and not report['full_recovery'] and not report['curriculum_installed'],'R5_R42_SCOPE')
    need(len(report['raw'])==25 and all(Path(k).name==k and k in files and pin(files[k])==v for k,v in report['raw'].items()),'R5_R42_RAW')
    traces={}
    for k in report['raw']:
        if not k.endswith('.npz'):continue
        with np.load(io.BytesIO(files[k]),allow_pickle=False) as z:result={i:z[i] for i in z.files}
        need(all(np.isfinite(x).all() for x in result.values()),'R5_R42_FINITE')
        for lane in DISCOVERY:
            if k==f'lane{lane}_online.npz':traces[lane]=result
    need(set(traces)==set(DISCOVERY) and [len(traces[i]['qpos'])-1 for i in DISCOVERY]==[11,21,15,14]
         and all(np.all(x['sub_clean']) for x in traces.values()),'R5_R42_TRACE')
    exact=0
    for row in report['rows']:
        lane=row['lane'];name=f'lane{lane}_online';dec=json.loads(files[name+'_decisions.json'])
        need(row['decision_pin']==pin(files[name+'_decisions.json']) and row['status']=='HOLD_NATIVE_PREVIEW'
             and sum(d.get('main_preview_exact',False) for d in dec)==len(traces[lane]['qpos'])-1
             and sum(d.get('retained_prefix_exact',False) for d in dec)==R4_PREFIX[lane],'R5_R42_DECISIONS')
        exact+=sum(d.get('main_preview_exact',False) for d in dec)
    need(exact==61 and set(r['lane'] for r in report['rows'])==set(DISCOVERY),'R5_R42_PARITY')
    receipt=dict(outer=pin(blob),plan=pin(files['plan.json']),report=pin(files['contact_report.json']),
                model=json.loads(files['model.json']),bootstrap=plan['bootstrap'],parent=plan['parent'],
                source_pins=plan['source_pins'],counts=report['counts'])
    if not touchdown:return receipt,traces
    name='lane12_online'
    with np.load(io.BytesIO(files[name+'_preview.npz']),allow_pickle=False) as z:
        preview={k:z[k] for k in z.files}
    old=traces[12];decision=json.loads(files[name+'_decisions.json'])
    need(all(np.isfinite(v).all() for v in preview.values()) and
         int(old['fork_control'])==12 and old['fork_state'].shape==(357,) and
         decision[13]['control']==14 and decision[13]['selected_attempt']==1 and
         decision[14]['control']==15 and not any(x['passed'] for x in decision[14]['previews']),
         'R43_RETAINED_SCOPE')
    trials={}
    for a in (1,0,2): # original full action first: reproduction control
        mask=(preview['control']==14)&(preview['attempt']==a)
        need(mask.sum()==SUBSTEPS and np.all(preview['clean'][mask]) and
             decision[13]['previews'][a]['passed'],'R43_RETAINED_CANDIDATE')
        data={k:v[mask] for k,v in preview.items() if k not in ('control','attempt')}
        u=data['ctrl'][0]
        need(u.shape==(29,) and np.all(data['ctrl']==u),'R43_TARGET_ABI')
        trials[a]=dict(attempt=a,preview=data)
    prev=old['ctrl'][13];full=trials[1]['preview']['ctrl'][0]
    need(np.array_equal(full,old['ctrl'][14]) and
         np.array_equal(trials[0]['preview']['ctrl'][0],prev) and
         np.array_equal(trials[2]['preview']['ctrl'][0],prev+.5*(full-prev)),
         'R43_ACTION_IDENTITY')
    # The historical failed physical preview is also a same-controller
    # negative control. Refuse alternative trials if it no longer reproduces.
    failed=preview['control']==15
    need(failed.any() and not np.all(preview['clean'][failed]),'R43_RETAINED_FAILURE')
    trials[1]['failed_preview']={k:v[failed] for k,v in preview.items()}
    return receipt,traces,trials


# Same-state native one-action continuations, not a new controller or a PPO
# admission. Forty controls after the 13-control common prefix (0.8 s).
R43_SCHEMA='B3_CONTACT_CPU_R4_R3'
R43_PREFIX=13
R43_HORIZON=53
R43_ARMS=(1,0,2)
R43_MAX_MAIN=R43_HORIZON*len(R43_ARMS)


def r4_main(argv):
    r5=argv[0] in ('--plan-r5','--check-r5')
    r43=argv[0] in ('--plan-r4-r3','--check-r4-r3')
    r42=argv[0] in ('--plan-r4-r2','--check-r4-r2')
    rev='r4-r3' if r43 else 'r5' if r5 else 'r4-r2' if r42 else 'r4'
    tag='R4_R3' if r43 else 'R5' if r5 else 'R4_R2' if r42 else 'R4'
    need(argv==['--plan-'+rev] or (len(argv)==2 and argv[0]=='--check-'+rev and len(argv[1])==64),'R4_CLI')
    need(Path.cwd()==rt.ROOT and rt.git('branch','--show-current')==rt.BRANCH and
         rt.git('rev-parse','HEAD')==rt.git('rev-parse','refs/remotes/origin/'+rt.BRANCH) and
         not rt.git('status','--porcelain','--untracked-files=no'),'R4_SOURCE')
    boot=bootstrap();ctx=context(rt.STORAGE);prior,traces=r4_read_r3(rt.STORAGE)
    plan,pd,_,z,bank=ctx
    spec=make_plan(ctx,boot,os.environ.get('IARL_CONTACT_LAUNCHER_SHA256',''))
    need(pd==prior['model'] and boot==prior['bootstrap'] and spec['parent']==prior['parent']
         and all(spec['source_pins'][k]==v for k,v in prior['source_pins'].items()
             if k!='research/active_recovery/stage_b_contact.py' and not ((r42 or r5 or r43) and k=='research/active_recovery/terrain_recovery.py')),'R4_FROZEN_ANCESTRY')
    if r42:
        need(rt.git('rev-parse',R42_SOURCE+':research/active_recovery/terrain_recovery.py')=='f3bd82ea6ef24701709e6464bc83ca20c9a890fc','R42_GENERATOR_BASE')
    spec.update(schema=R4_SCHEMA,prior_r3=prior,retained_prefix=R4_PREFIX,
         controls=R4_HORIZON,max_main=R4_MAX_MAIN,max_preview=R4_MAX_PREVIEW,
         max_linear_controls=R4_MAX_LINEAR,max_linear_substeps=R4_MAX_LINEAR*SUBSTEPS,
         max_controls=R4_MAX_MAIN+R4_MAX_PREVIEW,max_substeps=(R4_MAX_MAIN+R4_MAX_PREVIEW)*SUBSTEPS,
         diagnostic_center_cap_m=R4_CENTER_CAP,diagnostic_point_slip_mps=R4_POINT_SLIP,
         pose1_brake_seconds=.08,scope='CPU only retained prefix then closed loop landing/near-crouch geometry; no Actor or training')
    if r42:
        spec.update(schema=R42_SCHEMA,failed_r4_outer_sha256=R42_FAILED_SHA,natural_seed=26121970,
             natural_attempts_per_side=R42_NATURAL_ATTEMPTS,natural_settle_controls=R42_SETTLE_CONTROLS,
             max_settle_controls=R42_MAX_SETTLE,max_main=R42_MAX_MAIN,max_preview=R42_MAX_PREVIEW,
             max_linear_controls=R42_MAX_LINEAR,max_linear_substeps=R42_MAX_LINEAR*SUBSTEPS,
             max_controls=R42_MAX_MAIN+R42_MAX_PREVIEW+R42_MAX_SETTLE,
             max_substeps=(R42_MAX_MAIN+R42_MAX_PREVIEW+R42_MAX_SETTLE)*SUBSTEPS,
             natural_scope='separate diagnostic starts only; frozen original bank; native settled full state',
             solver_retry='explicit primal/dual 1e-9 and presolve=False; original per-row cert; lane HOLD if uncertified')
    trials={}
    if r5 or r43:
        if r43:prior42,retained42,trials=r5_read_r42(rt.STORAGE,touchdown=True)
        else:prior42,retained42=r5_read_r42(rt.STORAGE)
        need(pd==prior42['model'] and boot==prior42['bootstrap'] and spec['parent']==prior42['parent']
             and all(spec['source_pins'][k]==v for k,v in prior42['source_pins'].items()
                     if k!='research/active_recovery/stage_b_contact.py'),'R5_FROZEN_R42_ANCESTRY')
        # Match the full historical R3 prefixes before using earlier R42 forks.
        for lane in DISCOVERY:
            for k,v in traces[lane].items():
                if k not in retained42[lane] or k=='sub_control':continue
                n=R4_PREFIX[lane]*SUBSTEPS if k.startswith('sub_') else R4_PREFIX[lane]+1
                need(np.array_equal(v[:n],retained42[lane][k][:n]),'R5_R42_PRIOR_PARITY_'+k)
        traces=retained42
    if r43:
        spec.update(schema=R43_SCHEMA,prior_r42=prior42,retained_prefix={12:R43_PREFIX},
            discovery=[12],repeat=[],controls=R43_HORIZON,
            archived_fork_control=12,intervention_control=14,arms=list(R43_ARMS),
            horizon=R43_HORIZON,max_main=R43_MAX_MAIN,max_preview=3*R43_MAX_MAIN,
            max_linear_controls=60*R43_MAX_MAIN,max_linear_substeps=60*R43_MAX_MAIN*SUBSTEPS,
            max_controls=4*R43_MAX_MAIN,max_substeps=4*R43_MAX_MAIN*SUBSTEPS,
            natural_scope='deferred; lane12 only; unchanged R4-R2 after one archived action',
            action_pins={str(a):pin(trials[a]['preview']['ctrl'][0].tobytes()) for a in R43_ARMS},
            scope='CPU native matched touchdown continuation; no new objective, gate, pose or policy')
    if r5:
        spec.update(schema=R5_SCHEMA,prior_r42=prior42,retained_prefix=R5_PREFIX,horizons=R5_HORIZONS,
            max_main=R5_MAX_MAIN,max_preview=3*R5_MAX_MAIN,max_linear_controls=60*R5_MAX_MAIN,
            max_linear_substeps=60*R5_MAX_MAIN*SUBSTEPS,max_controls=4*R5_MAX_MAIN,
            max_substeps=4*R5_MAX_MAIN*SUBSTEPS,natural_scope='deferred; four original poses only',
            support_objective=dict(stance_bw=.55,stance_min_after_peer_bw=.30,feet_bw=.70,
                stance_shin_clearance_m=.002,shin_load_bw=.01,descent_touch_mps=.06,
                descent_max_mps=.55,descent_decel_mps2=.8,descent_brake_distance_m=.020),
            scope='old-pose native matched continuation; soft support viability and early descent braking; unchanged hard gates; ZERO SGD')
    # Preflight the precise retained initial-sample ABI in both plan and
    # check. Never index fork_state, fork_control or fork_state_signature.
    reference_starts={}
    for lane in DISCOVERY:
        old=traces[lane]
        need('qpos' in old and old['qpos'].ndim==2 and len(old['qpos'])>0,'R4_REFERENCE_QPOS')
        n=len(old['qpos'])
        for k in R2_START_FIELDS:
            need(k in old and old[k].ndim>=1 and len(old[k])==n,'R4_REFERENCE_FIELD_'+k)
        reference_starts[lane]={k:old[k][0] for k in R2_START_FIELDS}
    if r5 or r43:spec['reference_initial_fields']=list(R2_START_FIELDS)
    raw=rt.canonical(spec);key=hashlib.sha256(raw).hexdigest()
    if argv==['--plan-'+rev]:
        print('B3_CONTACT_'+tag+'_PLAN='+raw.decode().strip(),flush=True)
        print('B3_CONTACT_'+tag+'_PLAN_SHA256='+key,flush=True);return
    need(argv[1]==key,'R4_PLAN_DRIFT')
    need(shutil.disk_usage(rt.STORAGE).free>=2*1024**3,'R4_DISK_RESERVE')
    slot=rt.STORAGE/('b3_contact_cpu_'+rev.replace('-','_')+'_'+key);slot.mkdir(mode=0o700)
    rt.write(slot/'plan.json',raw)
    mj,m=load_model(plan,pd);cm=ContactModel(mj,m)
    pins={'model.json':rt.record(slot/'model.json',pd),
          'geometry_abi.json':rt.record(slot/'geometry_abi.json',dict(
              ground_ids=cm.ground.tolist(),ground_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,int(k)) for k in cm.ground],
              joint_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,j) for j in range(1,m.njnt)]))}
    counts=dict(main_controls=0,main_substeps=0,preview_controls=0,preview_substeps=0,
                linear_forward=0,linear_controls=0,linear_substeps=0)
    rows=[];natural={};settle_reports=[];settle_controls=0
    if r42:
        natural,settle_reports,settle_controls=r42_natural_starts(cm,slot,pins)
        pins['natural_seed_report.json']=rt.record(slot/'natural_seed_report.json',dict(rows=settle_reports,
            settle_controls=settle_controls,accepted_lanes=sorted(natural)))
    # Preserve pose2 continuation; then independently admitted new starts;
    # other original retained poses remain matched diagnostics.
    common_fork=None
    worklist=[(12,a) for a in R43_ARMS] if r43 else [(i,None) for i in (4,*sorted(natural),8,12,0)]
    for i,arm in worklist:
        fresh=i in natural;d=natural.get(i)
        if fresh:
            p=i-16;state=tuple(x.copy() for x in (d.qpos,d.qvel,d.ctrl));old=None
        else:
            p=int(z['initial_plant'][i]);state=run_start(z,i);old=traces[i]
            need(all(np.array_equal(state[j],old[k][0]) for j,k in enumerate(('qpos','qvel','ctrl'))),'R4_START')
        f=1-p;prefix=R43_PREFIX if r43 else 0 if fresh else (R5_PREFIX if r5 else R4_PREFIX)[i]
        # Use original R1 same-side CP3 geometry guide convention.
        guide_idx=min(range(8,12) if p==0 else range(12,16),key=lambda j:np.linalg.norm(bank[j,7:22]-state[0][7:22]))
        guide=bank[guide_idx];fkdata=cm.data(state[0]);start=cm.fk(fkdata,state[0]);g=cm.fk(fkdata,guide)
        landing=start['foot'][p,:2]+yaw_frame(start['rot'][p])@yaw_frame(g['rot'][p]).T@(g['foot'][f,:2]-g['foot'][p,:2])
        cm.r4=dict(prefix=prefix,horizon=R43_HORIZON if r43 else R5_HORIZONS[i] if r5 else R42_NATURAL_HORIZON if fresh else R4_HORIZON if i==4 else prefix+45,guide=guide,r5=r5,
                   landing_xy=landing,center_cap=R4_CENTER_CAP if i==8 else GATES['stance_slip_m'],
                   brake_seconds=.08 if i==0 else R3_BRAKE_SECONDS)
        if r43:cm.r4['r43_trial']=trials[arm]
        trace,pre,linear,run=r2_run(cm,state,p,r3=True,retained=old,initial_data=d,
            reference_initial=None if fresh else reference_starts[i])
        name=f'lane{i}_arm{arm}_online' if r43 else f'lane{i}_online'
        pins[name+'.npz']=save_npz(slot,name+'.npz',trace)
        if pre:pins[name+'_preview.npz']=save_npz(slot,name+'_preview.npz',r2_trace(pre,[]))
        if linear:pins[name+'_linear.npz']=save_npz(slot,name+'_linear.npz',{k:np.asarray([r[k] for r in linear]) for k in linear[0]})
        decisions=run.pop('decisions');pins[name+'_decisions.json']=rt.record(slot/(name+'_decisions.json'),decisions)
        need(sum(d.get('retained_prefix_exact',False) for d in decisions)==prefix,'R4_PREFIX_INCOMPLETE')
        for k,v in run['counts'].items():counts[k]+=v
        cap=R43_MAX_MAIN if r43 else R5_MAX_MAIN if r5 else R42_MAX_MAIN if r42 else R4_MAX_MAIN
        need(counts['main_controls']<=cap and counts['preview_controls']<=3*cap
             and counts['linear_controls']<=60*cap and counts['linear_substeps']<=60*cap*SUBSTEPS
             and counts['linear_forward']==counts['linear_substeps'],'R4_BUDGET')
        mapping=[d['mapping_envelope_excess_rad'] for d in decisions if d.get('mapping_envelope_excess_rad') is not None]
        run.update(lane=i,pose=None if fresh else i//4+1,plant=p,start_family='natural' if fresh else 'retained',guide_index=int(guide_idx),guide=guide.tolist(),
                   landing_xy=landing.tolist(),prefix=prefix,center_cap_m=cm.r4['center_cap'],
                   brake_seconds=cm.r4['brake_seconds'],mapping_low_height_controls=len(mapping),
                   mapping_peak_excess_rad=max(mapping,default=None),decision_pin=pins[name+'_decisions.json'])
        if r43:
            # All arms must reach precisely the same integration state after
            # replaying control 13; full action reproduces historical failure.
            fork=(int(trace['fork_state_signature']),trace['fork_state'])
            if common_fork is None:common_fork=fork
            need(fork[0]==common_fork[0] and np.array_equal(fork[1],common_fork[1]),
                 'R43_COMMON_FORK')
            need(decisions[13]['r43_archived_preview_exact'] and decisions[13]['main_preview_exact'],
                 'R43_MAIN_ARCHIVED_ACTION')
            if arm==1:
                need(run['status']=='HOLD_NATIVE_PREVIEW' and run['counts']['main_controls']==14
                     and all(np.array_equal(trace[k],v) for k,v in old.items() if not k.startswith('fork_')),
                     'R43_BASELINE_REPRODUCTION')
                failed=r2_trace([x for x in pre if x['control']==15],[])
                need(all(np.array_equal(failed[k],v) for k,v in trials[1]['failed_preview'].items()),
                     'R43_BASELINE_FAILED_PREVIEW')
            physical=trace['sub_loads'];peer=physical[:,f]
            # Report measurements, not a promotion score. A touch is not a
            # sustained load-bearing contact; phase gate remains R4-R2.
            run.update(arm=arm,action={'0':'hold','1':'full','2':'half'}[str(arm)],
                action_pin=spec['action_pins'][str(arm)],archived_action_exact=True,
                peer_contact_substeps=int(np.sum(trace['sub_foot_contact_count'][:,f]>0)),
                peer_load_10bw_substeps=int(np.sum(peer>=.10)),peer_peak_bw=float(peer.max()),
                free_foot_min_gap_m=float(trace['sub_foot_gap'][:,f].min()))
        rows.append(run)
        if r43:print('B3_CONTACT_'+tag+'_ARM',arm,run['status'],'phase',run['phase'],flush=True)
        else:print('B3_CONTACT_'+tag+'_LANE',i,run['status'],'phase',run['phase'],flush=True)
    status='REVIEW_CPU_NEAR_CROUCH_GEOMETRY' if any(r['phase']==4 and r['gate']['passed'] for r in rows) else 'HOLD_CPU_CONTINUATION'
    result=dict(status=status,rows=rows,raw=pins,counts=counts,training_authorized=False,optimizer_updates=0,
        native_mjx_controls=0,new_training_steps=0,full_recovery=False,curriculum_installed=False)
    if r5 or r43:
        result.update(natural_scope='deferred',natural_settle_controls=0,natural_admitted_lanes=[])
    if r43:result.update(baseline_reproduced=True,controller='R4-R2',matched_intervention_control=14)
    if r42:
        result.update(natural_admitted_lanes=sorted(natural),natural_settle_controls=settle_controls,
                      natural_recovery_witnesses=[r['lane'] for r in rows if r['start_family']=='natural' and r['phase']==4])
    receipt=rt.record(slot/'contact_report.json',result)
    rt.record(slot/'complete.json',dict(status=status,report=receipt,counts=counts,optimizer_updates=0,training_authorized=False))
    print('B3_CONTACT_'+tag+'_STATUS='+status+' ZERO_SGD',flush=True)



# IARL MASTER DIRECTIVE v2.6.23-V1: source-backed recovery teacher.
# Preserve CP3/locomotion and legacy contact routes. Start with the actual
# published HumanUP reference, not another hand-authored kneeling controller.
# Do not infer Isaac Gym trajectory column order from URDF ordering.
# P0 inspects the pinned model and source only; a compatibility receipt is
# neither a recovery witness nor approval for native simulation or PPO.
HUMANUP_COMMIT='7516e0f27e6f4d1e7365cf64ea577a78247bd8cb'
HUMANUP_URDF='simulation/legged_gym/resources/robots/g1_modified/g1_29dof_fixedwrist_custom_collision.urdf'
HUMANUP_PINS={
    HUMANUP_URDF:'69867f4129209ccf356b62dfe7d82fb8d8783370',
    'simulation/legged_gym/legged_gym/scripts/log_traj.py':'e8ce1bb8c67aafb4f2e74ad5f8937faa842405e9',
    'simulation/legged_gym/legged_gym/envs/g1waist/g1waist_up_config.py':'8aa4985df172fc015fd2ed5060ee849d5c6e2abd',
    'simulation/legged_gym/legged_gym/envs/g1track/g1waist_track_config.py':'adba057eba85b227bf64244127703ae2d8dd7535',
    'simulation/legged_gym/legged_gym/envs/g1track/g1waist_track.py':'fac6ff8f8422da90e8cbd1fcd3da778caa6a8a02',
    'simulation/legged_gym/legged_gym/envs/g1waistroll/g1waistroll_up_config.py':'92957867c8f1c0d61b285e497450fb0015e484f8',
}
HUMANUP_WRISTS={f'{side}_wrist_{axis}_joint' for side in ('left','right')
                for axis in ('roll','pitch','yaw')}


def humanup_joint_review(urdf, target):
    """Name-based static ABI, not a claim of global frame or zero-pose parity.

    target: ordered actuator rows with joint name, axis, range and addresses.
    A different axis or disjoint range requires review, never silent remapping.
    Fixed wrists are explicitly excluded from the 23-DOF reference.
    """
    import xml.etree.ElementTree as ET
    src={}
    fixed=set()
    for j in ET.fromstring(urdf).findall('joint'):
        name=j.attrib['name']
        need(name not in src and name not in fixed,'HUMANUP_DUPLICATE_SOURCE')
        if j.attrib['type']=='fixed':
            fixed.add(name)
        elif j.attrib['type']=='revolute':
            a=np.asarray(j.find('axis').attrib['xyz'].split(),float)
            l=j.find('limit').attrib
            rng=np.asarray([l['lower'],l['upper']],float)
            need(a.shape==(3,) and np.isfinite(a).all() and np.linalg.norm(a)>0
                 and np.isfinite(rng).all() and rng[0]<rng[1],'HUMANUP_URDF_JOINT')
            origin=j.find('origin')
            src[name]=dict(axis=a.tolist(),range_rad=rng.tolist(),
                origin={} if origin is None else dict(origin.attrib),effort_nm=float(l['effort']))
    names=[r['name'] for r in target]
    need(len(src)==23 and HUMANUP_WRISTS<=fixed,'HUMANUP_SOURCE_ABI')
    need(len(names)==len(set(names))==29,'HUMANUP_TARGET_ABI')
    rows=[]
    for i,r in enumerate(target):
        name=r['name']
        a=np.asarray(r['axis'],float);t=np.asarray(r['range_rad'],float)
        need(a.shape==(3,) and np.isfinite(a).all() and np.linalg.norm(a)>0 and
             t.shape==(2,) and np.isfinite(t).all() and t[0]<t[1],'HUMANUP_TARGET_ROW')
        row=dict(r,actuator_index=i,reference=name in src)
        if name in src:
            z=src[name];b=np.asarray(z['axis'],float);q=np.asarray(z['range_rad'],float)
            cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
            overlap=[float(max(t[0],q[0])),float(min(t[1],q[1]))]
            row.update(source=z,axis_cosine=cosine,axis_same_local=bool(cosine>=1-1e-6),
                       overlap_rad=overlap,range_identical=bool(np.allclose(t,q,atol=1e-5,rtol=0)))
        rows.append(row)
    missing=sorted(set(src)-set(names));extra=sorted(set(names)-set(src))
    review=sorted(r['name'] for r in rows if r['reference'] and
        (not r['axis_same_local'] or r['overlap_rad'][0]>=r['overlap_rad'][1]))
    return dict(rows=rows,source_dof=23,target_actuators=29,missing=missing,extra=extra,
        axes_or_disjoint_range_review=review,static_name_axis_compatible=not missing and
        set(extra)==HUMANUP_WRISTS and not review,
        wrist_policy='unresolved: fixed source wrist frames must be checked before neutral targets',
        trajectory_column_order_verified=False,global_joint_frames_verified=False)


def humanup_p0(args):
    """Compile the exact CP3 model and emit the static source/model receipt.

    No MjData integration, arbitrary pickle loading, upstream code execution,
    policy import, GPU training or reward edits. Reuse the B3 CPU bootstrap.
    """
    need(len(args)==2,'HUMANUP_USAGE: --humanup-p0 CHECKOUT REPORT.json')
    checkout=Path(args[0]).resolve();out=Path(args[1]).resolve()
    need(not out.exists() and out.parent.is_dir(),'HUMANUP_REPORT_PATH')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no'),'HUMANUP_SOURCE_TREE')
    boot=bootstrap()
    got=subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],timeout=30).decode().strip()
    need(got==HUMANUP_COMMIT,'HUMANUP_COMMIT')
    pins={}
    for path,sha in HUMANUP_PINS.items():
        f=checkout/path;need(f.is_file() and not f.is_symlink(),'HUMANUP_SOURCE_FILE')
        raw=f.read_bytes()
        need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==sha,'HUMANUP_SOURCE_PIN')
        pins[path]=pin(raw)
    a=archive_members(rt.STORAGE/(CONFIRM+'.tar.gz'),CONFIRM_SHA,CONFIRM,
        ('confirmation_plan.json','parent_review.json','complete.json','pd_model_receipt.json'))
    plan,parent,end,pd=(json.loads(a[k]) for k in ('confirmation_plan.json','parent_review.json','complete.json','pd_model_receipt.json'))
    need(end['status']=='B2_CP3_CONFIRM_HOLD_REVIEW' and end['selected']==parent['selected']=='CP3'
         and pd==parent['pd_model'] and pd['model_sha256']==tr.CP3_PD_SHA,'HUMANUP_CP3_BINDING')
    mj,m=load_model(plan,pd)
    target=[]
    for i in range(m.nu):
        j=int(m.actuator_trnid[i,0])
        need(int(m.actuator_trntype[i])==int(mj.mjtTrn.mjTRN_JOINT) and
             int(m.jnt_type[j])==int(mj.mjtJoint.mjJNT_HINGE) and m.jnt_limited[j],'HUMANUP_HINGE_ABI')
        target.append(dict(name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,j),
            qpos_address=int(m.jnt_qposadr[j]),qvel_address=int(m.jnt_dofadr[j]),
            axis=m.jnt_axis[j].tolist(),range_rad=m.jnt_range[j].tolist(),
            ctrl_range=m.actuator_ctrlrange[i].tolist(),force_range=m.actuator_forcerange[i].tolist(),
            gain=m.actuator_gainprm[i].tolist(),bias=m.actuator_biasprm[i].tolist(),
            joint_pos=m.jnt_pos[j].tolist()))
    abi=humanup_joint_review((checkout/HUMANUP_URDF).read_bytes(),target)
    r=dict(schema='IARL_HUMANUP_P0_STATIC_V1',source=rt.git('rev-parse','HEAD'),
        upstream_commit=HUMANUP_COMMIT,upstream_pins=pins,bootstrap=boot,cp3=pd,
        source_reference=dict(policy_dt=.02,up_seconds=8,roll_seconds=4,
            source_actions=23,reference_payload='joint positions, head height, projected gravity; not integration state',
            reference_data_admitted=False),
        target_policy_dt=DT,target_physics_dt=float(m.opt.timestep),joint_review=abi,
        status='REVIEW_REFERENCE_AND_FRAMES' if abi['static_name_axis_compatible'] else 'HOLD_MODEL_MAPPING',
        native_controls=0,physics_substeps=0,optimizer_updates=0,training_authorized=False)
    receipt=rt.record(out,r)
    print('IARL_HUMANUP_P0_STATUS='+r['status']+' ZERO_SGD',flush=True)
    print('IARL_HUMANUP_P0_REPORT='+str(out),flush=True)
    print('IARL_HUMANUP_P0_SHA256='+receipt['sha256'],flush=True)


# Exact owner-supplied published trajectory members, source tensors are
# contiguous little-endian float32. Read their bytes, never pickle.load.
HUMANUP_REFERENCE_MEMBERS={
 'getup_traj/dof_pos_all.pkl':('33677b673a09403e4bfcc5d9bba6b15ad2f065f07b2835fe80af001a6691b1c3',(58,23),249),
 'getup_traj/head_height_all.pkl':('7cb866506e0e55cf5e1cf9a671bf693215281a6ed0bd79e5e9ac1d7cb6241356',(58,1),248),
 'rollover_traj/dof_pos_all.pkl':('65f268021bd7e08547a6216409ffb01deab751e9c8e29179885d32afd7347b64',(61,23),239),
 'rollover_traj/head_height_all.pkl':('b775e691e391e651a9b68117a710c29ff0eeb4ddffed9a0a10cfb46f923a8ec4',(61,1),238),
 'rollover_traj/projected_gravity_all.pkl':('3a2599077321d07545162c29f926a3666fc47b550b40a6c6828ef6194a022fb5',(61,3),238),
}


def humanup_reference_payload(getup_zip,rollover_zip):
    """Decode precisely the five authenticated tensor records as inert bytes."""
    import pickletools,struct,zipfile
    result=dict(schema='IARL_HUMANUP_REFERENCE_V1',upstream_commit=HUMANUP_COMMIT,
        joint_names=list(tr.HUMANUP_JOINTS),source_order='URDF/config/explicit index groups corroborated; no runtime DOF-name metadata',
        source_policy_dt=.02,source_pins={},getup={},rollover={})
    fields={'dof_pos_all.pkl':'q','head_height_all.pkl':'head','projected_gravity_all.pkl':'gravity'}
    for mode,path in (('getup',getup_zip),('rollover',rollover_zip)):
        p=Path(path)
        need(p.is_file() and p.stat().st_size<64*1024,'HUMANUP_REFERENCE_ZIP_SIZE')
        with zipfile.ZipFile(p) as z:
            names=[n for n in HUMANUP_REFERENCE_MEMBERS if n.startswith(mode+'_traj/')]
            need(sorted(z.namelist())==sorted(names),'HUMANUP_REFERENCE_ZIP_INVENTORY')
            for name in names:
                expected,shape,offset=HUMANUP_REFERENCE_MEMBERS[name]
                need(0<z.getinfo(name).file_size<8192,'HUMANUP_REFERENCE_MEMBER_SIZE')
                raw=z.read(name)
                need(pin(raw)['sha256']==expected,'HUMANUP_REFERENCE_MEMBER_PIN')
                # No deserialization. Member hash binds the complete pickle
                # opcodes including shape, contiguous strides and zero offset.
                data=[arg for op,arg,_ in pickletools.genops(raw) if op.name=='BINBYTES']
                need(len(data)==1,'HUMANUP_REFERENCE_STORAGE')
                data=data[0][offset:]
                count=int(np.prod(shape))
                need(len(data)==8+4*count and struct.unpack('<Q',data[:8])[0]==count,'HUMANUP_REFERENCE_STORAGE_SHAPE')
                a=np.frombuffer(data[8:],'<f4').reshape(shape)
                need(np.isfinite(a).all(),'HUMANUP_REFERENCE_FINITE')
                result[mode][fields[name.split('/')[-1]]]=a.tolist()
                result['source_pins'][name]=pin(raw)
    return result


def humanup_reference_export(args):
    need(len(args)==3,'HUMANUP_REFERENCE_USAGE: --humanup-reference GETUP.zip ROLLOVER.zip OUT.json')
    p=Path(args[2]);need(not p.exists() and p.parent.is_dir(),'HUMANUP_REFERENCE_OUTPUT')
    result=humanup_reference_payload(args[0],args[1])
    rec=rt.record(p,result)
    print('HUMANUP_REFERENCE_JSON='+str(p),flush=True)
    print('HUMANUP_REFERENCE_SHA256='+rec['sha256'],flush=True)




HUMANUP_REFERENCE_SHA='98be632308ed88ee69f4eccb58a40ac2715a15bd10c60371f6e3fa209df45bb9'


def humanup_p1(args,*,check=False):
    """One native get-up teacher admission; never starts an optimizer.

    Reuse exact CP3 checkpoint/compiled model and existing PPO projection,
    not prior B3 kneeling banks or a tracking controller. A digest is scoped
    to the source, reference and exact bounded check.
    """
    from m463_push_ppo_train import ssrpc_bootstrap_identity
    need(len(args)==(2 if check else 1),'HUMANUP_P1_USAGE: REFERENCE.json [CHECK_DIGEST]')
    ref=Path(args[0]).resolve()
    need(ref.is_file() and ref.stat().st_size==62432,'HUMANUP_REFERENCE_FILE')
    raw=ref.read_bytes();need(pin(raw)['sha256']==HUMANUP_REFERENCE_SHA,'HUMANUP_REFERENCE_PIN')
    reference=json.loads(raw)
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no'),'HUMANUP_SOURCE_TREE')
    boot=ssrpc_bootstrap_identity(rt.ROOT)
    files=('confirmation_plan.json','parent_review.json','complete.json','pd_model_receipt.json')
    policy_name='selected_parent/policy_003932160.msgpack'
    a=archive_members(rt.STORAGE/(CONFIRM+'.tar.gz'),CONFIRM_SHA,CONFIRM,(*files,policy_name))
    original,parent,end,pd=(json.loads(a[k]) for k in files)
    row=parent['checkpoint'];need(end['selected']==parent['selected']=='CP3' and
        pd==parent['pd_model'] and pd['model_sha256']==tr.CP3_PD_SHA and
        pin(a[policy_name])=={k:row['policy'][k] for k in ('bytes','sha256')},'HUMANUP_CP3_BINDING')
    plan={k:original[k] for k in ('worker_jax_platforms','nvcc','brax_train_sha256',
        'parent_config','parent_reward','reset_penetration_limit_m')}
    plan.update(schema=rt.HUMANUP_SCHEMA,source=rt.git('rev-parse','HEAD'),bootstrap=boot,
        reference=pin(raw),upstream_commit=HUMANUP_COMMIT,confirmation=CONFIRM_SHA,
        recovery_parent=row,cp3_pd=pd,progressive=True,redesign_gain=2,
        recovery_check=dict(model_sha256=tr.CP3_PD_SHA),mode='supine_getup',
        seed=2601901,lanes=4,controls=36,episode_length=34,physics_substeps_cap=4*36*10,
        settle_cap=4*12*750,flat_only=True,external_assistance=False,
        optimizer_updates=0,training_authorized=False,
        proposed_ppo=dict(envs=8192,unroll=32,rollouts=20,controls_per_lane=640,
                          transitions=5242880,adam_updates=800))
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_P1_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_P1_PLAN_SCOPE=FOUR_SUPINE_LANES_36_CONTROLS_ZERO_SGD',flush=True)
    if not check:return
    need(args[1]==digest,'HUMANUP_P1_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_p1_check_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.record(slot/'worker.json',dict(digest=digest,native_check=True,training_authorized=False))
    print('IARL_HUMANUP_P1_SLOT='+str(slot),flush=True)
    api=rt.prepare_native(plan)
    jax,jp=api['jax'],api['jp']
    mj,m=load_model(original,pd,apply_nvcc=False)
    names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,int(j)) for j in m.actuator_trnid[:,0]]
    tab=tr.humanup_reference_table(reference,'getup',names,m.jnt_range[1:,0],m.jnt_range[1:,1])
    # Seed from mapped FIRST source joint pose; actual target physics
    # settles the supine root and determines all qvel/contact operands.
    bank=tr.build_fallen_bank(mj,m,seed=plan['seed'],per_posture=4,
        model_sha256=tr.CP3_PD_SHA,postures=('supine',),seed_joints=tab['target'][0])
    rt.record(slot/'supine_bank.json',{**bank,'qpos':bank['qpos'].tolist(),'qvel':bank['qvel'].tolist()})
    rt.write(slot/row['policy']['name'],a[policy_name])
    parent_pair=rt.load_recovery_parent(api,plan,slot=str(slot))
    make_env=rt.environment_factory(api,plan,slot,'worker.json',fallen_bank=bank,humanup_reference=reference)
    env=make_env(recovery_mode='supine',training_lifecycle=True)
    generated=rt.generated_ppo_source(api['raw'],api['add_fullstate_hooks'],recovery=True,humanup=True)
    rt.write(slot/'terrain_brax_generated.py',generated.encode())
    from functools import partial
    rand=tr.slope_randomizer(jax,jp,api['registry'].get_domain_randomizer(api['ENV']),
        env._floor_geom_id,recovery=True,cp3_pd=pd,angles=np.zeros(plan['lanes'],np.float32))
    keys=jax.random.split(jax.random.PRNGKey(plan['seed']+1),plan['lanes'])
    random_keys=jax.random.split(jax.random.PRNGKey(plan['seed']+2),plan['lanes'])
    wrapped=rt.training_wrapper(api,plan,env,episode_length=plan['episode_length'],
        action_repeat=1,randomization_fn=partial(rand,rng=random_keys))
    init=jax.jit(wrapped.reset)(keys);jax.block_until_ready(init)
    need(np.all(np.asarray(init.info['terrain_seeded_start'])) and np.all(np.asarray(init.info['terrain_valid'])==1),
        'HUMANUP_P1_RESET')
    policy=api['networks'].make_inference_fn(api['nets'])((parent_pair[0],parent_pair[1].policy),deterministic=True)
    def one(state):
        action,_=policy(state.obs,jax.random.PRNGKey(0))
        after=wrapped.step(state,action)
        value=api['nets'].value_network.apply(parent_pair[0],parent_pair[1].value,state.obs)
        bootstrap=api['nets'].value_network.apply(parent_pair[0],parent_pair[1].value,after.obs)
        trace=dict(reward=after.reward,done=after.done,truncation=after.info['truncation'],
            tick=after.info['terrain_recovery_tick'],prior_tick=state.info['terrain_recovery_tick'],
            valid=after.info['terrain_valid'],value=value,bootstrap=bootstrap,
            wrist_target=after.data.ctrl[:,tab['wrists']],
            **{k:after.info['getup_'+k] for k in tr.HUMANUP_METRICS})
        return after,trace
    def scan(state):
        return jax.lax.scan(lambda x,_:one(x),state,None,length=plan['controls'])
    after,z=jax.jit(scan)(init);jax.block_until_ready(after)
    z={k:np.asarray(v) for k,v in z.items()}
    need(all(np.isfinite(v).all() for v in z.values()) and np.all(z['valid']==1),'HUMANUP_P1_NATIVE_FINITE')
    done=z['done']!=0
    need(np.all(z['tick']==np.where(done,0,z['prior_tick']+1)),'HUMANUP_P1_AUTORESET_PHASE')
    need(np.allclose(z['humanup_phase'],np.minimum(z['prior_tick']+1,400)/400.,rtol=0,atol=1e-6),'HUMANUP_P1_REWARD_PHASE')
    # Use real collected rewards and value predictions in pinned Brax GAE.
    # A time-limit's pre-reset value is unavailable in this smoke, so report
    # finite GAE only, not exact time-limit bootstrap parity or gradient PASS.
    _,adv=api['losses'].compute_gae(truncation=jp.asarray(z['truncation']),
        termination=jp.asarray(done*(1-z['truncation'])),rewards=jp.asarray(z['reward']),
        values=jp.asarray(z['value']),bootstrap_value=jp.asarray(z['bootstrap'][-1]),
        lambda_=plan['parent_config'].get('gae_lambda',.95),discount=plan['parent_config']['discounting'])
    need(np.isfinite(np.asarray(adv)).all(),'HUMANUP_P1_GAE_FINITE')
    with (slot/'native_trace.npz').open('xb') as f:np.savez_compressed(f,**z)
    report=dict(status='REVIEW_NATIVE_TEACHER_ADMISSION',source=plan['source'],plan_sha256=digest,
        source_reference=plan['reference'],model=pd['model_sha256'],parent=row['policy'],
        bank=rt.receipt(slot/'supine_bank.json'),trace=rt.receipt(slot/'native_trace.npz'),
        generated_ppo=rt.receipt(slot/'terrain_brax_generated.py'),lanes=plan['lanes'],
        controls=plan['lanes']*plan['controls'],max_episode_tick=int(z['prior_tick'].max()+1),
        autoresets=int(done.sum()),time_limit_resets=int(np.sum(done&(z['truncation']>0))),
        native_terminal_count=int(np.sum(done&(z['truncation']==0))),gae_finite=True,
        phase_verified=True,tracking_score_min=float(z['humanup_score'].min()),
        tracking_score_mean=float(z['humanup_score'].mean()),
        head_proxy_error_min=float(z['humanup_head_error'].min()),
        head_proxy_error_max=float(z['humanup_head_error'].max()),
        head_frame_equivalence=False,gradient_verified=False,optimizer_updates=0,training_authorized=False,
        scientific_recovery=False)
    rt.record(slot/'humanup_p1_check.json',report)
    print('IARL_HUMANUP_P1_CHECK_REPORT='+str(slot/'humanup_p1_check.json'),flush=True)
    print('IARL_HUMANUP_P1_CHECK_STATUS='+report['status']+' ZERO_SGD',flush=True)




# Exact Owner-supplied native check receipt (no rerun and no optimizer).
HUMANUP_P1_DIGEST='a1aed45121496af3222249eadb3b8a26fb6dbdeb91c41b00685419618895c001'
HUMANUP_P1_REPORT=dict(bytes=1266,sha256='00c26e5175d54ee6ff181d8226303e21b7cdc89a0a37da31bd94d7561dcd42f0')
HUMANUP_P1_ARCHIVE='06c2b2bc0e67c7f552dfae7d2635fdb72fbe925daa228bb757d152876efcb923'


def humanup_p1_retained(slot):
    """Authenticate the accepted check once; recheck only its retained bytes."""
    admission=json.loads(rt.read_pinned(slot/'humanup_p1_check.json',HUMANUP_P1_REPORT))
    plan=json.loads(rt.read_pinned(slot/'plan.json',dict(bytes=20335,sha256=HUMANUP_P1_DIGEST)))
    need(admission['status']=='REVIEW_NATIVE_TEACHER_ADMISSION' and
         admission['source']==plan['source']=='a4ad9e625ab9a59b0378d135fac67e99f99162f1' and
         admission['plan_sha256']==HUMANUP_P1_DIGEST and
         admission['source_reference']==plan['reference']==dict(bytes=62432,sha256=HUMANUP_REFERENCE_SHA) and
         admission['model']==plan['cp3_pd']['model_sha256']==tr.CP3_PD_SHA and
         admission['parent']==plan['recovery_parent']['policy'] and
         admission['controls']==144 and admission['lanes']==4 and admission['max_episode_tick']==34 and
         admission['time_limit_resets']==admission['autoresets']==4 and admission['native_terminal_count']==0 and
         admission['phase_verified'] and admission['gae_finite'] and
         admission['optimizer_updates']==0 and not admission['training_authorized'] and
         not admission['scientific_recovery'],'HUMANUP_RETAINED_ADMISSION')
    payload={name:rt.read_pinned(slot/name,admission[key]) for name,key in (
         ('supine_bank.json','bank'),('native_trace.npz','trace'),
         ('terrain_brax_generated.py','generated_ppo'),(admission['parent']['name'],'parent'))}
    bank=json.loads(payload['supine_bank.json'])
    need(bank['physical_settle'] and bank['model_sha256']==tr.CP3_PD_SHA and
         bank['posture']==['supine']*4 and np.asarray(bank['qpos']).shape==(4,36) and
         np.asarray(bank['qvel']).shape==(4,35) and len(bank['contact_witnesses'])==4 and
         all(w['accepted'] and not w['forbidden_contact'] for w in bank['contact_witnesses']),
         'HUMANUP_RETAINED_BANK')
    with np.load(io.BytesIO(payload['native_trace.npz']),allow_pickle=False) as z:
        need(all(np.isfinite(z[k]).all() for k in z.files) and
             z['valid'].shape==(36,4) and np.all(z['valid']==1) and
             np.array_equal(z['done'],z['truncation']) and
             int(z['done'].sum())==4 and np.all(z['done'][33]==1) and
             np.all(z['tick']==np.where(z['done']!=0,0,z['prior_tick']+1)) and
             np.allclose(z['humanup_phase'],np.minimum(z['prior_tick']+1,400)/400.,atol=1e-6,rtol=0) and
             np.allclose(z['reward'],z['humanup_tracking']+z['humanup_regularization']+
                 z['humanup_foot_reward'],atol=3e-7,rtol=0),'HUMANUP_RETAINED_TRACE')
    return plan,admission,payload


HUMANUP_FAILED_PPO_DIGEST='6dc50516c8deadd21a2f2f5610728c4aa5fd1200142484da544a394fdcf41abc'
HUMANUP_FAILED_PPO_ARCHIVE='cf24ab370bbeea23fe6945c4773f4f28731794b57d633d3c3477719d18a4ea49'


def humanup_ppo_retained(slot):
    """Read only the two durable milestones; the third progress is not a checkpoint."""
    pins={
        'plan.json':(21700,HUMANUP_FAILED_PPO_DIGEST),
        'checkpoint_001310720.json':(519,'6afa0965c88a623d9443ec686b61bebd2dce1b980afd498ccb7da098d61ed316'),
        'checkpoint_002621440.json':(519,'2432be8c289e366e3d13352f26b7370b4e86c062658eab385ffb4571980b2a2a'),
        'training_progress_000000000.json':(9060,'f8c5c5bc41a4572a7a7726d727402e214fda1527cbf5e2d9920ebec6932f4b88'),
        'training_progress_001310720.json':(10579,'78a0fc0e38ea462a04f4f14881e39de8aff5a582f3ca45c02db2d58d43ceea45'),
        'training_progress_002621440.json':(10635,'89b700d6dac162dd7d9f26c02ba1c46780747016d4760f8a6e7c260f356f167f'),
        'training_progress_003932160.json':(10671,'228b3ccef3f26b1a437369a5f9ad721f88cb36539fc552971a6061266eeb866b'),
        'humanup_learning_curve_001310720.json':(2304,'522fcb6d403d38d28dfb367ae514fc5fb3863e24b32bf98fe69937f583d3331e'),
        'humanup_learning_curve_002621440.json':(4643,'886c3bc0f6e316cf713181fb2d8e2087110cf8a8d0cacf5e40fffe9b3d263549'),
        'humanup_learning_curve.json':(4643,'886c3bc0f6e316cf713181fb2d8e2087110cf8a8d0cacf5e40fffe9b3d263549'),
    }
    pins={n:dict(bytes=z[0],sha256=z[1]) for n,z in pins.items()}
    payload={n:rt.read_pinned(slot/n,pin) for n,pin in pins.items()}
    old=json.loads(payload.pop('plan.json'))
    failed=payload.pop('training_progress_003932160.json')
    rows=[]
    for i,step in enumerate((1310720,2621440),1):
        row=json.loads(payload['checkpoint_%09d.json'%step])
        need(row['steps']==row['new_training_steps']==step and row['adam']==200*i and
             row['normalizer_count']==float(old['recovery_parent']['normalizer_count'])+step and
             not row['reset_boundary'] and not row['exact_resume_supported'] and
             row['checkpoint_kind']=='policy_optimizer_rng_snapshot_without_collector',
             'HUMANUP_RETAINED_PPO_COUNTER')
        for key in ('policy','fullstate'):
            pin=row[key];name=key+'_%09d.msgpack'%step
            need(pin['name']==name,'HUMANUP_RETAINED_PPO_NAME')
            payload[name]=rt.read_pinned(slot/name,pin)
        rows.append(row)
    curve=json.loads(payload['humanup_learning_curve.json'])
    need([r['steps'] for r in curve]==[1310720,2621440] and
         [r['adam'] for r in curve]==[200,400] and
         json.loads(failed)['step']==3932160 and
         not (slot/'fullstate_003932160.msgpack').exists() and
         not (slot/'checkpoint_003932160.json').exists(),'HUMANUP_RETAINED_PPO_BOUNDARY')
    # The colliding path must still be the immutable original locomotion parent.
    parent=old['recovery_parent']['policy']
    need(parent['name']=='policy_003932160.msgpack','HUMANUP_RETAINED_COLLISION_NAME')
    rt.read_pinned(slot/parent['name'],parent)
    payload['prior_failed_progress_003932160.json']=failed
    return old,rows,payload,pins


def humanup_ppo(args,*,run=False,resume=False):
    """Single owner-digest bounded PPO, using the existing recovery trainer."""
    from m463_push_ppo_train import ssrpc_bootstrap_identity
    need(len(args)==(2 if run else 1),'HUMANUP_PPO_USAGE: REFERENCE.json [OWNER_DIGEST]')
    ref=Path(args[0]).resolve()
    raw=rt.read_pinned(ref,dict(bytes=62432,sha256=HUMANUP_REFERENCE_SHA))
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no'),'HUMANUP_SOURCE_TREE')
    boot=ssrpc_bootstrap_identity(rt.ROOT)
    retained=rt.STORAGE/('iarl_humanup_p1_check_'+HUMANUP_P1_DIGEST)
    plan,admission,payload=humanup_p1_retained(retained)
    need(boot==plan['bootstrap'],'HUMANUP_PPO_BOOTSTRAP_DRIFT')
    plan={k:v for k,v in plan.items() if k not in ('lanes','controls','physics_substeps_cap','settle_cap','optimizer_updates','proposed_ppo')}
    plan.update(source=rt.git('rev-parse','HEAD'),mode='supine_getup_teacher_pilot',
        humanup_admission=dict(report=HUMANUP_P1_REPORT,plan_sha256=HUMANUP_P1_DIGEST,
            archive_sha256=HUMANUP_P1_ARCHIVE,bank=admission['bank'],trace=admission['trace'],
            generated_ppo=admission['generated_ppo']),episode_length=500,
        humanup_training_generator=dict(bytes=29814,sha256='047bc5ac2fe62017827bbbc45649c70c2b0824b6bd900b6a8b7ddcf90ebf4e80'),
        teacher_only=True,training_authorized=False,scientific_acceptance=False,
        task=dict(envs=8192,unroll=32,minibatch_lanes=1024,minibatches=8,epochs=5,
            steps_per_rollout=262144,updates_per_rollout=40,proposed_rollouts_per_stage=20,
            proposed_steps_per_stage=5242880),
        checkpoint_rollouts=[5,10,15,20],new_training_steps_cap=5242880,expected_adam_updates=800,
        training_eval_count=5,training_eval_envs=4,training_resets_per_eval=0,
        train_seed=2601911,entropy_cost=.001,history_steps=plan['recovery_parent']['historical_steps']+
            plan['recovery_parent']['new_training_steps'],
        resource_reserve_bytes=2*1024**3,deadline_seconds=14400,
        optimizer_initialization='fresh Adam; exact CP3 actor, critic and observation normalizer',
        evaluation_scope='development only; same four supine poses, fresh randomization; independent evaluation after pilot',
        reward_scope='same native-admitted HumanUP P1; no new reward or head termination')
    if resume:
        old,rows,resume_payload,pins=humanup_ppo_retained(rt.STORAGE/('iarl_humanup_ppo_'+HUMANUP_FAILED_PPO_DIGEST))
        # Compare all physical, reward and model/config contracts (only the schedule changes).
        for key in ('bootstrap','reference','humanup_admission','humanup_training_generator',
                    'cp3_pd','recovery_parent','parent_config','train_seed','entropy_cost','episode_length'):
            need(old[key]==plan[key],'HUMANUP_RESUME_CONTRACT_'+key)
        plan.update(humanup_resume=dict(prior_plan_sha256=HUMANUP_FAILED_PPO_DIGEST,
            prior_archive_sha256=HUMANUP_FAILED_PPO_ARCHIVE,
            checkpoint=rows[-1],retained_checkpoints=rows,retained_receipts=pins,
            segment_controls_per_lane=640,segment_steps=5242880,segment_adam_updates=800,
            collector_restart_count=1,exact_resume_supported=False,
            discarded_steps=1310720,discarded_adam_updates=200),
            optimizer_initialization='restore CP2 policy, critic, normalizer, Adam and RNG; collector resets once',
            checkpoint_rollouts=[5,10,15,20,25,30],expected_adam_updates=1200)
        plan['task'].update(proposed_rollouts_per_stage=30,proposed_steps_per_stage=7864320)
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_PPO_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_PPO_SCOPE=8192x32x20=5242880_NEW_TRANSITIONS_800_NEW_ADAM_500_EPISODE_CONTROLS',flush=True)
    if resume:print('IARL_HUMANUP_PPO_RESUME=2621440_RETAINED_400_ADAM_7864320_FINAL_1200_ADAM_COLLECTOR_RESTART',flush=True)
    if not run:return
    need(args[1]==digest,'HUMANUP_PPO_OWNER_DIGEST')
    need(shutil.disk_usage(rt.STORAGE).free>=plan['resource_reserve_bytes'],'HUMANUP_PPO_FREE_SPACE')
    slot=rt.STORAGE/('iarl_humanup_ppo_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan)
    rt.record(slot/'worker.json',dict(digest=digest,training_authorized=True,pid=os.getpid(),
        new_training_steps_cap=5242880,new_adam_updates_cap=800,expected_adam_updates=plan['expected_adam_updates']))
    print('IARL_HUMANUP_PPO_SLOT='+str(slot),flush=True)
    rt.write(slot/'humanup_p1_check.json',rt.read_pinned(retained/'humanup_p1_check.json',HUMANUP_P1_REPORT))
    rt.write(slot/'supine_bank.json',payload['supine_bank.json'])
    rt.write(slot/'humanup_reference.json',raw)
    name=admission['parent']['name']
    parent=slot/'parent';parent.mkdir(mode=0o700)
    rt.write(parent/name,payload[name])
    if resume:
        for filename,data in resume_payload.items():rt.write(slot/filename,data)
    rt.humanup_checkpoint_namespace(slot,parent/name,plan)
    api=rt.prepare_native(plan)
    rt.train_recovery(api,slot,dict(plan,humanup_owner_authorized=True,recovery_parent_slot=str(parent)))



# HumanUP-R2: frozen matched attribution and reference feasibility only.
HUMANUP_R2_ARCHIVE='iarl_humanup_ppo_f1a6798ff887731665f1c1fb7b75cf94d74a15888865961365f3331723ff156a'
HUMANUP_R2_SHA='2e4ee729897d218c6a9972c0c762a115da0d6a04307d25c64ddecb185aaf5af6'
HUMANUP_R2_PARENT='1fa3b954c00bca6234576a817175c00667e05206'
HUMANUP_R2_POLICIES={'parent_CP3':'e5aa45d274b5b4b0bfd187287613d5bcfba37d86f73f9ff2c9a2dc8efbc2940f',
    'HumanUP_CP2':'8ae436f9b73ddf1b8d112af189f68cca73dbf7b8b471b0b544bfc1fdf4f29065',
    'HumanUP_CP6':'6f42cd150f5f9a1b0952184e09d6a7a6f1324ee29220d09b9030d6ffae1e22c0'}
HUMANUP_R2_HORIZON=500
# Official Stage II control.stiffness/damping, pinned g1waist_track_config.py.
# Both hip groups and all three waist DOFs are explicitly mapped by name.
HUMANUP_R2_PD={'hip_yaw':(150.,5.),'hip_roll':(150.,5.),'hip_pitch':(200.,5.),
    'knee':(200.,5.),'ankle':(20.,4.),'shoulder':(40.,10.),'elbow':(40.,10.),'waist':(200.,5.)}


def humanup_r2_inputs(archive,reference):
    names=('plan.json','worker_complete.json','training.json','supine_bank.json',
           'humanup_reference.json','checkpoint_002621440.json','checkpoint_007864320.json',
           'parent/policy_003932160.msgpack','policy_002621440.msgpack','policy_007864320.msgpack')
    a=archive_members(archive,HUMANUP_R2_SHA,HUMANUP_R2_ARCHIVE,names)
    old,end,train,bank=(json.loads(a[k]) for k in names[:4])
    raw=Path(reference).read_bytes()
    need(pin(raw)==old['reference']==dict(bytes=62432,sha256=HUMANUP_REFERENCE_SHA)
         and raw==a['humanup_reference.json'],'R2_REFERENCE')
    need(old['source']=='374c9a6325394ac4822edf5ba1f423a2a4561679'
         and rt.sha(rt.canonical(old))==HUMANUP_R2_ARCHIVE.removeprefix('iarl_humanup_ppo_')
         and old['cp3_pd']['model_sha256']==bank['model_sha256']==tr.CP3_PD_SHA
         and old['upstream_commit']==HUMANUP_COMMIT,'R2_ANCESTRY')
    need(end['status']=='TEACHER_PILOT_REVIEW_REQUIRED' and not end['scientific_acceptance']
         and end['training']==pin(a['training.json']) and train['actual_adam_updates']==1200
         and train['checkpoints'][-1]['steps']==7864320,'R2_COMPLETION')
    rows=dict(zip(HUMANUP_R2_POLICIES,(old['recovery_parent'],json.loads(a[names[5]]),json.loads(a[names[6]]))))
    payload=dict(zip(HUMANUP_R2_POLICIES,(a[k] for k in names[7:])))
    for label,row in rows.items():
        need(pin(payload[label])=={k:row['policy'][k] for k in ('bytes','sha256')}
             and row['policy']['sha256']==HUMANUP_R2_POLICIES[label],'R2_POLICY_'+label)
    need(rows['HumanUP_CP2']==train['checkpoints'][1] and rows['HumanUP_CP6']==train['checkpoints'][-1]
         and rows['HumanUP_CP2']['adam']==400 and rows['HumanUP_CP6']['adam']==1200,'R2_CHECKPOINTS')
    for key,shape in (('qpos',(4,36)),('qvel',(4,35))):
        bank[key]=np.asarray(bank[key],np.float32)
        need(bank[key].shape==shape and np.isfinite(bank[key]).all(),'R2_BANK_'+key)
    need(bank['posture']==['supine']*4 and bank['physical_settle'],'R2_BANK_POSTURE')
    return old,rows,payload,bank,json.loads(raw),pin(a['supine_bank.json'])


def humanup_r2_gain_pairs(names):
    need(len(names)==29 and set(names)==set(tr.HUMANUP_JOINTS+tr.HUMANUP_WRISTS),'R2_PD_NAMES')
    out={}
    for i,name in enumerate(names):
        if name in tr.HUMANUP_WRISTS:continue
        groups=[k for k in HUMANUP_R2_PD if k in name]
        need(len(groups)==1,'R2_PD_GROUP_'+name)
        out[i]=HUMANUP_R2_PD[groups[0]]
    need(len(out)==23,'R2_PD_COVERAGE')
    return out


def humanup_r2_contact_summary(trace,pairs):
    """Signed contact gap and normal-force exposure; not a severity threshold."""
    g=np.sort(trace['geom'],axis=-1);out=[]
    for a,b in pairs:
        match=np.all(g==[a,b],axis=-1)&trace['geom_valid']
        hit=match&(trace['dist']<0)
        dwell=0;longest=0
        for flag in hit.any(axis=1):
            dwell=dwell+1 if flag else 0;longest=max(longest,dwell)
        out.append(dict(pair=[int(a),int(b)],negative_gap_controls=int(hit.any(axis=1).sum()),
            longest_negative_gap_controls=longest,
            min_signed_gap_m=float(np.min(trace['dist'][match])) if match.any() else None,
            peak_pair_normal_n=float(np.max(np.sum(np.where(match,trace['contact_normal'],0.),axis=1))),
            terminal_negative_gap=bool(hit[-1].any())))
    return out


def humanup_r2_apply_source_pd(m,names,array_names):
    """Assert isolated treatment, exact unchanged model arrays/limits/wrists."""
    prior={k:np.asarray(getattr(m,k)).copy() for k in array_names}
    gains=humanup_r2_gain_pairs(names)
    for i,(kp,kd) in gains.items():
        m.actuator_gainprm[i,0]=kp
        m.actuator_biasprm[i,1]=-kp
        m.actuator_biasprm[i,2]=-kd
    expected_gain=prior['actuator_gainprm'].copy()
    expected_bias=prior['actuator_biasprm'].copy()
    for i,(kp,kd) in gains.items():
        expected_gain[i,0]=kp;expected_bias[i,1:3]=[-kp,-kd]
    prior['actuator_gainprm']=expected_gain;prior['actuator_biasprm']=expected_bias
    need(all(np.array_equal(getattr(m,k),v) for k,v in prior.items()),'R2_PD_ONLY_MUTATION')


def humanup_r2_decision(p0,pd0,pd1):
    """No automatic training or termination change. Strict engineering screen."""
    need(len(p0)==12 and len(pd0)==4 and (pd1 is None or len(pd1)==4),'R2_COVERAGE')
    nominal=all(r['strict_pass'] for r in pd0)
    need((pd1 is None)==(nominal or not all(r['valid'] for r in pd0)),'R2_PD_CONDITIONAL')
    source=pd1 is not None and all(r['strict_pass'] for r in pd1)
    # If standing is physically observed but legacy contact/limit guard fails,
    # review measured severity rather than assume reference infeasibility.
    any_stand=any(r['stable_final'] for r in pd0+(pd1 or []))
    if nominal:next_step='REVIEW_SOURCE_FIDELITY_CP3_PD'
    elif source:next_step='REVIEW_ISOLATED_SOURCE_PD_AND_SOURCE_FIDELITY'
    elif any_stand:next_step='HOLD_MIXED_OR_GUARD_FAILURE_REVIEW_CONTACT_SEVERITY'
    else:next_step='REVIEW_HUMANUP_STAGE_I_DISCOVERY_ON_G1'
    if any(not r['valid'] for r in p0+pd0+(pd1 or [])):
        next_step='HOLD_TECHNICAL_EVIDENCE'
    return dict(status=next_step,training_authorized=False,optimizer_updates=0,
                scientific_recovery=False,cp3_reference_strict=nominal,source_pd_reference_strict=bool(source))


# R2 clock correction: same EpisodeWrapper/VmapWrapper contract as
# terrain_runtime.b2_reachability_probe, which avoids PTR_WRAPPED_CLOCK_REQUIRED.
HUMANUP_R2_WRAPPER_BLOB='2c09c8268a29d14c832dd07050575e4541ee98af'
HUMANUP_R2_V1_SOURCE_BLOB='69434f79f675796894e9dff3cbdc9a9b43500c31'


def humanup_r2_wrapper_pin():
    from importlib.machinery import PathFinder
    spec=PathFinder.find_spec('brax')
    need(spec is not None and spec.submodule_search_locations,'R2_BRAX_LOCATION')
    f=Path(next(iter(spec.submodule_search_locations)))/'envs/wrappers/training.py'
    raw=f.read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    need(blob==HUMANUP_R2_WRAPPER_BLOB,'R2_WRAPPER_SOURCE_PIN')
    return pin(raw)


def humanup_r2_episode_task(env,episode_wrapper,vmap_wrapper):
    # No AutoReset: let the owner loop stop on the true first terminal.
    # The 501st control is never dispatched; avoid artificial timeout at 500.
    return episode_wrapper(vmap_wrapper(env),episode_length=HUMANUP_R2_HORIZON+1,action_repeat=1)


def humanup_r2_verify_clock(clock,truncation,recovery_tick,expected,*,done=None,native_done=None):
    operands=[np.asarray(v) for v in (clock,truncation,recovery_tick)]
    need(all(v.shape==() and np.isfinite(v) for v in operands)
         and 0<=expected<=HUMANUP_R2_HORIZON
         and operands[0]==expected and operands[1]==0 and operands[2]==expected,
         'R2_WRAPPED_CLOCK')
    if done is not None:
        need(native_done is not None and np.asarray(done).shape==np.asarray(native_done).shape==()
             and done in (0,1) and native_done in (0,1) and done==native_done,'R2_TERMINAL_PARITY')


def humanup_r2_p0(api,plan,slot,bank,reference,rows,payload):
    """Nominal CP3 MJX with real episode clock, single-lane Vmap.
    One initial state per retained pose. No AutoReset, no timeout within cap.
    """
    from brax.training.acme import running_statistics
    from brax.envs.wrappers.training import EpisodeWrapper,VmapWrapper
    jax,jp=api['jax'],api['jp']
    env=rt.environment_factory(api,plan,slot,'worker.json',fallen_bank=bank,
                               humanup_reference=reference)(recovery_mode='supine',training_lifecycle=True)
    task=humanup_r2_episode_task(env,EpisodeWrapper,VmapWrapper)
    def unbatch(state):
        return jax.tree_util.tree_map(lambda v:v[0],state)
    mj=env.mj_model
    need(np.array_equal(np.asarray(env.mjx_model.qpos0),np.asarray(mj.qpos0,dtype=np.float32)),'R2_NOMINAL_QPOS0')
    feet=tuple(int(x) for x in env._feet_geom_id)
    shins=(mj.geom('left_shin').id,mj.geom('right_shin').id)
    pairs=np.sort(np.asarray((feet,(feet[0],shins[1]),(feet[1],shins[0])),np.int32),axis=1)
    reset=jax.jit(task.reset)
    starts={};keys={}
    for i in range(64):
        key=jax.random.fold_in(jax.random.PRNGKey(plan['seed']),i)
        batched=reset(key[None,:]);jax.block_until_ready(batched)
        s=unbatch(batched)
        humanup_r2_verify_clock(s.info['steps'],s.info['truncation'],s.info['terrain_recovery_tick'],0)
        lane=int(np.asarray(s.info['terrain_seed_index']))
        need(0<=lane<4 and bool(s.info['terrain_seeded_start']) and float(s.info['terrain_valid'])==1
             and not bool(s.done),'R2_RESET_VALID')
        if lane not in starts:
            q=np.asarray(s.data.qpos);v=np.asarray(s.data.qvel);u=np.asarray(s.data.ctrl)
            need(np.allclose(q[2:],bank['qpos'][lane,2:],atol=2e-6,rtol=0)
                 and np.allclose(v,bank['qvel'][lane],atol=2e-6,rtol=0)
                 and np.allclose(u,q[7:],atol=2e-6,rtol=0),'R2_MATCHED_BANK')
            starts[lane]=batched;keys[lane]=i
        if len(starts)==4:break
    need(len(starts)==4,'R2_BANK_COVERAGE')
    starts=[starts[i] for i in range(4)]
    initial={k:np.stack([np.asarray(getattr(s.data,k))[0] for s in starts]) for k in ('qpos','qvel','ctrl')}
    rt.record(slot/'p0_reset.json',dict(key_fold_indices=[keys[i] for i in range(4)],reset_calls=max(keys.values())+1,
                                        wrapper='EpisodeWrapper(VmapWrapper(env))',episode_length=501,
                                        action_repeat=1,autoreset=False,wrapper_clock_initial=0,
                                        policy_inputs='same reset State and fixed policy RNG for all checkpoints',
                                        nominal_not_domain_randomized=True,
                                        pairs=pairs.tolist(),geom_names=[mj.geom(i).name for i in range(mj.ngeom)]))
    save_npz(slot,'p0_reset.npz',initial)
    inference=api['networks'].make_inference_fn(api['nets'])
    def one(batched,norm,actor):
        s=unbatch(batched)
        action,_=inference((norm,actor),deterministic=True)(s.obs,jax.random.PRNGKey(0))
        norm_obs=running_statistics.normalize(s.obs,norm)
        after=task.step(batched,action[None,:])
        t=unbatch(after);d=t.data;c=d.contact
        g=c.geom;valid=jp.all(g>=0,axis=1)
        adr=c.efc_address
        ix=jp.clip(adr,0,d.efc_force.shape[0]-4)
        edges=d.efc_force[ix[:,None]+jp.arange(4)]
        active=valid&(adr>=0)&(adr<=d.efc_force.shape[0]-4)&(c.dim==3)&(c.dist<=c.includemargin)
        match=jp.all(jp.sort(g,axis=1)[:,None,:]==jp.asarray(pairs)[None,:,:],axis=2)&valid[:,None]
        collisions=jp.any(match&(c.dist[:,None]<0),axis=0)
        load=tr.recovery_contact_loads(jp,env,d)
        trace=dict(action=action,obs=s.obs['state'],critic_obs=s.obs['privileged_state'],
                   normalized_obs=norm_obs['state'],normalized_critic_obs=norm_obs['privileged_state'],
                   next_obs=t.obs['state'],qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl,
                   actuator_force=d.actuator_force,joint_torque=d.qfrc_actuator[6:],
                   com=d.subtree_com[0],body_pos=d.xpos,base_speed=jp.linalg.norm(d.qvel[:3]),
                   geom=g,geom_valid=valid,dist=jp.where(valid,c.dist,0.),contact_active=active,
                   contact_dim=c.dim,contact_address=adr,contact_pos=jp.where(valid[:,None],c.pos,0.),
                   contact_edges=jp.where(active[:,None],edges,0.),
                   contact_normal=jp.where(active,jp.sum(edges,axis=1),0.),
                   unsupported_active=valid&(adr>=0)&(c.dist<=c.includemargin)&~active,
                   collision=collisions,done=t.done,reward=t.reward,valid=t.info['terrain_valid'],
                   clock=t.info['steps'],truncation=t.info['truncation'],
                   recovery_tick=t.info['terrain_recovery_tick'],
                   **load,**{k:t.info['getup_'+k] for k in tr.HUMANUP_METRICS},
                   **{k:t.info['getup_'+k] for k in ('fatal_native','fatal_witness','fatal_invalid','pelvis_height','up_alignment')},
                   **{k:t.metrics[k] for k in ('terrain_joint_excess','terrain_ctrl_excess','terrain_min_plane_dist')})
        return after,trace
    step=jax.jit(one);reports=[]
    for label,row in rows.items():
        pdir=slot/label;pdir.mkdir()
        rt.write(pdir/row['policy']['name'],payload[label])
        norm,params=rt.load_recovery_parent(api,plan,row=row,slot=pdir)
        for lane,s in enumerate(starts):
            rec=[];finite=True
            for tick in range(HUMANUP_R2_HORIZON):
                s,z=step(s,norm,params.policy)
                z={k:np.asarray(v) for k,v in z.items()}
                try:
                    humanup_r2_verify_clock(z['clock'],z['truncation'],z['recovery_tick'],tick+1,
                                             done=z['done'],native_done=z['humanup_terminal'])
                except RuntimeError:
                    # Preserve the actual fault witness, not a fabricated clock.
                    buf=io.BytesIO();np.savez_compressed(buf,**z)
                    receipt=rt.write(slot/f'p0_clock_fault_{label}_{lane}.npz',buf.getvalue())
                    rt.record(slot/'p0_clock_fault.json',dict(policy=label,pose=lane,expected=tick+1,trace=receipt))
                    raise
                rec.append(z)
                finite=all(np.isfinite(v).all() for v in z.values())
                if not finite or bool(z['done']):break
            trace={k:np.stack([r[k] for r in rec]) for k in rec[0]}
            # Nonfinite native failure is itself evidence; retain raw arrays.
            buf=io.BytesIO();np.savez_compressed(buf,**trace)
            receipt=rt.write(slot/f'p0_{label}_{lane}.npz',buf.getvalue())
            z=rec[-1];coll=np.asarray(z['collision'],bool)
            cause=dict(native=bool(z['fatal_native']),witness_invalid=bool(z['fatal_witness']),
                       invalid=bool(z['fatal_invalid']),root_speed=bool(z['base_speed']>2.5),
                       height=bool(z['pelvis_height']>1.2 or z['pelvis_height']<0),
                       interleg_pairs=np.flatnonzero(coll).tolist())
            # A native flag with no matching pair and finite state remains unexplained.
            attributed=not cause['native'] or bool(coll.any()) or not finite
            valid=finite and bool(np.all(trace['valid']==1)) and not bool(trace['unsupported_active'].any()) and attributed
            report=dict(policy=label,pose=lane,controls=len(rec),done=bool(z['done']),cause=cause,
                        valid=valid,trace=receipt,normalizer_count=row['normalizer_count'],
                        stable_controls=int(np.sum(trace['humanup_stable']!=0)),
                        wrapped_clock_verified=True,truncation_count=0,autoreset=False,
                        interleg_contact=humanup_r2_contact_summary(trace,pairs) if finite else None)
            reports.append(report);print('R2_P0',label,lane,len(rec),cause,flush=True)
    rt.record(slot/'p0_report.json',reports)
    return reports,initial


def humanup_r2_reference(mj,m,initial,reference,slot,label):
    """Native CPU MuJoCo reference-only tracking; no Actor, no reset midstream.
    Record every substep's contact/limit gate; continue legacy interleg
    terminal diagnostically, never waive it for a strict pass.
    """
    cm=ContactModel(mj,m)
    names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,int(j)) for j in m.actuator_trnid[:,0]]
    tab=tr.humanup_reference_table(reference,'getup',names,cm.lo,cm.hi)
    spec=tr.RecoverySpec()
    rt.record(slot/f'p1_{label}_model.json',dict(joints=names,kp=m.actuator_gainprm[:,0].tolist(),
        kd=(-m.actuator_biasprm[:,2]).tolist(),force_range=m.jnt_actfrcrange[1:].tolist(),
        ctrl_range=m.actuator_ctrlrange.tolist(),reference_raw_excess_rad=tab['max_raw_excess_rad'],
        reference_raw_excess_samples=tab['raw_excess_samples'],reference_ticks=tab['ticks'],
        contact_columns=['control','substep','geom_a','geom_b','gap_m','efc_address','normal_n','tangent1_n','tangent2_n','torque0','torque1','torque2'],
        substep_columns=['control','substep','joint_excess_rad','ctrl_excess_rad','force_excess_nm','ground_gap_m','interleg_gap_m','root_speed_mps','pelvis_height_m','left_foot_bw','right_foot_bw','left_shin_bw','right_shin_bw','other_bw'],
        sim_dt=float(m.opt.timestep),contact_sampling='mj_forward after every integrated substep',head_frame_equivalence=False))
    out=[]
    for lane in range(4):
        d=cm.data(*(initial[k][lane] for k in ('qpos','qvel','ctrl')))
        mj.mj_forward(m,d)
        rows=[];contacts=[];subtrace=[];valid=True;first_legacy=None;peak=dict(joint=0.,force=0.,ground=0.)
        strict=True;controls=0;substeps=0
        for tick in range(1,HUMANUP_R2_HORIZON+1):
            target=tab['target'][min(tick,tab['ticks'])]
            d.ctrl[:]=target
            for sub in range(10):
                mj.mj_step(m,d);substeps+=1
                mj.mj_forward(m,d)
                if not all(np.isfinite(v).all() for v in (d.qpos,d.qvel,d.ctrl,d.qfrc_actuator)) or any(w.number for w in d.warning):
                    valid=False;break
                g=cm.measure(d)
                legacy=False
                for ci in range(d.ncon):
                    c=d.contact[ci];pair=tuple(sorted((int(c.geom1),int(c.geom2))))
                    w=np.zeros(6)
                    if c.efc_address>=0:mj.mj_contactForce(m,d,ci,w)
                    contacts.append([tick,sub+1,*pair,float(c.dist),int(c.efc_address),*w])
                    legacy|=pair in cm.forbidden and c.dist<0
                if legacy and first_legacy is None:first_legacy=[tick,sub+1]
                peak['joint']=max(peak['joint'],g['joint_excess'])
                peak['force']=max(peak['force'],g['force_excess'])
                peak['ground']=max(peak['ground'],-g['ground_gap'])
                # Prior CP3 engineering tolerances, not a calibrated hardware criterion.
                clean=(not legacy and g['forbidden_gap']>=0 and g['joint_excess']<=GATES['joint_rad']
                       and g['ctrl_excess']<=GATES['joint_rad'] and g['force_excess']<=GATES['force_nm']
                       and g['ground_gap']>=-GATES['contact_penetration_m'])
                strict &= clean
                subtrace.append([tick,sub+1,g['joint_excess'],g['ctrl_excess'],g['force_excess'],g['ground_gap'],
                    g['forbidden_gap'],float(np.linalg.norm(d.qvel[:3])),float(d.qpos[2]),*g['loads']])
                if np.linalg.norm(d.qvel[:3])>2.5 or not 0<=d.qpos[2]<=1.2:
                    strict=False # diagnostic continuation, no safety claim
                if not np.isfinite(g['loads']).all():valid=False;break
            if not valid:break
            controls=tick
            loads=g['loads'];up=float(d.site_xmat[cm.site].reshape(3,3)[2,2])
            # Match the existing recovery height/up/dwell plus measured bilateral loads.
            stable=(d.qpos[2]>=spec.upright_height and up>=spec.upright_up
                    and np.linalg.norm(d.qvel[:3])<=GATES['terminal_lin_mps']
                    and np.linalg.norm(d.qvel[3:6])<=GATES['terminal_ang_radps']
                    and np.all(loads[:2]>=GATES['foot_bw']) and sum(loads[:2])>=GATES['support_bw']
                    and sum(loads[2:])<=GATES['other_bw'] and not g['other_active'])
            score,_,error=tr.humanup_tracking_term(np,d.qpos[7:],tab['q'],tab['ids'],np.asarray(min(tick,tab['ticks'])))
            # The geometry-center head proxy is not source head_link.
            head=float(d.geom_xpos[m.geom('recovery_head').id,2])
            rows.append(dict(qpos=g['qpos'],qvel=g['qvel'],ctrl=g['ctrl'],joint_torque=g['actuator'],
                actuator_force=d.actuator_force.copy(),loads=loads,com=g['com'],up=up,
                stable=stable,strict_prefix=strict,tracking_score=score,tracking_error2=error,
                head_proxy=head,head_proxy_error=abs(head-tab['head'][min(tick,tab['ticks'])]),
                ground_gap=g['ground_gap'],forbidden_gap=g['forbidden_gap'],joint_excess=g['joint_excess'],
                force_excess=g['force_excess'],ctrl_excess=g['ctrl_excess']))
        arrays={k:np.asarray([r[k] for r in rows]) for k in rows[0]} if rows else {}
        arrays['contacts']=np.asarray(contacts,float).reshape(-1,12)
        arrays['substeps']=np.asarray(subtrace,float).reshape(-1,14)
        # store actual contacts, even when diagnostic stops; never assert finite PASS from absent rows.
        buf=io.BytesIO();np.savez_compressed(buf,**arrays)
        receipt=rt.write(slot/f'p1_{label}_{lane}.npz',buf.getvalue())
        valid &= all(np.isfinite(v).all() for v in arrays.values())
        stable_final=bool(controls==HUMANUP_R2_HORIZON and all(r['stable'] for r in rows[-spec.stable_ticks:]))
        report=dict(pose=lane,controls=controls,substeps=substeps,valid=bool(valid),stable_final=stable_final,
                    strict_pass=bool(valid and stable_final and strict),first_legacy_interleg=first_legacy,
                    peak=peak,trace=receipt)
        out.append(report);print('R2_P1',label,report,flush=True)
    rt.record(slot/f'p1_{label}_report.json',out)
    return out


def humanup_r2(args,*,check=False):
    from m463_push_ppo_train import ssrpc_bootstrap_identity
    need(len(args)==(3 if check else 2),'R2_USAGE: ARCHIVE REFERENCE [DIGEST]')
    old,rows,payload,bank,ref,bank_pin=humanup_r2_inputs(*args[:2])
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         rt.git('rev-parse','HEAD^^')==HUMANUP_R2_PARENT and
         rt.git('rev-parse','HEAD^:research/active_recovery/stage_b_contact.py')==HUMANUP_R2_V1_SOURCE_BLOB and
         not rt.git('status','--porcelain','--untracked-files=no'),'R2_SOURCE_TREE')
    boot=ssrpc_bootstrap_identity(rt.ROOT)
    need(boot==old['bootstrap'],'R2_BOOTSTRAP_DRIFT')
    launcher=os.environ.get('IARL_HUMANUP_R2_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'R2_LAUNCHER')
    plan={k:old[k] for k in ('worker_jax_platforms','nvcc','brax_train_sha256','parent_config','parent_reward',
        'reset_penetration_limit_m','cp3_pd','recovery_parent','recovery_check','progressive','redesign_gain','reference')}
    plan.update(schema='IARL_HUMANUP_R2_P0_P1_CLOCK_R1',source=rt.git('rev-parse','HEAD'),bootstrap=boot,
        p0_wrapper=dict(source=humanup_r2_wrapper_pin(),git_blob=HUMANUP_R2_WRAPPER_BLOB,
                        episode_length=HUMANUP_R2_HORIZON+1,action_repeat=1,vmap_lanes=1,autoreset=False),
        launcher_sha256=launcher,archive_sha256=HUMANUP_R2_SHA,bank=bank_pin,policies=rows,
        seed=2601921,horizon=500,source_pd=HUMANUP_R2_PD,source_pd_blob=HUMANUP_PINS[
        'simulation/legged_gym/legged_gym/envs/g1track/g1waist_track_config.py'],
        p0_max_controls=6000,p1_max_controls=4000,max_physics_substeps=100000,
        nominal_no_domain_randomization=True,p1_source_pd_conditional=True,
        source_reference_ticks=400,optimizer_updates=0,training_authorized=False,
        source_pins={f:rt.receipt(rt.ROOT/f) for f in ('research/active_recovery/stage_b_contact.py',
            'research/active_recovery/terrain_runtime.py','research/active_recovery/terrain_recovery.py')},
        proposed_ppo=dict(envs=8192,controls_per_lane_min=640,transitions_min=5242880,authorized=False))
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_R2_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_R2_SCOPE=6000_MJX_MAX_4000_CPU_MAX_ZERO_SGD',flush=True)
    if not check:return
    need(args[2]==digest,'R2_OWNER_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_r2_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.record(slot/'worker.json',dict(digest=digest,training_authorized=False))
    print('IARL_HUMANUP_R2_SLOT='+str(slot),flush=True)
    api=rt.prepare_native(plan)
    p0,initial=humanup_r2_p0(api,plan,slot,bank,ref,rows,payload)
    mj,m=load_model(old,plan['cp3_pd'],apply_nvcc=False)
    pd0=humanup_r2_reference(mj,m,initial,ref,slot,'CP3_PD')
    pd1=None
    if all(r['valid'] for r in pd0) and not all(r['strict_pass'] for r in pd0):
        # New isolated model; preserve all CP3 physics, physical force limits and wrist PD.
        mj,m=load_model(old,plan['cp3_pd'],apply_nvcc=False)
        names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,int(j)) for j in m.actuator_trnid[:,0]]
        humanup_r2_apply_source_pd(m,names,plan['cp3_pd']['array_pins'])
        pd1=humanup_r2_reference(mj,m,initial,ref,slot,'SOURCE_PD')
    decision=humanup_r2_decision(p0,pd0,pd1)
    rt.record(slot/'complete.json',dict(**decision,p0=p0,p1_cp3=pd0,p1_source_pd=pd1,
        p0_controls=sum(r['controls'] for r in p0),p1_controls=sum(r['controls'] for r in pd0+(pd1 or [])),
        p1_substeps=sum(r['substeps'] for r in pd0+(pd1 or [])),plan_sha256=digest))
    print('IARL_HUMANUP_R2_STATUS='+decision['status'],flush=True)


# HumanUP-R3 M0 — source-backed geometry-only diagnostic, no policy/SGD.
HUMANUP_R3_ARCHIVE_SHA='16b51fd304e437fb709553618bdf7c17f707cf0602072cacbe6210c0a0a41144'
HUMANUP_R3_R2_DIGEST='a49dadf19db9d2d996a020a8a91bbc057c29564443491ef0676028d8b44ecb0b'
HUMANUP_R3_PARENT='92439726650ddc73aa408a5119ac1be6fde91d4c'
HUMANUP_R3_HORIZON=150
HUMANUP_R3_STATIC_TICKS=(0,117,124,130,150)
HUMANUP_R3_STAGE1_CONFIG='simulation/legged_gym/legged_gym/envs/g1waist/g1waist_up_config.py'
HUMANUP_R3_PREFIX='iarl_humanup_r2_'+HUMANUP_R3_R2_DIGEST


def humanup_r3_archive(path):
    """Re-use exact R2 reset + four source-PD native trajectories, not P0
    policies or optimizer states. All retained members authenticated."""
    path=Path(path);need(path.is_file() and not path.is_symlink() and path.stat().st_size<128*1024**2,'R3_ARCHIVE')
    raw=path.read_bytes();need(pin(raw)['sha256']==HUMANUP_R3_ARCHIVE_SHA,'R3_ARCHIVE_SHA')
    names=['plan.json','complete.json','p0_reset.npz','p1_SOURCE_PD_model.json',
           'p1_SOURCE_PD_report.json']+[f'p1_SOURCE_PD_{k}.npz' for k in range(4)]
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        files={}
        for m in tf:
            leading=HUMANUP_R3_PREFIX+'/'
            if not m.name.startswith(leading):continue
            key=m.name[len(leading):]
            if key not in names:continue
            need(m.isfile() and key not in files and m.size<=8*1024**2,'R3_ARCHIVE_MEMBER')
            files[key]=tf.extractfile(m).read()
    need(set(files)==set(names),'R3_ARCHIVE_COVERAGE')
    p,e,model,report=[json.loads(files[k]) for k in ('plan.json','complete.json','p1_SOURCE_PD_model.json','p1_SOURCE_PD_report.json')]
    need(rt.sha(rt.canonical(p))==HUMANUP_R3_R2_DIGEST==e['plan_sha256'] and
         p['source']==HUMANUP_R3_PARENT and p['cp3_pd']['model_sha256']==tr.CP3_PD_SHA and
         e['optimizer_updates']==0 and not e['training_authorized'] and e['p1_substeps']==40000 and
         report==e['p1_source_pd'] and len(report)==4,'R3_ARCHIVE_BINDING')
    def unpack(k):
        with np.load(io.BytesIO(files[k]),allow_pickle=False) as z:out={key:z[key] for key in z.files}
        need(all(np.isfinite(v).all() for v in out.values()),'R3_ARCHIVE_FINITE')
        return out
    initial=unpack('p0_reset.npz')
    need(set(initial)=={'qpos','qvel','ctrl'} and all(initial[k].shape==(4,n) for k,n in
         [('qpos',36),('qvel',35),('ctrl',29)]) and np.allclose(initial['qpos'][:,7:],initial['ctrl'],rtol=0,atol=2e-6),'R3_RESET_ABI')
    trajectories=[]
    for i,r in enumerate(report):
        k=f'p1_SOURCE_PD_{i}.npz'
        need(r['pose']==i and r['controls']==500 and r['substeps']==5000 and r['valid'] and pin(files[k])==r['trace'],'R3_TRACE_PIN')
        z=unpack(k)
        for key,shape in [('qpos',(500,36)),('qvel',(500,35)),('ctrl',(500,29)),('loads',(500,5)),
                          ('up',(500,)),('substeps',(5000,14))]:
            need(z[key].shape==shape,'R3_TRACE_ABI_'+key)
        need(z['contacts'].ndim==2 and z['contacts'].shape[1]==12 and
             np.array_equal(z['substeps'][:,0],np.repeat(np.arange(1,501),10)) and
             np.array_equal(z['substeps'][:,1],np.tile(np.arange(1,11),500)),'R3_SUBSTEP_ABI')
        trajectories.append(z)
    return p,initial,trajectories,model,{k:pin(v) for k,v in files.items()}


def humanup_r3_source_geometry(urdf):
    import xml.etree.ElementTree as ET
    # ElementTree deliberately excludes XML comments. The source has a
    # visual mesh and a COMMENTED mesh collision, not a second collision.
    tree=ET.fromstring(urdf);out={}
    for side in ('left','right'):
        link=side+'_hip_yaw_link';nodes=tree.findall("./link[@name='"+link+"']")
        need(len(nodes)==1,'R3_SOURCE_LINK_'+side)
        cols=nodes[0].findall('collision')
        need(len(cols)==1,'R3_SOURCE_HIP_COLLISIONS_'+side)
        c=cols[0];geos=c.findall('geometry');origins=c.findall('origin')
        need(len(geos)==len(origins)==1 and len(geos[0])==1 and
             geos[0][0].tag=='cylinder','R3_SOURCE_HIP_CYLINDER_'+side)
        o=origins[0];g=geos[0][0]
        spec=dict(link=link,xyz=list(map(float,o.get('xyz','').split())),
                  rpy=list(map(float,o.get('rpy','').split())),radius=float(g.get('radius')),
                  length=float(g.get('length')),active_collision='cylinder',mesh_collision=False)
        need(spec==tr.humanup_r3_expected_hip(side),'R3_SOURCE_HIP_SPEC_'+side)
        out[side]=spec
    return out


def humanup_r3_upstream(checkout):
    """Read git objects only. Never import Isaac Gym or execute remote code.
    The pinned config is the M1 contract, not a claim of reward parity."""
    import ast
    checkout=Path(checkout).resolve()
    def git(*args):return subprocess.check_output(['git','-C',str(checkout),*args],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'R3_UPSTREAM_COMMIT')
    def read(path,expected=None):
        raw=git('show',HUMANUP_COMMIT+':'+path)
        blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if expected is not None:need(blob==expected,'R3_UPSTREAM_BLOB')
        return raw,dict(git_blob=blob,**pin(raw))
    urdf,u=read(HUMANUP_URDF,HUMANUP_PINS[HUMANUP_URDF])
    cfg,c=read(HUMANUP_R3_STAGE1_CONFIG,HUMANUP_PINS[HUMANUP_R3_STAGE1_CONFIG])
    # Source expressions preserve inherited/nonliteral values without eval.
    sections={}
    def walk(node,path=()):
        for n in node.body:
            if isinstance(n,ast.ClassDef):walk(n,path+(n.name,))
            elif isinstance(n,ast.Assign) and path:
                for t in n.targets:
                    if isinstance(t,ast.Name):sections['.'.join(path+(t.id,))]=ast.unparse(n.value)
    walk(ast.parse(cfg.decode()))
    need(len(sections)>20,'R3_SOURCE_CONFIG_AST')
    source_dir=HUMANUP_R3_STAGE1_CONFIG.rsplit('/',1)[0]
    base_dir=source_dir.rsplit('/',1)[0]+'/base'
    paths=git('ls-tree','-r','--name-only',HUMANUP_COMMIT,'--',source_dir,base_dir).decode().splitlines()
    implementation={};functions={}
    for path in paths:
        if path.endswith('.py') and path!=HUMANUP_R3_STAGE1_CONFIG:
            body,implementation[path]=read(path)
            # Capture names of inherited rewards/obs/reset/controller methods
            # without importing or guessing reward formulas.
            functions[path]=sorted({n.name for n in ast.walk(ast.parse(body.decode()))
                if isinstance(n,ast.FunctionDef) and (n.name.startswith('_reward_') or
                   n.name in ('compute_observations','_compute_torques','reset_idx','check_termination','step'))})
    need(any(k.startswith(source_dir+'/') for k in implementation),'R3_SOURCE_IMPLEMENTATION')
    return dict(commit=HUMANUP_COMMIT,urdf=u,stage1_config=c,config_expressions=sections,
                implementation_files=implementation,implementation_functions=functions,
                hip_geometry=humanup_r3_source_geometry(urdf))


def humanup_r3_stage1_target(xp,action,default,ids,low,high):
    """Held source-scale 23-action mapping for M1, not connected to PPO.
    Six other joints are neutral position targets, NOT physical fixed joints.
    Target clamp is an explicit G1 safety adaptation; no tanh/full-range map."""
    a=xp.asarray(action);d=xp.asarray(default);ids=xp.asarray(ids)
    if a.shape!=(23,) or d.shape!=(29,) or ids.shape!=(23,):
        raise ValueError('R3_STAGE1_ACTION_ABI')
    # Matrix projection works for both NumPy and JAX without mutating input.
    projection=(xp.arange(29)[:,None]==ids[None,:]).astype(d.dtype)
    target=projection@(d[ids]+.5*xp.clip(a,-5.,5.))
    return xp.clip(target,low,high)


def humanup_r3_normal_edges(xp,force,geom,dim,address,dist,margin,*,strict_lt=False):
    """Pyramidal constraints: 1 normal for dim1, four edges for dim3.
    Missing/unsupported/invalid addresses are explicitly not measurements.
    Use for new route, leave the consumed R2 telemetry untouched.
    When strict_lt=True, match pinned MJX 3.2.7 strict dist < includemargin boundary.
    """
    n=force.shape[0]
    if n<1:raise ValueError('R3_EMPTY_EFC')
    act_cmp=(dist<margin) if strict_lt else (dist<=margin)
    valid=xp.all(geom>=0,axis=-1)&(address>=0)&act_cmp
    count=xp.where(dim==1,1,xp.where(dim==3,4,0))
    fits=(count>0)&(address<=n-count)
    ix=xp.clip(address[:,None]+xp.arange(4),0,n-1)
    used=xp.arange(4)[None,:]<count[:,None]
    raw=xp.where(used,force[ix],0.)
    good=valid&fits&xp.all(~used|(xp.isfinite(raw)&(raw>=0.)),axis=1)
    edges=xp.where(good[:,None],raw,0.)
    return dict(valid=good,unsupported_active=valid&~good,edges=edges,normal=xp.sum(edges,axis=1))


def humanup_r3_sample(cm,d,hip,tick,sub):
    g=cm.measure(d);contacts=[];hip_n=0.
    for i in range(d.ncon):
        c=d.contact[i];a,b=sorted((int(c.geom1),int(c.geom2)))
        w=np.zeros(6)
        if c.efc_address>=0:cm.mj.mj_contactForce(cm.m,d,i,w)
        need(np.isfinite(w).all() and np.isfinite(c.dist),'R3_CONTACT_FORCE')
        if c.efc_address>=0 and cm.floor in (a,b) and (a in hip or b in hip):hip_n+=max(0.,w[0])
        contacts.append([int(tick),int(sub),a,b,float(c.dist),int(c.dim),int(c.efc_address),*map(float,w)])
    # signed gap and raw force remain separate (dim1 is decoded by the
    # official CPU mj_contactForce, no masked zero interpreted as real load).
    need(all(np.isfinite(g[k]).all() for k in ('qpos','qvel','ctrl','actuator','loads','com')) and
         all(np.isfinite(g[k]) for k in ('ground_gap','joint_excess','force_excess','ctrl_excess','forbidden_gap')) and
         not g['warnings'],'R3_NATIVE_FINITE')
    up=float(d.site_xmat[cm.site].reshape(3,3)[2,2]);need(np.isfinite(up),'R3_UP_FINITE')
    return g,up,float(hip_n/cm.bw),contacts


def humanup_r3_static(cm,initial,retained,hip,slot,label):
    rows=[];contacts=[]
    for lane,z in enumerate(retained):
        for tick in HUMANUP_R3_STATIC_TICKS:
            q,v,u=(initial[k][lane] if tick==0 else z[k][tick-1] for k in ('qpos','qvel','ctrl'))
            d=cm.data(q,v,u);cm.mj.mj_forward(cm.m,d)
            g,up,h,c=humanup_r3_sample(cm,d,hip,tick,0)
            gaps=cm.gap(d,cm.ground)
            rows.append(dict(pose=lane,control=tick,qpos=q.tolist(),ground_gap_m=g['ground_gap'],
                             ground_geom_ids=cm.ground.tolist(),ground_gaps_m=gaps.tolist(),
                             hip_geom_ids=[int(i) for i in sorted(hip)],hip_min_gap_m=float(cm.gap(d,sorted(hip)).min()),
                             hip_bw=h,foot_bw=float(sum(g['loads'][:2])),up=up,
                             joint_excess_rad=g['joint_excess'],interleg_gap_m=g['forbidden_gap']))
            contacts.extend([[lane,*x] for x in c])
    rt.record(slot/f'static_{label}.json',dict(rows=rows,contacts=contacts,
              scope='same qpos/qvel/ctrl, cold mj_forward, not continuous dynamics or force parity'))
    return rows


def humanup_r3_replay(cm,initial,retained,hip,slot):
    """Only candidate rollout; reuse archived baseline. One uninterrupted
    150-control rollout per lane; no reset/replay of full R2 or warmstart injection."""
    out=[]
    for lane,z in enumerate(retained):
        d=cm.data(*(initial[k][lane] for k in ('qpos','qvel','ctrl')));cm.mj.mj_forward(cm.m,d)
        rows=[];contacts=[];subtrace=[];reason=None;attempted=0
        for tick in range(1,HUMANUP_R3_HORIZON+1):
            d.ctrl[:]=z['ctrl'][tick-1]
            need(np.all(d.ctrl>=cm.lo-1e-9) and np.all(d.ctrl<=cm.hi+1e-9),'R3_TARGET_BOUNDS')
            for sub in range(1,11):
                attempted+=1;cm.mj.mj_step(cm.m,d);cm.mj.mj_forward(cm.m,d)
                try:g,up,h,c=humanup_r3_sample(cm,d,hip['candidate'],tick,sub)
                except RuntimeError as err:
                    reason=str(err);break
                contacts.extend(c)
                subtrace.append([tick,sub,g['ground_gap'],g['joint_excess'],g['force_excess'],g['ctrl_excess'],
                                 g['forbidden_gap'],float(d.qpos[2]),up,h,*g['loads']])
                # Same R2 hard numerical/root-speed limits; strict CP3 gates
                # assessed separately, not relaxed based on geometry.
                if np.linalg.norm(d.qvel[:3])>2.5 or not 0<=d.qpos[2]<=1.2 or g['force_excess']>GATES['force_nm']:
                    reason='R3_PHYSICAL_STOP';break
            if reason is not None:break
            rows.append(dict(qpos=g['qpos'],qvel=g['qvel'],ctrl=g['ctrl'],loads=g['loads'],
                             joint_torque=g['actuator'],up=up,hip_bw=h,com=g['com']))
        arr={k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
        if reason is not None:
            # Preserve the exact attempted state, including nonfinite failure.
            arr.update(fault_qpos=d.qpos.copy(),fault_qvel=d.qvel.copy(),fault_ctrl=d.ctrl.copy(),
                       fault_torque=d.qfrc_actuator.copy())
        arr['contacts']=np.asarray(contacts,float).reshape(-1,13)
        arr['substeps']=np.asarray(subtrace,float).reshape(-1,15)
        buf=io.BytesIO();np.savez_compressed(buf,**arr);receipt=rt.write(slot/f'candidate_{lane}.npz',buf.getvalue())
        # Baseline same time window (not matched dynamical states). The
        # baseline hip load is recomputed using actual archived contact IDs.
        old=z['substeps'];base_window=(old[:,0]>=118)&(old[:,0]<=130)
        b=z['contacts'];mask=(b[:,0]>=118)&(b[:,0]<=130)&(b[:,5]>=0)
        historical_hip=np.isin(b[:,2:4],list(hip['baseline'])).any(axis=1)&np.isin(b[:,2:4],cm.floor).any(axis=1)
        summary=dict(pose=lane,controls=len(rows),attempted_substeps=attempted,stop=reason,trace=receipt,
                      baseline=dict(hip_bw=float(b[mask&historical_hip,6].sum()/(130*cm.bw)),
                                    foot_bw=float(old[base_window,9:11].sum(axis=1).mean()),
                                    min_gap_m=float(old[old[:,0]<=HUMANUP_R3_HORIZON,5].min()),
                                    max_joint_excess_rad=float(old[old[:,0]<=HUMANUP_R3_HORIZON,2].max()),
                                    max_up=float(z['up'][:HUMANUP_R3_HORIZON].max()),
                                    max_pelvis_m=float(z['qpos'][:HUMANUP_R3_HORIZON,2].max())))
        if len(rows)==HUMANUP_R3_HORIZON:
            a=arr['substeps'];window=(a[:,0]>=118)&(a[:,0]<=130)
            summary['candidate']=dict(hip_bw=float(a[window,9].mean()),foot_bw=float(a[window,10:12].sum(1).mean()),
                  min_gap_m=float(a[:,2].min()),max_joint_excess_rad=float(a[:,3].max()),
                  max_up=float(arr['up'].max()),max_pelvis_m=float(arr['qpos'][:,2].max()),
                  min_interleg_gap_m=float(a[:,6].min()),strict_geometry=bool(np.all(a[:,2]>=-GATES['contact_penetration_m']) and
                      np.all(a[:,3]<=GATES['joint_rad']) and np.all(a[:,4]<=GATES['force_nm']) and
                      np.all(a[:,5]<=GATES['joint_rad']) and np.all(a[:,6]>=0)))
        out.append(summary);print('HUMANUP_R3_LANE',summary,flush=True)
    return out


def humanup_r3_cpu_import_preflight(plan):
    """Reuse the pinned native shim, then exercise the real CPU import path.

    Unlike the GPU PPO bootstrap this never registers a CUDA backend, loads
    a policy, constructs a model, or advances physics. Both plan and check
    must pass in their own process before a digest or slot is issued.
    """
    need(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
         'jax' not in sys.modules and 'jaxlib' not in sys.modules,'R3_CPU_PREIMPORT')
    mujoco,_,_=load_model_imports(plan,apply_nvcc=True,log_nvcc=True)
    import jax
    import jaxlib
    backend=jax.default_backend()
    need(jax.__version__==jaxlib.__version__=='0.4.35' and backend=='cpu' and
         not jax.config.x64_enabled,'R3_CPU_RUNTIME')
    receipt=dict(jax=jax.__version__,jaxlib=jaxlib.__version__,mujoco=mujoco.__version__,
                 backend=backend,x64=False,nvcc=plan['nvcc'])
    print('IARL_HUMANUP_R3_CPU_IMPORT_OK',receipt,flush=True)
    return receipt


def humanup_r3_model_preflight(p,src,old_model):
    """Compile and authenticate both native CPU models, but integrate zero steps."""
    # This process has already applied the shim and imported Playground/JAX.
    mj,m=load_model(p,p['cp3_pd'],apply_nvcc=False)
    mj,variant,model_receipt=load_model(p,p['cp3_pd'],apply_nvcc=False,r3_hip_geometry=src['hip_geometry'])
    # Same source PD, fresh native state. Verify actual archive joint order and gains.
    for mod in (m,variant):
        names=[mj.mj_id2name(mod,mj.mjtObj.mjOBJ_JOINT,int(i)) for i in mod.actuator_trnid[:,0]]
        need(names==old_model['joints'],'R3_JOINT_ORDER')
        humanup_r2_apply_source_pd(mod,names,p['cp3_pd']['array_pins'])
        need(np.array_equal(mod.actuator_gainprm[:,0],old_model['kp']) and
             np.array_equal(-mod.actuator_biasprm[:,2],old_model['kd']) and
             np.array_equal(mod.jnt_actfrcrange[1:],old_model['force_range']) and
             np.array_equal(mod.actuator_ctrlrange,old_model['ctrl_range']),'R3_PD_ARCHIVE_PARITY')
    base_hip={int(m.geom('recovery_'+side+'_hip_yaw').id) for side in ('left','right')}
    cand_hip={int(c['proxy_id']) for c in model_receipt['changes']}
    cm=ContactModel(mj,m);cv=ContactModel(mj,variant)
    need(cm.bw==cv.bw and cm.floor==cv.floor and base_hip==cand_hip and
         np.array_equal(cm.ground,cv.ground) and cm.forbidden==cv.forbidden,'R3_MATCHED_PAIR_ABI')
    model_receipt.update(baseline_ground_pairs=cm.ground.tolist(),candidate_ground_pairs=cv.ground.tolist(),
                        baseline_forbidden_pairs=[[int(a),int(b)] for a,b in sorted(cm.forbidden)],
                        baseline_geom_names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,i) for i in range(m.ngeom)],
                        candidate_geom_names=[mj.mj_id2name(variant,mj.mjtObj.mjOBJ_GEOM,i) for i in range(variant.ngeom)],
                        source_pd_kp=variant.actuator_gainprm[:,0].tolist(),source_pd_kd=(-variant.actuator_biasprm[:,2]).tolist(),
                        bodyweight_n=cv.bw)
    # Strict canonical serializer catches unsupported types and nonfinite
    # values before the one-use authorization exists; never stringify IDs.
    raw=rt.canonical(model_receipt)
    print('IARL_HUMANUP_R3_MODEL_RECEIPT_OK '+rt.sha(raw),flush=True)
    return cm,cv,base_hip,cand_hip,raw


def humanup_r3(args,*,check=False):
    need(len(args)==(3 if check else 2),'R3_USAGE: R2_ARCHIVE HUMANUP_CHECKOUT [DIGEST]')
    p,initial,z,old_model,archive_pins=humanup_r3_archive(args[0])
    src=humanup_r3_upstream(args[1]);boot=bootstrap()
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no'),'R3_TREE')
    # Allow the prior documentation-only review commit, but preserve the
    # exact R2 source ancestor. The launcher separately checks reviewed diff.
    need(subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_R3_PARENT,rt.git('rev-parse','HEAD')],
                        cwd=rt.ROOT,check=False).returncode==0,'R3_PARENT')
    launcher=os.environ.get('IARL_HUMANUP_R3_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'R3_LAUNCHER')
    cpu_import=humanup_r3_cpu_import_preflight(p)
    cm,cv,base_hip,cand_hip,model_raw=humanup_r3_model_preflight(p,src,old_model)
    plan=dict(schema='IARL_HUMANUP_R3_M0_CYLINDER_ONLY_CPU_V4',source=rt.git('rev-parse','HEAD'),
         model_receipt_sha256=rt.sha(model_raw),
         launcher_sha256=launcher,bootstrap=boot,cpu_import=cpu_import,archive_sha256=HUMANUP_R3_ARCHIVE_SHA,
         prior_plan=HUMANUP_R3_R2_DIGEST,archive_members=archive_pins,upstream=src,cp3_model=tr.CP3_PD_SHA,
         unchanged='source PD, torque limits, initial states, exact archived targets, all original contact pairs, timestep and solver',
         static_ticks=list(HUMANUP_R3_STATIC_TICKS),static_max_forward=40,replay_initial_forward_max=4,
         max_candidate_controls=4*HUMANUP_R3_HORIZON,max_physics_substeps=4*HUMANUP_R3_HORIZON*10,
         optimizer_updates=0,training_authorized=False,source_stage1_status='HELD_CONTRACT_ONLY',
         proposed_ppo=dict(envs=8192,controls_per_lane_min=640,authorized=False),
         source_pins={f:rt.receipt(rt.ROOT/f) for f in ('research/active_recovery/stage_b_contact.py',
                      'research/active_recovery/terrain_recovery.py','research/active_recovery/terrain_runtime.py')})
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_R3_COLLISION=2_HIP_CYLINDERS_ONLY_ALL_PAIRS_UNCHANGED_NO_MESH',flush=True)
    print('IARL_HUMANUP_R3_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_R3_SCOPE=40_STATIC_FORWARD_MAX_600_CPU_CONTROLS_MAX_ZERO_SGD',flush=True)
    if not check:return
    need(args[2]==digest,'R3_OWNER_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_r3_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan)
    rt.write(slot/'model.json',model_raw)
    a=humanup_r3_static(cm,initial,z,base_hip,slot,'baseline')
    b=humanup_r3_static(cv,initial,z,cand_hip,slot,'candidate')
    # Candidate must not introduce a worse reset penetration than the
    # original beyond the pre-existing 3 mm engineering tolerance;
    # absolute R2 reset cap also retained. No lift/re-seat of initial state.
    ready=all(y['ground_gap_m']>=min(-GATES['contact_penetration_m'],x['ground_gap_m']) and
              y['ground_gap_m']>=-p['reset_penetration_limit_m'] and
              y['hip_min_gap_m']>=min(-GATES['contact_penetration_m'],x['hip_min_gap_m'])
              for x,y in zip(a,b) if x['control']==0)
    static_delta=[dict(pose=x['pose'],control=x['control'],gap_delta_m=y['ground_gap_m']-x['ground_gap_m'],
                       hip_gap_delta_m=y['hip_min_gap_m']-x['hip_min_gap_m'],
                       hip_bw_delta=y['hip_bw']-x['hip_bw'],foot_bw_delta=y['foot_bw']-x['foot_bw'])
                  for x,y in zip(a,b)]
    # replay helper receives both ID sets; candidate sample needs only candidate IDs.
    out=humanup_r3_replay(cv,initial,z,dict(baseline=base_hip,candidate=cand_hip),slot) if ready else []
    status='HOLD_RESET_GEOMETRY' if not ready else ('REVIEW_MATCHED_GEOMETRY_EVIDENCE' if
             all(r['controls']==HUMANUP_R3_HORIZON and r['stop'] is None for r in out) else 'HOLD_PARTIAL_NATIVE')
    rt.record(slot/'complete.json',dict(status=status,static_delta=static_delta,reset_eligible=ready,lanes=out,
                  candidate_controls=sum(r['controls'] for r in out),
                  candidate_substeps=sum(r['attempted_substeps'] for r in out),
                  baseline_replay_controls=0,optimizer_updates=0,training_authorized=False,
                  scientific_recovery=False,stage1_status='HELD_SOURCE_CONTRACT_ONLY',plan_sha256=digest))
    print('IARL_HUMANUP_R3_STATUS='+status,flush=True)

# M1 consumes M0 and R2 as immutable evidence; no replay or native import.
HUMANUP_M1_M0_SHA='a2bd77ed6621c763fd724dfdee0ea21a4890dfbf0814d654abf5e78aeb82eca0'
HUMANUP_M1_M0_DIGEST='0ff4321d5990d175e879c5bb2fd18b6d035c87e4d1cbc08c0bf9ad57d6600426'
HUMANUP_M1_M0_HEAD='6dc2d3ec739715840cbadbe750029799b71b3233'
HUMANUP_M1_M0_MODEL='1db1f733b97e0b977a09cbe8c7570a409115953877f4a7c7c23972807810db28'
HUMANUP_M1_M0_COMPLETE='299020edf37794f6b31fc7ae98d685f198b5780edad937c8f1b9004fc353da01'
HUMANUP_M1_M0_LAUNCHER='3339e2ab176b250a62363fa3898bc87f8e19e2f4c362dd82aa1c01b8739d00dd'
HUMANUP_M1_BASE='simulation/legged_gym/legged_gym/envs/'
HUMANUP_M1_RSL='simulation/rsl_rl/rsl_rl/'
HUMANUP_M1_SOURCE_PINS={
    HUMANUP_M1_BASE+'g1waist/g1waist_up.py':'8afe410d4454fdef19e603e9d9aabe7b733b0d43',
    HUMANUP_R3_STAGE1_CONFIG:HUMANUP_PINS[HUMANUP_R3_STAGE1_CONFIG],
    HUMANUP_URDF:HUMANUP_PINS[HUMANUP_URDF],
    HUMANUP_M1_BASE+'base/humanoid.py':'4f5d7ee0f580fd5a00861d882caa0d0d8f3a3c28',
    HUMANUP_M1_BASE+'base/humanoid_config.py':'d0ff846f7a319e9573c447916ae51bd3c14bb7bc',
    HUMANUP_M1_BASE+'base/legged_robot.py':'923c0680dd47ba0ec14dd9577b2ad4b52fcd6de8',
    HUMANUP_M1_BASE+'base/legged_robot_config.py':'7ddc82c19c47e1eed77326906da753335609b54d',
    HUMANUP_M1_RSL+'algorithms/ppo_rma.py':'024db6e35b6cacaa3100c4277b8ddc16946e490a',
    HUMANUP_M1_RSL+'modules/actor_critic_rma.py':'37cc4339810a879d26332b793362271757802c5f',
    HUMANUP_M1_RSL+'runners/on_policy_runner.py':'f676e13d16865e948c12d22f8777e97508553145',
    HUMANUP_M1_RSL+'storage/rollout_storage.py':'6f7a20a7caced279d8a44fdcc50ab024bb678a49',
    HUMANUP_M1_RSL+'utils/running_mean_std.py':'de7af9177d6916c2803b4aabb6f3f4e0d9011e7f'}


def humanup_m1_m0_evidence(r3,r2):
    """Validate exact M0 receipts, matched targets, raw control/substep grids.
    Return authenticated reset bank and model ABI, not a physics admission.
    Never extract archives to paths or run retained target streams.
    """
    rp,initial,old,old_model,retained_pins=humanup_r3_archive(r2)
    path=Path(r3)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<8*1024**2,'M1_M0_ARCHIVE')
    raw=path.read_bytes();need(pin(raw)['sha256']==HUMANUP_M1_M0_SHA,'M1_M0_HASH')
    prefix='iarl_humanup_r3_'+HUMANUP_M1_M0_DIGEST+'/'
    wanted={'plan.json','model.json','complete.json','static_baseline.json','static_candidate.json',
            *[f'candidate_{i}.npz' for i in range(4)]}
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            if not member.name.startswith(prefix):continue
            key=member.name[len(prefix):]
            need(key in wanted and key not in files and member.isfile() and member.size<4*1024**2,'M1_M0_MEMBER')
            files[key]=tf.extractfile(member).read()
    need(set(files)==wanted,'M1_M0_COVERAGE')
    p,m,c=[json.loads(files[k]) for k in ('plan.json','model.json','complete.json')]
    need(rt.sha(rt.canonical(p))==HUMANUP_M1_M0_DIGEST==c['plan_sha256'] and
         p['source']==HUMANUP_M1_M0_HEAD and p['schema']=='IARL_HUMANUP_R3_M0_CYLINDER_ONLY_CPU_V4' and
         rt.sha(files['model.json'])==p['model_receipt_sha256']==HUMANUP_M1_M0_MODEL and
         rt.sha(files['complete.json'])==HUMANUP_M1_M0_COMPLETE and
         p['launcher_sha256']==HUMANUP_M1_M0_LAUNCHER and p['archive_members']==retained_pins and
         p['archive_sha256']==HUMANUP_R3_ARCHIVE_SHA and p['prior_plan']==HUMANUP_R3_R2_DIGEST and
         p['cp3_model']==tr.CP3_PD_SHA and p['upstream']['commit']==HUMANUP_COMMIT,'M1_M0_BINDING')
    need(c['status']=='REVIEW_MATCHED_GEOMETRY_EVIDENCE' and c['reset_eligible'] and
         not c['scientific_recovery'] and not c['training_authorized'] and not p['training_authorized'] and
         c['optimizer_updates']==0 and c['baseline_replay_controls']==0 and
         c['candidate_controls']==600 and c['candidate_substeps']==6000 and len(c['lanes'])==4,'M1_M0_STATUS')
    for k in ('static_baseline.json','static_candidate.json'):
        static=json.loads(files[k]);rows=static['rows']
        need(len(rows)==20 and len(static['contacts'])>0,'M1_M0_STATIC')
        for row,(lane,tick) in zip(rows,((i,t) for i in range(4) for t in HUMANUP_R3_STATIC_TICKS)):
            expected=initial['qpos'][lane] if tick==0 else old[lane]['qpos'][tick-1]
            need(row['pose']==lane and row['control']==tick and np.array_equal(row['qpos'],expected),'M1_M0_STATIC_STATE')
    results=[]
    for i,lane in enumerate(c['lanes']):
        key=f'candidate_{i}.npz';need(lane['pose']==i and lane['trace']==pin(files[key]) and
              lane['controls']==150 and lane['attempted_substeps']==1500 and lane['stop'] is None,'M1_M0_TRACE_PIN')
        with np.load(io.BytesIO(files[key]),allow_pickle=False) as z:
            a={k:z[k] for k in z.files}
        need(all(np.isfinite(v).all() for v in a.values()) and
             a['qpos'].shape==(150,36) and a['qvel'].shape==(150,35) and a['ctrl'].shape==(150,29) and
             a['substeps'].shape==(1500,15) and a['joint_torque'].shape==(150,29) and
             a['contacts'].ndim==2 and a['contacts'].shape[1]==13 and
             np.array_equal(a['ctrl'],old[i]['ctrl'][:150]) and
             np.array_equal(a['substeps'][:,0],np.repeat(np.arange(1,151),10)) and
             np.array_equal(a['substeps'][:,1],np.tile(np.arange(1,11),150)),'M1_M0_TRACE_ABI')
        s=a['substeps'];window=(s[:,0]>=118)&(s[:,0]<=130)
        strict=bool(np.all(s[:,2]>=-GATES['contact_penetration_m']) and
                    np.all(s[:,3]<=GATES['joint_rad']) and np.all(s[:,4]<=GATES['force_nm']) and
                    np.all(s[:,5]<=GATES['joint_rad']) and np.all(s[:,6]>=0.))
        need(strict==lane['candidate']['strict_geometry'] and not strict,'M1_M0_STRICT')
        results.append(dict(pose=i,strict_geometry=strict,max_pelvis_m=float(a['qpos'][:,2].max()),
            final_pelvis_m=float(a['qpos'][-1,2]),max_up=float(a['up'].max()),
            hip_bw=float(s[window,9].mean()),foot_bw=float(s[window,10:12].sum(1).mean()),
            worst_ground_gap_m=float(s[:,2].min()),joint_excess_rad=float(s[:,3].max()),
            excess_penetration_substeps=int(np.sum(s[:,2]<-GATES['contact_penetration_m'])),
            baseline=lane['baseline']))
    return dict(archive=pin(raw),members={k:pin(v) for k,v in files.items()},
                retained_r2=retained_pins,lanes=results,source=p['source'],
                model_pinned_but_not_admitted=True),initial,old_model


def humanup_m1_world_contact(xp,force,geom,dim,address,dist,margin,frame,friction,geom_body,nbody,*,strict_lt=False):
    """New held MJX pyramidal world-net contact decoder.

    Contact frame rows are normal/tangent vectors. Positive force acts on
    geom2, negative on geom1. Decode tangential edges using the two friction
    coefficients; do not equate sum of normal forces with net foot force.
    Invalid active constraints invalidate the sample, never zero-as-evidence.
    Only dim1/3 pyramid is supported; caller checks actual cone/model ABI.
    When strict_lt=True, use strict dist < margin matching pinned MJX 3.2.7.
    """
    n=geom.shape[0]
    if (geom.shape!=(n,2) or frame.shape!=(n,3,3) or friction.ndim!=2 or
            friction.shape[0]!=n or friction.shape[1]<2 or geom_body.ndim!=1 or len(geom_body)<1 or nbody<1):
        raise ValueError('M1_CONTACT_ABI')
    z=humanup_r3_normal_edges(xp,force,geom,dim,address,dist,margin,strict_lt=strict_lt)
    act_cmp=(dist<margin) if strict_lt else (dist<=margin)
    active=xp.all(geom>=0,axis=1)&act_cmp
    # Address -1 for active geometry is unknown force, not measured zero.
    mu=friction[:,:2];e=z['edges']
    orth=xp.matmul(frame,xp.swapaxes(frame,-1,-2))
    good=z['valid']&xp.all(geom<len(geom_body),axis=1)&xp.all(xp.isfinite(frame),axis=(1,2))&(
        xp.max(xp.abs(orth-xp.eye(3,dtype=frame.dtype)),axis=(1,2))<1e-4)&(
        (dim==1)|xp.all(xp.isfinite(mu)&(mu>=0.),axis=1))
    ids=geom_body[xp.clip(geom,0,len(geom_body)-1)]
    good=good&xp.all((ids>=0)&(ids<nbody),axis=1)
    tangent=xp.where((good&(dim==3))[:,None],
        xp.stack((e[:,0]-e[:,1],e[:,2]-e[:,3]),axis=1)*mu,0.)
    local=xp.concatenate((z['normal'][:,None],tangent),axis=1)
    world=xp.where(good[:,None],xp.sum(local[:,:,None]*frame,axis=1),0.)
    sign=(xp.arange(nbody)[:,None]==ids[None,:,1]).astype(world.dtype)-(
          xp.arange(nbody)[:,None]==ids[None,:,0]).astype(world.dtype)
    return dict(valid=good,unknown_active=active&~good,normal=xp.where(good,z['normal'],0.),
                contact_world=world,body_net=sign@world,edges=e)


def humanup_m1_source_contract(read):
    """Read pinned blobs via supplied read(path)->bytes; never import upstream.
    Check the implemented literal components against actual source AST.
    """
    import ast
    receipts={}
    for path,expected in HUMANUP_M1_SOURCE_PINS.items():
        raw=read(path)
        blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        need(blob==expected,'M1_SOURCE_BLOB_'+path)
        receipts[path]=dict(git_blob=blob,**pin(raw))
    cfg=ast.parse(read(HUMANUP_R3_STAGE1_CONFIG).decode())
    def section(node,name):
        return next(n for n in node.body if isinstance(n,ast.ClassDef) and n.name==name)
    root=section(cfg,'G1WaistHumanUPCfg')
    def values(node):
        return {n.targets[0].id:ast.literal_eval(n.value) for n in node.body if isinstance(n,ast.Assign)
                and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and
                isinstance(n.value,(ast.Constant,ast.Dict,ast.List,ast.Tuple,ast.UnaryOp))}
    rewards=section(root,'rewards');scales=values(section(rewards,'scales'))
    need(scales==tr.HUMANUP_M1_WEIGHTS and
         set(scales)&set(values(rewards)['regularization_names'])==tr.HUMANUP_M1_REGULARIZED,'M1_SOURCE_REWARD')
    defaults=values(section(root,'init_state'))['default_joint_angles']
    need(tuple(defaults)==tr.HUMANUP_JOINTS and tuple(defaults.values())==tr.HUMANUP_M1_DEFAULT,'M1_SOURCE_DEFAULT')
    need(values(section(root,'control'))['action_scale']==.5 and values(section(root,'control'))['decimation']==20
         and values(section(root,'sim'))['dt']==.001 and values(section(root,'normalization'))['clip_actions']==5 and
         not values(section(root,'domain_rand'))['drag_robot_up'] and not values(section(root,'domain_rand'))['domain_rand_general'],
         'M1_SOURCE_SETTINGS')
    import xml.etree.ElementTree as ET
    urdf=ET.fromstring(read(HUMANUP_URDF))
    joints={j.attrib['name']:j for j in urdf.findall('joint')}
    dynamic={n for n,j in joints.items() if j.get('type')=='revolute'}
    need(dynamic==set(tr.HUMANUP_JOINTS) and
         all(joints[n].get('type')=='fixed' for n in tr.HUMANUP_WRISTS),'M1_SOURCE_URDF_DOF')
    mechanism={}
    for n in tr.HUMANUP_JOINTS+tr.HUMANUP_WRISTS:
        j=joints[n];limit=j.find('limit');axis=j.find('axis');origin=j.find('origin')
        mechanism[n]=dict(type=j.get('type'),parent=j.find('parent').get('link'),
                          child=j.find('child').get('link'),origin=dict(origin.attrib) if origin is not None else {},
                          axis=None if axis is None else list(map(float,axis.get('xyz').split())),
                          limit=None if limit is None else {k:float(v) for k,v in limit.attrib.items()})
    # Actual inherited asset loader requests cylinder-to-capsule conversion,
    # and the parent controller uses 80% of imported URDF effort. These are
    # runtime source intentions; the Isaac Gym compiled geometry/efforts
    # themselves have not been measured in the target lab.
    parent=section(ast.parse(read(HUMANUP_M1_BASE+'base/humanoid_config.py').decode()),'HumanoidCfg')
    asset=values(section(parent,'asset'));terrain=values(section(parent,'terrain'))
    need(asset['collapse_fixed_joints'] and asset['replace_cylinder_with_capsule'] and
         asset['self_collisions']==0 and terrain['static_friction']==terrain['dynamic_friction']==1.,
         'M1_SOURCE_ASSET_SETTINGS')
    collisions={}
    for link in urdf.findall('link'):
        rows=[]
        for c in link.findall('collision'):
            geom=c.find('geometry');origin=c.find('origin')
            need(geom is not None and len(geom)==1,'M1_SOURCE_COLLISION')
            rows.append(dict(type=geom[0].tag,parameters=dict(geom[0].attrib),
                             origin=dict(origin.attrib) if origin is not None else {}))
        if rows:collisions[link.get('name')]=rows
    need(all(n in {x.get('name') for x in urdf.findall('link')} for n in
             ('head_link','left_ankle_roll_link','right_ankle_roll_link')),'M1_SOURCE_BODY')
    return dict(commit=HUMANUP_COMMIT,files=receipts,action=dict(size=23,raw_clip=10.,scale=.5,
        target_bound_adaptation=True,wrist_neutral_not_fixed=True,default=defaults),observations=dict(
        proprio=74,latent=54,history=[10,74],total=868,clip=100.,normalizer_clip=5.,normalizer_eps=1e-5,
        source_accumulation='float64'),reward_weights=scales,assistance=False,
        source_mechanical=dict(joints=mechanism,active_collision=collisions,
            foot_bodies=['left_ankle_roll_link','right_ankle_roll_link'],head_body='head_link',
            fixed_wrists=True,source_pd=values(section(root,'control')),
            imported_geometry_intent=dict(collapse_fixed_joints=True,replace_cylinder_with_capsule=True,
                self_collisions=0,static_friction=1.,dynamic_friction=1.,restitution=terrain['restitution']),
            torque_limit_multiplier=.8),
        source_clock=dict(sim_dt=.001,decimation=20,control_dt=.02,timeout_gt=500),
        target_clock=dict(sim_dt=.002,decimation=10,control_dt=.02,wrapper_timeout_at=500),
        source_learner=dict(network='ActorCriticRMA',algorithm='PPORMA',hidden=[512,256,128],
          privileged_encoder=[64,20],dagger_every=20,rollout=24,action_std=list(tr.HUMANUP_M1_STD)),
        status='HELD_SOURCE_KERNELS_NATIVE_BINDING_AND_LEARNER_PENDING')


def humanup_m1_mechanical_comparison(source,model):
    """Compare source effort*0.8 to historical R2/M0 force caps.
    This does not mutate either model; proposed cap never exceeds CP3.
    Real effective gear, axis and imported effort remain native gates.
    """
    mech=source['source_mechanical'];source_joints=mech['joints']
    rows=[]
    for name,kp,kd,limits in zip(model['joints'],model['kp'],model['kd'],model['force_range']):
        target=min(-float(limits[0]),float(limits[1]))
        need(target>0 and name in source_joints,'M1_FORCE_RANGE')
        row=dict(name=name,archived_kp=float(kp),archived_kd=float(kd),archive_cap_nm=target)
        j=source_joints[name]
        if j['type']=='revolute':
            effort=float(j['limit']['effort']);cap=effort*mech['torque_limit_multiplier']
            need(cap>0,'M1_SOURCE_CAP')
            groups=mech['source_pd']['stiffness']
            matches=[k for k in groups if k in name]
            need(len(matches)==1,'M1_SOURCE_GAIN_GROUP')
            group=matches[0]
            row.update(source_kp=float(groups[group]),source_kd=float(mech['source_pd']['damping'][group]),
                       source_urdf_effort_nm=effort,source_derived_cap_nm=cap,
                       archive_to_source_ratio=target/cap,proposed_isolated_cap_nm=min(target,cap))
        else:row.update(source_joint_fixed=True,proposed_isolated_cap_nm=None)
        rows.append(row)
    need(len(rows)==29,'M1_COMPARE_ABI')
    return dict(joints=rows,archive_model_changed=False,source_compiled_isaac_measured=False,
                candidate_requires_native_gate=True)


def humanup_m1_review(args):
    """Owner-usable read-only receipt, never a --plan or runtime digest."""
    need(len(args)==3,'M1_USAGE: --humanup-m1-review R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT')
    evidence,initial,model=humanup_m1_m0_evidence(*args[:2])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_UPSTREAM_COMMIT')
    source=humanup_m1_source_contract(lambda path:git('show',HUMANUP_COMMIT+':'+path))
    contract=tr.humanup_m1_actuator_contract(model['joints'],model['ctrl_range'],model['ctrl_range'])
    # Historical control range is not proof of current physical joint limits.
    receipt=dict(schema='IARL_HUMANUP_M1_HELD_SOURCE_REVIEW_1',evidence=evidence,source=source,
        archived_action_name_map={k:v.tolist() for k,v in contract.items()},reset_rows=int(len(initial['qpos'])),
        mechanical_comparison=humanup_m1_mechanical_comparison(source,model),
        model_and_learner_admitted=False,native_authorized=False,training_authorized=False,optimizer_updates=0)
    print(rt.canonical(receipt).decode(),flush=True)



# Native teacher admission. This entry point authorizes only its own new
# consumed digest; no PPO dispatch, optimizer, historical controller replay.
HUMANUP_M1_PARENT='9402aed1eb6c6f10c499a90c3e0820f56036af3b'
HUMANUP_M1_SETTLE_SUBSTEPS=800
HUMANUP_M1_SETTLE_DWELL=50


def humanup_m1_binding_source(read,old_model):
    import xml.etree.ElementTree as ET
    source=humanup_m1_source_contract(read)
    import ast
    def section(node,name):
        return next(x for x in node.body if isinstance(x,ast.ClassDef) and x.name==name)
    def values(node):
        return {x.targets[0].id:ast.literal_eval(x.value) for x in node.body
            if isinstance(x,ast.Assign) and len(x.targets)==1 and isinstance(x.targets[0],ast.Name)
            and isinstance(x.value,(ast.Constant,ast.Dict,ast.List,ast.Tuple,ast.UnaryOp))}
    parent=section(ast.parse(read(HUMANUP_M1_BASE+'base/humanoid_config.py').decode()),'HumanoidCfgPPO')
    actor=values(section(parent,'policy'));alg=values(section(parent,'algorithm'))
    child=section(ast.parse(read(HUMANUP_R3_STAGE1_CONFIG).decode()),'G1WaistHumanUPCfgPPO')
    need(actor['init_noise_std']==1. and not actor['fix_action_std'] and not actor['action_std_curriculum']
        and actor['activation']=='elu' and actor['actor_hidden_dims']==actor['critic_hidden_dims']==[512,256,128]
        and actor['priv_encoder_dims']==[64,20] and values(section(parent,'runner'))['num_steps_per_env']==24
        and values(section(child,'runner'))['algorithm_class_name']=='PPORMA'
        and values(section(child,'algorithm'))['grad_penalty_coef_schedule']==[0.,0.,700,1000]
        and all(alg[k]==v for k,v in dict(gamma=.99,lam=.95,clip_param=.2,entropy_coef=.01,
           value_loss_coef=1.,use_clipped_value_loss=True,learning_rate=.0002,desired_kl=.008,
           schedule='adaptive',num_learning_epochs=5,num_mini_batches=4,dagger_update_freq=20,
           max_grad_norm=1.,priv_reg_coef_schedual=[0,.1,2000,3000]).items()),'M1_RMA_SOURCE_CONFIG')
    source['action']['wrist_neutral_not_fixed']=False
    source['action']['wrist_fixed_native_candidate']=True
    source['status']='R1_SOURCE_CLOCK_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    source['target_clock']=dict(sim_dt=tr.HUMANUP_M1_PHYSICS_DT,decimation=tr.HUMANUP_M1_DECIMATION,
        control_dt=tr.HUMANUP_M1_CONTROL_DT,wrapper_timeout_at=500)
    u=ET.fromstring(read(HUMANUP_URDF))
    j=u.find("./joint[@name='head_joint']");h=u.find("./link[@name='head_link']/inertial/origin")
    need(j is not None and j.get('type')=='fixed' and h is not None,'M1_HEAD')
    source.update(head_frame=dict(parent=j.find('parent').get('link'),
        joint_origin=dict(j.find('origin').attrib),inertial_origin=dict(h.attrib)),
        mechanical_comparison=humanup_m1_mechanical_comparison(source,old_model))
    # Actual source flags select unit initial trainable std; the vector in
    # the config is used only in fixed/curriculum branches (both false).
    source['source_learner'].update(actual_initial_std=[1.]*23,action_std=[1.]*23,
        config_std_vector=list(tr.HUMANUP_M1_STD),fixed_std=False,std_curriculum=False,
        actor_latent=20,history_conv=[[30,20,4,2],[20,10,2,1]],critic_input=868,
        gamma=.99,gae_lambda=.95,ppo_clip=.2,value_clip=.2,entropy_coef=.01,
        value_coef=1.,learning_rate=.0002,adaptive_kl=.008,epochs=5,minibatches=4,
        priv_coef=[0.,.1,2000,3000],gradient_penalty_coef=0.,
        timeout_bootstrap='gamma * current V; done still masks GAE recursion',
        source_rollout=24,proposed_local_rollout=32)
    return source


def humanup_m1_native_import(old,*,extend_allocator_adapter=False,bootstrap_receipt_out=None):
    """Use prior GPU bootstrap identity and nvcc shim without loading CP3
    policy/checkpoint or unrelated training state. Real GPU backend required.
    When extend_allocator_adapter=True (HF5 extend only), historical bootstrap
    identity is verified in a pure-host subprocess with historical env projection
    while keeping the active process allocator env (PREALLOCATE=true, 0.85, default)
    strictly intact before importing JAX/MuJoCo.
    """
    need(os.environ.get('JAX_PLATFORMS')=='cuda' and 'jax' not in sys.modules and
         'jaxlib' not in sys.modules,'M1_GPU_PREIMPORT')
    if extend_allocator_adapter:
        alloc_ok,alloc_errs=humanup_m1_hf5_allocator_env_check()
        need(alloc_ok,'M1_HF5_EXTEND_ALLOCATOR_ENV:'+','.join(alloc_errs))
        boot_rec=humanup_m1_hf5_historical_bootstrap_verify(rt.ROOT,old['bootstrap'])
        boot=boot_rec['historical_bootstrap_sha256']
        alloc_ok2,alloc_errs2=humanup_m1_hf5_allocator_env_check()
        need(alloc_ok2,'M1_HF5_EXTEND_ALLOCATOR_ENV_POST_BOOT:'+','.join(alloc_errs2))
        if isinstance(bootstrap_receipt_out,dict):
            bootstrap_receipt_out.update(boot_rec)
        print('IARL_HUMANUP_M1_HF5_EXTEND_BOOTSTRAP_OK '+rt.sha(rt.canonical(boot_rec)),flush=True)
    else:
        from m463_push_ppo_train import ssrpc_bootstrap_identity
        boot=ssrpc_bootstrap_identity(rt.ROOT)
        need(boot==old['bootstrap'],'M1_BOOTSTRAP_DRIFT')
    os.environ['JAX_PLATFORMS']=rt.WORKER_PLATFORMS
    mj,_,_=load_model_imports(old,apply_nvcc=True,log_nvcc=True)
    import jax,jaxlib
    import jax.numpy as jp
    from mujoco import mjx
    from brax.envs.wrappers.training import EpisodeWrapper,VmapWrapper
    need(jax.__version__==jaxlib.__version__=='0.4.35' and mj.__version__=='3.2.7' and
         jax.default_backend()=='gpu' and jax.process_count()==jax.local_device_count()==1 and
         not jax.config.x64_enabled and bool(jax.local_devices(backend='cpu')),'M1_GPU_RUNTIME')
    wrap=humanup_r2_wrapper_pin()
    native=dict(bootstrap=boot,jax=jax.__version__,jaxlib=jaxlib.__version__,mujoco=mj.__version__,
        gpu=str(jax.devices()[0].device_kind),wrapper=wrap,platforms=rt.WORKER_PLATFORMS,
        nvcc=old['nvcc'],x64=False)
    print('IARL_HUMANUP_M1_NATIVE_IMPORT_OK '+rt.sha(rt.canonical(native)),flush=True)
    return native,jax,jp,mjx,EpisodeWrapper,VmapWrapper


def humanup_m1_cpu_measure(mj,m,d,binding,*,gates=None):
    """Full signed-gap and actual CPU mj_contactForce witness; no proxy
    normal-force replacement. Head origin/COM and two foot frames exposed.
    """
    gates=GATES if gates is None else gates
    g=np.asarray(binding['ground_ids']);floor=binding['floor_id'];size=m.geom_size[g]
    axis=d.geom_xmat[g].reshape(-1,3,3)[:,2,2]
    gap=d.geom_xpos[g,2]-m.geom_pos[floor,2]-size[:,0]-size[:,1]*np.abs(axis)
    guard=min(mj.mj_geomDistance(m,d,int(a),int(b),1.,None) for a,b in binding['guard_ids'])
    force=d.qfrc_actuator[6:];cap=np.array(binding['caps']);lim=np.array(binding['limits'])
    joint=float(np.maximum(np.maximum(lim[:,0]-d.qpos[7:],d.qpos[7:]-lim[:,1]),0.).max())
    fex=float(np.maximum(np.abs(force)-cap,0.).max());uex=float(np.maximum(np.abs(d.ctrl)-cap,0.).max())
    body_net=np.zeros((m.nbody,3));feet=np.zeros(2);ground=0.;contacts=[];unknown=0
    for i in range(d.ncon):
        c=d.contact[i];a,b=int(c.geom1),int(c.geom2)
        if c.dist>c.includemargin:continue
        f=np.full(6,np.nan)
        if c.efc_address>=0 and int(c.dim) in (1,3):mj.mj_contactForce(m,d,i,f)
        w=f[:3]@c.frame.reshape(3,3)
        if not (np.isfinite(f).all() and np.isfinite(w).all() and f[0]>=0):
            unknown+=1
            contacts.append([a,b,int(c.dim),int(c.efc_address),float(c.dist),float(c.includemargin),*f.tolist(),*w.tolist()])
            continue
        ba,bb=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
        body_net[ba]-=w;body_net[bb]+=w
        if floor in (a,b):
            ground+=float(f[0]);other=bb if a==floor else ba
            for k,body in enumerate(binding['foot_bodies']):
                if other==body:feet[k]+=f[0]
        contacts.append([a,b,int(c.dim),int(c.efc_address),float(c.dist),float(c.includemargin),*f.tolist(),*w.tolist()])
    # Free-joint physical velocity for root height/speed checks.
    speed=float(np.linalg.norm(d.qvel[:3]));angular=float(np.linalg.norm(d.qvel[3:6]))
    up=float(d.xmat[binding['pelvis_body']].reshape(3,3)[2,2])
    finite=all(np.isfinite(v).all() for v in (d.qpos,d.qvel,d.ctrl,force,gap,body_net))
    warning_count=int(sum(int(x.number) for x in d.warning))
    strict=bool(finite and not unknown and not warning_count and float(gap.min())>=-gates['contact_penetration_m'] and
          guard>=gates['forbidden_gap_m'] and joint<=gates['joint_rad'] and
          fex<=gates['force_nm'] and uex<=gates['force_nm'] and np.all(d.qfrc_applied==0) and
          np.all(d.xfrc_applied==0))
    foot_velocity=[]
    for site in binding['foot_sites']:
        twist=np.zeros(6);mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_SITE,site,twist,0)
        foot_velocity.append(twist[3:].copy())
    return dict(strict=strict,finite=finite,warning_count=warning_count,unknown_active=unknown,ground_gap_m=float(gap.min()),
        guard_gap_m=float(guard),joint_excess_rad=joint,force_excess_nm=fex,command_excess_nm=uex,
        body_net=body_net,foot_load=feet,ground_load=float(ground),other_load=float(ground-feet.sum()),
        contacts=np.asarray(contacts,float).reshape(-1,15),root_speed=speed,root_angular=angular,up=up,
        head_z=d.site_xpos[binding['head_sites'],2].copy(),
        foot_xyz=d.site_xpos[binding['foot_sites']].copy(),
        foot_rmat=d.site_xmat[binding['foot_sites']].reshape(2,3,3).copy(),foot_velocity=np.asarray(foot_velocity))


# Bounded static pose solve: no physics integration, no policy optimizer.
# Retain original physical 0.8s settle and 50ms final dwell at source clock.
HUMANUP_M1_STATIC_EVAL_MAX=80
HUMANUP_M1_STATIC_NFEV=24


def humanup_m1_equilibrium_search(evaluate,*,start=(0.,.00045),
        bounds=((-.20,.00005),(.20,.0028)),scale=(.10,.0005),
        names=('pitch','depth_m'),grid=(),nfev=HUMANUP_M1_STATIC_NFEV,prefer_valid=False):
    """Bounded deterministic statics, no simulation steps/learner.
    R1 defaults preserve the standing search; R2 may seed a small fixed
    geometry grid before a single local solve. Retain the best finite row.
    """
    from scipy.optimize import least_squares
    rows=[];best=None;best_valid=None;valid_count=0
    def residual(x):
        nonlocal best,best_valid,valid_count
        need(len(rows)<HUMANUP_M1_STATIC_EVAL_MAX,'M1_STATIC_BUDGET')
        r,candidate=evaluate(np.asarray(x,float))
        r=np.asarray(r,float)
        need(r.ndim==1 and np.isfinite(r).all(),'M1_STATIC_RESIDUAL')
        score=float(r@r)
        rows.append(dict(**{k:float(v) for k,v in zip(names,x)},residual=r.tolist(),score=score))
        item=(score,np.asarray(x,float).copy(),candidate)
        if best is None or score<best[0]:best=item
        if prefer_valid and candidate['valid']:
            valid_count+=1
            if best_valid is None or score<best_valid[0]:best_valid=item
        return r
    for x in grid:residual(x)
    initial=(best_valid or best)[1] if best is not None else start
    result=least_squares(residual,initial,bounds=bounds,x_scale=scale,diff_step=.002,
        max_nfev=nfev,ftol=1e-5,xtol=1e-5,gtol=1e-5)
    need(best is not None,'M1_STATIC_EMPTY')
    selected=best_valid or best
    report=dict(evaluations=len(rows),solver_nfev=int(result.nfev),
        solver_converged=bool(result.success),selected_score=selected[0],rows=rows)
    if prefer_valid:report['physically_admissible_static_evaluations']=valid_count
    return selected[1],selected[2],report


def humanup_m1_standing_equilibrium(mj,m,binding,slot):
    """Find one independent near-source standing seed. Flat-foot sagittal
    parameterization (root pitch + opposite ankle pitch) and contact depth.
    Real MuJoCo inverse at qvel=qacc=0 estimates required physical torques.
    Free-root residual drives the bounded static solve; no root wrench is
    applied. Source action inverse maps the estimated joint torque via PD.
    A small sagittal feedback is a diagnostic HOLD ONLY, not a learner.
    """
    default=np.asarray(tr.HUMANUP_M1_DEFAULT,float)
    kp=np.asarray(binding['kp']);kd=np.asarray(binding['kd'])
    cap=np.asarray(binding['caps']);lim=np.asarray(binding['limits'])
    bw=binding['bodyweight_n'];floor=binding['floor_id']
    ground=np.asarray(binding['ground_ids']);foot_ids=np.asarray([g for g in ground
        if m.geom_bodyid[g] in binding['foot_bodies']],int)
    need(len(foot_ids)==4 and list(binding['joints'])==list(tr.HUMANUP_JOINTS),'M1_R1_STANDING_GEOMETRY')
    def evaluate(x):
        theta,depth=x
        q=np.r_[0.,0.,.8,np.cos(theta/2.),0.,np.sin(theta/2.),0.,default]
        q[7+4]-=theta;q[7+10]-=theta
        d=mj.MjData(m);d.qpos[:]=q
        mj.mj_forward(m,d)
        size=m.geom_size[foot_ids];axis=d.geom_xmat[foot_ids].reshape(-1,3,3)[:,2,2]
        gap=d.geom_xpos[foot_ids,2]-m.geom_pos[floor,2]-size[:,0]-size[:,1]*abs(axis)
        q[2]+=-depth-float(gap.min())
        d.qpos[:]=q;d.qvel[:]=0.;d.ctrl[:]=0.;mj.mj_forward(m,d)
        com=d.subtree_com[binding['pelvis_body']].copy()
        support=d.geom_xpos[foot_ids,:2].mean(axis=0)
        d.qacc[:]=0.;mj.mj_inverse(m,d)
        inv=d.qfrc_inverse.copy()
        tau=inv[6:].copy();target=q[7:]+tau/kp
        # Residual in bodyweight-scaled units. Small regularizers discourage
        # excessive pose changes and unreachable holding torque/action.
        force=inv[:3]/bw;moment=inv[3:6]/(.5*bw)
        cap_bad=np.maximum(abs(tau)-cap,0.)/cap
        target_bad=np.maximum(np.maximum(lim[:,0]-target,target-lim[:,1]),0.)
        pose_bad=np.maximum(np.maximum(lim[:,0]-q[7:],q[7:]-lim[:,1]),0.)
        raw=2.*(target-default)
        res=np.r_[force,moment,.02*(com[:2]-support)/.1,cap_bad,target_bad,pose_bad,
                  np.maximum(abs(raw)-10.,0.),.001*theta]
        candidate=dict(qpos=q.copy(),inverse=inv,target=target,action=raw,com=com,support=support)
        return res,candidate
    point,c,report=humanup_m1_equilibrium_search(evaluate)
    q=c['qpos'];target=c['target'];raw=c['action'];inv=c['inverse']
    # Only a reachable legal action is used. Tiny rounding discrepancies at
    # a hard bound are clipped and explicitly reported; estimated static
    # reachability permits .005 rad/.1 Nm before actual clipped integration.
    # These are NOT additional actual command/actuator safety tolerances.
    mapped=np.clip(target,lim[:,0],lim[:,1])
    action=np.clip(2.*(mapped-default),-10.,10.)
    t=default+.5*action
    reachable=bool(np.isfinite(q).all() and np.isfinite(inv).all() and
        np.max(np.maximum(np.maximum(lim[:,0]-q[7:],q[7:]-lim[:,1]),0.))<=GATES['joint_rad'] and
        np.max(abs(t-target))<=.005 and np.max(abs(inv[6:])-cap)<=.1 and
        abs(q[2]-.8)<=.10)
    hold=dict(reference_action=action.tolist(),reference_pitch=float(point[0]),
        pitch_gain=float(1.5*bw*max(float(c['com'][2])-float(m.geom_pos[floor,2]),.1)/(kp[4]+kp[10])),
        limits=lim.tolist(),controller='diagnostic sagittal ankle feedback; ordinary source raw action only',
        pitch_rate_gain=1.,extra_target_cap_rad=.18)
    d=mj.MjData(m);d.qpos[:]=q;d.qvel[:]=0.
    d.ctrl[:]=tr.humanup_m1_pd_torque(np,t,q[7:],d.qvel[6:],kp,kd,cap)[0]
    mj.mj_forward(m,d);meas=humanup_m1_cpu_measure(mj,m,d,binding)
    rt.record(slot/'standing_equilibrium.json',dict(solver=report,selected_pitch_rad=float(point[0]),
        selected_depth_m=float(point[1]),qpos=q.tolist(),inverse_generalized_force=inv.tolist(),
        inverse_root_residual=inv[:6].tolist(),com_xyz=c['com'].tolist(),foot_center_xy=c['support'].tolist(),
        target_before_clip=target.tolist(),target=t.tolist(),raw_action_before_clip=raw.tolist(),
        target_projection_rad=float(np.max(abs(t-target))),reachable=reachable,hold=hold,
        actual_forward_qacc=d.qacc.tolist(),actual_ground_n=meas['ground_load'],
        actual_foot_n=meas['foot_load'].tolist(),actual_ground_gap_m=meas['ground_gap_m'],
        actual_strict=meas['strict'],physics_substeps=0,optimizer_updates=0))
    return q,hold,reachable


def humanup_m1_damping_proxy(mj,m,d,binding,*,details=False):
    """Frozen-pose mass-matrix proxy (not contact/closed-loop stability proof).
    Expose whether source clock reduces explicit damping stiffness ratio.
    """
    from scipy.linalg import eigh
    mass=np.empty((m.nv,m.nv));mj.mj_fullM(m,mass,d.qM)
    diag=np.asarray(m.dof_damping).copy();diag[6:]+=np.asarray(binding['kd'])
    eigen=eigh(np.diag(diag),mass,eigvals_only=True)
    report=dict(max_damping_rate_per_s=float(eigen[-1]),source_dt_ratio=float(eigen[-1]*m.opt.timestep),
        old_2ms_ratio=float(eigen[-1]*.002),note='frozen unconstrained mass matrix; proxy, not a gate')
    if details:
        inertia=1./np.diag(np.linalg.inv(mass))[6:]
        report['actuators']={name:dict(effective_inertia=float(i),total_damping=float(k),
            dt_damping_over_inertia=float(m.opt.timestep*k/i))
            for name,i,k in zip(binding['joints'],inertia,diag[6:])}
    return report

def humanup_m1_settle_bank(mj,m,initial,binding,slot):
    """Requalify projected seeds, never rewrite an accepted integrated pose.
    Four authenticated fallen lanes and one independent source-default stand.
    One bounded attempt each, no automatic retries. All actual substeps
    observed; no optimizer or reward used for reset settling.
    """
    qids=np.asarray(binding['archived_qpos_addresses']);vids=np.asarray(binding['archived_qvel_addresses'])
    lim=np.array(binding['limits']);cap=np.array(binding['caps']);kp=np.array(binding['kp']);kd=np.array(binding['kd'])
    ground_ids=binding['ground_ids'];bw=binding['bodyweight_n']
    rows=[];bank=[];hold=None
    for lane in range(5):
        standing=lane==4
        q=np.r_[0.,0.,.8,1.,0.,0.,0.,tr.HUMANUP_M1_DEFAULT] if standing else np.r_[
            initial['qpos'][lane,:7],initial['qpos'][lane,qids]].astype(float)
        v=np.zeros(29) if standing else np.r_[initial['qvel'][lane,:6],initial['qvel'][lane,vids]].astype(float)
        old_q=q.copy();old_v=v.copy()
        reachable=True
        if standing:
            q,hold,reachable=humanup_m1_standing_equilibrium(mj,m,binding,slot)
        # Explicit, reported initialization only. Source fixed wrist removal
        # changes this SEED, never claim archival state is the new bank.
        q[3:7]/=np.linalg.norm(q[3:7]);q[7:]=np.clip(q[7:],lim[:,0],lim[:,1])
        projection=float(np.max(abs(q[7:]-old_q[7:]))) if not standing else 0.
        target=q[7:].copy();default=np.asarray(tr.HUMANUP_M1_DEFAULT)
        action=2.*(target-default)
        d=mj.MjData(m);d.qpos[:]=q;d.qvel[:]=v
        def update_hold():
            nonlocal action,target
            if standing:
                action=tr.humanup_m1_hold_action(np,d.qpos,d.qvel,np.asarray(hold['reference_action']),
                    hold['reference_pitch'],hold['pitch_gain'],lim)
                target=np.clip(default+.5*action,lim[:,0],lim[:,1])
        update_hold()
        def torque():
            return tr.humanup_m1_pd_torque(np,target,d.qpos[7:],d.qvel[6:],kp,kd,cap)[0]
        d.ctrl[:]=torque();mj.mj_forward(m,d)
        # Near-plane placement solely on unintegrated seed, not a reset
        # recovery result. Bound the difference; no adjustment during settle.
        size=m.geom_size[ground_ids];axis=d.geom_xmat[ground_ids].reshape(-1,3,3)[:,2,2]
        g=float(np.min(d.geom_xpos[ground_ids,2]-m.geom_pos[binding['floor_id'],2]-size[:,0]-size[:,1]*abs(axis)))
        # Standing statics already chose the contact-compression height.
        # Never lift it back into free flight after solving equilibrium.
        shift=float(q[2]-.8) if standing else max(.001-g,0.)
        allowed=abs(shift)<=.10 if standing else abs(shift)<=.05
        reason=None
        if not reachable:reason='STANDING_ACTION_UNREACHABLE'
        elif not allowed or projection>.03:reason='SEED_PROJECTION_LIMIT'
        if reason is None and not standing:
            d.qpos[2]+=shift;d.ctrl[:]=torque();mj.mj_forward(m,d)
        proxy=humanup_m1_damping_proxy(mj,m,d,binding) if reason is None else None
        # Normalize absolute times only by starting from fresh MjData.
        x=[];contacts=[];quality=[];actions=[];chatter=np.zeros(23,np.int32);peak=0
        for sub in range(HUMANUP_M1_SETTLE_SUBSTEPS+1):
            if reason is not None:break
            if sub:
                if standing and (sub-1)%tr.HUMANUP_M1_DECIMATION==0:update_hold()
                prev_tau=d.ctrl.copy();prev_qd=d.qvel[6:].copy()
                d.ctrl[:]=torque();mj.mj_step(m,d);mj.mj_forward(m,d)
                chatter=tr.humanup_m1_chatter_update(np,prev_tau,d.ctrl,prev_qd,d.qvel[6:],cap,chatter)
                peak=max(peak,int(chatter.max()))
            w=humanup_m1_cpu_measure(mj,m,d,binding)
            okay=w['strict'] and 0<=d.qpos[2]<=1.2 and w['root_speed']<=2.5 and peak<tr.HUMANUP_M1_CHATTER_EDGES
            supported=w['ground_load']>=GATES['support_bw']*bw
            quiet=w['root_speed']<=GATES['terminal_lin_mps'] and w['root_angular']<=GATES['terminal_ang_radps'] and np.max(abs(d.qvel[6:]))<=.5
            pose=bool(d.qpos[2]>=.55 and w['up']>=.9 and w['head_z'][1]>1.1 and
                      np.min(w['foot_load'])>=GATES['foot_bw']*bw and w['other_load']<=GATES['other_bw']*bw) if standing else bool(d.qpos[2]<.35 and w['up']<.5)
            quality.append(bool(okay and supported and quiet and pose))
            x.append([sub,*d.qpos,*d.qvel,*d.ctrl,d.time,w['ground_gap_m'],w['guard_gap_m'],
                      w['joint_excess_rad'],w['force_excess_nm'],w['command_excess_nm'],w['root_speed'],
                      w['root_angular'],w['up'],*w['head_z'],*w['foot_load'],w['ground_load'],w['other_load'],
                      w['unknown_active'],w['warning_count'],int(okay)])
            actions.append([sub,*action,*target,*chatter])
            contacts.extend([[sub,*r] for r in w['contacts']])
            if not okay:reason='SATURATED_PD_CHATTER' if peak>=tr.HUMANUP_M1_CHATTER_EDGES else 'STRICT_PHYSICAL_STOP'
        if reason is None and (len(quality)!=HUMANUP_M1_SETTLE_SUBSTEPS+1 or not all(quality[-HUMANUP_M1_SETTLE_DWELL:])):
            reason='RESET_DWELL_NOT_QUALIFIED'
        rec=humanup_m1_save_raw(slot,f'settle_{lane}.npz',dict(seed_qpos=old_q,seed_qvel=old_v,
            projected_qpos=q,archived_qpos=initial['qpos'][lane] if not standing else old_q,
            archived_qvel=initial['qvel'][lane] if not standing else old_v,trace=np.asarray(x,float),
            action_target_chatter=np.asarray(actions,float).reshape(-1,70),contacts=np.asarray(contacts,float).reshape(-1,16),
            final_qpos=d.qpos.copy(),final_qvel=d.qvel.copy(),final_ctrl=d.ctrl.copy()))
        accepted=reason is None
        rows.append(dict(lane=lane,standing=standing,accepted=accepted,reason=reason,
            seed_joint_projection_rad=projection,seed_vertical_adjustment_m=float(shift) if allowed else None,
            substeps=max(0,len(x)-1),settled_height_m=float(d.qpos[2]),settled_time_s=float(d.time),
            qualified_dwell_substeps=int(sum(quality[-HUMANUP_M1_SETTLE_DWELL:])),trace=rec,
            saturated_reversal_peak=peak,damping_proxy=proxy))
        if accepted:bank.append(dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy()))
    rt.record(slot/'reset_report.json',dict(lanes=rows,accepted=len(bank),optimizer_updates=0,
        scope='independent physical reset qualification, no get-up witness',
        trace_columns=['substep',*[f'qpos_{i}' for i in range(30)],*[f'qvel_{i}' for i in range(29)],
            *[f'ctrl_{i}' for i in range(23)],'time','ground_gap_m','guard_gap_m','joint_excess_rad',
            'force_excess_nm','command_excess_nm','root_speed','root_angular','up','head_origin_z','head_com_z',
            'left_foot_n','right_foot_n','ground_n','other_n','unknown_active','warning_count','strict'],
        action_target_chatter_columns=['substep',*[f'raw_action_{i}' for i in range(23)],
            *[f'target_{i}' for i in range(23)],*[f'consecutive_saturated_reversal_{i}' for i in range(23)]],
        contact_columns=['substep','geom1','geom2','dim','efc_address','dist','margin',
            'normal','tangent1','tangent2','torque_normal','torque_tangent1','torque_tangent2',
            'world_fx','world_fy','world_fz']))
    if len(bank)!=5:return None,rows,hold
    bank={k:np.stack([r[k] for r in bank]) for k in ('qpos','qvel','ctrl')}
    save_npz(slot,'teacher_reset_bank.npz',bank)
    return bank,rows,hold


def humanup_m1_compare_reset(mj,m,jax,jp,env,measure,bank,slot,*,gates=None,indices=range(5)):
    """Cold same-state CPU and independent native MJX vector contact check.
    Use official MJX support.contact_force as a second decoder for active
    constraints. Comparison tolerances are engineering admission, not
    claims of identical solver trajectories.
    """
    from mujoco.mjx._src import support
    from mujoco_playground._src import mjx_env
    step=jax.jit(lambda q,v,u:mjx_env.init(env.mjx_model,qpos=q,qvel=v,ctrl=u))
    inspect=jax.jit(measure);rows=[]
    for i in indices:
        d=mj.MjData(m);d.qpos[:]=bank['qpos'][i];d.qvel[:]=bank['qvel'][i];d.ctrl[:]=bank['ctrl'][i]
        mj.mj_forward(m,d)
        c=humanup_m1_cpu_measure(mj,m,d,env._m1_binding,gates=gates)
        md=step(*[jp.asarray(bank[k][i],jp.float32) for k in ('qpos','qvel','ctrl')])
        w=jax.device_get(inspect(md));host=jax.device_get(md)
        contact=host.contact;active=np.all(np.asarray(contact.geom)>=0,axis=1)&(np.asarray(contact.efc_address)>=0)&(
            np.asarray(contact.dist)<=np.asarray(contact.includemargin))
        decoded=humanup_m1_world_contact(np,np.asarray(host.efc_force),np.asarray(contact.geom),
            np.asarray(contact.dim),np.asarray(contact.efc_address),np.asarray(contact.dist),np.asarray(contact.includemargin),
            np.asarray(contact.frame).reshape(-1,3,3),np.asarray(contact.friction),np.asarray(m.geom_bodyid),m.nbody)
        # Official support decoder matches a host readback of raw EFC at
        # every active contact, not merely a masked sum.
        official=np.zeros_like(decoded['contact_world'])
        for k in np.flatnonzero(active):
            official[k]=np.asarray(support.contact_force(env.mjx_model,md,int(k),to_world_frame=True))[:3]
        error=float(np.max(np.abs(official-decoded['contact_world'])))
        decoder_bound=max(.001,1e-5*float(np.max(abs(official))))
        force_error=np.linalg.norm(np.asarray(w['body_net'])-c['body_net'],axis=1)
        bound=np.maximum(.05*env._m1_binding['bodyweight_n'],.15*np.linalg.norm(c['body_net'],axis=1))
        pose_err=max(float(np.max(abs(np.asarray(host.qpos)-bank['qpos'][i]))),
                     float(np.max(abs(np.asarray(host.qvel)-bank['qvel'][i]))))
        torque_err=float(np.max(abs(np.asarray(host.qfrc_actuator[6:])-d.qfrc_actuator[6:])))
        guard_err=abs(min(float(w['guard_gap']),0.)-min(c['guard_gap_m'],0.))
        gap_err=abs(float(w['ground_gap'])-c['ground_gap_m'])
        head_err=float(np.max(abs(np.asarray(w['head'])-c['head_z'])))
        foot_err=float(np.max(abs(np.asarray(w['feet_xyz'])-c['foot_xyz'])))
        rmat_err=float(np.max(abs(np.asarray(host.site_xmat)[env._m1_binding['foot_sites']].reshape(2,3,3)-c['foot_rmat'])))
        vel_err=float(np.max(abs(np.asarray(w['feet_velocity'])-c['foot_velocity'])))
        valid=bool(c['strict'] and not w['fault'] and not np.any(decoded['unknown_active']) and
            pose_err<2e-6 and gap_err<1e-4 and head_err<1e-4 and foot_err<1e-4 and
            rmat_err<=1e-4 and vel_err<=1e-3 and
            error<=decoder_bound and torque_err<=.01 and guard_err<=.0001 and np.all(force_error<=bound))
        trace=humanup_m1_save_raw(slot,f'contact_reset_{i}.npz',dict(cpu_body_net=c['body_net'],mjx_body_net=w['body_net'],
             cpu_contacts=c['contacts'],cpu_foot_velocity=c['foot_velocity'],mjx_foot_velocity=w['feet_velocity'],
             cpu_foot_rmat=c['foot_rmat'],mjx_foot_rmat=np.asarray(host.site_xmat)[env._m1_binding['foot_sites']],mjx_geom=np.asarray(contact.geom),mjx_dim=np.asarray(contact.dim),
             mjx_address=np.asarray(contact.efc_address),mjx_dist=np.asarray(contact.dist),mjx_margin=np.asarray(contact.includemargin),
             mjx_frame=np.asarray(contact.frame),mjx_friction=np.asarray(contact.friction),mjx_efc=np.asarray(host.efc_force),
             mjx_world_force=decoded['contact_world'],official_world_force=official,mjx_valid=decoded['valid'],
             mjx_unknown=decoded['unknown_active']))
        rows.append(dict(lane=i,valid=valid,body_net_max_error_n=float(force_error.max()),
            decoder_max_error_n=error,decoder_tolerance_n=decoder_bound,ground_gap_error_m=gap_err,head_frame_error_m=head_err,
            foot_frame_error_m=foot_err,foot_rotation_matrix_error=rmat_err,foot_velocity_error_mps=vel_err,
            state_error=pose_err,torque_error_nm=torque_err,
            guard_penetration_error_m=guard_err,trace=trace))
    rt.record(slot/'contact_parity.json',dict(lanes=rows,checked_indices=list(indices),valid=all(r['valid'] for r in rows),
        tolerances=dict(body_force='max(0.05BW,0.15 CPU body net)',decoder_abs_n=.001,decoder_relative=1e-5,frame_gap_m=.0001,
                        foot_matrix=.0001,foot_velocity_mps=.001,torque_nm=.01)))
    return all(r['valid'] for r in rows)


def humanup_m1_save_raw(slot,name,arrays):
    """Fault samples also belong to evidence. Never treat them as finite passes."""
    blob=io.BytesIO();np.savez_compressed(blob,**arrays)
    return rt.write(slot/name,blob.getvalue())


def humanup_m1_clock(state,tick,*,boundary=False,previous_time=None):
    """Check wrapped clock, real physics clock and physical-fault precedence."""
    i=state.info;fault=np.asarray(i['m1_physical_fault'],bool)
    source=np.asarray(i['m1_source_fault'],bool);done=np.asarray(state.done,bool)
    trunc=np.asarray(i['truncation'],bool);timeout=np.asarray(i['m1_timeout'],bool)
    sub=np.asarray(i['m1_substeps'])
    expected_timeout=boundary&~(fault|source)
    actual_time=np.asarray(state.data.time)
    if previous_time is not None:
        # Each active lane has its own episode clock. A partial physical terminal
        # consumes only its actual integrated substeps, never a synthetic 20.
        elapsed=actual_time-np.asarray(previous_time)
        if not (np.all(np.isfinite(actual_time)) and np.all((sub>=1)&(sub<=20)) and
                np.all(abs(elapsed-sub*.001)<=2e-6)):return False
    return bool(np.all(np.asarray(i['steps'])==tick) and np.all(np.asarray(i['m1_tick'])==tick)
        and np.all(done==(fault|source|expected_timeout)) and np.all(trunc==expected_timeout)
        and np.all(timeout==expected_timeout) and np.all(sub[~fault]==np.where(np.broadcast_to(tick,actual_time.shape)[~fault]>0,tr.HUMANUP_M1_DECIMATION,0))
        and np.all(abs(actual_time[~fault]-.02*np.broadcast_to(tick,actual_time.shape)[~fault])<=
                np.maximum(2e-6,np.broadcast_to(tick,actual_time.shape)[~fault]*2e-6)))


def humanup_m1_key_bank(jax,jp,*,seed=rt.HUMANUP_M1_SEED):
    """Select exactly one actual key per lane for a stratified admission only."""
    key=jax.random.PRNGKey(seed)
    keys=jax.vmap(lambda n:jax.random.fold_in(key,n))(jp.arange(128,dtype=jp.uint32))
    ids=np.asarray(jax.vmap(lambda k:jax.random.randint(k,(),0,5))(keys))
    need(set(ids.tolist())==set(range(5)),'M1_KEY_COVERAGE')
    return keys[jp.asarray([int(np.flatnonzero(ids==i)[0]) for i in range(5)])]


def humanup_m1_state_trace(state):
    d=state.data;i=state.info;c=d.contact
    out=dict(qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl,time=d.time,obs=state.obs,reward=state.reward,done=state.done,
        contact_geom=c.geom,contact_dim=c.dim,contact_address=c.efc_address,contact_dist=c.dist,
        contact_margin=c.includemargin,contact_frame=c.frame,contact_friction=c.friction,efc_force=d.efc_force,
        raw_action=i['m1_raw'],clipped_action=i['m1_clipped'],last_target=i['m1_target'],
        source_target=i['m1_source_target'],target_clamp=i['m1_target_clamp'],torque=i['m1_last_torque'],qfrc_actuator=d.qfrc_actuator,
        physical_fault=i['m1_physical_fault'],source_fault=i['m1_source_fault'],timeout=i['m1_timeout'],
        truncation=i['truncation'],steps=i['steps'],substeps=i['m1_substeps'],regularization=i['m1_regularization'],
        chatter_run=i['m1_chatter_run'],chatter_peak=i['m1_chatter_peak'])
    out.update({'w_'+k:v for k,v in i['m1_witness'].items()})
    out.update({'r_'+k:v for k,v in i['m1_raw_reward'].items()})
    out.update({'weighted_'+k:v for k,v in i['m1_weighted_reward'].items()})
    return {k:np.asarray(v) for k,v in out.items()}


def humanup_m1_r5_outcome(w,gates):
    """Global technical errors vs finite episode failure; never relax a physical gate."""
    finite=all(np.isfinite(x).all() for x in w.values())
    n=np.asarray(w['substeps'])
    technical=(not finite or not np.all(w['w_valid']) or np.any(w['w_unknown']) or
        not np.all(w['w_no_external']) or np.any(w['w_force_excess']>gates['force_nm']) or
        np.any(w['w_command_excess']>gates['force_nm']) or
        np.any(w['chatter_peak']>=tr.HUMANUP_M1_CHATTER_EDGES) or np.any((n<1)|(n>20)))
    geometric=(w['w_joint_excess']>gates['joint_rad'])|(w['w_ground_gap'] < -gates['contact_penetration_m'])|(
        w['w_guard_gap']<gates['forbidden_gap_m'])
    envelope=(w['w_root_speed']>2.5)|(w['w_root_height']<0.)|(w['w_root_height']>1.2)
    witnessed=geometric|envelope
    physical=np.asarray(w['physical_fault'],bool)
    source=np.asarray(w['source_fault'],bool)
    technical=bool(technical or np.any(physical&~witnessed) or np.any(witnessed&~physical)
        or np.any((n<20)&~physical) or np.any((physical|source)&~np.asarray(w['done'],bool))
        or np.any((physical|source)&np.asarray(w['truncation'],bool)))
    return technical,physical|source


def humanup_m1_r5_merge_reset(jax,jp,initial,terminal,mask):
    """Re-use the actual deterministic bank reset, only at true terminal boundaries.
    Vmapped dynamic leaves have a lane axis. Static/non-batched leaves may not drift.
    """
    n=mask.shape[0]
    def merge(a,b):
        if a.ndim and a.shape[0]==n:
            return jp.where(mask.reshape((n,)+(1,)*(a.ndim-1)),a,b)
        return b
    return jax.tree_util.tree_map(merge,initial,terminal)


def humanup_m1_r5_verify_reset(jax,initial,terminal,merged,mask):
    n=len(mask);a,b,c=[jax.tree_util.tree_leaves(x) for x in (initial,terminal,merged)]
    if not (len(a)==len(b)==len(c)):return False
    for x,y,z in zip(a,b,c):
        x,y,z=map(np.asarray,(x,y,z))
        if x.shape!=y.shape or y.shape!=z.shape:return False
        if x.ndim and x.shape[0]==n:
            if not (np.array_equal(x[mask],z[mask]) and np.array_equal(y[~mask],z[~mask])):return False
        elif not (np.array_equal(x,y) and np.array_equal(y,z)):return False
    return True


def humanup_m1_native_rollout(jax,jp,task,keys,bank,slot,*,anchor=None,lane_local=False,expected_attempts=None):
    """Source PPORMA iteration-0 collection (history actor) and two gradient
    paths on genuinely integrated observations. Legacy stops at first done;
    R5 uses deterministic bank reset on true per-lane terminal only.
    """
    reset=jax.jit(task.reset);step=jax.jit(task.step)
    params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_SEED+1))
    def param_digest():
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(params)))
    before=param_digest()
    apply=jax.jit(lambda o:rt.humanup_m1_rma_apply(jax,jp,params,o,history=True))
    state=reset(keys);trace=[humanup_m1_state_trace(state)]
    initial=state
    episode_ticks=np.zeros(5,np.int32);episode_ids=np.zeros(5,np.int32)
    lifecycle=[];reset_count=0;terminal_count=0;actual_substeps=0;continued_after_reset=0;survivor_witness=0
    previous_reset=np.zeros(5,bool);failure=None
    if lane_local:
        merge=jax.jit(lambda s,mask:humanup_m1_r5_merge_reset(jax,jp,initial,s,mask))
    indices=np.asarray(state.info['m1_index'])
    reset_error=max(float(np.max(abs(np.asarray(getattr(state.data,k))-bank[k]))) for k in ('qpos','qvel','ctrl'))
    ready=bool(np.array_equal(indices,np.arange(5)) and reset_error<=2e-6 and
        humanup_m1_clock(state,0) and not np.any(np.asarray(state.done)))
    stats=(jp.zeros(868,jp.float32),jp.ones(868,jp.float32),jp.asarray(1.,jp.float32))
    ref_mean=np.zeros(868);ref_var=np.ones(868);ref_count=1.
    norms=[];rows=[];max_norm_error=0.;max_reward_error=0.;max_logp_error=0.
    scale=1.;heights=np.zeros(5);key=jax.random.PRNGKey(rt.HUMANUP_M1_SEED+2)
    max_context_error=0.;max_history_ratio_error=0.;first_actions=None;attempts=[]
    def normalize(obs):
        nonlocal stats,ref_mean,ref_var,ref_count,max_norm_error
        batch=np.asarray(obs,np.float32)
        stats=tr.humanup_m1_moments(jp,*stats,obs)
        # Independent mixed-precision source update: float32 torch batch
        # moments, float64 buffers, then cast to float32 for normalization.
        n=len(batch);total=ref_count+n;delta=batch.mean(0).astype(float)-ref_mean
        ref_var=(ref_var*ref_count+batch.var(0,ddof=1).astype(float)*n+
                 delta**2*ref_count*n/total)/total
        ref_mean=ref_mean+delta*n/total;ref_count=total
        expected=np.clip((batch-ref_mean.astype(np.float32))/np.sqrt(ref_var.astype(np.float32)+np.float32(1e-5)),-5,5)
        obs_norm=tr.humanup_m1_normalize(jp,obs,stats[0],stats[1])
        max_norm_error=max(max_norm_error,float(np.max(abs(np.asarray(obs_norm)-expected))))
        norms.append(dict(mean=np.asarray(stats[0]),var=np.asarray(stats[1]),count=np.asarray(stats[2])))
        return obs_norm
    status='HOLD_RESET_MJX'
    if ready:
        obs=normalize(state.obs)
        horizon=rt.HUMANUP_M1_CHECK_HORIZON*(2 if lane_local else 1)
        for tick in range(1,horizon+1):
            mean,value,_,_=apply(obs);key,subkey=jax.random.split(key)
            source_mean=mean;std=jp.broadcast_to(params['std'],mean.shape);context={}
            if anchor is not None:
                raw_obs=state.obs
                bias,alpha=rt.humanup_m1_condition(jp,raw_obs,jp.asarray(anchor,jp.float32))
                mean=bias+alpha*mean;std=alpha*std
                ref_bias,ref_alpha=rt.humanup_m1_condition(np,np.asarray(raw_obs),np.asarray(anchor,np.float32))
                max_context_error=max(max_context_error,float(np.max(abs(np.asarray(bias)-ref_bias))),
                    float(np.max(abs(np.asarray(alpha)-ref_alpha))))
                context=dict(condition_bias=bias,condition_alpha=alpha,raw_obs=raw_obs,source_mean=source_mean)
            eps=jax.random.normal(subkey,mean.shape,dtype=jp.float32)
            raw=mean+std*eps
            logp,_=rt.humanup_m1_gaussian(jp,mean,std,raw)
            ref_lp=np.sum(-.5*((np.asarray(raw)-np.asarray(mean))/np.asarray(std))**2-
                np.log(np.asarray(std))-.5*np.log(2*np.pi),axis=-1)
            if anchor is not None:
                # Same history distribution must give ratio 1; privileged actor
                # may deliberately differ per source PPORMA.
                same_mean=bias+alpha*apply(obs)[0]
                same_lp,_=rt.humanup_m1_gaussian(jp,same_mean,std,raw)
                max_history_ratio_error=max(max_history_ratio_error,float(np.max(abs(np.exp(np.asarray(same_lp-logp))-1.))))
            if anchor is not None:
                attempts.append(dict(**{k:np.asarray(v) for k,v in context.items()},mean=np.asarray(mean),
                    std=np.asarray(std),raw=np.asarray(raw),eps=np.asarray(eps),logp=np.asarray(logp),
                    obs=np.asarray(obs),accepted=np.asarray(False)))
            if tick==1:first_actions=np.asarray(raw).copy()
            if lane_local and expected_attempts is not None and tick<=len(expected_attempts):
                if not np.allclose(np.asarray(raw),expected_attempts[tick-1],atol=3e-5,rtol=0.):
                    status='HOLD_R5_POLICY_PREFIX_DRIFT';break
            max_logp_error=max(max_logp_error,float(np.max(abs(np.asarray(logp)-ref_lp))))
            state=state.replace(info={**state.info,'m1_regularization':jp.full((5,),float(scale),jp.float32)})
            pre_time=np.asarray(state.data.time).copy()
            state=step(state,raw);w=humanup_m1_state_trace(state);trace.append(w)
            if lane_local:actual_substeps+=int(np.sum(w['substeps']));episode_ticks+=1
            clock_tick=episode_ticks if lane_local else tick
            if not humanup_m1_clock(state,clock_tick,**(dict(previous_time=pre_time,boundary=episode_ticks==500) if lane_local else {})):
                status='HOLD_WRAPPER_CLOCK';break
            if lane_local:
                technical,fatal=humanup_m1_r5_outcome(w,HUMANUP_M1_R2_GATES)
                if technical:status='HOLD_NATIVE_TECHNICAL';failure='numeric/decoder/external/actuator/chatter or unwitnessed fault';break
                # Known R43 prefixes include a loser and survivors. Never require perfect survival.
                done=np.asarray(w['done'],bool)
                terminal_count+=int(fatal.sum());continued_after_reset+=int(previous_reset.sum())
                survivor_witness+=int(np.any(done) and np.any(~done))
            elif np.any(w['physical_fault']):
                status='HOLD_NATIVE_PHYSICAL';break
            if not all(np.isfinite(x).all() for x in (w['obs'],w['reward'],w['qpos'],w['qvel'])):
                status='HOLD_NATIVE_NUMERIC';break
            max_reward_error=max(max_reward_error,float(np.max(abs(w['reward']-
                sum(w['weighted_'+k] for k in tr.HUMANUP_M1_WEIGHTS)))))
            if not np.array_equal(np.asarray(raw),w['raw_action']):
                status='HOLD_POLICY_ACTION_PARITY';break
            delivered=state
            if lane_local:
                if np.any(done):
                    state=merge(delivered,jp.asarray(done))
                    if not humanup_m1_r5_verify_reset(jax,initial,delivered,state,done):
                        status='HOLD_R5_RESET_PARITY';break
                    reset_count+=int(done.sum())
                lifecycle.append(dict(episode_id=episode_ids.copy(),episode_tick=episode_ticks.copy(),
                    pre_time=pre_time,post_time=np.asarray(delivered.data.time),done=done.copy(),
                    timeout=np.asarray(w['truncation']),fatal=fatal.copy(),reset=done.copy(),
                    actual_substeps=np.asarray(w['substeps']),next_time=np.asarray(state.data.time),
                    next_qpos=np.asarray(state.data.qpos),next_qvel=np.asarray(state.data.qvel),
                    next_ctrl=np.asarray(state.data.ctrl),next_raw_obs=np.asarray(state.obs)))
                previous_reset=done.copy();episode_ids+=done.astype(np.int32);episode_ticks=np.where(done,0,episode_ticks)
                if not humanup_m1_clock(state,episode_ticks,boundary=False) or np.any(np.asarray(state.done)):
                    status='HOLD_R5_RESET_CLOCK';break
            next_obs=normalize(state.obs);_,next_value,_,_=apply(next_obs)
            if lane_local:next_value=jp.where(jp.asarray(done),0.,next_value)
            rows.append(dict(obs=obs,raw=raw,mean=mean,std=std,
                logp=logp,value=value,next_value=next_value,reward=delivered.reward,
                done=delivered.done,timeout=jp.asarray(delivered.info['truncation']),valid=jp.ones((5,),bool),**context,
                **(dict(episode_id=lifecycle[-1]['episode_id'],actual_substeps=w['substeps']) if lane_local else {})))
            if anchor is not None:attempts[-1]['accepted']=np.asarray(True)
            obs=next_obs
            heights=np.where(w['done']!=0,w['qpos'][:,2],heights)
            scale,standing=tr.humanup_m1_curriculum(np,scale,heights,tick)
            if not lane_local and np.any(w['done']):
                status='HOLD_SHORT_SOURCE_TERMINAL';break
        else:status='REVIEW_ROLLOUT'
        if lane_local and status=='REVIEW_ROLLOUT' and not (terminal_count>0 and reset_count>0 and
                continued_after_reset>0 and survivor_witness>0 and len(rows)==horizon):
            status='HOLD_R5_LIFECYCLE_WITNESS'
    humanup_m1_save_raw(slot,'rollout.npz',{k:np.stack([r[k] for r in trace]) for k in trace[0]})
    if attempts:humanup_m1_save_raw(slot,'policy_attempts.npz',{k:np.stack([r[k] for r in attempts]) for k in attempts[0]})
    if norms:humanup_m1_save_raw(slot,'normalizer.npz',{k:np.stack([r[k] for r in norms]) for k in norms[0]})
    if lifecycle:humanup_m1_save_raw(slot,'lifecycle.npz',{k:np.stack([r[k] for r in lifecycle]) for k in lifecycle[0]})
    grad_report=None
    if len(rows)>=2 and (not lane_local or status=='REVIEW_ROLLOUT'):
        batch={k:jp.stack([r[k] for r in rows]) for k in rows[0]}
        def gae(xp):
            keys=('reward','value','next_value','done','timeout','valid')
            data=[xp.asarray(batch[k]) for k in keys]
            if not lane_local:return rt.humanup_m1_gae(xp,*data)
            # GAE independently at each actual 32-control unroll; continuing state is never reset at the cut.
            chunks=[rt.humanup_m1_gae(xp,*[v[i:i+32] for v in data]) for i in (0,32)]
            return tuple(xp.concatenate([v[j] for v in chunks],axis=0) for j in range(3))
        ret,adv,unscaled=gae(jp)
        humanup_m1_save_raw(slot,'learner_batch.npz',{**{k:np.asarray(v) for k,v in batch.items()},
            'returns':np.asarray(ret),'adv':np.asarray(adv),'unscaled_adv':np.asarray(unscaled)})
        ref_ret,ref_adv,_=gae(np)
        gae_error=max(float(np.max(abs(np.asarray(ret)-ref_ret))),float(np.max(abs(np.asarray(adv)-ref_adv))))
        b={k:v.reshape((-1,)+v.shape[2:]) for k,v in batch.items()}
        b.update(returns=ret.reshape(-1),adv=adv.reshape(-1))
        fn=lambda p:rt.humanup_m1_rma_losses(jax,jp,p,b,0)
        loss,pg=jax.jit(jax.value_and_grad(lambda p:fn(p)[0]))(params)
        hist,hg=jax.jit(jax.value_and_grad(lambda p:fn(p)[1]))(params)
        _,_,parts=fn(params)
        def norm(tree):
            return float(np.sqrt(sum(np.sum(np.asarray(x,dtype=np.float64)**2) for x in jax.tree_util.tree_leaves(tree))))
        pnorm={k:norm(v) for k,v in pg.items()};hnorm={k:norm(v) for k,v in hg.items()}
        finite=all(np.isfinite(x).all() for x in [np.asarray(loss),np.asarray(hist),*map(np.asarray,jax.tree_util.tree_leaves(pg)),
            *map(np.asarray,jax.tree_util.tree_leaves(hg)),*map(np.asarray,parts.values())])
        same=param_digest()==before
        good=bool(finite and same and gae_error<=2e-4 and max_norm_error<=2e-4 and max_logp_error<=2e-4
            and max_reward_error<=2e-4 and max_context_error<=2e-6 and max_history_ratio_error<=2e-5 and pnorm['actor']>0 and pnorm['critic']>0 and pnorm['std']>0 and
            pnorm['history']==0 and hnorm['history']>0 and all(hnorm[k]==0 for k in hnorm if k!='history'))
        grad_report=dict(valid=good,finite=finite,params_unchanged=same,parameter_sha256=before,
            loss=float(loss) if finite else None,history_loss=float(hist) if finite else None,
            parts={k:float(v) for k,v in parts.items()} if finite else {},
            ppo_grad_norm=pnorm if finite else {},history_grad_norm=hnorm if finite else {},
            gae_abs_error=gae_error,normalizer_abs_error=max_norm_error,raw_logp_abs_error=max_logp_error,
            reward_sum_abs_error=max_reward_error,optimizer_updates=0,
            batch_transitions=5*len(rows),history_actor=True,ppo_update_actor='privileged',
            observable_conditioned=anchor is not None,context_abs_error=max_context_error,
            same_history_ratio_error=max_history_ratio_error)
        rt.record(slot/'learner_report.json',grad_report)
        if status=='REVIEW_ROLLOUT' and not good:status='HOLD_LEARNER_PARITY'
    if status=='REVIEW_ROLLOUT' and grad_report is None:status='HOLD_LEARNER_MISSING'
    result=dict(status=status,accepted_controls=len(rows)*5,attempted_controls=(len(trace)-1)*5,
        reset_error=reset_error,optimizer_updates=0,learner=grad_report)
    if lane_local:
        result.update(actual_mjx_substeps=actual_substeps,terminal_controls=terminal_count,
            reset_count=reset_count,continued_after_reset=continued_after_reset,survivor_witness_controls=survivor_witness,
            accepted_terminal_controls=sum(int(np.asarray(r['done']).sum()) for r in rows),
            full_controls=sum(int(np.sum(r['actual_substeps']==20)) for r in rows),
            unroll_lengths=[min(32,max(0,len(rows)-i)) for i in (0,32)],
            failure=failure,terminal_reward_scope='unchanged control reward; partial failure is absorbing, no terminal bootstrap; actual substeps recorded',
            reset_scope='cached actual deterministic bank reset only on done; survivor full-state exact; no get-up credit')
    if status=='REVIEW_ROLLOUT' and anchor is not None:
        result['admitted_first_actions']=first_actions.tolist()
    rt.record(slot/'rollout_report.json',result)
    return result


def humanup_m1_timeout_probe(jax,jp,task,keys,slot,hold):
    """Actual 500-control standing episode, legal diagnostic balance action;
    no manually edited counter, external correction or scientific get-up credit.
    """
    reset=jax.jit(task.reset);step=jax.jit(task.step)
    s=reset(keys[4:5]);rows=[];actions=[];status='HOLD_TIMEOUT_RESET'
    if humanup_m1_clock(s,0) and not np.any(np.asarray(s.done)):
        for tick in range(1,rt.HUMANUP_M1_TIMEOUT+1):
            action=tr.humanup_m1_hold_action(jp,s.data.qpos,s.data.qvel,
                jp.asarray(hold['reference_action'],jp.float32),hold['reference_pitch'],
                hold['pitch_gain'],jp.asarray(hold['limits'],jp.float32))
            s=step(s,action);actions.append(np.asarray(action[0]))
            i=s.info;w=i['m1_witness']
            rows.append([tick,float(s.data.time[0]),float(s.data.qpos[0,2]),float(w['head'][0,1]),
                float(w['ground_gap'][0]),float(w['guard_gap'][0]),float(w['joint_excess'][0]),
                float(w['force_excess'][0]),int(i['m1_substeps'][0]),int(s.done[0]),int(i['truncation'][0]),
                int(i['m1_physical_fault'][0]),int(i['m1_source_fault'][0]),int(i['m1_chatter_peak'][0])])
            if not humanup_m1_clock(s,tick,boundary=tick==rt.HUMANUP_M1_TIMEOUT):
                status='HOLD_TIMEOUT_CLOCK';break
            if bool(np.asarray(i['m1_physical_fault'])[0]):status='HOLD_TIMEOUT_PHYSICAL';break
            if bool(np.asarray(i['m1_source_fault'])[0]):status='HOLD_TIMEOUT_SOURCE_TERMINAL';break
            if tick==rt.HUMANUP_M1_TIMEOUT:
                status='REVIEW_TIMEOUT' if bool(np.asarray(i['truncation'])[0]) else 'HOLD_TIMEOUT_MISSING'
    humanup_m1_save_raw(slot,'timeout.npz',dict(trace=np.asarray(rows,float).reshape(-1,14),
        final_qpos=np.asarray(s.data.qpos),final_qvel=np.asarray(s.data.qvel),
        raw_action=np.asarray(actions,float).reshape(-1,23)))
    result=dict(status=status,attempted_controls=len(rows),optimizer_updates=0,
        action_scope='diagnostic standing hold only, not policy/recovery',
        trace_columns=['control','time','root_z','head_com_z','ground_gap_m','guard_gap_m',
            'joint_excess_rad','force_excess_nm','substeps','done','truncation','physical_fault','source_fault','chatter_peak'])
    rt.record(slot/'timeout_report.json',result)
    return result


def humanup_m1_capacity(jax,jp,task,keys,slot,lanes,*,admitted_actions=None):
    """One reset and one zero-action control. Not throughput or training proof."""
    import time
    ids=jp.arange(lanes)%5
    # Match the source initial fixed standing fraction (approximately 20%).
    selected=keys[ids];start=time.monotonic()
    reset=jax.jit(task.reset);step=jax.jit(task.step)
    s=reset(selected);jax.block_until_ready(s.obs);reset_s=time.monotonic()-start
    ready=humanup_m1_clock(s,0) and not np.any(np.asarray(s.done))
    if admitted_actions is not None:
        need(np.asarray(admitted_actions).shape==(5,23) and np.isfinite(admitted_actions).all(),'M1_R4_CAPACITY_ACTION')
        ready=bool(ready and np.array_equal(np.asarray(s.info['m1_index']),np.asarray(ids)))
    count=0;elapsed=None
    if ready:
        action=jp.zeros((lanes,23),jp.float32) if admitted_actions is None else jp.asarray(admitted_actions,jp.float32)[ids]
        start=time.monotonic();s=step(s,action);jax.block_until_ready(s.obs)
        elapsed=time.monotonic()-start;count=lanes
    okay=bool(ready and humanup_m1_clock(s,1) and not np.any(np.asarray(s.done)))
    if admitted_actions is not None and ready:okay=bool(okay and np.array_equal(np.asarray(s.info['m1_raw']),np.asarray(action)))
    result=dict(lanes=lanes,valid=okay,attempted_controls=count,compile_reset_wall_s=reset_s,
        compile_step_wall_s=elapsed,optimizer_updates=0,not_training_capacity=True,
        action_scope='raw_zero' if admitted_actions is None else 'retained_admitted_first_stochastic_actions',
        actual_mjx_substeps=int(np.asarray(s.info['m1_substeps']).sum()))
    humanup_m1_save_raw(slot,f'capacity_{lanes}.npz',dict(qpos=np.asarray(s.data.qpos),qvel=np.asarray(s.data.qvel),
        done=np.asarray(s.done),physical=np.asarray(s.info['m1_physical_fault']),
        ground_gap=np.asarray(s.info['m1_witness']['ground_gap']),guard_gap=np.asarray(s.info['m1_witness']['guard_gap']),
        chatter_peak=np.asarray(s.info['m1_chatter_peak']),substeps=np.asarray(s.info['m1_substeps'])))
    rt.record(slot/f'capacity_{lanes}.json',result)
    return result


HUMANUP_M1_R1_PRIOR_SHA='4a5277355fd694bd6ed59203e7e0c394b51ecfcf7de8ff40e5f8a62b8939554f'
HUMANUP_M1_R1_PRIOR_DIGEST='a51578940e07c1833d275fdce58bcaf681ccebf2f935414febc152022e4076cd'
HUMANUP_M1_R1_PRIOR_MODEL='6bf02042bd02bf5f9cf09e0f435198f968d7c044cb35c5b1554b636db2d27e72'


def humanup_m1_r1_prior(path):
    """Authenticate the consumed M1 receipt; never rerun the old clock.
    The exact archive was already reviewed; preserve raw evidence identity.
    """
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<8*1024**2,'M1_R1_PRIOR_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_R1_PRIOR_SHA,'M1_R1_PRIOR_HASH')
    prefix='iarl_humanup_m1_'+HUMANUP_M1_R1_PRIOR_DIGEST+'/'
    names={'plan.json','model.json','complete.json','reset_report.json','source_contract.json',
        *[f'settle_{i}.npz' for i in range(5)]}
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for part in tf:
            if not part.name.startswith(prefix) or part.name==prefix:continue
            key=part.name[len(prefix):]
            if not key:continue
            need(key in names and key not in files and part.isfile() and part.size<=4*1024**2,'M1_R1_PRIOR_MEMBER')
            files[key]=tf.extractfile(part).read()
    need(set(files)==names,'M1_R1_PRIOR_COVERAGE')
    p,m,c,r=[json.loads(files[k]) for k in ('plan.json','model.json','complete.json','reset_report.json')]
    need(rt.sha(files['plan.json'])==HUMANUP_M1_R1_PRIOR_DIGEST==c['plan_sha256'] and
        rt.sha(files['model.json'])==p['model_receipt_sha256']==HUMANUP_M1_R1_PRIOR_MODEL and
        rt.sha(files['source_contract.json'])==p['source_contract_sha256'] and
        p['source']==HUMANUP_M1_PARENT and c['status']=='HOLD_RESET_QUALIFICATION' and
        c['ppo_admission']=='NO_GO' and c['results']=={'settled_lanes':0} and
        not c['training_authorized'] and not c['scientific_recovery'] and c['optimizer_updates']==0 and
        r['accepted']==0 and r['optimizer_updates']==0 and len(r['lanes'])==5,'M1_R1_PRIOR_BINDING')
    lanes=[]
    for i,row in enumerate(r['lanes']):
        key=f'settle_{i}.npz'
        need(row['lane']==i and row['trace']==pin(files[key]) and not row['accepted'] and
             row['substeps']==(27,30,31,31,400)[i],'M1_R1_PRIOR_TRACE')
        with np.load(io.BytesIO(files[key]),allow_pickle=False) as z:trace=z['trace']
        need(trace.shape==(row['substeps']+1,101) and np.isfinite(trace).all(),'M1_R1_PRIOR_TRACE_ABI')
        cols={k:trace[:,j] for j,k in enumerate(r['trace_columns'])}
        lanes.append(dict(lane=i,substeps=row['substeps'],reason=row['reason'],
            minimum_ground_gap_m=float(cols['ground_gap_m'].min()),last_root_speed=float(cols['root_speed'][-1]),
            last_root_angular=float(cols['root_angular'][-1]),trace=row['trace']))
    return dict(archive=pin(raw),plan_sha256=HUMANUP_M1_R1_PRIOR_DIGEST,model_sha256=HUMANUP_M1_R1_PRIOR_MODEL,
        source=p['source'],status=c['status'],lanes=lanes,optimizer_updates=0),m,p

HUMANUP_M1_R2_PARENT='ece6cf713e9f9f28f0e32327d7a7382a0a3ea530'
HUMANUP_M1_R2_PRIOR_SHA='14e70e44e2e1aca0b57ff6713a47e0c43939b4381b741824343b686a432f8bb1'
HUMANUP_M1_R2_PRIOR_DIGEST='4dd10a60476773d74320268a48d91c55e8c413817a5a0e6f845ace2e7808d0a2'
HUMANUP_M1_R2_PRIOR_MODEL='118fd146adcc6e67c853b1076e1d0f564b08359ccf820e1c8a91ee8e0369c517'
HUMANUP_M1_R2_GATES={**GATES,'joint_rad':.00025}
HUMANUP_M1_R2_ANGLE=.08
HUMANUP_M1_R2_Z=.025
HUMANUP_M1_R2_MARGIN=.001
HUMANUP_M1_R2_WARMUP=1


def humanup_m1_r2_prior(path):
    """Authenticate all consumed R1 raw lanes and reuse only accepted stand.
    No historical integration; old fallen lanes remain rejected evidence.
    """
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<8*1024**2,'M1_R2_PRIOR_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_R2_PRIOR_SHA,'M1_R2_PRIOR_HASH')
    prefix='iarl_humanup_m1_r1_'+HUMANUP_M1_R2_PRIOR_DIGEST+'/'
    names={'plan.json','model.json','complete.json','reset_report.json','source_contract.json','standing_equilibrium.json',
           *[f'settle_{i}.npz' for i in range(5)]}
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for part in tf:
            if not part.name.startswith(prefix) or part.name==prefix:continue
            key=part.name[len(prefix):]
            if not key:continue
            need(key in names and key not in files and part.isfile() and part.size<=4*1024**2,'M1_R2_PRIOR_MEMBER')
            files[key]=tf.extractfile(part).read()
    need(set(files)==names,'M1_R2_PRIOR_COVERAGE')
    plan,model,complete,report,source,eq=[json.loads(files[k]) for k in ('plan.json','model.json','complete.json',
        'reset_report.json','source_contract.json','standing_equilibrium.json')]
    need(rt.sha(files['plan.json'])==HUMANUP_M1_R2_PRIOR_DIGEST==complete['plan_sha256'] and
         plan['source']==HUMANUP_M1_R2_PARENT and plan['schema']=='IARL_HUMANUP_R3_M1_R1_SOURCE_CLOCK_EQUILIBRIUM_1' and
         rt.sha(files['model.json'])==plan['model_receipt_sha256']==HUMANUP_M1_R2_PRIOR_MODEL and
         rt.sha(files['source_contract.json'])==plan['source_contract_sha256'] and
         plan['prior_m1']['archive']['sha256']==HUMANUP_M1_R1_PRIOR_SHA and
         complete['status']=='HOLD_RESET_QUALIFICATION' and complete['results']=={'settled_lanes':1} and
         complete['ppo_admission']=='NO_GO' and complete['optimizer_updates']==plan['optimizer_updates']==report['optimizer_updates']==0 and
         not complete['training_authorized'] and not complete['scientific_recovery'] and
         report['accepted']==1 and len(report['lanes'])==5 and eq['reachable'] and eq['actual_strict'],'M1_R2_PRIOR_BINDING')
    rows=[];stand=None
    for i,row in enumerate(report['lanes']):
        key=f'settle_{i}.npz'
        need(row['lane']==i and row['trace']==pin(files[key]) and row['accepted']==(i==4) and row['standing']==(i==4) and
             row['substeps']==(64,65,64,64,800)[i] and row['saturated_reversal_peak']==0,'M1_R2_PRIOR_TRACE')
        with np.load(io.BytesIO(files[key]),allow_pickle=False) as z:a={k:z[k] for k in z.files}
        n=row['substeps']+1;t=a['trace'];ac=a['action_target_chatter']
        need(t.shape==(n,101) and ac.shape==(n,70) and all(np.isfinite(v).all() for v in a.values()) and
             np.array_equal(t[:,0],np.arange(n)) and np.array_equal(ac[:,0],t[:,0]) and
             np.array_equal(t[-1,1:31],a['final_qpos']) and np.array_equal(t[-1,31:60],a['final_qvel']) and
             np.array_equal(t[-1,60:83],a['final_ctrl']),'M1_R2_PRIOR_TRACE_ABI')
        col={k:t[:,j] for j,k in enumerate(report['trace_columns'])}
        need(np.all(col['strict'][:-1]==1) and col['strict'][-1]==int(i==4),'M1_R2_PRIOR_STRICT')
        if i==4:
            bw=model['bodyweight_n'];d=slice(-HUMANUP_M1_SETTLE_DWELL,None)
            need(row['qualified_dwell_substeps']==50 and np.all(col['root_speed'][d]<=GATES['terminal_lin_mps']) and
                 np.all(col['root_angular'][d]<=GATES['terminal_ang_radps']) and np.max(abs(t[d,37:60]))<=.5 and
                 np.all(t[d,3]>=.55) and np.all(col['up'][d]>=.9) and np.all(col['head_com_z'][d]>1.1) and
                 np.all(col['left_foot_n'][d]>=GATES['foot_bw']*bw) and np.all(col['right_foot_n'][d]>=GATES['foot_bw']*bw) and
                 np.all(col['other_n'][d]<=GATES['other_bw']*bw),'M1_R2_STANDING_DWELL')
            stand={k:a['final_'+k].copy() for k in ('qpos','qvel','ctrl')}
        else:
            need(row['reason']=='STRICT_PHYSICAL_STOP' and col['ground_gap_m'][-1]<-GATES['contact_penetration_m'],
                 'M1_R2_HISTORICAL_STOP')
        rows.append(dict(lane=i,accepted=row['accepted'],substeps=row['substeps'],trace=row['trace'],
            minimum_ground_gap_m=float(col['ground_gap_m'].min()),last_root_speed=float(col['root_speed'][-1]),
            joint_excess_rad=float(col['joint_excess_rad'].max()),reason=row['reason']))
    need(stand is not None,'M1_R2_STANDING_MISSING')
    evidence=dict(archive=pin(raw),plan_sha256=HUMANUP_M1_R2_PRIOR_DIGEST,source=plan['source'],
        model_sha256=HUMANUP_M1_R2_PRIOR_MODEL,lanes=rows,standing_equilibrium=pin(files['standing_equilibrium.json']),
        standing_trace=report['lanes'][4]['trace'],historical_fallen_replayed=False,optimizer_updates=0)
    return evidence,model,plan,source,stand,eq['hold']


def humanup_m1_r2_source_reset(read):
    """Extract literal Stage-I reset from pinned actual source AST.
    Isaac root state is xyz, xyzw, world linear/angular; MuJoCo uses wxyz
    and local free-joint angular qvel. Source DOF velocity is reset to zero.
    """
    import ast
    path=HUMANUP_M1_BASE+'g1waist/g1waist_up.py'
    raw=read(path)
    need(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==HUMANUP_M1_SOURCE_PINS[path],'M1_R2_SOURCE_RESET_PIN')
    tree=ast.parse(raw.decode());values={}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1:continue
        target=node.targets[0]
        if not isinstance(target,ast.Attribute) or not isinstance(target.value,ast.Name) or target.value.id!='self':continue
        if target.attr not in ('initial_root_states','initial_dof_pos'):continue
        call=node.value
        # Source exact expression torch.tensor([...]).to(...).repeat(...).
        need(isinstance(call,ast.Call) and call.func.attr=='repeat' and
             isinstance(call.func.value,ast.Call) and call.func.value.func.attr=='to','M1_R2_SOURCE_RESET_AST')
        tensor=call.func.value.func.value
        need(isinstance(tensor,ast.Call) and tensor.func.attr=='tensor' and len(tensor.args)==1 and
             target.attr not in values,'M1_R2_SOURCE_RESET_TENSOR')
        values[target.attr]=ast.literal_eval(tensor.args[0])
    need(set(values)=={'initial_root_states','initial_dof_pos'} and len(values['initial_root_states'])==13 and
         len(values['initial_dof_pos'])==23,'M1_R2_SOURCE_RESET_ABI')
    need('self.dof_vel[env_ids] = 0.0' in raw.decode() and 'self.gym.simulate(self.sim)' in raw.decode(),
         'M1_R2_SOURCE_RESET_PROTOCOL')
    return dict(file=path,git_blob=HUMANUP_M1_SOURCE_PINS[path],root_state_xyz_xyzw_world_velocity=values['initial_root_states'],
        joints=list(tr.HUMANUP_JOINTS),dof_pos=values['initial_dof_pos'],dof_vel=[0.]*23,
        source_plane=True,source_warmup_steps=1,source_lines=[92,97,301,349,431,451])


def humanup_m1_r2_reset_state(source,*,rotation=None):
    from scipy.spatial.transform import Rotation
    r=np.asarray(source['root_state_xyz_xyzw_world_velocity'],float)
    rot=Rotation.from_quat(r[3:7]) if rotation is None else rotation
    xyzw=rot.as_quat();quat=xyzw[[3,0,1,2]];quat=quat if quat[0]>=0 else -quat
    q=np.r_[r[:3],quat,np.asarray(source['dof_pos'],float)]
    v=np.r_[r[7:10],rot.inv().apply(r[10:13]),np.asarray(source['dof_vel'],float)]
    need(q.shape==(30,) and v.shape==(29,) and np.isfinite(q).all() and np.isfinite(v).all(),'M1_R2_SOURCE_RESET_STATE')
    return q,v


def humanup_m1_r2_bank(fallen,stand):
    """Four identical canonical-source slots, independent policy RNG;
    not four independent fallen poses or evidence of OOD robustness.
    """
    return {k:np.stack([fallen[k]]*4+[stand[k]]) for k in ('qpos','qvel','ctrl')}


HUMANUP_M1_R4_MARGINS=(.010,.025)
HUMANUP_M1_R4_PREDICT_DT=.020
HUMANUP_M1_R4_PREDICT_MARGIN=.001
HUMANUP_M1_R4_PRIOR_POINT=(-6.871917594318316e-05,.0008730339253923708,.0005590057075538722)


def humanup_m1_dynamic_margin(q,v,a,limits,horizon=HUMANUP_M1_R4_PREDICT_DT):
    """Worst quadratic-path margin over [0,T], including interior extremum.
    Forward qacc is a local screen only, not a guarantee of finite-time safety.
    """
    q,v,a,limits=map(np.asarray,(q,v,a,limits))
    need(q.shape==v.shape==a.shape==(23,) and limits.shape==(23,2),'M1_R4_MARGIN_ABI')
    t=np.clip(np.divide(-v,a,out=np.zeros_like(v,dtype=float),where=abs(a)>1e-12),0.,horizon)
    end=q+horizon*v+.5*horizon*horizon*a;vertex=q+t*v+.5*t*t*a
    lo=np.minimum(np.minimum(q,end),vertex);hi=np.maximum(np.maximum(q,end),vertex)
    return np.minimum(lo-limits[:,0],limits[:,1]-hi)


def humanup_m1_r2_fallen(mj,m,binding,source,slot,*,r4_margin=None):
    """One canonical fallen initialization, at most one physical substep.
    Cold source geometry first. If inadmissible, find one bounded static
    adaptation before any integration (root roll/pitch/depth only plus
    1mrad inward joint margin); inverse-PD bias for this single warmup only.
    No correction after stepping, no recovery witness, no learned hold.
    """
    from scipy.spatial.transform import Rotation
    from itertools import product
    gates=HUMANUP_M1_R2_GATES
    q0,v0=humanup_m1_r2_reset_state(source)
    cap=np.asarray(binding['caps']);kp=np.asarray(binding['kp']);kd=np.asarray(binding['kd'])
    lim=np.asarray(binding['limits']);default=np.asarray(tr.HUMANUP_M1_DEFAULT)
    bw=binding['bodyweight_n'];ground=np.asarray(binding['ground_ids']);floor=binding['floor_id']
    need(list(binding['joints'])==source['joints'] and
         np.max(np.maximum(lim[:,0]-q0[7:],q0[7:]-lim[:,1]))<=0.,'M1_R2_SOURCE_JOINT_LIMITS')
    def measure(d):return humanup_m1_cpu_measure(mj,m,d,binding,gates=gates)
    def safe(d,w):
        return bool(w['strict'] and np.isfinite(d.qacc).all() and 0<=d.qpos[2]<.35 and w['root_speed']<=2.5)
    def clean(value):
        if isinstance(value,np.ndarray):return clean(value.tolist())
        if isinstance(value,list):return [clean(v) for v in value]
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,(np.floating,float)):return float(value) if np.isfinite(value) else None
        if isinstance(value,np.generic):return value.item()
        return value
    def snapshot(d,w):
        return clean(dict(qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),ctrl=d.ctrl.tolist(),qacc=d.qacc.tolist(),time=float(d.time),
            **{k:w[k] for k in ('strict','ground_gap_m','guard_gap_m','joint_excess_rad','force_excess_nm','command_excess_nm',
                'root_speed','root_angular','up','ground_load','unknown_active','warning_count')},
            contacts=w['contacts'].tolist()))
    literal=mj.MjData(m);literal.qpos[:]=q0;literal.qvel[:]=v0;literal.ctrl[:]=0.;mj.mj_forward(m,literal)
    w=measure(literal);base=snapshot(literal,w);d=literal
    selected='SOURCE_LITERAL';static=None;action=None
    # A far-above-ground pose is not a faithful near-ground fallen reset.
    direct=safe(d,w) and w['ground_gap_m']<=.001
    if not direct or r4_margin is not None:
        need(w['finite'] and np.isfinite(literal.qacc).all() and not w['warning_count'] and not w['unknown_active'],
             'M1_R2_LITERAL_TECHNICAL_FAULT')
        source_R=Rotation.from_quat(q0[[4,5,6,3]])
        margins=np.full(23,HUMANUP_M1_R2_MARGIN)
        if r4_margin is not None:
            need(r4_margin in HUMANUP_M1_R4_MARGINS,'M1_R4_MARGIN_PLAN')
            margins[list(binding['joints']).index('waist_pitch_joint')]=r4_margin
        qjoint=np.clip(q0[7:],lim[:,0]+margins,lim[:,1]-margins)
        def evaluate(x):
            roll,pitch,depth=x
            rot=Rotation.from_rotvec([roll,pitch,0.])*source_R
            q,v=humanup_m1_r2_reset_state(source,rotation=rot);q[7:]=qjoint
            z=mj.MjData(m);z.qpos[:]=q;mj.mj_forward(m,z)
            size=m.geom_size[ground];axis=z.geom_xmat[ground].reshape(-1,3,3)[:,2,2]
            gap=z.geom_xpos[ground,2]-m.geom_pos[floor,2]-size[:,0]-size[:,1]*abs(axis)
            q[2]+=-depth-float(gap.min())
            z.qpos[:]=q;z.qvel[:]=0.;z.ctrl[:]=0.;mj.mj_forward(m,z)
            z.qacc[:]=0.;mj.mj_inverse(m,z)
            inv=z.qfrc_inverse.copy();tau=inv[6:];target=q[7:]+tau/kp
            raw=2.*(target-default);a=np.clip(2.*(np.clip(target,lim[:,0],lim[:,1])-default),-10.,10.)
            mapped=np.clip(default+.5*a,lim[:,0],lim[:,1])
            z.qvel[:]=v;z.ctrl[:]=tr.humanup_m1_pd_torque(np,mapped,q[7:],v[6:],kp,kd,cap)[0];mj.mj_forward(m,z)
            mw=measure(z);valid=safe(z,mw) and abs(q[2]-q0[2])<=HUMANUP_M1_R2_Z and mw['ground_load']>=.5*bw
            res=np.r_[inv[:3]/bw,inv[3:6]/(.5*bw),np.maximum(abs(tau)-cap,0.)/cap,
                np.maximum(np.maximum(lim[:,0]-target,target-lim[:,1]),0.),
                np.maximum(abs(raw)-10.,0.),.02*np.array([roll,pitch])/.08,
                .02*(q[2]-q0[2])/.025,10.*max(.5-mw['ground_load']/bw,0.),0. if valid else 100.]
            dynamic=None
            if r4_margin is not None:
                margin=humanup_m1_dynamic_margin(q[7:],v[6:],z.qacc[6:],lim)
                max_ratio=float(np.max(abs(tau)/cap))
                valid=bool(valid and np.min(margin)>=HUMANUP_M1_R4_PREDICT_MARGIN and max_ratio<=1.
                    and np.all(abs(raw)<=10.) and np.all(target>=lim[:,0]) and np.all(target<=lim[:,1]))
                # Preserve inverse/root residual, add native forward acceleration
                # and joint viability residuals, hard-reject illegal torque/target.
                h=HUMANUP_M1_R4_PREDICT_DT
                res=np.r_[res[:-1],.5*h*h*z.qacc[:3]/.01,.5*h*h*z.qacc[3:6]/.02,
                    .5*h*h*z.qacc[6:]/.02,np.maximum(HUMANUP_M1_R4_PREDICT_MARGIN-margin,0.)/.001,
                    np.maximum(abs(tau)/cap-.95,0.),0. if valid else 100.]
                dynamic=dict(predicted_margin_rad=margin.tolist(),inverse_torque_ratio=max_ratio,
                    horizon_s=h,forward_qacc=z.qacc.tolist(),feasible=valid)
            payload=dict(qpos=q.copy(),qvel=v.copy(),action=a.copy(),ctrl=z.ctrl.copy(),valid=bool(valid),
                inverse=inv.tolist(),snapshot=snapshot(z,mw),target_projection_rad=float(np.max(abs(mapped-target))),dynamic=dynamic)
            return res,payload
        # 27 fixed statics plus <=12 local iterations * four residual calls.
        grid=list(product((-.04,0.,.04),(-.04,0.,.04),(.00045,.0012,.0022)))
        start=(0.,0.,.00045)
        if r4_margin is not None:
            start=HUMANUP_M1_R4_PRIOR_POINT
            grid=[start,*product((start[0]-.02,start[0]+.02),(start[1]-.02,start[1]+.02),(.00045,.0008))]
        point,c,info=humanup_m1_equilibrium_search(evaluate,start=start,
            bounds=((-HUMANUP_M1_R2_ANGLE,-HUMANUP_M1_R2_ANGLE,.00005),(HUMANUP_M1_R2_ANGLE,HUMANUP_M1_R2_ANGLE,.0028)),
            scale=(.04,.04,.0005),names=('roll','pitch','depth_m'),grid=grid,nfev=8 if r4_margin is not None else 12,prefer_valid=True)
        selected='BOUNDED_STATIC_SOURCE_ADAPTATION';action=c['action']
        d=mj.MjData(m);d.qpos[:]=c['qpos'];d.qvel[:]=c['qvel'];d.ctrl[:]=c['ctrl'];mj.mj_forward(m,d);w=measure(d)
        direct=bool(c['valid'] and safe(d,w) and w['ground_load']>=.5*bw)
        static=dict(solver=info,selected_roll_pitch_depth=point.tolist(),inverse_generalized_force=c['inverse'],
            target_projection_rad=c['target_projection_rad'],selected_candidate=c['snapshot'],valid=direct,
            **({'dynamic':c['dynamic'],'waist_margin_rad':r4_margin} if r4_margin is not None else {}))
    before=snapshot(d,w);raw_before={k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl','qacc')}
    steps=0;accepted=False
    if direct:
        # Source reset_idx simulates once. No prior action exists at cold boot;
        # literal uses zero torque, corrected pose uses explicit legal bias.
        # Store actual post-step state; no velocity reset or pose rewrite.
        mj.mj_step(m,d);mj.mj_forward(m,d);steps=1;w=measure(d);accepted=safe(d,w)
        if r4_margin is not None:
            postmargin=humanup_m1_dynamic_margin(d.qpos[7:],d.qvel[6:],d.qacc[6:],lim)
            static['post_warmup_predicted_margin_rad']=postmargin.tolist()
            accepted=bool(accepted and np.min(postmargin)>=HUMANUP_M1_R4_PREDICT_MARGIN)
    after=snapshot(d,w)
    rec=humanup_m1_save_raw(slot,'source_fallen_reset.npz',dict(literal_qpos=q0,literal_qvel=v0,
        **{k:np.stack([raw_before[k],getattr(d,k)]) for k in raw_before},
        time=np.array([before['time'],after['time']])))
    report=dict(accepted=accepted,mode=selected,source_literal=base,static=static,initial=before,final=after,
        root_z_adjustment_m=float(before['qpos'][2]-q0[2]),joint_projection_rad=float(np.max(abs(np.asarray(before['qpos'])[7:]-q0[7:]))),
        warmup_action=None if action is None else action.tolist(),physics_substeps=steps,optimizer_updates=0,
        no_post_step_state_edit=True,trace=rec,scope='canonical source reset, not an equilibrated 0.8s fallen pose or get-up')
    rt.record(slot/'source_fallen_reset.json',report)
    return ({k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl')} if accepted else None),report


def humanup_m1_r2_reset_bank(mj,m,binding,source,stand,slot):
    # R1 accepted 800 continuous stand substeps on exactly the same native
    # model; cold forward rechecks that immutable endpoint, no repeat settle.
    d=mj.MjData(m)
    for k in ('qpos','qvel','ctrl'):getattr(d,k)[:]=stand[k]
    mj.mj_forward(m,d);w=humanup_m1_cpu_measure(mj,m,d,binding)
    bw=binding['bodyweight_n']
    ok=bool(w['strict'] and w['root_speed']<=GATES['terminal_lin_mps'] and
        w['root_angular']<=GATES['terminal_ang_radps'] and np.max(abs(d.qvel[6:]))<=.5 and
        d.qpos[2]>=.55 and w['up']>=.9 and w['head_z'][1]>1.1 and
        min(w['foot_load'])>=GATES['foot_bw']*bw and w['other_load']<=GATES['other_bw']*bw)
    rt.record(slot/'standing_reuse.json',dict(accepted=ok,prior_plan=HUMANUP_M1_R2_PRIOR_DIGEST,
        previous_800_substeps_reused=True,new_physics_substeps=0,strict=w['strict'],root_speed=w['root_speed'],
        root_angular=w['root_angular'],ground_gap_m=w['ground_gap_m'],foot_load=w['foot_load'].tolist()))
    fallen,report=humanup_m1_r2_fallen(mj,m,binding,source,slot) if ok else (None,{'accepted':False,'physics_substeps':0})
    bank=humanup_m1_r2_bank(fallen,stand) if fallen is not None and ok else None
    rt.record(slot/'reset_report.json',dict(accepted=int(ok)+int(report['accepted']),unique_required=2,
        distinct_fallen_poses=int(report['accepted']),standing_reused=ok,fallen_accepted=bool(report['accepted']),
        bank_slots=5 if bank is not None else 0,slot_aliases=[0,0,0,0,4] if bank is not None else [],
        historical_fallen_status=['REJECTED_R1_NOT_REPLAYED']*4,physics_substeps=report['physics_substeps'],
        optimizer_updates=0,scope='source Stage-I canonical reset distribution, historical OOD not admitted'))
    if bank is not None:save_npz(slot,'teacher_reset_bank.npz',bank)
    return bank,report,ok


HUMANUP_M1_R3_PARENT='491bdbb26cc7c581270296baf5267ede49a25226'
HUMANUP_M1_R3_PRIOR_DIGEST='fc9ebdbedff0449a130000d50be3f78a61d12a56e7f01c122fb88997f31195e4'
HUMANUP_M1_R3_PRIOR_SHA='62e92a0e2e7791592dc77e37df44fd6095889e53c2b7376b6b29a60b0513622d'
HUMANUP_M1_R3_ALPHA=.1


def humanup_m1_r3_prior(path):
    """Read exact consumed M1-R2 evidence; no historical stepping."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==86346,'M1_R3_PRIOR_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_R3_PRIOR_SHA,'M1_R3_PRIOR_HASH')
    prefix='iarl_humanup_m1_r2_'+HUMANUP_M1_R3_PRIOR_DIGEST
    logs='iarl_humanup_m1_r2_check_2bpAqOHB'
    names={'plan.json','model.json','source_contract.json','complete.json','reset_report.json',
           'source_fallen_reset.json','source_fallen_reset.npz','teacher_reset_bank.npz',
           'standing_reuse.json','contact_parity.json','contact_reset_0.npz','contact_reset_4.npz',
           'rollout_report.json','rollout.npz','normalizer.npz'}
    wanted={prefix+'/'+k for k in names}|{logs+'/'+k for k in ('status.txt','source_head.txt','runtime.log','resources.log')}
    files={};dirs=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for m in tf:
            if m.isdir():
                need(m.name in (prefix,logs) and m.name not in dirs,'M1_R3_PRIOR_DIRECTORY')
                dirs.add(m.name);continue
            need(m.isfile() and m.name in wanted and m.name not in files and m.size<1024**2,'M1_R3_PRIOR_MEMBER')
            files[m.name]=tf.extractfile(m).read()
    need(set(files)==wanted and dirs=={prefix,logs},'M1_R3_PRIOR_COVERAGE')
    need(files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_R3_PARENT and
         files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=check','DIGEST='+HUMANUP_M1_R3_PRIOR_DIGEST],
         'M1_R3_PRIOR_LAUNCHER')
    f={k:files[prefix+'/'+k] for k in names}
    p,m,s,c,r,fr,st,par,roll=[json.loads(f[k+'.json']) for k in
        ('plan','model','source_contract','complete','reset_report','source_fallen_reset','standing_reuse','contact_parity','rollout_report')]
    need(rt.sha(f['plan.json'])==HUMANUP_M1_R3_PRIOR_DIGEST==c['plan_sha256'] and
         p['schema']=='IARL_HUMANUP_R3_M1_R2_SOURCE_FALLEN_RESET_1' and p['source']==HUMANUP_M1_R3_PARENT and
         rt.sha(f['model.json'])==p['model_receipt_sha256']==HUMANUP_M1_R2_PRIOR_MODEL and
         rt.sha(f['source_contract.json'])==p['source_contract_sha256'] and p['gates']==HUMANUP_M1_R2_GATES and
         p['clock']==m['physics_clock'] and p['reset_slot_aliases']==[0,0,0,0,4] and p['unique_reset_states']==2 and
         c['status']==roll['status']=='HOLD_NATIVE_PHYSICAL' and c['results']['rollout']==roll and
         c['ppo_admission']=='NO_GO' and not c['training_authorized'] and not c['scientific_recovery'] and
         p['optimizer_updates']==c['optimizer_updates']==roll['optimizer_updates']==r['optimizer_updates']==fr['optimizer_updates']==0,
         'M1_R3_PRIOR_BINDING')
    need(r['accepted']==2 and r['bank_slots']==5 and r['slot_aliases']==[0,0,0,0,4] and
         r['distinct_fallen_poses']==1 and fr['accepted'] and fr['physics_substeps']==1 and
         fr['no_post_step_state_edit'] and fr['trace']==pin(f['source_fallen_reset.npz']) and
         st['accepted'] and st['strict'] and st['previous_800_substeps_reused'] and st['new_physics_substeps']==0 and
         par['valid'] and par['checked_indices']==[0,4] and len(par['lanes'])==2 and
         all(row['lane']==i and row['valid'] and row['trace']==pin(f[f'contact_reset_{i}.npz'])
             for row,i in zip(par['lanes'],(0,4))),'M1_R3_PRIOR_RESET')
    arr={}
    for k in sorted(names):
        if k.endswith('.npz'):
            with np.load(io.BytesIO(f[k]),allow_pickle=False) as z:arr[k]={a:z[a] for a in z.files}
            need(all(x.dtype.kind in 'biufc' and np.isfinite(x).all() for x in arr[k].values()),'M1_R3_PRIOR_FINITE')
    bank=arr['teacher_reset_bank.npz'];trace=arr['rollout.npz'];reset=arr['source_fallen_reset.npz']
    need(set(bank)=={'qpos','qvel','ctrl'} and all(bank[k].shape==(5,n) and reset[k].shape==(2,n) and
         trace[k].shape==(2,5,n) and np.array_equal(bank[k][:4],np.tile(bank[k][0],(4,1))) and
         np.array_equal(bank[k][0],reset[k][-1]) and
         np.max(abs(bank[k]-trace[k][0]))<=2e-6 for k,n in (('qpos',30),('qvel',29),('ctrl',23))) and
         not np.array_equal(bank['qpos'][0],bank['qpos'][4]) and np.allclose(reset['time'],[0.,.001],atol=1e-12,rtol=0),
         'M1_R3_PRIOR_BANK')
    need(trace['raw_action'].shape==(2,5,23) and trace['obs'].shape==(2,5,868) and
         np.array_equal(trace['substeps'],[[0]*5,[11,10,2,9,20]]) and
         np.array_equal(trace['physical_fault'],[[False]*5,[True]*4+[False]]) and
         not np.any(trace['source_fault']) and not np.any(trace['timeout']) and
         np.array_equal(trace['steps'],[[0]*5,[1]*5]) and
         np.allclose(trace['time'],trace['substeps']*.001,atol=2e-6,rtol=0) and
         roll['attempted_controls']==5 and roll['accepted_controls']==0 and roll['learner'] is None,
         'M1_R3_PRIOR_ROLLOUT')
    anchor=np.asarray(fr['warmup_action'],np.float32)
    old=trace['raw_action'][1,0].astype(np.float32)
    need(anchor.shape==old.shape==(23,) and np.isfinite(anchor).all() and np.max(abs(anchor))<=10. and
         np.isfinite(old).all(),'M1_R3_PRIOR_ACTION')
    evidence=dict(archive=pin(raw),members={k:pin(v) for k,v in sorted(files.items())},source=p['source'],
        plan_sha256=HUMANUP_M1_R3_PRIOR_DIGEST,status=c['status'],unique_reset_states=2,slot_aliases=[0,0,0,0,4],
        prior_attempted_controls=5,prior_accepted_controls=0,prior_mjx_substeps=52,optimizer_updates=0)
    return evidence,p,m,s,bank,anchor,old


def humanup_m1_r3_actions(anchor,old):
    a=np.asarray(anchor,np.float32);b=np.asarray(old,np.float32)
    need(a.shape==b.shape==(23,) and np.isfinite(a).all() and np.isfinite(b).all() and np.max(abs(a))<=10.,
         'M1_R3_ACTION_ABI')
    return {'A_WARMUP_HOLD':a.copy(),'B_RAW_ZERO':np.zeros_like(a),
            'C_ANCHORED_R2_LANE0':a+np.float32(HUMANUP_M1_R3_ALPHA)*(b-a)}


def humanup_m1_r3_decision(a,b,c=None):
    """A/B independent; C only when A safe and B local physical stop."""
    if a=='TECHNICAL' or b=='TECHNICAL' or c=='TECHNICAL':return 'HOLD_DIAGNOSTIC_TECHNICAL'
    if a!='PASS':return 'HOLD_RESET_DYNAMIC_SUSTAINABILITY'
    if b=='PASS':return 'HOLD_EXPLORATION_VARIANCE_REVIEW'
    if b!='PHYSICAL':return 'HOLD_SOURCE_TERMINAL_REVIEW'
    if c is None:return 'RUN_CONDITIONAL_C'
    if c=='PASS':return 'REVIEW_ANCHORED_DISTRIBUTION_PLAN_ONLY'
    return 'HOLD_BOUNDED_ANCHOR_RESPONSE'


def humanup_m1_r3_probe(jax,jp,task,bank,anchor,old,binding,slot,*,r4=False,expected_start=None,expected_c=None,expected_fork=None):
    """Deterministic matched controls. No actor, learner, optimizer or retry."""
    reset=jax.jit(task.reset);step=jax.jit(task.step)
    state0=reset(humanup_m1_key_bank(jax,jp,seed=rt.HUMANUP_M1_SEED+3)[:1])
    start=humanup_m1_state_trace(state0)
    if expected_start is not None:
        need(set(start)==set(expected_start) and all(np.array_equal(start[k],expected_start[k]) for k in start),
             'M1_R43_MATCHED_RESET_DRIFT')
    err=max(float(np.max(abs(start[k][0]-bank[k][0]))) for k in ('qpos','qvel','ctrl'))
    ready=bool(int(np.asarray(state0.info['m1_index'])[0])==0 and err<=2e-6 and
         humanup_m1_clock(state0,0) and not np.any(start['done']) and
         all(np.isfinite(v).all() for v in start.values()))
    def full_digest(state):
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(state)))
    fork=full_digest(state0)
    if expected_fork is not None:need(fork==expected_fork,'M1_R43_FULL_FORK_DRIFT')
    reset_trace=humanup_m1_save_raw(slot,'matched_reset.npz',start)
    rt.record(slot/'matched_reset.json',dict(full_state_sha256=fork,reset_index=int(np.asarray(state0.info['m1_index'])[0]),
        reset_error=err if np.isfinite(err) else None,clock_s=float(start['time'][0]) if np.isfinite(start['time'][0]) else None,
        valid=ready,trace=reset_trace,physical_state_untouched=True,retained_reset_aliases=[0,0,0,0,4]))
    need(ready,'M1_R3_REHYDRATION')
    actions=humanup_m1_r3_actions(anchor,old);reports={}
    lim=np.asarray(binding['limits']);kp=np.asarray(binding['kp']);kd=np.asarray(binding['kd']);cap=np.asarray(binding['caps'])
    pad=lambda a:np.r_[a,np.zeros(6)]
    arms=(('A_WARMUP_HOLD',2),('C_ANCHORED_R2_LANE0',1)) if r4 else (
        ('A_WARMUP_HOLD',2),('B_RAW_ZERO',1),('C_ANCHORED_R2_LANE0',1))
    if r4:
        bias,alpha=rt.humanup_m1_condition(np,start['obs'],np.asarray(anchor,np.float32))
        actions['C_ANCHORED_R2_LANE0']=(bias+alpha*np.asarray(old,np.float32))[0].astype(np.float32)
    if expected_c is not None:
        need(np.array_equal(actions['C_ANCHORED_R2_LANE0'],expected_c),'M1_R43_MATCHED_ACTION_DRIFT')
    for name,count in arms:
        if name.startswith('C') and (reports['A_WARMUP_HOLD']['outcome']!='PASS' if r4 else
                humanup_m1_r3_decision(reports['A_WARMUP_HOLD']['outcome'],reports['B_RAW_ZERO']['outcome'])!='RUN_CONDITIONAL_C'):
            break
        need(full_digest(state0)==fork,'M1_R3_FORK_DRIFT')
        state=state0;raw=actions[name];rows=[start];samples=[];outcome='PASS';delivered=0
        mapping=tr.humanup_m1_action(np,raw,pad(tr.HUMANUP_M1_DEFAULT),np.arange(23),pad(lim[:,0]),pad(lim[:,1]))
        target=mapping['target'][:23]
        clipped,predicted=tr.humanup_m1_pd_torque(np,target,start['qpos'][0,7:],start['qvel'][0,6:],kp,kd,cap)
        for tick in range(1,count+1):
            state=step(state,jp.asarray(raw[None,:],jp.float32));w=humanup_m1_state_trace(state);rows.append(w)
            sub={k:np.asarray(v)[0] for k,v in state.info['m1_diagnostic'].items()}
            n=int(w['substeps'][0]);valid=sub['valid_step']
            samples.append(sub);delivered+=n
            finite=all(np.isfinite(x).all() for x in w.values()) and all(np.isfinite(x[valid]).all() for x in sub.values())
            clock_ok=(0<=n<=20 and np.array_equal(valid,np.arange(20)<n) and
                abs(float(w['time'][0])-delivered*.001)<=2e-6 and
                np.allclose(sub['time'][valid],np.arange(delivered-n+1,delivered+1)*.001,atol=2e-6,rtol=0) and
                humanup_m1_clock(state,tick) and np.array_equal(w['raw_action'][0],raw) and
                np.allclose(w['last_target'][0],target,atol=2e-6,rtol=0) and
                (n==0 or all(np.array_equal(sub[k][n-1],w[k][0]) for k in ('qpos','qvel','ctrl','time'))))
            if not finite or not clock_ok:outcome='TECHNICAL';break
            if bool(w['physical_fault'][0]):outcome='PHYSICAL';break
            if bool(w['source_fault'][0]) or bool(w['done'][0]):outcome='SOURCE_TERMINAL';break
            if n!=20:outcome='TECHNICAL';break
        trace=humanup_m1_save_raw(slot,name+'.npz',{**{k:np.stack([r[k] for r in rows]) for k in start},
            **{'sub_'+k:np.stack([x[k] for x in samples]) for k in samples[0]},
            'initial_predicted_tau':predicted,'initial_clipped_tau':clipped,'diagnostic_raw':raw})
        reports[name]=dict(outcome=outcome,planned_controls=count,attempted_controls=len(samples),
            delivered_substeps=delivered,completed_nonterminal_controls=sum(
                int(w['substeps'][0]==20 and not w['done'][0]) for w in rows[1:]),
            raw_action=raw.tolist(),initial_target_jump_rms_rad=float(np.sqrt(np.mean((target-start['qpos'][0,7:])**2))),
            initial_predicted_saturated=int(np.sum(abs(predicted)>=cap)),fork_sha256=fork,trace=trace)
        actual={k:np.concatenate([s[k][s['valid_step']] for s in samples]) for k in
            ('w_ground_gap','w_joint_excess','w_ground_load','w_root_speed','w_base_angular','qvel','ctrl','chatter_peak')}
        if delivered and all(np.isfinite(x).all() and len(x)==delivered for x in actual.values()):
            reports[name].update(min_ground_gap_m=float(actual['w_ground_gap'].min()),
                max_joint_excess_rad=float(actual['w_joint_excess'].max()),
                max_ground_load_bw=float(actual['w_ground_load'].max()/binding['bodyweight_n']),
                max_root_speed_mps=float(actual['w_root_speed'].max()),
                max_root_angular_radps=float(np.linalg.norm(actual['w_base_angular'],axis=-1).max()),
                max_joint_speed_radps=float(abs(actual['qvel'][:,6:]).max()),
                max_saturated_motors=int(np.sum(abs(actual['ctrl'])>=.99*cap,axis=-1).max()),
                max_chatter_peak=int(actual['chatter_peak'].max()))
        if expected_start is not None:
            reports[name]['witness_fault']=any(bool(np.any(x['w_fault'][x['valid_step']])) for x in samples)
            reports[name]['source_fault']=any(bool(np.any(w['source_fault'])) for w in rows[1:])
        rt.record(slot/(name+'.json'),reports[name])
        if outcome=='TECHNICAL':break
    need(full_digest(state0)==fork,'M1_R3_FORK_DRIFT')
    status=humanup_m1_r3_decision(reports['A_WARMUP_HOLD']['outcome'],reports.get('B_RAW_ZERO',{}).get('outcome'),
        reports.get('C_ANCHORED_R2_LANE0',{}).get('outcome'))
    if r4:
        a=reports['A_WARMUP_HOLD']['outcome'];c=reports.get('C_ANCHORED_R2_LANE0',{}).get('outcome')
        status=('HOLD_DIAGNOSTIC_TECHNICAL' if 'TECHNICAL' in (a,c) else
                'REVIEW_CONDITIONED_ROLLOUT' if a==c=='PASS' else
                'HOLD_RESET_DYNAMIC_SUSTAINABILITY' if a!='PASS' else 'HOLD_BOUNDED_ANCHOR_RESPONSE')
    return dict(status=status,arms=reports,actual_mjx_substeps=sum(r['delivered_substeps'] for r in reports.values()),
        attempted_controls=sum(r['attempted_controls'] for r in reports.values()),accepted_training_transitions=0,
        optimizer_updates=0,ppo_admission='NO_GO',training_authorized=False)


HUMANUP_M1_R4_PARENT='4ccf71a31ebcd71bfbedcf37737cb0f0531ff1c3'
HUMANUP_M1_R4_PRIOR_SHA='661a7ccbf271bba6ed6113a1aa8d757b5d096195f4a81c9ea0f07d2b63678f70'
HUMANUP_M1_R4_PRIOR_DIGEST='fdc3eba082ac4741740b0183610ab5b52514db5dfc6f038d47cdd7407469427e'


def humanup_m1_r4_prior(path,retained):
    """Exact consumed M1-R3 parent archive and raw matched-arm failure binding."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==135226,'M1_R4_PRIOR_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_R4_PRIOR_SHA,'M1_R4_PRIOR_HASH')
    prefix='iarl_humanup_m1_r3_'+HUMANUP_M1_R4_PRIOR_DIGEST;logs='iarl_humanup_m1_r3_check_7woFXQ32'
    names={'plan.json','model.json','source_contract.json','complete.json','matched_reset.json','matched_reset.npz',
           'A_WARMUP_HOLD.json','A_WARMUP_HOLD.npz','B_RAW_ZERO.json','B_RAW_ZERO.npz'}
    wanted={prefix+'/'+k for k in names}|{logs+'/'+k for k in ('status.txt','source_head.txt','runtime.log','resources.log')}
    files={};dirs=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for m in tf:
            if m.isdir():
                need(m.name in (prefix,logs) and m.name not in dirs,'M1_R4_PRIOR_DIRECTORY');dirs.add(m.name);continue
            need(m.isfile() and m.name in wanted and m.name not in files and m.size<1024**2,'M1_R4_PRIOR_MEMBER')
            files[m.name]=tf.extractfile(m).read()
    need(set(files)==wanted and dirs=={prefix,logs},'M1_R4_PRIOR_COVERAGE')
    f={k:files[prefix+'/'+k] for k in names}
    p,m,s,c,r,a,b=[json.loads(f[k+'.json']) for k in ('plan','model','source_contract','complete','matched_reset','A_WARMUP_HOLD','B_RAW_ZERO')]
    rr,rp,rm,rs,bank,anchor,old=retained
    need(rt.sha(f['plan.json'])==HUMANUP_M1_R4_PRIOR_DIGEST==c['plan_sha256'] and p['source']==HUMANUP_M1_R4_PARENT and
         files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_R4_PARENT and
         files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=check','DIGEST='+HUMANUP_M1_R4_PRIOR_DIGEST] and
         p['schema']=='IARL_HUMANUP_R3_M1_R3_MATCHED_RESET_TRANSITION_1' and p['prior_m1_r2']==rr and
         p['gates']==HUMANUP_M1_R2_GATES and p['clock']==m['physics_clock'] and
         rt.sha(f['model.json'])==p['model_receipt_sha256'] and m==rm and
         rt.sha(f['source_contract.json'])==p['source_contract_sha256'] and s==rs and p['native']==rp['native'] and
         c['status']==c['results']['status']=='HOLD_RESET_DYNAMIC_SUSTAINABILITY' and
         c['results']['arms']=={'A_WARMUP_HOLD':a,'B_RAW_ZERO':b} and c['results']['actual_mjx_substeps']==15 and
         c['optimizer_updates']==c['results']['optimizer_updates']==0 and c['ppo_admission']=='NO_GO' and
         not c['training_authorized'] and not c['scientific_recovery'] and c['results']['accepted_training_transitions']==0 and
         r['valid'] and r['reset_index']==0 and r['clock_s']==0. and r['reset_error']<=2e-6 and
         r['full_state_sha256']==a['fork_sha256']==b['fork_sha256'],'M1_R4_PRIOR_BINDING')
    arr={}
    for k,row in (('matched_reset',r),('A_WARMUP_HOLD',a),('B_RAW_ZERO',b)):
        need(row['trace']==pin(f[k+'.npz']),'M1_R4_PRIOR_TRACE_PIN')
        with np.load(io.BytesIO(f[k+'.npz']),allow_pickle=False) as z:arr[k]={n:z[n] for n in z.files}
        need(all(v.dtype.kind in 'biufc' and np.isfinite(v).all() for v in arr[k].values()),'M1_R4_PRIOR_FINITE')
    initial=arr['matched_reset'];lim=np.array(m['limits'])
    need(all(np.max(abs(initial[k][0]-bank[k][0]))<=2e-6 for k in ('qpos','qvel','ctrl')),'M1_R4_PRIOR_RESET')
    for k,row,n,action in (('A_WARMUP_HOLD',a,5,anchor),('B_RAW_ZERO',b,10,np.zeros(23))):
        z=arr[k];mask=z['sub_valid_step'][0]
        need(all(np.array_equal(z[key][0],value) for key,value in initial.items()) and
             np.array_equal(mask,np.arange(20)<n) and np.array_equal(z['sub_physical_stop'][0,:n],np.arange(n)==n-1) and
             np.array_equal(z['sub_w_fault'][0,:n],np.arange(n)==n-1) and
             np.allclose(z['sub_time'][0,:n],np.arange(1,n+1)*.001,atol=2e-6,rtol=0) and
             np.array_equal(z['raw_action'][-1,0],action) and np.array_equal(z['sub_qpos'][0,n-1],z['qpos'][-1,0]) and
             np.array_equal(z['sub_qvel'][0,n-1],z['qvel'][-1,0]) and not np.any(z['source_fault']) and
             row['delivered_substeps']==n and row['outcome']=='PHYSICAL' and row['completed_nonterminal_controls']==0,
             'M1_R4_PRIOR_ARM')
    j=m['joints'].index('waist_pitch_joint');za=arr['A_WARMUP_HOLD'];zb=arr['B_RAW_ZERO']
    need(np.all(za['sub_ctrl'][0,:5,j]==40.) and np.all(zb['sub_ctrl'][0,:10,j]==40.) and
         za['sub_qvel'][0,0,6+j]<initial['qvel'][0,6+j]<zb['sub_qvel'][0,0,6+j] and
         lim[j,0]-za['sub_qpos'][0,4,7+j]>.00025 and za['sub_w_ground_gap'][0,:5].min()>-.003 and
         zb['sub_w_ground_gap'][0,9]<-.003 and zb['sub_w_joint_excess'][0,:10].max()==0.,'M1_R4_PRIOR_FAILURE_MODE')
    return dict(archive=pin(raw),members={k:pin(v) for k,v in sorted(files.items())},source=p['source'],
        plan_sha256=HUMANUP_M1_R4_PRIOR_DIGEST,status=c['status'],actual_mjx_substeps=15,
        arm_a_substeps=5,arm_b_substeps=10,waist_pitch_margin_rad=float(initial['qpos'][0,7+j]-lim[j,0]),
        arm_a_waist_excess_rad=float(lim[j,0]-za['sub_qpos'][0,4,7+j]),
        arm_b_ground_gap_m=float(zb['sub_w_ground_gap'][0,9]),optimizer_updates=0)


HUMANUP_M1_R42_PARENT='cb186c53a338de67b05bb03978bdef5fa83d8090'
HUMANUP_M1_R42_SHA='fcc856e73e6516d63970281a8484135b5174307fc5fc0c6abd913fb16c271816'
HUMANUP_M1_R42_DIGEST='c47b2c6124ebbab33fd16b0efd9813b04669ed11b5e0dce1cebe5836e8fc6e7c'
HUMANUP_M1_R42_RAW_DELTA=.08
HUMANUP_M1_R42_ACCEL_GAIN=10.


def humanup_m1_r42_prior(path,retained,consumed_r3):
    """Bind the exact unstepped R4 candidate 1, not a new reset search."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==43214,'M1_R42_PRIOR_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_R42_SHA,'M1_R42_PRIOR_HASH')
    prefix='iarl_humanup_m1_r4_'+HUMANUP_M1_R42_DIGEST;logs='iarl_humanup_m1_r4_check_6ind5haV'
    dirs={prefix,logs,prefix+'/candidate_0',prefix+'/candidate_1'}
    names={'plan.json','model.json','source_contract.json','complete.json'}|{
        f'candidate_{i}/source_fallen_reset.{ext}' for i in range(2) for ext in ('json','npz')}
    wanted={prefix+'/'+k for k in names}|{logs+'/'+k for k in ('status.txt','source_head.txt','runtime.log','resources.log')}
    files={};seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            if member.isdir():
                need(member.name in dirs and member.name not in seen,'M1_R42_PRIOR_DIRECTORY');seen.add(member.name);continue
            need(member.isfile() and member.name in wanted and member.name not in files and member.size<1024**2,'M1_R42_PRIOR_MEMBER')
            files[member.name]=tf.extractfile(member).read()
    need(set(files)==wanted and seen==dirs,'M1_R42_PRIOR_COVERAGE')
    f={k:files[prefix+'/'+k] for k in names}
    p,m,source,c=[json.loads(f[k+'.json']) for k in ('plan','model','source_contract','complete')]
    rr,rp,rm,rs,*_=retained
    need(rt.sha(f['plan.json'])==c['plan_sha256']==HUMANUP_M1_R42_DIGEST and p['source']==HUMANUP_M1_R42_PARENT
         and p['schema']=='IARL_HUMANUP_R3_M1_R4_DYNAMIC_RESET_CONDITIONED_ADMISSION_1'
         and p['prior_m1_r2']==rr and p['prior_m1_r3']==consumed_r3 and p['native']==rp['native']
         and p['gates']==HUMANUP_M1_R2_GATES and p['clock']==m['physics_clock']
         and m==rm and source==rs and rt.sha(f['model.json'])==p['model_receipt_sha256']
         and rt.sha(f['source_contract.json'])==p['source_contract_sha256']
         and files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_R42_PARENT
         and files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=check','DIGEST='+HUMANUP_M1_R42_DIGEST]
         and c['status']=='HOLD_DYNAMIC_RESET' and c['optimizer_updates']==0
         and c['ppo_admission']=='NO_GO' and not c['training_authorized'] and not c['scientific_recovery']
         and len(c['results']['candidates'])==2,'M1_R42_PRIOR_BINDING')
    for i in range(2):
        stem=f'candidate_{i}/source_fallen_reset';r=json.loads(f[stem+'.json'])
        row=c['results']['candidates'][i]
        need(row['candidate']==i and row['status']=='HOLD_DYNAMIC_RESET' and not row['static_accepted']
             and not r['accepted'] and row['cpu_substeps']==r['physics_substeps']==0 and r['optimizer_updates']==0
             and r['no_post_step_state_edit'] and r['trace']==pin(f[stem+'.npz']),'M1_R42_PRIOR_TRACE')
        with np.load(io.BytesIO(f[stem+'.npz']),allow_pickle=False) as z:arr={k:z[k] for k in z.files}
        need(set(arr)=={'literal_qpos','literal_qvel','qpos','qvel','ctrl','qacc','time'}
             and all(np.isfinite(v).all() for v in arr.values()) and np.array_equal(arr['time'],[0.,0.])
             and all(arr[k].shape==(2,n) and np.array_equal(arr[k][0],arr[k][1])
                     and np.array_equal(arr[k][0],r['initial'][k]) for k,n in (('qpos',30),('qvel',29),('ctrl',23),('qacc',29))),
             'M1_R42_PRIOR_UNSTEPPED')
    # Candidate 1 is last by construction, not selected by a fresh search.
    anchor=np.asarray(r['warmup_action'],float);w=m['joints'].index('waist_pitch_joint')
    need(anchor.shape==(23,) and np.isfinite(anchor).all() and np.max(abs(anchor))<=10.
         and r['initial']['strict'] and r['static']['waist_margin_rad']==.025
         and not r['static']['valid'] and min(r['static']['dynamic']['predicted_margin_rad'])>=.001
         and r['static']['dynamic']['inverse_torque_ratio']>1. and abs(arr['ctrl'][0,w])==m['caps'][w]
         and r['initial']['ground_load']>=.5*m['bodyweight_n']
         and abs(r['root_z_adjustment_m'])<=HUMANUP_M1_R2_Z,'M1_R42_PRIOR_CANDIDATE')
    evidence=dict(archive=pin(raw),members={k:pin(v) for k,v in sorted(files.items())},
        plan_sha256=HUMANUP_M1_R42_DIGEST,source=p['source'],candidate=1,
        cpu_substeps=0,mjx_substeps=0,optimizer_updates=0,initial_waist_accel_radps2=float(arr['qacc'][0,6+w]),
        initial_ground_load_bw=r['initial']['ground_load']/m['bodyweight_n'])
    return evidence,{k:arr[k][0].copy() for k in ('qpos','qvel','ctrl','qacc')},anchor


def humanup_m1_r42_fallen(mj,m,binding,seed,anchor,slot,*,corrected=False):
    """Fresh cold forward per action, actual bounded PD; one source warmup.
    The inverse equilibrium residual is diagnostic only, never a torque override.
    Correction is one deterministic coordinate candidate, no repeated integration.
    """
    lim=np.asarray(binding['limits']);cap=np.asarray(binding['caps']);kp=np.asarray(binding['kp']);kd=np.asarray(binding['kd'])
    default=np.asarray(tr.HUMANUP_M1_DEFAULT,float);q=seed['qpos'];v=seed['qvel']
    widx=binding['joints'].index('waist_pitch_joint');bw=binding['bodyweight_n']
    def evaluate(raw):
        raw=np.asarray(raw,float);target=default+.5*raw
        if np.any(abs(raw)>10.) or np.any(target<lim[:,0]-1e-12) or np.any(target>lim[:,1]+1e-12):return None
        target=np.clip(target,lim[:,0],lim[:,1])
        d=mj.MjData(m);d.qpos[:]=q;d.qvel[:]=v
        d.ctrl[:]=tr.humanup_m1_pd_torque(np,target,q[7:],v[6:],kp,kd,cap)[0]
        mj.mj_forward(m,d);w=humanup_m1_cpu_measure(mj,m,d,binding,gates=HUMANUP_M1_R2_GATES)
        need(w['finite'] and not w['unknown_active'] and not w['warning_count'] and np.isfinite(d.qacc).all(),'M1_R42_FORWARD_TECHNICAL')
        margin=humanup_m1_dynamic_margin(q[7:],v[6:],d.qacc[6:],lim)
        return d,w,dict(raw=raw.tolist(),target=target.tolist(),ctrl=d.ctrl.tolist(),qacc=d.qacc.tolist(),
            predicted_margin_rad=margin.tolist(),ground_load_bw=float(w['ground_load']/bw),
            ground_gap_m=w['ground_gap_m'],guard_gap_m=w['guard_gap_m'],strict=w['strict'])
    base=evaluate(anchor);need(base is not None,'M1_R42_ARCHIVED_ACTION')
    d,w,br=base
    need(np.max(abs(d.ctrl-seed['ctrl']))<=1e-9 and np.array_equal(d.qpos,q) and np.array_equal(d.qvel,v)
         and np.max(abs(d.qacc-seed['qacc']))<=1e-6,'M1_R42_COLD_REPLAY')
    rows=[br];selected=base
    def physical(x):
        return bool(x[1]['strict'] and x[1]['ground_load']>=.5*bw and 0<=x[0].qpos[2]<.35 and x[1]['root_speed']<=2.5)
    need(physical(base),'M1_R42_COLD_PHYSICAL_DRIFT')
    if corrected:
        selected=None
        for j in range(23):
            for sign in (-1.,1.):
                raw=np.asarray(anchor,float).copy();raw[j]+=sign*HUMANUP_M1_R42_RAW_DELTA
                item=evaluate(raw)
                if item is None:continue
                r=item[2];r.update(joint=binding['joints'][j],sign=sign);rows.append(r)
                # Screen only the optional intervention; hard limits are actual-state gates.
                if not physical(item) or min(r['predicted_margin_rad'])<.001 or r['qacc'][6+widx]<br['qacc'][6+widx]+HUMANUP_M1_R42_ACCEL_GAIN:continue
                # Prefer waist direction, then less root angular acceleration; no extra simulation.
                rank=lambda x:(x[2]['qacc'][6+widx],-float(np.linalg.norm(x[0].qacc[3:6])))
                if selected is None or rank(item)>rank(selected):selected=item
    report=dict(corrected=corrected,forward_rows=rows,selected=None,physics_substeps=0,accepted=False,
        outcome='PHYSICAL',optimizer_updates=0,no_post_step_state_edit=True)
    if selected is not None and physical(selected):
        d,w,r=selected;report['selected']=r
        before={k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl','qacc')}
        mj.mj_step(m,d);mj.mj_forward(m,d)
        post=humanup_m1_cpu_measure(mj,m,d,binding,gates=HUMANUP_M1_R2_GATES)
        report['physics_substeps']=1
        report['trace']=humanup_m1_save_raw(slot,'source_fallen_reset.npz',dict(
            **{k:np.stack([before[k],getattr(d,k)]) for k in before},time=np.array([0.,d.time])))
        technical=not(post['finite'] and not post['unknown_active'] and not post['warning_count']
                      and np.isfinite(d.qacc).all() and abs(d.time-.001)<=1e-12)
        accepted=bool(not technical and post['strict'] and 0<=d.qpos[2]<.35 and post['root_speed']<=2.5)
        report.update(accepted=accepted,outcome='TECHNICAL' if technical else 'PASS' if accepted else 'PHYSICAL',
            final={k:post[k] if np.isfinite(post[k]) else None for k in ('joint_excess_rad','ground_gap_m','guard_gap_m',
                'ground_load','root_speed','root_angular','force_excess_nm','command_excess_nm')})
    rt.record(slot/'source_fallen_reset.json',report)
    return ({k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl')} if report['accepted'] else None),report


HUMANUP_M1_R43_PARENT='2ec67756185de020ce1a49e8f306df1a8817d7af'
HUMANUP_M1_R43_SHA='186993f5ac1ba5f8c3ac370bad563dcda23d1b3195e61d6c3c118ffc84fdc78e'
HUMANUP_M1_R43_DIGEST='277f527cbb338df283383d34a8196dd230d26ced1ce591ad0a643522aebe3817'
HUMANUP_M1_R43_YAWS=('left_shoulder_yaw_joint','right_shoulder_yaw_joint')


def humanup_m1_r43_prior(path,retained,consumed_r3,consumed_r4,seed,anchor):
    """Consume the successful physical warmup and exact matched A/C fork; no reset search."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==325334,'M1_R43_PRIOR_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_R43_SHA,'M1_R43_PRIOR_HASH')
    prefix='iarl_humanup_m1_r4_r2_'+HUMANUP_M1_R43_DIGEST;logs='iarl_humanup_m1_r4_r2_check_7RmsSu68'
    dirs={prefix,logs,prefix+'/candidate_0'}
    stems=('source_fallen_reset','matched_reset','A_WARMUP_HOLD','C_ANCHORED_R2_LANE0')
    names={'plan.json','model.json','source_contract.json','complete.json'}|{
        'candidate_0/'+stem+'.'+ext for stem in stems for ext in ('json','npz')}|{
        'candidate_0/'+k for k in ('teacher_reset_bank.npz','contact_reset_0.npz','contact_parity.json')}
    wanted={prefix+'/'+k for k in names}|{logs+'/'+k for k in ('status.txt','source_head.txt','runtime.log','resources.log')}
    files={};seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            if member.isdir():
                need(member.name in dirs and member.name not in seen,'M1_R43_PRIOR_DIRECTORY');seen.add(member.name);continue
            need(member.isfile() and member.name in wanted and member.name not in files and member.size<1024**2,'M1_R43_PRIOR_MEMBER')
            files[member.name]=tf.extractfile(member).read()
    need(set(files)==wanted and seen==dirs,'M1_R43_PRIOR_COVERAGE')
    f={k:files[prefix+'/'+k] for k in names}
    p,m,s,c=[json.loads(f[k+'.json']) for k in ('plan','model','source_contract','complete')]
    rr,rp,rm,rs,old_bank,_,old=retained
    need(rt.sha(f['plan.json'])==c['plan_sha256']==HUMANUP_M1_R43_DIGEST
         and p['source']==HUMANUP_M1_R43_PARENT and p['schema']=='IARL_HUMANUP_M1_R4_R2_DYNAMIC_BOUNDED_ACTION_1'
         and p['prior_m1_r2']==rr and p['prior_m1_r3']==consumed_r3 and p['prior_m1_r4']==consumed_r4
         and p['native']==rp['native'] and p['gates']==HUMANUP_M1_R2_GATES and p['clock']==m['physics_clock']
         and m==rm and s==rs and rt.sha(f['model.json'])==p['model_receipt_sha256']
         and rt.sha(f['source_contract.json'])==p['source_contract_sha256']
         and files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_R43_PARENT
         and files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=check','DIGEST='+HUMANUP_M1_R43_DIGEST]
         and c['status']=='HOLD_BOUNDED_ANCHOR_RESPONSE' and c['optimizer_updates']==0
         and c['ppo_admission']=='NO_GO' and not c['training_authorized'] and not c['scientific_recovery']
         and len(c['results']['candidates'])==1,'M1_R43_PRIOR_BINDING')
    row=c['results']['candidates'][0];probe=row['probe']
    need(row['candidate']==0 and not row['correction'] and row['warmup_accepted'] and row['cpu_substeps']==1
         and probe['actual_mjx_substeps']==54 and probe['accepted_training_transitions']==probe['optimizer_updates']==0
         and set(probe['arms'])==set(stems[2:]),'M1_R43_PRIOR_SCOPE')
    arrays={}
    for key in names:
        if key.endswith('.npz'):
            with np.load(io.BytesIO(f[key]),allow_pickle=False) as z:arrays[key.split('/')[-1][:-4]]={k:z[k] for k in z.files}
    need(all(np.isfinite(v).all() for x in arrays.values() for v in x.values()),'M1_R43_PRIOR_FINITE')
    reports={k:json.loads(f['candidate_0/'+k+'.json']) for k in stems}
    need(all(reports[k]['trace']==pin(f['candidate_0/'+k+'.npz']) for k in stems),'M1_R43_PRIOR_TRACE')
    warm=arrays[stems[0]];wr=reports[stems[0]];bank=arrays['teacher_reset_bank'];start=arrays['matched_reset']
    need(wr['accepted'] and not wr['corrected'] and wr['physics_substeps']==1 and np.array_equal(warm['time'],[0.,.001])
         and all(np.array_equal(warm[k][0],seed[k]) for k in seed)
         and set(bank)=={'qpos','qvel','ctrl'}
         and all(np.array_equal(bank[k][:4],np.stack([warm[k][1]]*4)) and np.array_equal(bank[k][4],old_bank[k][4])
                 for k in bank),'M1_R43_PRIOR_WARMUP')
    reset=reports['matched_reset']
    need(reset['valid'] and reset['physical_state_untouched'] and reset['clock_s']==0. and reset['reset_index']==0
         and all(np.max(abs(start[k][0]-bank[k][0]))<=2e-6 for k in bank)
         and not np.any(start['done']),'M1_R43_PRIOR_RESET')
    for arm,n,outcome in ((stems[2],40,'PASS'),(stems[3],14,'PHYSICAL')):
        a=arrays[arm];r=reports[arm];valid=a['sub_valid_step']
        need(r==probe['arms'][arm] and r['outcome']==outcome and r['delivered_substeps']==n
             and r['fork_sha256']==reset['full_state_sha256']
             and all(np.array_equal(a[k][0],v) for k,v in start.items())
             and np.array_equal(valid.reshape(-1),np.arange(valid.size)<n)
             and np.allclose(a['sub_time'][valid],np.arange(1,n+1)*.001,atol=2e-6,rtol=0)
             and not np.any(a['sub_w_fault'][valid]) and not np.any(a['source_fault'])
             and np.array_equal(a['diagnostic_raw'],np.asarray(r['raw_action'],np.float32))
             and np.array_equal(a['sub_physical_stop'][valid],np.arange(n)==(n-1 if outcome=='PHYSICAL' else -1)),
             'M1_R43_PRIOR_MATCHED_ARM')
    a=arrays[stems[2]]['diagnostic_raw'];C=arrays[stems[3]];action=C['diagnostic_raw']
    bias,alpha=rt.humanup_m1_condition(np,start['obs'],a)
    yaw=m['joints'].index('right_shoulder_yaw_joint')
    need(np.array_equal(a,np.asarray(anchor,np.float32)) and np.array_equal(action,(bias+alpha*old.astype(np.float32))[0])
         and reports[stems[2]]['max_chatter_peak']==0 and reports[stems[3]]['max_chatter_peak']==8
         and np.flatnonzero(C['sub_chatter_run'][C['sub_valid_step']][-1]>=8).tolist()==[yaw],
         'M1_R43_PRIOR_CHATTER')
    evidence=dict(archive=pin(raw),members={k:pin(v) for k,v in sorted(files.items())},source=p['source'],
        plan_sha256=HUMANUP_M1_R43_DIGEST,matched_reset_sha256=reset['full_state_sha256'],reused_fallen_warmup_substeps=1,
        prior_hold_substeps=40,prior_c_substeps=14,prior_chatter_joint=m['joints'][yaw],prior_chatter_peak=8,
        optimizer_updates=0)
    return evidence,bank,start,a,action


def humanup_m1_r43_treatment(binding):
    """Only symmetric shoulder yaw Kd changes; compiled base model is untouched."""
    ids=[binding['joints'].index(k) for k in HUMANUP_M1_R43_YAWS]
    kd=list(binding['kd'])
    need(all(kd[i]==10. and binding['kp'][i]==40. and binding['caps'][i]==20. for i in ids),'M1_R43_SOURCE_GAINS')
    for i in ids:kd[i]=5.
    effective={**binding,'kd':kd}
    return effective,dict(joints=list(HUMANUP_M1_R43_YAWS),indices=ids,source_kd=list(binding['kd']),effective_kd=kd,
        effective_binding_sha256=rt.sha(rt.canonical(effective)),kp_unchanged=True,caps_unchanged=True,
        clock_unchanged=True,scope='all admitted lanes; symmetric; provisional, not a source model replacement')


def humanup_m1_r43_cpu_clock_probe(mj,m,binding,start,raw,slot):
    """Conditional CPU-only original-Kd clock contrast, never an admission route."""
    lim=np.asarray(binding['limits']);pad=lambda a:np.r_[a,np.zeros(6)]
    target=tr.humanup_m1_action(np,raw,pad(tr.HUMANUP_M1_DEFAULT),np.arange(23),pad(lim[:,0]),pad(lim[:,1]))['target'][:23]
    kp,kd,cap=[np.asarray(binding[k]) for k in ('kp','kd','caps')]
    original=float(m.opt.timestep);need(original==.001,'M1_R43_CPU_CLOCK')
    reports=[]
    try:
        for dt in (.001,.0005):
            m.opt.timestep=dt;d=mj.MjData(m)
            for k in ('qpos','qvel','ctrl'):getattr(d,k)[:]=start[k][0]
            mj.mj_forward(m,d)
            def witness():
                w=humanup_m1_cpu_measure(mj,m,d,binding,gates=HUMANUP_M1_R2_GATES)
                return w,bool(w['strict'] and w['root_speed']<=2.5 and 0.<=d.qpos[2]<=1.2)
            w,ok=witness();n=0;outcome='PASS' if ok else 'TECHNICAL';run=np.zeros(23,int);previous=np.zeros(23);rows=[]
            def sample():
                return dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),qacc=d.qacc.copy(),
                    time=np.array(d.time),chatter_run=run.copy(),ground_gap_m=np.array(w['ground_gap_m']),
                    joint_excess_rad=np.array(w['joint_excess_rad']))
            rows.append(sample())
            if ok:
                for _ in range(round(.02/dt)):
                    v=d.qvel[6:].copy()
                    tau,predicted=tr.humanup_m1_pd_torque(np,target,d.qpos[7:],v,kp,kd,cap)
                    if not np.isfinite(predicted).all():outcome='TECHNICAL';break
                    d.ctrl[:]=tau;mj.mj_step(m,d);mj.mj_forward(m,d);n+=1
                    w,ok=witness();run=tr.humanup_m1_chatter_update(np,previous,tau,v,d.qvel[6:],cap,run)
                    previous=tau;rows.append(sample())
                    if not w['finite'] or not np.isfinite(d.qacc).all() or abs(d.time-n*dt)>1e-8:outcome='TECHNICAL';break
                    if not ok:outcome='PHYSICAL';break
                    if run.max()>=tr.HUMANUP_M1_CHATTER_EDGES:outcome='CHATTER';break
            trace=humanup_m1_save_raw(slot,'cpu_clock_'+str(round(dt*1e6))+'us.npz',
                {k:np.stack([r[k] for r in rows]) for k in rows[0]})
            reports.append(dict(dt_s=dt,outcome=outcome,actual_substeps=n,elapsed_s=float(d.time),
                max_chatter_peak=int(max(r['chatter_run'].max() for r in rows)),trace=trace))
            # Do not try a different clock unless the original CPU also reproduces chatter.
            if outcome!='CHATTER':break
    finally:m.opt.timestep=original
    return dict(engine='CPU_MuJoCo',source_kd=True,physical_window_s=.02,arms=reports,
        same_chatter_edge_gate=True,admission=False,optimizer_updates=0)


HUMANUP_M1_R5_PARENT='0dc6184c1c648e5e8a4068c80738aa0e37c86ebe'
HUMANUP_M1_R5_SHA='2056d9199a6cc4314a3967839576d859dafe9b7e60578781dd01c6b730d04a08'
HUMANUP_M1_R5_DIGEST='d6cbb4d8a2324883335fb16f68ee8a0c44d5679b596e920f1f354e7505c7edac'
HUMANUP_M1_R5_REPLAY_TOL=dict(qpos=2e-5,qvel=2e-3,ctrl=.05)


def humanup_m1_r5_prior(path,retained,consumed_r42,bank,start,anchor,action):
    """Authenticate R43's consumed A/C pass and actual stochastic failure; never rebuild its reset."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==434173,'M1_R5_PRIOR_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_R5_SHA,'M1_R5_PRIOR_HASH')
    prefix='iarl_humanup_m1_r4_r3_'+HUMANUP_M1_R5_DIGEST;logs='iarl_humanup_m1_r4_r3_check_hQl1FWF4'
    dirs={prefix,logs,prefix+'/candidate_0'}
    stems=('A_WARMUP_HOLD','C_ANCHORED_R2_LANE0','matched_reset')
    names={'plan.json','model.json','source_contract.json','complete.json','control_treatment.json',
        'rollout_report.json','rollout.npz','policy_attempts.npz','normalizer.npz'}|{
        'candidate_0/'+k+'.'+ext for k in stems for ext in ('json','npz')}|{
        'candidate_0/'+k for k in ('teacher_reset_bank.npz','contact_reset_0.npz','contact_parity.json')}
    wanted={prefix+'/'+k for k in names}|{logs+'/'+k for k in ('status.txt','source_head.txt','runtime.log','resources.log')}
    files={};seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            if member.isdir():
                need(member.name in dirs and member.name not in seen,'M1_R5_PRIOR_DIRECTORY');seen.add(member.name);continue
            need(member.isfile() and member.name in wanted and member.name not in files and member.size<2*1024**2,'M1_R5_PRIOR_MEMBER')
            files[member.name]=tf.extractfile(member).read()
    need(set(files)==wanted and seen==dirs,'M1_R5_PRIOR_COVERAGE')
    f={k:files[prefix+'/'+k] for k in names}
    p,m,s,c=[json.loads(f[k+'.json']) for k in ('plan','model','source_contract','complete')]
    rr,rp,rm,rs,*_=retained
    _,treatment=humanup_m1_r43_treatment(m)
    need(rt.sha(f['plan.json'])==c['plan_sha256']==HUMANUP_M1_R5_DIGEST and p['source']==HUMANUP_M1_R5_PARENT
         and p['schema']=='IARL_HUMANUP_M1_R4_R3_DISCRETE_DAMPING_ADMISSION_1'
         and p['prior_m1_r2']==rr and p['prior_m1_r4_r2']==consumed_r42 and p['native']==rp['native']
         and p['gates']==HUMANUP_M1_R2_GATES and p['clock']==m['physics_clock'] and p['treatment']==treatment
         and m==rm and s==rs and rt.sha(f['model.json'])==p['model_receipt_sha256']
         and rt.sha(f['source_contract.json'])==p['source_contract_sha256']
         and files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_R5_PARENT
         and files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=check','DIGEST='+HUMANUP_M1_R5_DIGEST]
         and c['status']=='HOLD_NATIVE_PHYSICAL' and c['optimizer_updates']==0 and c['ppo_admission']=='NO_GO'
         and not c['training_authorized'] and not c['scientific_recovery'],'M1_R5_PRIOR_BINDING')
    row=c['results']['candidates'][0];probe=row['probe'];r=json.loads(f['rollout_report.json'])
    need(len(c['results']['candidates'])==1 and row['warmup_reused'] and row['cpu_substeps']==0
         and probe['status']=='REVIEW_CONDITIONED_ROLLOUT' and probe['actual_mjx_substeps']==60
         and r==c['results']['rollout'] and r['status']=='HOLD_NATIVE_PHYSICAL'
         and r['accepted_controls']==5 and r['attempted_controls']==10 and r['learner'] is None
         and r['optimizer_updates']==0 and np.array_equal(np.asarray(c['results']['condition_anchor'],np.float32),anchor),
         'M1_R5_PRIOR_SCOPE')
    arrays={}
    for k in names:
        if k.endswith('.npz'):
            with np.load(io.BytesIO(f[k]),allow_pickle=False) as z:arrays[k.rsplit('/',1)[-1][:-4]]={n:z[n] for n in z.files}
    need(all(np.isfinite(v).all() for x in arrays.values() for v in x.values()),'M1_R5_PRIOR_FINITE')
    for key,n,act in ((stems[0],40,anchor),(stems[1],20,action)):
        a=arrays[key];r0=json.loads(f['candidate_0/'+key+'.json'])
        need(r0==probe['arms'][key] and r0['outcome']=='PASS' and r0['delivered_substeps']==n
             and r0['max_chatter_peak']==0 and not r0['witness_fault'] and not r0['source_fault']
             and r0['trace']==pin(f['candidate_0/'+key+'.npz']) and np.array_equal(a['diagnostic_raw'],act)
             and all(np.array_equal(a[k][0],v) for k,v in start.items()),'M1_R5_PRIOR_MATCHED_PASS')
    reset=json.loads(f['candidate_0/matched_reset.json'])
    parity=json.loads(f['candidate_0/contact_parity.json'])
    need(reset['valid'] and reset['trace']==pin(f['candidate_0/matched_reset.npz'])
         and reset['full_state_sha256']==consumed_r42['matched_reset_sha256']
         and parity['valid'] and parity['lanes'][0]['trace']==pin(f['candidate_0/contact_reset_0.npz'])
         and all(np.array_equal(arrays['matched_reset'][k],v) for k,v in start.items())
         and all(np.array_equal(arrays['teacher_reset_bank'][k],v) for k,v in bank.items()),'M1_R5_PRIOR_RESET')
    w=arrays['rollout'];a=arrays['policy_attempts'];fault=np.zeros((3,5),bool);fault[2,2]=True
    n=np.array([[0]*5,[20]*5,[20,20,13,20,20]])
    need(a['raw'].shape==(2,5,23) and np.array_equal(a['accepted'],[True,False])
         and np.array_equal(a['raw'],w['raw_action'][1:]) and np.array_equal(w['physical_fault'],fault)
         and np.array_equal(w['w_fault'],fault) and np.array_equal(w['done'].astype(bool),fault)
         and not np.any(w['source_fault']) and not np.any(w['chatter_peak'])
         and np.all(w['w_valid']) and not np.any(w['w_unknown'])
         and np.array_equal(w['substeps'],n) and np.allclose(w['time'],np.cumsum(n,axis=0)*.001,atol=2e-6,rtol=0)
         and all(np.max(abs(w[k][0]-bank[k]))<=2e-6 for k in bank)
         and np.allclose(a['raw'],a['mean']+a['std']*a['eps'],atol=2e-6,rtol=0)
         and np.allclose(a['logp'],np.sum(-.5*((a['raw']-a['mean'])/a['std'])**2-np.log(a['std'])-.5*np.log(2*np.pi),axis=-1),atol=2e-5,rtol=0)
         and np.array_equal(a['raw_obs'],w['obs'][:-1]),'M1_R5_PRIOR_ROLLOUT')
    waist=m['joints'].index('waist_pitch_joint')
    need(np.flatnonzero(np.maximum(np.asarray(m['limits'])[:,0]-w['qpos'][-1,2,7:],
         w['qpos'][-1,2,7:]-np.asarray(m['limits'])[:,1])>HUMANUP_M1_R2_GATES['joint_rad']).tolist()==[waist]
         and np.all(w['ctrl'][1:,2,waist]==m['caps'][waist])
         and w['w_joint_excess'][-1,2]>.00025 and w['qvel'][-1,2,6+waist]<0
         and not humanup_m1_r5_outcome({k:v[-1] for k,v in w.items()},HUMANUP_M1_R2_GATES)[0],
         'M1_R5_PRIOR_FAILURE')
    evidence=dict(archive=pin(raw),members={k:pin(v) for k,v in sorted(files.items())},source=p['source'],
        plan_sha256=HUMANUP_M1_R5_DIGEST,prior_substeps=int(n.sum()),prior_accepted_controls=5,
        prior_full_controls=9,failed_lane=2,failed_elapsed_ms=33,failed_joint=m['joints'][waist],
        matched_A_C_pass=True,treatment=treatment,optimizer_updates=0)
    return evidence,w,a['raw']


def humanup_m1_r5_contrast(jax,jp,task,keys,bank,reference,actions,binding,slot):
    """Same batch shape, same RNG/reset as R43; lane3 replaces only leg actions
    in lane2 by lane0's actual requests. All other lanes are retained controls.
    No search, replay/contrast never enters learner.
    """
    reset=jax.jit(task.reset);step=jax.jit(task.step)
    state=reset(keys);start=humanup_m1_state_trace(state);trace=[start];samples=[]
    need(humanup_m1_clock(state,0) and not np.any(start['done']) and
         np.array_equal(np.asarray(state.info['m1_index']),np.arange(5)) and
         all(np.array_equal(start[k],reference[k][0]) for k in ('qpos','qvel','ctrl')) and
         all(np.max(abs(start[k][0]-start[k][i]))==0. for k in ('qpos','qvel','ctrl') for i in (2,3)),
         'M1_R5_CONTRAST_RESET')
    leg=[i for i,name in enumerate(binding['joints']) if any(x in name for x in ('hip_','knee_','ankle_'))]
    need(leg==list(range(12)),'M1_R5_LEG_ABI')
    raw=actions.copy();raw[:,3]=raw[:,2];raw[:,3,leg]=raw[:,0,leg]
    count=0;active=np.ones(5,bool);status='REVIEW_CONTRAST';parity=[]
    for tick in (1,2):
        prev=trace[-1];state=step(state,jp.asarray(raw[tick-1],jp.float32))
        w=humanup_m1_state_trace(state);trace.append(w)
        sub={k:np.asarray(v).copy() for k,v in state.info['m1_diagnostic'].items()}
        valid=sub['valid_step']&active[:,None];sub['valid_step']=valid;samples.append(sub)
        n=np.sum(valid,axis=1);count+=int(n.sum())
        pick=lambda x:x[active] if x.ndim and x.shape[0]==5 else x
        technical,_=humanup_m1_r5_outcome({k:pick(v) for k,v in w.items()},HUMANUP_M1_R2_GATES)
        # No integration after a stopped lane; ignore stale diagnostic padding.
        clock=bool(np.array_equal(n[active],w['substeps'][active]) and
            np.array_equal(valid,active[:,None]&(np.arange(20)[None,:]<n[:,None])) and
            np.allclose(w['time']-prev['time'],n*.001,atol=2e-6,rtol=0) and
            np.all(w['steps'][active]==tick) and np.all(np.asarray(state.info['m1_tick'])[active]==tick) and
            not np.any(w['timeout'][active]) and np.array_equal(w['raw_action'][active],raw[tick-1,active]) and
            all(np.array_equal(w[k][~active],prev[k][~active]) for k in ('qpos','qvel','ctrl','time')))
        for lane in np.flatnonzero(active):
            clock=clock and n[lane]>0 and np.allclose(sub['time'][lane,valid[lane]],
                prev['time'][lane]+np.arange(1,n[lane]+1)*.001,atol=2e-6,rtol=0)
            clock=clock and all(np.array_equal(sub[k][lane,n[lane]-1],w[k][lane]) for k in ('qpos','qvel','ctrl','time'))
            clock=clock and not np.any(sub['physical_stop'][lane,:max(0,n[lane]-1)]) and bool(sub['physical_stop'][lane,n[lane]-1])==bool(w['physical_fault'][lane])
        finite=all(np.isfinite(v).all() for v in w.values()) and all(np.isfinite(v[valid]).all() for v in sub.values())
        # Actual original endpoints, same substep counts and fault flags, within declared numerical tolerance.
        errors={k:float(np.max(abs(w[k][[0,2]]-reference[k][tick,[0,2]]))) for k in HUMANUP_M1_R5_REPLAY_TOL}
        same=bool(all(errors[k]<=v for k,v in HUMANUP_M1_R5_REPLAY_TOL.items()) and
            np.array_equal(w['physical_fault'][[0,2]],reference['physical_fault'][tick,[0,2]]) and
            np.array_equal(n[[0,2]],reference['substeps'][tick,[0,2]]))
        parity.append(dict(control=tick,errors=errors,matched=same))
        if technical or not finite or not clock:status='HOLD_R5_CONTRAST_TECHNICAL';break
        if not same:status='HOLD_R5_CONTRAST_REPLAY_DRIFT';break
        active=active&~np.asarray(w['done'],bool)
    out={**{k:np.stack([x[k] for x in trace]) for k in start},
        **{'sub_'+k:np.stack([x[k] for x in samples]) for k in samples[0]},'requested_raw':raw}
    receipt=humanup_m1_save_raw(slot,'matched_action_contrast.npz',out)
    waist=binding['joints'].index('waist_pitch_joint')
    report=dict(status=status,trace=receipt,actual_mjx_substeps=count,attempted_lane_controls=5*len(samples),
        replay_parity=parity,optimizer_updates=0,leg_indices=leg,intervention_lane=3,
        original_success_lane=0,original_failed_lane=2,not_learning_actions=True,replay_tolerances=HUMANUP_M1_R5_REPLAY_TOL)
    if status=='REVIEW_CONTRAST':
        last=trace[-1]
        report['endpoints']=[dict(lane=i,elapsed_s=float(last['time'][i]),waist_q=float(last['qpos'][i,7+waist]),
            waist_qd=float(last['qvel'][i,6+waist]),waist_tau=float(last['ctrl'][i,waist]),
            joint_excess=float(last['w_joint_excess'][i]),physical=bool(last['physical_fault'][i])) for i in (0,2,3)]
        # The contrast can support or falsify leg coupling; no admission conditioned on a manual action improving.
        report['leg_swap_avoids_original_failure']=not bool(last['done'][3])
    rt.record(slot/'matched_action_contrast.json',report)
    return report


def humanup_m1_native(args,*,check=False,r3=False,r4=False,r42=False,r43=False,r5=False):
    need(sum((r3,r4,r42,r43,r5))<=1 and len(args)==(5 if check else 4)+int(r3)+2*int(r4)+3*int(r42)+4*int(r43)+5*int(r5),
        'M1_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R1_ARCHIVE [M1_R2_ARCHIVE] [M1_R3_ARCHIVE] [M1_R4_ARCHIVE] [M1_R42_ARCHIVE] [M1_R43_ARCHIVE] [DIGEST]')
    r43=r43 or r5
    retained=humanup_m1_r3_prior(args[4]) if r3 or r4 or r42 or r43 else None
    consumed_r3=humanup_m1_r4_prior(args[5],retained) if r4 or r42 or r43 else None
    consumed_r4,retained_seed,retained_anchor=humanup_m1_r42_prior(args[6],retained,consumed_r3) if r42 or r43 else (None,None,None)
    if r43:consumed_r42,bank43,start43,anchor43,action43=humanup_m1_r43_prior(args[7],retained,consumed_r3,consumed_r4,retained_seed,retained_anchor)
    if r5:consumed_r43,reference43,actions43=humanup_m1_r5_prior(args[8],retained,consumed_r42,bank43,start43,anchor43,action43)
    prior,prior_model,prior_plan,prior_source,stand,hold=humanup_m1_r2_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_UPSTREAM_COMMIT')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    need(rt.canonical(source)==rt.canonical(prior_source),'M1_R2_SOURCE_CONTRACT_DRIFT')
    fallen_source=humanup_m1_r2_source_reset(read)
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_R2_PARENT,head],cwd=rt.ROOT).returncode==0,'M1_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
    mj,m,binding=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source)
    # Entire compiled model, source clock, native runtime identical to R1.
    need(rt.canonical(binding)==rt.canonical(prior_model) and
         rt.canonical(native)==rt.canonical(prior_plan['native']),'M1_R2_MODEL_OR_RUNTIME_DRIFT')
    source['fallen_reset']=fallen_source
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    model_raw=rt.canonical(binding);source_raw=rt.canonical(source)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_raw),flush=True)
    plan=dict(schema='IARL_HUMANUP_R3_M1_R2_SOURCE_FALLEN_RESET_1',source=head,launcher_sha256=launcher,
        evidence=evidence,prior_m1_r1=prior,native=native,source_contract_sha256=rt.sha(source_raw),model_receipt_sha256=rt.sha(model_raw),
        cp3_model=tr.CP3_PD_SHA,gates=HUMANUP_M1_R2_GATES,seed=rt.HUMANUP_M1_SEED,reset_lanes=5,
        clock=binding['physics_clock'],unique_reset_states=2,reset_slot_aliases=[0,0,0,0,4],
        standing_reuse=dict(prior_trace=prior['standing_trace'],prior_dwell_ms=50,prior_settle_ms=800,new_steps=0),
        fallen_source=fallen_source,fallen_warmup_substeps=1,contact_parity_unique_indices=[0,4],rollout_lanes=5,rollout_horizon=32,timeout_controls=500,capacity_lanes=[128,8192],
        static_equilibrium=dict(only_if_literal_not_admissible=True,max_residual_evaluations=HUMANUP_M1_STATIC_EVAL_MAX,
            fixed_grid=27,max_scipy_nfev=12,root_roll_pitch_bound_rad=HUMANUP_M1_R2_ANGLE,
            root_z_bound_m=HUMANUP_M1_R2_Z,inward_joint_margin_rad=HUMANUP_M1_R2_MARGIN,
            depth_bounds_m=[.00005,.0028],minimum_actual_support_bw=.5,
            inverse_PD_bias_warmup_only=True,optimizer_updates=0),
        joint_tolerance_note='R2 soft actual-state tolerance .00025rad; exact physical target limits unchanged; standing reuse original strict gates',
        chatter_gate=dict(saturated_fraction=.99,consecutive_velocity_torque_reversal_edges=tr.HUMANUP_M1_CHATTER_EDGES),
        contact_decoder_tolerance='max(.001N,1e-5*peak official N); actual physical caps unchanged',
        max_cpu_substeps=HUMANUP_M1_R2_WARMUP,max_mjx_controls=5*32+500+128+8192,
        max_mjx_substeps=(5*32+500+128+8192)*tr.HUMANUP_M1_DECIMATION,
        wrapper=dict(episode_length=500,action_repeat=1,autoreset=False),optimizer_updates=0,
        learning_scope='architecture, raw distribution, normalization, GAE, clipped loss and history gradients; no optimizer',
        training_authorized=False,scientific_recovery=False,
        source_pins={f:rt.receipt(rt.ROOT/f) for f in ('research/active_recovery/stage_b_contact.py',
            'research/active_recovery/terrain_recovery.py','research/active_recovery/terrain_runtime.py')})
    if r3 or r4 or r42 or r43:
        rr,rp,rm,rs,bank,anchor,old_action=retained
        need(rt.canonical(binding)==rt.canonical(rm) and rt.canonical(source)==rt.canonical(rs) and
             rt.canonical(native)==rt.canonical(rp['native']) and rt.canonical(evidence)==rt.canonical(rp['evidence']) and
             all(np.array_equal(bank[k][4],stand[k]) for k in stand),'M1_R3_RETAINED_DRIFT')
        plan=dict(schema='IARL_HUMANUP_R3_M1_R3_MATCHED_RESET_TRANSITION_1',source=head,launcher_sha256=launcher,
            prior_m1_r2=rr,model_receipt_sha256=rt.sha(model_raw),source_contract_sha256=rt.sha(source_raw),
            native=native,clock=binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,seed=rt.HUMANUP_M1_SEED,
            reset_index=0,reset_key_seed=rt.HUMANUP_M1_SEED+3,unique_reset_states=2,reset_slot_aliases=[0,0,0,0,4],standing_replayed=False,
            arms={k:dict(raw=v.tolist(),controls=2 if k.startswith('A') else 1)
                  for k,v in humanup_m1_r3_actions(anchor,old_action).items()},
            conditional_c='only A PASS and B PHYSICAL; stop all probes after technical fault',alpha=HUMANUP_M1_R3_ALPHA,retained_r2_action_lane=0,
            max_cpu_substeps=0,max_mjx_controls=4,max_mjx_substeps=80,
            wrapper=plan['wrapper'],source_pins=plan['source_pins'],optimizer_updates=0,
            learning_scope='diagnostic-only; no stochastic distribution change or learner admission',
            ppo_admission='NO_GO',training_authorized=False,scientific_recovery=False)
    if r4 or r42 or r43:
        plan=dict(schema='IARL_HUMANUP_R3_M1_R4_DYNAMIC_RESET_CONDITIONED_ADMISSION_1',source=head,
            launcher_sha256=launcher,prior_m1_r3=consumed_r3,prior_m1_r2=rr,
            model_receipt_sha256=rt.sha(model_raw),source_contract_sha256=rt.sha(source_raw),
            native=native,clock=binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,seed=rt.HUMANUP_M1_SEED,
            reset_slot_aliases=[0,0,0,0,4],unique_reset_states_after_admission=2,standing_replayed=False,
            candidate_waist_margins_rad=list(HUMANUP_M1_R4_MARGINS),candidate_order='first physically admitted; second only after first rejected; no retry after technical or stochastic fault',
            static_equilibrium=dict(root_roll_pitch_depth_start=list(HUMANUP_M1_R4_PRIOR_POINT),fixed_grid=9,
                max_residual_evaluations_per_candidate=HUMANUP_M1_STATIC_EVAL_MAX,max_scipy_nfev=8,
                root_roll_pitch_bound_rad=HUMANUP_M1_R2_ANGLE,root_z_bound_m=HUMANUP_M1_R2_Z,
                other_joint_margin_rad=HUMANUP_M1_R2_MARGIN,depth_bounds_m=[.00005,.0028],
                prediction_horizon_s=HUMANUP_M1_R4_PREDICT_DT,predicted_min_margin_rad=HUMANUP_M1_R4_PREDICT_MARGIN,
                exact_inverse_caps_and_target=True,forward_acceleration_residual=True),
            candidate_controls=dict(hold=2,conditional_transformed_retained_r2_lane0=1),
            distribution=dict(anchor='selected legal inverse-warmup raw action (fixed global per admitted bank)',
                alpha='1-.9*clip((.9-cos(raw_obs[3])*cos(raw_obs[4]))/.25,0,1)',
                effective_mean='(1-alpha)*anchor+alpha*source_mean',effective_std='alpha*source_std',
                actual_raw_logprob=True,entropy_kl_effective=True,no_hidden_lane_id=True,fully_upright_source=True),
            max_cpu_substeps=2,max_mjx_controls=6+5*32+500+128+8192,
            max_mjx_substeps=(6+5*32+500+128+8192)*20,rollout_lanes=5,rollout_horizon=32,
            timeout_controls=500,capacity_lanes=[128,8192],capacity_action='first admitted stochastic action for each matching reset',
            wrapper=plan['wrapper'],source_pins=plan['source_pins'],optimizer_updates=0,
            learning_scope='conditional actual rollout, normalizer, GAE, effective Gaussian and source RMA gradients only',
            ppo_admission='NO_GO',training_authorized=False,scientific_recovery=False)
    if r42 or r43:
        plan.update(schema='IARL_HUMANUP_M1_R4_R2_DYNAMIC_BOUNDED_ACTION_1',prior_m1_r4=consumed_r4,
            candidate_order='exact R4 candidate1; one corrected action only on actual physical failure of warmup or A hold',
            bounded_action=dict(raw_delta=HUMANUP_M1_R42_RAW_DELTA,min_waist_accel_improvement=HUMANUP_M1_R42_ACCEL_GAIN,
                max_selection_forward_calls=47,max_total_action_forward_calls=48,max_cpu_warmup_substeps=2,unchanged_initial_qpos_qvel=True,
                actual_pd_cap=True,forecast_only_for_optional_correction=True),
            standing_replayed=False)
        plan.pop('static_equilibrium');plan.pop('candidate_waist_margins_rad')
        plan['distribution']['anchor']='selected actual legal raw action, fixed global per admitted bank'
    active_binding=binding
    if r43:
        active_binding,treatment=humanup_m1_r43_treatment(binding)
        plan.update(schema='IARL_HUMANUP_M1_R4_R3_DISCRETE_DAMPING_ADMISSION_1',prior_m1_r4_r2=consumed_r42,
            treatment=treatment,candidate_order='one exact retained warmed reset; no new warmup or candidate search',
            retained_actions=dict(A=anchor43.tolist(),C=action43.tolist()),
            max_cpu_substeps=60,max_mjx_controls=3+5*32+500+128+8192,
            max_mjx_substeps=(3+5*32+500+128+8192)*20,
            cpu_clock_contrast='only C chatter without physical witness/source fault; original Kd CPU 1ms, then .5ms only if CPU chatter reproduces; no admission')
        plan.pop('bounded_action')
    if r5:
        plan.update(schema='IARL_HUMANUP_M1_R5_WHOLE_BODY_LANE_LOCAL_ADMISSION_1',prior_m1_r4_r3=consumed_r43,
            candidate_order='retained R43 A/C pass; no new warmup or replay of A/C',
            matched_contrast=dict(controls=2,lanes=5,retained_action_lanes=[0,1,2,4],
                hybrid_lane=3,source_action_lane=2,replaced_leg_action_lane=0, replay_tolerances=HUMANUP_M1_R5_REPLAY_TOL,
                no_action_selection_for_learner=True),
            rollout_horizon=64,continuous_unrolls=[32,32],max_cpu_substeps=0,
            collector_reset='cached deterministic reset; merge terminal lanes only, no reset at unroll cut',
            max_mjx_controls=10+5*64+500+128+8192,max_mjx_substeps=(10+5*64+500+128+8192)*20,
            learning_scope='finite witnessed physical terminals only; stop affected lane, keep unchanged control reward, no bootstrap at fatal; true deterministic bank reset; exact survivor tree; 2 independent GAE unrolls; no SGD',
            terminal_timing='actual substeps 1..20; absorbing failure at control boundary, original reward dt; never integrate extra time',
            technical_stop='nonfinite/decoder/external/cap/chatter/unwitnessed fault, wrapper clock, policy/reset drift',
            proposed_ppo=dict(environments=8192,controls_per_lane=640,rollout=32,transitions=5242880,
                source_ppo_minibatch_updates=400,optimizer_updates='reconcile PPORMA history schedule separately; no authority'))
        plan.pop('cpu_clock_contrast');plan.pop('candidate_controls')
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_M1_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_M1_SCOPE='+('R5_RETAINED_AC_9150_MJX_LANE_CONTROLS_MAX_ZERO_CPU_STEPS_ZERO_OPTIMIZER' if r5 else 'R43_RETAINED_WARMED_RESET_8983_MJX_CONTROLS_MAX_60_CPU_SUBSTEPS_ZERO_OPTIMIZER' if r43 else 'R42_RETAINED_CANDIDATE_MAX_TWO_WARMUPS_8986_MJX_CONTROLS_ZERO_OPTIMIZER' if r42 else 'R4_TWO_CPU_WARMUP_SUBSTEPS_8986_MJX_CONTROLS_MAX_ZERO_OPTIMIZER' if r4 else 'R3_ZERO_CPU_SUBSTEPS_4_MJX_CONTROLS_MAX_ZERO_OPTIMIZER' if r3 else '1_CPU_WARMUP_SUBSTEP_80_STATIC_EVALS_8980_MJX_CONTROLS_MAX_ZERO_OPTIMIZER'),flush=True)
    if not check:return
    need(args[-1]==digest,'M1_OWNER_DIGEST')
    slot=rt.STORAGE/(('iarl_humanup_m1_r5_' if r5 else 'iarl_humanup_m1_r4_r3_' if r43 else 'iarl_humanup_m1_r4_r2_' if r42 else 'iarl_humanup_m1_r4_' if r4 else 'iarl_humanup_m1_r3_' if r3 else 'iarl_humanup_m1_r2_')+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
    status='HOLD_TECHNICAL';result={}
    try:
        if r5:
            status='HOLD_R5_CONTRAST';save_npz(slot,'teacher_reset_bank.npz',bank43)
            rt.record(slot/'control_treatment.json',treatment)
            keys=humanup_m1_key_bank(jax,jp)
            env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank43,active_binding,humanup_m1_world_contact,
                HUMANUP_M1_R2_GATES,diagnostic=True,r5=True)
            task=episode(vmap(env),episode_length=500,action_repeat=1)
            result['contrast']=humanup_m1_r5_contrast(jax,jp,task,keys,bank43,reference43,actions43,active_binding,slot)
            status=result['contrast']['status']
            if status=='REVIEW_CONTRAST':
                del task,env;jax.clear_caches()
                env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank43,active_binding,humanup_m1_world_contact,
                    HUMANUP_M1_R2_GATES,r5=True)
                task=episode(vmap(env),episode_length=500,action_repeat=1)
                result['rollout']=humanup_m1_native_rollout(jax,jp,task,keys,bank43,slot,anchor=anchor43,
                    lane_local=True,expected_attempts=actions43)
                status=result['rollout']['status']
                if status=='REVIEW_ROLLOUT':
                    result['timeout']=humanup_m1_timeout_probe(jax,jp,task,keys,slot,hold)
                    status=result['timeout']['status']
                    if status=='REVIEW_TIMEOUT':
                        status='HOLD_CAPACITY'
                        for lanes in (128,8192):
                            jax.clear_caches()
                            result[f'capacity_{lanes}']=humanup_m1_capacity(jax,jp,task,keys,slot,lanes,
                                admitted_actions=result['rollout']['admitted_first_actions'])
                            if not result[f'capacity_{lanes}']['valid']:break
                        else:status='GO_REVIEW_PPORMA_TRAINING_PLAN'
            rt.record(slot/'complete.json',dict(status=status,results=result,plan_sha256=digest,optimizer_updates=0,
                training_authorized=False,scientific_recovery=False,
                ppo_admission='GO_TO_REVIEW_FRESH_PPORMA_PLAN_ONLY' if status.startswith('GO_') else 'NO_GO'))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return
        if r4 or r42 or r43:
            status='HOLD_DYNAMIC_RESET';result['candidates']=[]
            if r43:
                d=mj.MjData(m)
                for k in bank43:getattr(d,k)[:]=start43[k][0]
                mj.mj_forward(m,d)
                result['damping_proxy']=dict(source=humanup_m1_damping_proxy(mj,m,d,binding,details=True),
                    treatment=humanup_m1_damping_proxy(mj,m,d,active_binding,details=True))
                rt.record(slot/'control_treatment.json',dict(treatment=treatment,damping_proxy=result['damping_proxy']))
            for index,margin in enumerate((.025,) if r43 else (.025,.025) if r42 else HUMANUP_M1_R4_MARGINS):
                sub=slot/f'candidate_{index}';sub.mkdir(mode=0o700)
                if r43:
                    fallen={k:bank43[k][0] for k in bank43};fr=dict(physics_substeps=0,outcome='RETAINED')
                elif r42:
                    fallen,fr=humanup_m1_r42_fallen(mj,m,binding,retained_seed,retained_anchor,sub,corrected=bool(index))
                else:fallen,fr=humanup_m1_r2_fallen(mj,m,binding,fallen_source,sub,r4_margin=margin)
                status='HOLD_DYNAMIC_RESET'
                row=dict(candidate=index,waist_margin_rad=margin,static_accepted=fallen is not None,
                    cpu_substeps=fr['physics_substeps'],status='HOLD_DYNAMIC_RESET')
                result['candidates'].append(row)
                if r42:
                    row['warmup_accepted']=row.pop('static_accepted')
                    row.update(correction=bool(index),warmup_outcome=fr['outcome'])
                    if fr['outcome']=='TECHNICAL':row['status']=status='HOLD_DIAGNOSTIC_TECHNICAL';break
                if fallen is None:continue
                if r43:
                    row.pop('static_accepted');row.update(warmup_reused=True,warmup_outcome='RETAINED')
                    new_bank=bank43;new_anchor=anchor43
                else:
                    new_bank=humanup_m1_r2_bank(fallen,stand);new_anchor=np.asarray(fr['selected']['raw'] if r42 else fr['warmup_action'],np.float32)
                save_npz(sub,'teacher_reset_bank.npz',new_bank)
                env,measure=rt.humanup_m1_native_environment(jax,jp,mjx,m,new_bank,active_binding,humanup_m1_world_contact,
                    HUMANUP_M1_R2_GATES,diagnostic=True);env._m1_binding=active_binding
                if not humanup_m1_compare_reset(mj,m,jax,jp,env,measure,new_bank,sub,gates=HUMANUP_M1_R2_GATES,indices=(0,)):
                    row['status']=status='HOLD_CONTACT_PARITY';break
                task=episode(vmap(env),episode_length=500,action_repeat=1)
                row['probe']=humanup_m1_r3_probe(jax,jp,task,new_bank,new_anchor,old_action,active_binding,sub,r4=True,
                    **(dict(expected_start=start43,expected_c=action43,expected_fork=consumed_r42['matched_reset_sha256']) if r43 else {}))
                row['status']=status=row['probe']['status']
                if status=='HOLD_DIAGNOSTIC_TECHNICAL':break
                if status!='REVIEW_CONDITIONED_ROLLOUT':
                    if r43:
                        c=row['probe']['arms'].get('C_ANCHORED_R2_LANE0',{})
                        if c.get('outcome')=='PHYSICAL' and c.get('max_chatter_peak',0)>=tr.HUMANUP_M1_CHATTER_EDGES and not c['witness_fault'] and not c['source_fault']:
                            result['cpu_clock_contrast']=humanup_m1_r43_cpu_clock_probe(mj,m,binding,start43,action43,sub)
                            row['status']=status='HOLD_DAMPING_RESPONSE'
                        break
                    if r42 and row['probe']['arms']['A_WARMUP_HOLD']['outcome']!='PHYSICAL':break
                    del task,env,measure
                    jax.clear_caches();continue
                # No new candidate after stochastic admission starts. Same
                # selected bank; discard diagnostic telemetry compilation.
                result['selected_candidate']=index
                result['condition_anchor']=new_anchor.tolist()
                del task,env,measure
                jax.clear_caches()
                env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,new_bank,active_binding,humanup_m1_world_contact,HUMANUP_M1_R2_GATES)
                task=episode(vmap(env),episode_length=500,action_repeat=1)
                keys=humanup_m1_key_bank(jax,jp)
                result['rollout']=humanup_m1_native_rollout(jax,jp,task,keys,new_bank,slot,anchor=new_anchor)
                status=result['rollout']['status']
                if status=='REVIEW_ROLLOUT':
                    result['timeout']=humanup_m1_timeout_probe(jax,jp,task,keys,slot,hold)
                    status=result['timeout']['status']
                    if status=='REVIEW_TIMEOUT':
                        status='HOLD_CAPACITY'
                        for lanes in (128,8192):
                            jax.clear_caches()
                            result[f'capacity_{lanes}']=humanup_m1_capacity(jax,jp,task,keys,slot,lanes,
                                admitted_actions=result['rollout']['admitted_first_actions'])
                            if not result[f'capacity_{lanes}']['valid']:break
                        else:status='GO_REVIEW_PPORMA_TRAINING_PLAN'
                break
            rt.record(slot/'complete.json',dict(status=status,results=result,plan_sha256=digest,optimizer_updates=0,
                training_authorized=False,scientific_recovery=False,
                ppo_admission='GO_TO_REVIEW_FRESH_PPORMA_PLAN_ONLY' if status.startswith('GO_') else 'NO_GO'))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return
        if r3:
            status='HOLD_MATCHED_PROBE'
            env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank,binding,humanup_m1_world_contact,
                HUMANUP_M1_R2_GATES,diagnostic=True)
            task=episode(vmap(env),episode_length=500,action_repeat=1)
            result=humanup_m1_r3_probe(jax,jp,task,bank,anchor,old_action,binding,slot)
            status=result['status']
            rt.record(slot/'complete.json',dict(status=status,results=result,plan_sha256=digest,optimizer_updates=0,
                training_authorized=False,scientific_recovery=False,ppo_admission='NO_GO'))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return
        status='HOLD_RESET_QUALIFICATION'
        bank,fallen,standing=humanup_m1_r2_reset_bank(mj,m,binding,fallen_source,stand,slot)
        result.update(qualified_unique_reset_states=int(standing)+int(fallen['accepted']),
            admitted_bank_slots=5 if bank is not None else 0,fallen_warmup_substeps=fallen['physics_substeps'],
            historical_fallen_admitted=0,standing_reused=bool(standing))
        status='HOLD_RESET_QUALIFICATION'
        if bank is not None:
            env,measure=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank,binding,humanup_m1_world_contact,HUMANUP_M1_R2_GATES)
            env._m1_binding=binding
            status='HOLD_CONTACT_PARITY'
            if humanup_m1_compare_reset(mj,m,jax,jp,env,measure,bank,slot,gates=HUMANUP_M1_R2_GATES,indices=(0,4)):
                task=episode(vmap(env),episode_length=500,action_repeat=1)
                keys=humanup_m1_key_bank(jax,jp)
                result['rollout']=humanup_m1_native_rollout(jax,jp,task,keys,bank,slot)
                status=result['rollout']['status']
                if status=='REVIEW_ROLLOUT':
                    result['timeout']=humanup_m1_timeout_probe(jax,jp,task,keys,slot,hold)
                    status=result['timeout']['status']
                    if status=='REVIEW_TIMEOUT':
                        status='HOLD_CAPACITY'
                        for lanes in (128,8192):
                            # Release compiled smaller batches before the large smoke.
                            jax.clear_caches()
                            result[f'capacity_{lanes}']=humanup_m1_capacity(jax,jp,task,keys,slot,lanes)
                            if not result[f'capacity_{lanes}']['valid']:break
                        else:status='GO_REVIEW_PPORMA_TRAINING_PLAN'
    except Exception as exc:
        rt.record(slot/'complete.json',dict(status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            results=result,plan_sha256=digest,optimizer_updates=0,training_authorized=False,
            scientific_recovery=False,ppo_admission='NO_GO'))
        raise
    rt.record(slot/'complete.json',dict(status=status,results=result,plan_sha256=digest,optimizer_updates=0,
        training_authorized=False,scientific_recovery=False,
        ppo_admission='GO_TO_REVIEW_FRESH_PPORMA_PLAN_ONLY' if status.startswith('GO_') else 'NO_GO'))
    print('IARL_HUMANUP_M1_STATUS='+status,flush=True)


HUMANUP_M1_PPO_P1_PARENT='f063b772860660a626fe7c283e914d37e476b76c'
HUMANUP_M1_PPO_P1_R5_SIZE=6916296
HUMANUP_M1_PPO_P1_R5_SHA='39430ce513fb181dfae971783b7dd3aff7ffeb1e0a8dcbc04660b4c3d3b9cc0c'
HUMANUP_M1_PPO_P1_R5_DIGEST='1e6bce76f19177dbf16e1f8aed7a22b6327350ce2c18e864a7e9b627e7124f28'
HUMANUP_M1_PPO_P1_R5_PINS={
    'plan.json':'1e6bce76f19177dbf16e1f8aed7a22b6327350ce2c18e864a7e9b627e7124f28',
    'model.json':'118fd146adcc6e67c853b1076e1d0f564b08359ccf820e1c8a91ee8e0369c517',
    'source_contract.json':'7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075',
    'teacher_reset_bank.npz':'de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99',
    'matched_action_contrast.npz':'8df83d18b67351386969fe906f57a81076a81635bc8398ce91ff52affec192ab',
    'rollout.npz':'bc77992d68f89afdd6ef3640dcfbf465eede24cd6e6a2215fc96680c7e5e340a',
    'lifecycle.npz':'145543dd1070c6e99067dd20526c94aedabd60d882e49ee3d861d0120479a43d',
    'learner_batch.npz':'8d08a0398dfb999403e1ab5075ae11326f2a9dd52e6b299d84f62965fea35619',
}
HUMANUP_M1_PPO_P1_R5_PARAM_SHA='952cdd4fdc1739848936196c537bca7ba02f73a47f78df36145b6beeb1cdbde0'


def humanup_m1_ppo_p1_prior(path):
    """Authenticate exact consumed M1-R5 archive without rerunning prior admission."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_PPO_P1_R5_SIZE,'M1_PPO_P1_R5_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_PPO_P1_R5_SHA,'M1_PPO_P1_R5_HASH')
    prefix='iarl_humanup_m1_r5_'+HUMANUP_M1_PPO_P1_R5_DIGEST
    logs='iarl_humanup_m1_r5_check_wGNYiZpY'
    dirs={prefix,logs}
    files={};seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P1_R5_UNSAFE')
            if member.isdir():
                need(member.name in dirs and member.name not in seen,'M1_PPO_P1_R5_DIR');seen.add(member.name);continue
            need(member.isfile() and member.name not in files and member.size<4*1024**2,'M1_PPO_P1_R5_MEMBER')
            files[member.name]=tf.extractfile(member).read()
    need(seen==dirs and len(files)==25,'M1_PPO_P1_R5_COUNT')
    for k,exp in HUMANUP_M1_PPO_P1_R5_PINS.items():
        full=prefix+'/'+k
        need(full in files and rt.sha(files[full])==exp,'M1_PPO_P1_R5_PIN:'+k)
    need(files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_PPO_P1_PARENT,'M1_PPO_P1_R5_HEAD')
    need(files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=check','DIGEST='+HUMANUP_M1_PPO_P1_R5_DIGEST],'M1_PPO_P1_R5_STATUS')
    plan=json.loads(files[prefix+'/plan.json'])
    model=json.loads(files[prefix+'/model.json'])
    source=json.loads(files[prefix+'/source_contract.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    treatment=json.loads(files[prefix+'/control_treatment.json'])
    learner=json.loads(files[prefix+'/learner_report.json'])
    need(plan['source']==HUMANUP_M1_PPO_P1_PARENT
         and plan['schema']=='IARL_HUMANUP_M1_R5_WHOLE_BODY_LANE_LOCAL_ADMISSION_1'
         and complete['status']=='GO_REVIEW_PPORMA_TRAINING_PLAN'
         and complete['ppo_admission']=='GO_TO_REVIEW_FRESH_PPORMA_PLAN_ONLY'
         and complete['optimizer_updates']==0 and not complete['training_authorized']
         and not complete['scientific_recovery']
         and learner['valid'] and learner['finite'] and learner['params_unchanged']
         and learner['parameter_sha256']==HUMANUP_M1_PPO_P1_R5_PARAM_SHA
         and learner['optimizer_updates']==0,'M1_PPO_P1_R5_CONTRACT')
    npz_count=0
    for name,blob in files.items():
        if name.endswith('.npz'):
            npz_count+=1
            with np.load(io.BytesIO(blob),allow_pickle=False) as z:
                need(all(np.isfinite(z[k]).all() for k in z.files if np.issubdtype(z[k].dtype,np.number)),'M1_PPO_P1_R5_NPZ_FINITE:'+name)
    need(npz_count==10,'M1_PPO_P1_R5_NPZ_COUNT')
    with np.load(io.BytesIO(files[prefix+'/teacher_reset_bank.npz']),allow_pickle=False) as z:
        bank={k:z[k].copy() for k in ('qpos','qvel','ctrl')}
    need(bank['qpos'].shape==(5,30) and bank['qvel'].shape==(5,29) and bank['ctrl'].shape==(5,23),'M1_PPO_P1_BANK_SHAPE')
    anchor=np.asarray(plan['retained_actions']['A'],np.float32)
    need(anchor.shape==(23,) and np.isfinite(anchor).all(),'M1_PPO_P1_ANCHOR')
    evidence=dict(archive=pin(raw),source=HUMANUP_M1_PPO_P1_PARENT,plan_sha256=HUMANUP_M1_PPO_P1_R5_DIGEST,
        model_receipt_sha256=HUMANUP_M1_PPO_P1_R5_PINS['model.json'],
        source_contract_sha256=HUMANUP_M1_PPO_P1_R5_PINS['source_contract.json'],
        bank_sha256=HUMANUP_M1_PPO_P1_R5_PINS['teacher_reset_bank.npz'],
        initial_param_sha256=HUMANUP_M1_PPO_P1_R5_PARAM_SHA,
        file_count=len(files),npz_count=npz_count,optimizer_updates=0,status=complete['status'])
    return evidence,bank,anchor,treatment,model,source,plan


def humanup_m1_ppo_p1_preflight_prior(path,expected_r5_sha,expected_model_sha,expected_source_sha):
    """Authenticate a completed P1 8192x32 zero-optimizer preflight archive before --run-plan/--run."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<64*1024**2,'M1_PPO_P1_PREFLIGHT_FILE')
    raw=path.read_bytes()
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P1_PREFLIGHT_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_PPO_P1_PREFLIGHT_SIZE')
                files[member.name]=tf.extractfile(member).read()
    comp_keys=[k for k in files if k.endswith('/complete.json') and 'iarl_humanup_m1_ppo_p1_check_' in k]
    need(len(comp_keys)==1,'M1_PPO_P1_PREFLIGHT_SLOT')
    prefix=comp_keys[0].rsplit('/',1)[0]
    for req in ('plan.json','complete.json','preflight_report.json','model.json','source_contract.json'):
        need(prefix+'/'+req in files,'M1_PPO_P1_PREFLIGHT_MISSING:'+req)
    plan=json.loads(files[prefix+'/plan.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    report=json.loads(files[prefix+'/preflight_report.json'])
    plan_sha=rt.sha(files[prefix+'/plan.json'])
    need(plan['schema']=='IARL_HUMANUP_M1_PPO_P1_PREFLIGHT_1'
         and complete['plan_sha256']==plan_sha
         and complete['status']=='GO_REVIEW_M1_PPO_P1_TRAINING'
         and complete['optimizer_updates']==0 and not complete['training_authorized']
         and plan['prior_m1_r5']['archive']['sha256']==expected_r5_sha
         and rt.sha(files[prefix+'/model.json'])==expected_model_sha
         and rt.sha(files[prefix+'/source_contract.json'])==expected_source_sha
         and report['valid'] and report['finite'] and report['params_unchanged']
         and report['optimizer_updates']==0 and not report['technical_fault']
         and report['num_envs']==rt.HUMANUP_M1_PPO_ENVS and report['rollout_len']==rt.HUMANUP_M1_PPO_ROLLOUT,
         'M1_PPO_P1_PREFLIGHT_CONTRACT')
    return dict(archive=pin(raw),plan_sha256=plan_sha,complete_sha256=rt.sha(files[prefix+'/complete.json']),
        preflight_report_sha256=rt.sha(files[prefix+'/preflight_report.json']),
        source=plan['source'],sps=report.get('sps'),unroll_wall_s=report.get('unroll_wall_s'),
        estimated_20_unroll_s=report.get('estimated_20_unroll_s'),optimizer_updates=0)


def humanup_m1_flatten_pytree(prefix,tree,out):
    """Flatten nested dict/tuple/list of arrays into deterministic NPZ keys."""
    if isinstance(tree,dict):
        for k in sorted(tree):humanup_m1_flatten_pytree(f'{prefix}__{k}',tree[k],out)
    elif isinstance(tree,(tuple,list)):
        for i,v in enumerate(tree):humanup_m1_flatten_pytree(f'{prefix}__{i}',v,out)
    else:
        out[prefix]=np.asarray(tree)


def humanup_m1_unflatten_pytree(prefix,template,arrays,*,xp=np):
    """Exact inverse of humanup_m1_flatten_pytree with strict key, shape, dtype and finiteness checks."""
    used=set()
    def build(pfx,tpl):
        if isinstance(tpl,dict):
            return {k:build(f'{pfx}__{k}',tpl[k]) for k in sorted(tpl)}
        if isinstance(tpl,tuple):
            return tuple(build(f'{pfx}__{i}',v) for i,v in enumerate(tpl))
        if isinstance(tpl,list):
            return [build(f'{pfx}__{i}',v) for i,v in enumerate(tpl)]
        need(pfx in arrays,f'M1_UNFLATTEN_MISSING:{pfx}')
        used.add(pfx)
        arr=np.asarray(arrays[pfx])
        exp=np.asarray(tpl)
        need(arr.shape==exp.shape,f'M1_UNFLATTEN_SHAPE:{pfx}')
        need(arr.dtype==exp.dtype,f'M1_UNFLATTEN_DTYPE:{pfx}')
        if np.issubdtype(arr.dtype,np.number):
            need(bool(np.isfinite(arr).all()),f'M1_UNFLATTEN_FINITE:{pfx}')
        return xp.asarray(arr)
    out=build(prefix,template)
    extra=[k for k in arrays if (k==prefix or k.startswith(prefix+'__')) and k not in used]
    need(not extra,f'M1_UNFLATTEN_EXTRA:{extra[:3]}')
    return out


def humanup_m1_save_checkpoint(slot,name,arrays,*,compressed=False):
    """Atomic collision-checked NPZ checkpoint writer. Fail closed on existing target."""
    target=Path(slot)/name
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'M1_CHECKPOINT_COLLISION:{target.name}')
    buf=io.BytesIO()
    if compressed:np.savez_compressed(buf,**arrays)
    else:np.savez(buf,**arrays)
    raw=buf.getvalue()
    tmp=Path(slot)/f'.tmp_{name}_{os.getpid()}'
    try:
        with tmp.open('xb') as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        os.link(tmp,target)
    finally:
        if tmp.exists():tmp.unlink()
    return pin(raw)


def humanup_m1_summarize_unroll(telem,raw_adv,unroll_idx,wall_s,num_envs,rollout_len,*,joints=None):
    """Aggregate on-device per-step telemetry into stratum-split JSON summary."""
    f_mask=np.asarray(telem['fallen_mask'],bool)
    adv=np.asarray(raw_adv,np.float32)
    def agg_stratum(s,mask):
        cnt=float(np.sum(s['count']))
        done=float(np.sum(s['done']))
        fatal=float(np.sum(s['fatal']))
        nonterm=max(cnt-done,0.)
        sub_adv=adv[mask]
        out=dict(
            transitions=int(round(cnt)),
            actual_mjx_substeps=int(np.sum(s['substeps'])),
            done=int(round(done)),
            fatal=int(round(fatal)),
            fatal_rate=float(fatal/cnt) if cnt>0 else 0.,
            timeout=int(round(float(np.sum(s['timeout'])))),
            joint_fault=int(round(float(np.sum(s['joint_fault'])))),
            pen_fault=int(round(float(np.sum(s['pen_fault'])))),
            guard_fault=int(round(float(np.sum(s['guard_fault'])))),
            env_fault=int(round(float(np.sum(s['env_fault'])))),
            nonterminal_mean_reward=float(np.sum(s['rew_nonterm_sum'])/nonterm) if nonterm>0 else None,
            terminal_mean_reward=float(np.sum(s['rew_term_sum'])/done) if done>0 else None,
            mean_root_z=float(np.sum(s['root_z_sum'])/cnt) if cnt>0 else None,
            max_root_z=float(np.max(s['root_z_max'])) if cnt>0 else None,
            mean_head_z=float(np.sum(s['head_z_sum'])/cnt) if cnt>0 else None,
            max_head_z=float(np.max(s['head_z_max'])) if cnt>0 else None,
            mean_up=float(np.sum(s['up_sum'])/cnt) if cnt>0 else None,
            max_up=float(np.max(s['up_max'])) if cnt>0 else None,
            bilateral_support_rate=float(np.sum(s['bilat_sum'])/cnt) if cnt>0 else None,
            other_ground_rate=float(np.sum(s['other_c_sum'])/cnt) if cnt>0 else None,
            mean_condition_alpha=float(np.sum(s['alpha_sum'])/cnt) if cnt>0 else None,
            mean_done_ep_len=float(np.sum(s['done_len_sum'])/done) if done>0 else None,
            max_ep_tick=int(np.max(s['max_tick'])) if cnt>0 else 0,
            mean_raw_adv=float(np.mean(sub_adv)) if sub_adv.size else None,
            std_raw_adv=float(np.std(sub_adv)) if sub_adv.size else None,
            pos_adv_fraction=float(np.mean(sub_adv>0.)) if sub_adv.size else None)
        if 'alpha_std_sum' in s:
            nf_c=float(np.sum(s['nf_count']))
            j_hits=np.sum(np.asarray(s['target_clamp_joint_hits'],np.float64),axis=0)
            j_max=np.max(np.asarray(s['target_clamp_joint_max'],np.float64),axis=0)
            j_rates=(j_hits/cnt).tolist() if cnt>0 else [0.]*len(j_hits)
            j_max_l=j_max.tolist()
            out.update(
                mean_condition_alpha_mean=out['mean_condition_alpha'],
                mean_condition_alpha_std=float(np.sum(s['alpha_std_sum'])/cnt) if cnt>0 else None,
                mean_eff_mean_rms=float(np.sum(s['eff_mean_rms_sum'])/cnt) if cnt>0 else None,
                mean_eff_std_mean=float(np.sum(s['eff_std_mean_sum'])/cnt) if cnt>0 else None,
                mean_action_spread_rms=(float(np.sum(s['action_spread_sum'])/cnt) if ('action_spread_sum' in s and cnt>0) else None),
                raw_clip_rate=float(np.sum(s['raw_clip_sum'])/cnt) if cnt>0 else None,
                torque_sat_rate=float(np.sum(s['tau_sat_sum'])/cnt) if cnt>0 else None,
                target_clamp_any_rate=float(np.sum(s['target_clamp_any_sum'])/cnt) if cnt>0 else None,
                target_clamp_joint_rates=j_rates,
                target_clamp_joint_max_rad=j_max_l,
                nonfatal=dict(
                    count=int(round(nf_c)),
                    mean_root_z=float(np.sum(s['nf_root_z_sum'])/nf_c) if nf_c>0 else None,
                    max_root_z=float(np.max(s['nf_root_z_max'])) if nf_c>0 else None,
                    mean_head_z=float(np.sum(s['nf_head_z_sum'])/nf_c) if nf_c>0 else None,
                    max_head_z=float(np.max(s['nf_head_z_max'])) if nf_c>0 else None,
                    mean_up=float(np.sum(s['nf_up_sum'])/nf_c) if nf_c>0 else None,
                    max_up=float(np.max(s['nf_up_max'])) if nf_c>0 else None,
                    early_progress_count=int(round(float(np.sum(s['nf_early_progress_sum'])))),
                    motion_milestone_count=int(round(float(np.sum(s['nf_motion_milestone_sum'])))),
                    up_ge_065_count=int(round(float(np.sum(s['nf_up_065_sum'])))),
                    up_ge_090_count=int(round(float(np.sum(s['nf_up_090_sum'])))),
                    bilateral_support_rate=float(np.sum(s['nf_bilat_sum'])/nf_c) if nf_c>0 else None,
                    single_foot_support_rate=float(np.sum(s['nf_single_foot_sum'])/nf_c) if nf_c>0 else None,
                    any_foot_loaded_rate=float(np.sum(s['nf_any_foot_sum'])/nf_c) if nf_c>0 else None,
                    other_ground_rate=float(np.sum(s['nf_other_c_sum'])/nf_c) if nf_c>0 else None,
                    max_bilat_dwell=int(np.max(s['max_bilat_dwell'])) if cnt>0 else 0))
            if joints is not None and len(joints)==len(j_rates):
                top=sorted(range(len(j_rates)),key=lambda i:(-j_rates[i],-j_max_l[i]))[:5]
                out['top_target_clamp_joints']=[dict(joint=joints[i],rate=j_rates[i],max_rad=j_max_l[i]) for i in top if j_rates[i]>0]
        return out
    transitions=num_envs*rollout_len
    return dict(
        unroll=unroll_idx,transitions=transitions,wall_s=float(wall_s),
        sps=float(transitions/max(wall_s,1e-6)),
        technical_fault=bool(np.any(telem['technical'])),
        action_clip_rate=float(np.mean(telem['act_clip'])),
        torque_sat_rate=float(np.mean(telem['tau_sat'])),
        fallen=agg_stratum(telem['fallen'],f_mask),
        standing=agg_stratum(telem['standing'],~f_mask))


def humanup_m1_ppo_p1(args,*,mode='plan'):
    """M1-PPO-P1 Source-Conditioned PPORMA preflight (--plan/--check, 0 updates)
    and separately authorized pilot (--run-plan/--run, 8192x640, 400 PPO + 20 hist updates).
    """
    import time, warnings
    need(mode in ('plan','check','run-plan','run'),'M1_PPO_P1_MODE')
    expected_len=dict(plan=4,check=5,**{'run-plan':5,'run':6})[mode]
    need(len(args)==expected_len,
         'M1_PPO_P1_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE [PREFLIGHT_ARCHIVE] [DIGEST]')
    r5_ev,bank,anchor,treatment,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_PPO_P1_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_PPO_P1_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_PPO_P1_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_PPO_P1_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_PPO_P1_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
    mj,m,binding=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source)
    need(rt.canonical(binding)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_PPO_P1_MODEL_DRIFT')
    active_binding,active_treatment=humanup_m1_r43_treatment(binding)
    need(active_treatment==treatment,'M1_PPO_P1_TREATMENT_DRIFT')
    model_raw=rt.canonical(binding);source_raw=rt.canonical(source)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_raw),flush=True)
    local_adaptations=dict(
        rollout_steps_per_env=dict(local=rt.HUMANUP_M1_PPO_ROLLOUT,upstream=24,
            note='local admitted 32-tick unroll; curriculum counter increments +1/control, cycle=(counter//24)%50000 preserved'),
        episode_timeout=dict(local=rt.HUMANUP_M1_TIMEOUT,upstream='>500',note='EpisodeWrapper timeout at 500 with gamma*current_V correction'),
        shoulder_yaw_kd=dict(local=5.0,upstream=10.0,note='retained R43 symmetric shoulder yaw Kd=5'),
        normalizer_precision=dict(local='float32 (JAX_ENABLE_X64=0)',upstream='float64 buffers'),
        action_conditioning=dict(formula='effective_mean=(1-alpha)*anchor+alpha*source_mean; effective_std=alpha*source_std',
            alpha='1-.9*clip((.9-cos(roll)*cos(pitch))/.25,0,1)',anchor_source='R43 admitted legal anchor'),
        minibatch_accumulation=dict(minibatch_size=65536,microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,
            microbatch_size=16384,note='exact mathematical gradient/KL mean over 65536 rows to fit RTX 3060 12 GiB'),
        reset_coverage=dict(unique_states=2,fallen_slots=4,standing_slots=1,
            note='4 fallen slots alias ONE canonical fallen state; limited coverage, no diversity or generalization claim'))
    source_pins={f:rt.receipt(rt.ROOT/f) for f in ('research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py','research/active_recovery/terrain_runtime.py')}
    common=dict(source=head,launcher_sha256=launcher,prior_m1_r5=r5_ev,evidence=evidence,
        native=native,model_receipt_sha256=rt.sha(model_raw),source_contract_sha256=rt.sha(source_raw),
        treatment=active_treatment,clock=binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        seed=rt.HUMANUP_M1_SEED,num_envs=rt.HUMANUP_M1_PPO_ENVS,rollout_len=rt.HUMANUP_M1_PPO_ROLLOUT,
        episode_horizon=rt.HUMANUP_M1_TIMEOUT,epochs=rt.HUMANUP_M1_PPO_EPOCHS,
        minibatches=rt.HUMANUP_M1_PPO_MINIBATCHES,microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,
        lr=rt.HUMANUP_M1_PPO_LR,desired_kl=rt.HUMANUP_M1_PPO_KL_TARGET,
        max_grad_norm=rt.HUMANUP_M1_PPO_MAX_GRAD_NORM,dagger_update_freq=rt.HUMANUP_M1_PPO_DAGGER_FREQ,
        local_adaptations=local_adaptations,source_pins=source_pins)
    if mode in ('plan','check'):
        plan=dict(schema='IARL_HUMANUP_M1_PPO_P1_PREFLIGHT_1',**common,
            unrolls=1,transitions=rt.HUMANUP_M1_PPO_ENVS*rt.HUMANUP_M1_PPO_ROLLOUT,
            optimizer_updates=0,ppo_updates=0,history_updates=0,
            training_authorized=False,scientific_recovery=False,
            scope='P1 bounded 8192x32 collector + GAE + 1 PPO minibatch grad + 1 history minibatch grad; ZERO optimizer updates')
        digest=rt.sha(rt.canonical(plan))
        print('IARL_HUMANUP_M1_PLAN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=PPO_P1_PREFLIGHT_8192X32_ZERO_OPTIMIZER',flush=True)
        if mode=='plan':return
        need(args[4]==digest,'M1_PPO_P1_CHECK_DIGEST')
        slot=rt.STORAGE/('iarl_humanup_m1_ppo_p1_check_'+digest);slot.mkdir(mode=0o700)
        rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
        rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank)
    else:
        preflight_ev=humanup_m1_ppo_p1_preflight_prior(
            args[4],r5_ev['archive']['sha256'],rt.sha(model_raw),rt.sha(source_raw))
        plan=dict(schema='IARL_HUMANUP_M1_PPO_P1_TRAIN_1',**common,
            prior_preflight=preflight_ev,
            unrolls=rt.HUMANUP_M1_PPO_UNROLLS,
            controls_per_lane=rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_ROLLOUT,
            transitions=rt.HUMANUP_M1_PPO_ENVS*rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_ROLLOUT,
            checkpoints=list(rt.HUMANUP_M1_PPO_CHECKPOINTS),
            ppo_updates=rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_EPOCHS*rt.HUMANUP_M1_PPO_MINIBATCHES,
            history_updates=rt.HUMANUP_M1_PPO_EPOCHS*rt.HUMANUP_M1_PPO_MINIBATCHES,
            total_optimizer_updates=(rt.HUMANUP_M1_PPO_UNROLLS+1)*rt.HUMANUP_M1_PPO_EPOCHS*rt.HUMANUP_M1_PPO_MINIBATCHES,
            optimizer_accounting='exact upstream ppo_rma.py: 20 unrolls x 5 epochs x 4 minibatches = 400 PPO Adam + 1 DAgger (it=0) x 5 x 4 = 20 hist Adam = 420 total; rma_counter 0->21',
            training_authorized=True,scientific_recovery=False,
            eval_scope='independent CP4 eval: det + 16 stoch x fallen/standing x privileged/history, 500 controls, 0 optimizer, 0 assistance')
        digest=rt.sha(rt.canonical(plan))
        print('IARL_HUMANUP_M1_RUN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=PPO_P1_PILOT_8192X640_400_PPO_20_HIST_UPDATES',flush=True)
        if mode=='run-plan':return
        need(args[5]==digest,'M1_PPO_P1_RUN_DIGEST')
        slot=rt.STORAGE/('iarl_humanup_m1_ppo_p1_run_'+digest);slot.mkdir(mode=0o700)
        rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
        rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank)

    # Build isolated native MJX environment & two canonical single-lane templates (fallen=0, standing=4).
    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank,active_binding,humanup_m1_world_contact,
            HUMANUP_M1_R2_GATES,r5=True)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        keys5=humanup_m1_key_bank(jax,jp)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5=jax.jit(task.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_PPO_P1_TEMPLATE_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()

        # Initialize 8192 continuous lanes with source initial standing fraction (0.20 -> 1638 standing, 6554 fallen).
        n_envs=rt.HUMANUP_M1_PPO_ENVS;r_len=rt.HUMANUP_M1_PPO_ROLLOUT
        lane_ids=jp.arange(n_envs,dtype=jp.int32)
        key=jax.random.PRNGKey(rt.HUMANUP_M1_SEED+10)
        key,k_init,k_run=jax.random.split(key,3)
        init_fallen_draws=jax.random.randint(k_init,(n_envs,),0,4,dtype=jp.int32)
        init_idx=rt.humanup_m1_reset_indices(jp,lane_ids,jp.asarray(.2,jp.float32),n_envs,init_fallen_draws)
        init_stand=init_idx==4
        init_env=jax.tree_util.tree_map(
            lambda f,s:jp.where(init_stand.reshape((n_envs,)+(1,)*f.ndim),
                jp.broadcast_to(s[None],(n_envs,)+s.shape),
                jp.broadcast_to(f[None],(n_envs,)+f.shape)) if hasattr(f,'ndim') else f,
            fallen_tpl,standing_tpl)
        init_env=init_env.replace(info={**init_env.info,'m1_index':init_idx})
        nm,nv,nc=tr.humanup_m1_moments(jp,jp.zeros(868,jp.float32),jp.ones(868,jp.float32),
            jp.asarray(1.,jp.float32),init_env.obs)
        obs_n=tr.humanup_m1_normalize(jp,init_env.obs,nm,nv)
        cstate=dict(env_state=init_env,obs_norm=obs_n,norm_mean=nm,norm_var=nv,norm_count=nc,
            reg_scale=jp.asarray(1.,jp.float32),term_heights=jp.zeros((n_envs,),jp.float32),
            control_counter=jp.asarray(0,jp.int32),episode_ticks=jp.zeros((n_envs,),jp.int32),rng_key=k_run)
        params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_SEED+1))
        def param_digest(p):
            return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
        init_param_sha=param_digest(params)
        need(init_param_sha==HUMANUP_M1_PPO_P1_R5_PARAM_SHA,'M1_PPO_P1_INIT_PARAM_PARITY')
        collector=rt.humanup_m1_production_collector(jax,jp,task,fallen_tpl,standing_tpl,anchor,gates_run,
            num_envs=n_envs,rollout_len=r_len)

        def build_flat(rollout):
            valid=jp.ones((r_len,n_envs),jp.bool_)
            ret,adv,raw_adv=rt.humanup_m1_gae(jp,rollout['reward'],rollout['value'],rollout['next_value'],
                rollout['done'],rollout['timeout'],valid)
            flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in rollout.items()}
            flat.update(returns=ret.reshape(-1),adv=adv.reshape(-1),valid=valid.reshape(-1))
            return flat,raw_adv

        if mode=='check':
            status='HOLD_PREFLIGHT_COLLECT'
            t0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                cstate,rollout,telem=collector(cstate,params,jp.asarray(True))
                jax.block_until_ready(rollout['reward'])
            t_collect=time.monotonic()-t0
            record_warnings('preflight_collect',cw)
            flat,raw_adv=build_flat(rollout)
            del rollout
            unroll_summary=humanup_m1_summarize_unroll(telem,raw_adv,0,t_collect,n_envs,r_len)
            mb_size=(n_envs*r_len)//rt.HUMANUP_M1_PPO_MINIBATCHES
            idx0=jp.arange(mb_size,dtype=jp.int32)
            t1=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                ppo_grad_fn=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                    jax,jp,p,fb,ix,jp.asarray(0,jp.int32),mode='ppo',microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES))
                hist_grad_fn=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                    jax,jp,p,fb,ix,jp.asarray(0,jp.int32),mode='history',microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES))
                p_loss,p_parts,p_g=ppo_grad_fn(params,flat,idx0)
                h_loss,h_parts,h_g=hist_grad_fn(params,flat,idx0)
                jax.block_until_ready(h_loss)
            t_grad=time.monotonic()-t1
            record_warnings('preflight_grad',cw)
            def gnorm(tree):
                return float(np.sqrt(sum(np.sum(np.asarray(x,dtype=np.float64)**2) for x in jax.tree_util.tree_leaves(tree))))
            pnorm={k:gnorm(v) for k,v in p_g.items()};hnorm={k:gnorm(v) for k,v in h_g.items()}
            finite=all(np.isfinite(np.asarray(x)).all() for x in [p_loss,h_loss,
                *jax.tree_util.tree_leaves(p_g),*jax.tree_util.tree_leaves(h_g),
                *p_parts.values(),*h_parts.values(),raw_adv])
            unchanged=(param_digest(params)==init_param_sha)
            tech=unroll_summary['technical_fault']
            good=bool(finite and unchanged and not tech and pnorm['actor']>0 and pnorm['critic']>0 and pnorm['std']>0
                and pnorm['history']==0 and hnorm['history']>0 and all(hnorm[k]==0 for k in hnorm if k!='history'))
            # Estimate 20 unrolls: ~20*t_collect (first includes JIT) + ~20*20*t_grad/2
            est_20=float(rt.HUMANUP_M1_PPO_UNROLLS*(t_collect+10.*t_grad))
            preflight_report=dict(valid=good,finite=finite,params_unchanged=unchanged,
                parameter_sha256=init_param_sha,technical_fault=tech,optimizer_updates=0,
                num_envs=n_envs,rollout_len=r_len,transitions=n_envs*r_len,minibatch_size=mb_size,
                microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,
                unroll_wall_s=float(t_collect),grad_wall_s=float(t_grad),
                sps=float((n_envs*r_len)/max(t_collect,1e-6)),estimated_20_unroll_s=est_20,
                ppo_loss=float(p_loss) if finite else None,history_loss=float(h_loss) if finite else None,
                parts={k:float(v) for k,v in p_parts.items()} if finite else {},
                ppo_grad_norm=pnorm,history_grad_norm=hnorm,
                unroll_summary=unroll_summary,warning_count=len(warn_records),warning_origins=warn_records[:32])
            rt.record(slot/'preflight_report.json',preflight_report)
            status='GO_REVIEW_M1_PPO_P1_TRAINING' if good else ('HOLD_PREFLIGHT_TECHNICAL' if tech else 'HOLD_PREFLIGHT_GRADIENT')
            rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,optimizer_updates=0,
                training_authorized=False,scientific_recovery=False,preflight=preflight_report))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return

        # mode == 'run': Separately authorized 8192 x 640 PPORMA pilot (20 continuous unrolls).
        ppo_opt=rt.humanup_m1_adam_init(jax,jp,params,rt.HUMANUP_M1_PPO_GROUPS,rt.HUMANUP_M1_PPO_LR)
        hist_opt=rt.humanup_m1_adam_init(jax,jp,params,rt.HUMANUP_M1_HIST_GROUPS,rt.HUMANUP_M1_PPO_LR)
        rma_counter=jp.asarray(0,jp.int32)
        ppo_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_ppo_update(jax,jp,p,o,fb,k,c))
        dag_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_dagger_update(jax,jp,p,o,fb,k,c))
        opt_key=jax.random.PRNGKey(rt.HUMANUP_M1_SEED+500)
        unroll_logs=[];checkpoints={};ppo_updates_cum=0;hist_updates_cum=0;status='HOLD_PPO_RUNNING'
        t_start=time.monotonic()
        for u in range(rt.HUMANUP_M1_PPO_UNROLLS):
            use_hist=(u%rt.HUMANUP_M1_PPO_DAGGER_FREQ==0)
            tu0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                cstate,rollout,telem=collector(cstate,params,jp.asarray(use_hist))
                jax.block_until_ready(rollout['reward'])
            t_col=time.monotonic()-tu0
            record_warnings(f'unroll_{u}_collect',cw)
            flat,raw_adv=build_flat(rollout)
            del rollout
            u_sum=humanup_m1_summarize_unroll(telem,raw_adv,u,t_col,n_envs,r_len)
            if u_sum['technical_fault'] or not bool(np.isfinite(np.asarray(raw_adv)).all()):
                unroll_logs.append(u_sum);status='HOLD_PPO_TECHNICAL';break
            opt_key,k_ppo,k_dag=jax.random.split(opt_key,3)
            tu1=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                params,ppo_opt,rma_counter,pm=ppo_step_jit(params,ppo_opt,flat,k_ppo,rma_counter)
                jax.block_until_ready(pm['loss'])
                ppo_updates_cum+=int(pm['updates'])
                hm=None
                if use_hist:
                    params,hist_opt,rma_counter,hm=dag_step_jit(params,hist_opt,flat,k_dag,rma_counter)
                    jax.block_until_ready(hm['hist_loss'])
                    hist_updates_cum+=int(hm['updates'])
            t_upd=time.monotonic()-tu1
            record_warnings(f'unroll_{u}_update',cw)
            del flat
            p_finite=all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params))
            m_finite=all(np.isfinite(np.asarray(v)).all() for v in pm.values()) and (
                hm is None or all(np.isfinite(np.asarray(v)).all() for v in hm.values()))
            std_np=np.asarray(params['std'])
            u_sum.update(
                history_actor=use_hist,update_wall_s=float(t_upd),
                ppo_updates_cum=ppo_updates_cum,hist_updates_cum=hist_updates_cum,
                rma_counter=int(rma_counter),
                ppo_metrics={k:float(v) for k,v in pm.items()},
                hist_metrics={k:float(v) for k,v in hm.items()} if hm is not None else None,
                action_std=dict(min=float(std_np.min()),mean=float(std_np.mean()),max=float(std_np.max())),
                normalizer_count=float(cstate['norm_count']),
                regularization_scale=float(cstate['reg_scale']),
                param_sha256=param_digest(params),finite=bool(p_finite and m_finite))
            unroll_logs.append(u_sum)
            print(f'IARL_M1_PPO_UNROLL {u+1}/{rt.HUMANUP_M1_PPO_UNROLLS} ppo={ppo_updates_cum} hist={hist_updates_cum} '
                  f'sps={u_sum["sps"]:.0f} f_rz={u_sum["fallen"]["max_root_z"]:.3f} s_rz={u_sum["standing"]["mean_root_z"]:.3f} '
                  f'lr={float(pm["lr_after"]):.2e} kl={float(pm["kl_mean"]):.4f}',flush=True)
            if not (p_finite and m_finite):
                status='HOLD_PPO_NONFINITE';break
            u1=u+1
            if u1 in rt.HUMANUP_M1_PPO_CHECKPOINTS:
                cp_idx=rt.HUMANUP_M1_PPO_CHECKPOINTS.index(u1)+1
                cp_ctrl=u1*r_len;cp_trans=cp_ctrl*n_envs
                cp_name=f'cp{cp_idx}_{cp_ctrl:04d}_{cp_trans}.npz'
                arrays={}
                humanup_m1_flatten_pytree('params',params,arrays)
                humanup_m1_flatten_pytree('ppo_opt',ppo_opt,arrays)
                humanup_m1_flatten_pytree('hist_opt',hist_opt,arrays)
                arrays.update(norm_mean=np.asarray(cstate['norm_mean']),norm_var=np.asarray(cstate['norm_var']),
                    norm_count=np.asarray(cstate['norm_count']),reg_scale=np.asarray(cstate['reg_scale']),
                    control_counter=np.asarray(cstate['control_counter']),rma_counter=np.asarray(rma_counter),
                    rng_key=np.asarray(cstate['rng_key']),opt_key=np.asarray(opt_key),
                    unroll=np.asarray(u1,np.int32),ppo_updates=np.asarray(ppo_updates_cum,np.int32),
                    hist_updates=np.asarray(hist_updates_cum,np.int32))
                checkpoints[f'CP{cp_idx}']=dict(file=cp_name,unroll=u1,controls_per_lane=cp_ctrl,
                    transitions=cp_trans,ppo_updates=ppo_updates_cum,hist_updates=hist_updates_cum,
                    param_sha256=u_sum['param_sha256'],receipt=humanup_m1_save_checkpoint(slot,cp_name,arrays))
        else:
            # Save exact collector resume state + run independent post-pilot evaluation.
            es=cstate['env_state']
            resume_arrays=dict(
                qpos=np.asarray(es.data.qpos),qvel=np.asarray(es.data.qvel),ctrl=np.asarray(es.data.ctrl),
                time=np.asarray(es.data.time),m1_tick=np.asarray(es.info['m1_tick']),
                m1_index=np.asarray(es.info['m1_index']),m1_history=np.asarray(es.info['m1_history']),
                m1_raw=np.asarray(es.info['m1_raw']),m1_clipped=np.asarray(es.info['m1_clipped']),
                m1_last_qd=np.asarray(es.info['m1_last_qd']),m1_last_force=np.asarray(es.info['m1_last_force']),
                m1_last_height=np.asarray(es.info['m1_last_height']),m1_last_torque=np.asarray(es.info['m1_last_torque']),
                m1_chatter_run=np.asarray(es.info['m1_chatter_run']),episode_steps=np.asarray(es.info['steps']),
                episode_ticks=np.asarray(cstate['episode_ticks']),term_heights=np.asarray(cstate['term_heights']),
                control_counter=np.asarray(cstate['control_counter']),reg_scale=np.asarray(cstate['reg_scale']),
                rng_key=np.asarray(cstate['rng_key']))
            resume_receipt=humanup_m1_save_checkpoint(slot,'collector_state_resume.npz',resume_arrays)
            del collector;jax.clear_caches()
            eval_report=rt.humanup_m1_evaluate_policy(jax,jp,task,fallen_tpl,standing_tpl,anchor,params,
                cstate['norm_mean'],cstate['norm_var'],HUMANUP_M1_R2_GATES)
            rt.record(slot/'eval_report.json',eval_report)
            sci_rec=bool(eval_report['privileged']['fallen_det']['unsupported_fallen_to_standing'] or
                         eval_report['privileged']['fallen_stoch']['unsupported_getup_count']>0 or
                         eval_report['history']['fallen_det']['unsupported_fallen_to_standing'] or
                         eval_report['history']['fallen_stoch']['unsupported_getup_count']>0)
            status='PILOT_COMPLETE_REVIEW_SCIENCE'
            rt.record(slot/'training_metrics.json',dict(unrolls=unroll_logs,checkpoints=checkpoints,
                collector_resume=resume_receipt,total_wall_s=float(time.monotonic()-t_start),
                warning_count=len(warn_records),warning_origins=warn_records[:64]))
            rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,
                ppo_updates=ppo_updates_cum,history_updates=hist_updates_cum,
                optimizer_updates=ppo_updates_cum+hist_updates_cum,rma_counter=int(rma_counter),
                transitions=len(unroll_logs)*n_envs*r_len,checkpoints=checkpoints,
                collector_resume=resume_receipt,eval_summary={
                    k:{kk:vv for kk,vv in v.items() if kk!='episodes'} for k,v in eval_report.items()},
                training_authorized=True,scientific_recovery=sci_rec,
                unique_reset_states=2,warning_count=len(warn_records)))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return
        # Early HOLD inside training loop
        rt.record(slot/'training_metrics.json',dict(unrolls=unroll_logs,checkpoints=checkpoints,
            total_wall_s=float(time.monotonic()-t_start),warning_count=len(warn_records),warning_origins=warn_records[:64]))
        rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,
            ppo_updates=ppo_updates_cum,history_updates=hist_updates_cum,
            optimizer_updates=ppo_updates_cum+hist_updates_cum,rma_counter=int(rma_counter),
            transitions=len(unroll_logs)*n_envs*r_len,checkpoints=checkpoints,
            training_authorized=True,scientific_recovery=False,warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,optimizer_updates=0,
            training_authorized=(mode=='run'),scientific_recovery=False,warning_count=len(warn_records)))
        raise


HUMANUP_M1_PPO_P2_PARENT='52a75abfc1a8b1c240a6178bb722cb169c08c0e2'
HUMANUP_M1_PPO_P2_P1_RUN_SIZE=61800256
HUMANUP_M1_PPO_P2_P1_RUN_SHA='206ea00c94fe343eb04bf96a1ca6a0ba8d08d6d131351d6946f13300e1b93495'
HUMANUP_M1_PPO_P2_P1_RUN_DIGEST='06ea59a24f08540c81c352922356b0505c414c49cc59021657bb9e757a5ce0e0'
HUMANUP_M1_PPO_P2_P1_CHECK_SHA='9beacc5dbb8e2d8d1a0860e8ba2b3807556625ca08bfe4162994f651957f7337'
HUMANUP_M1_PPO_P2_P1_CHECK_DIGEST='37ae81c4514b33576e1399a6ccba0fbb278db0694138231f7620c72decab8234'
HUMANUP_M1_PPO_P2_CP4_SHA='ee70255edb65273ee152590b98c6072bd67816db4536c650e09a9550ce00aa9c'
HUMANUP_M1_PPO_P2_CP4_PARAM_SHA='a54964b6f57786c7443e0c3436dc690a0440167ade53d6900a57f012b882460c'
HUMANUP_M1_PPO_P2_CSR_SHA='e1221a58053ddc448f7ecf081530f2f6ec4969bade4613be000bf83017f65965'


def humanup_m1_ppo_p2_prior(path):
    """Authenticate exact completed M1-PPO-P1 run archive and extract CP4 + collector curriculum state."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_PPO_P2_P1_RUN_SIZE,'M1_PPO_P2_P1_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_PPO_P2_P1_RUN_SHA,'M1_PPO_P2_P1_HASH')
    prefix='iarl_humanup_m1_ppo_p1_run_'+HUMANUP_M1_PPO_P2_P1_RUN_DIGEST
    logs='iarl_humanup_m1_ppo_p1_run_MeXSBz9D'
    dirs={prefix,logs}
    files={};seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P2_P1_UNSAFE')
            if member.isdir():
                need(member.name in dirs and member.name not in seen,'M1_PPO_P2_P1_DIR');seen.add(member.name);continue
            need(member.isfile() and member.name not in files and member.size<64*1024**2,'M1_PPO_P2_P1_MEMBER')
            files[member.name]=tf.extractfile(member).read()
    need(seen==dirs and len(files)==17,'M1_PPO_P2_P1_COUNT')
    pins={
        'plan.json':HUMANUP_M1_PPO_P2_P1_RUN_DIGEST,
        'model.json':HUMANUP_M1_PPO_P1_R5_PINS['model.json'],
        'source_contract.json':HUMANUP_M1_PPO_P1_R5_PINS['source_contract.json'],
        'teacher_reset_bank.npz':HUMANUP_M1_PPO_P1_R5_PINS['teacher_reset_bank.npz'],
        'cp4_0640_5242880.npz':HUMANUP_M1_PPO_P2_CP4_SHA,
        'collector_state_resume.npz':HUMANUP_M1_PPO_P2_CSR_SHA,
    }
    for k,exp in pins.items():
        full=prefix+'/'+k
        need(full in files and rt.sha(files[full])==exp,'M1_PPO_P2_P1_PIN:'+k)
    need(files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_PPO_P2_PARENT,'M1_PPO_P2_P1_HEAD')
    need(files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=run','DIGEST='+HUMANUP_M1_PPO_P2_P1_RUN_DIGEST],'M1_PPO_P2_P1_STATUS')
    plan=json.loads(files[prefix+'/plan.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    model=json.loads(files[prefix+'/model.json'])
    source=json.loads(files[prefix+'/source_contract.json'])
    treatment=json.loads(files[prefix+'/control_treatment.json'])
    need(plan['schema']=='IARL_HUMANUP_M1_PPO_P1_TRAIN_1'
         and plan['source']==HUMANUP_M1_PPO_P2_PARENT
         and plan['prior_preflight']['archive']['sha256']==HUMANUP_M1_PPO_P2_P1_CHECK_SHA
         and plan['prior_preflight']['plan_sha256']==HUMANUP_M1_PPO_P2_P1_CHECK_DIGEST
         and plan['prior_m1_r5']['archive']['sha256']==HUMANUP_M1_PPO_P1_R5_SHA
         and complete['status']=='PILOT_COMPLETE_REVIEW_SCIENCE'
         and complete['plan_sha256']==HUMANUP_M1_PPO_P2_P1_RUN_DIGEST
         and not complete['scientific_recovery']
         and complete['transitions']==5242880
         and complete['ppo_updates']==400 and complete['history_updates']==20
         and complete['optimizer_updates']==420 and complete['rma_counter']==21
         and complete['checkpoints']['CP4']['param_sha256']==HUMANUP_M1_PPO_P2_CP4_PARAM_SHA
         and complete['checkpoints']['CP4']['receipt']['sha256']==HUMANUP_M1_PPO_P2_CP4_SHA
         and complete['collector_resume']['sha256']==HUMANUP_M1_PPO_P2_CSR_SHA,'M1_PPO_P2_P1_CONTRACT')
    with np.load(io.BytesIO(files[prefix+'/cp4_0640_5242880.npz']),allow_pickle=False) as z:
        cp4={k:z[k].copy() for k in z.files}
    with np.load(io.BytesIO(files[prefix+'/collector_state_resume.npz']),allow_pickle=False) as z:
        csr={k:z[k].copy() for k in z.files}
    with np.load(io.BytesIO(files[prefix+'/teacher_reset_bank.npz']),allow_pickle=False) as z:
        bank={k:z[k].copy() for k in ('qpos','qvel','ctrl')}
    for tag,arrs in (('cp4',cp4),('csr',csr),('bank',bank)):
        need(all(np.isfinite(v).all() for v in arrs.values() if np.issubdtype(v.dtype,np.number)),'M1_PPO_P2_FINITE:'+tag)
    need(len(cp4)==102 and len(csr)==20,'M1_PPO_P2_NPZ_KEYS')
    evidence=dict(archive=pin(raw),source=HUMANUP_M1_PPO_P2_PARENT,plan_sha256=HUMANUP_M1_PPO_P2_P1_RUN_DIGEST,
        prior_preflight_sha256=HUMANUP_M1_PPO_P2_P1_CHECK_SHA,prior_preflight_plan_sha256=HUMANUP_M1_PPO_P2_P1_CHECK_DIGEST,
        cp4_sha256=HUMANUP_M1_PPO_P2_CP4_SHA,cp4_param_sha256=HUMANUP_M1_PPO_P2_CP4_PARAM_SHA,
        collector_snapshot_sha256=HUMANUP_M1_PPO_P2_CSR_SHA,
        transitions=5242880,ppo_updates=400,history_updates=20,optimizer_updates=420,
        rma_counter=21,status=complete['status'],scientific_recovery=False)
    return evidence,cp4,csr,bank,treatment,model,source,plan


def humanup_m1_ppo_p2_load_cp4(cp4_arrays,csr_arrays,jax,jp):
    """Restore CP4 weights, PPO/DAgger Adam optimizers, normalizer and curriculum state with exact pin checks."""
    tpl_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_SEED+1))
    tpl_ppo=rt.humanup_m1_adam_init(jax,jp,tpl_params,rt.HUMANUP_M1_PPO_GROUPS,rt.HUMANUP_M1_PPO_LR)
    tpl_hist=rt.humanup_m1_adam_init(jax,jp,tpl_params,rt.HUMANUP_M1_HIST_GROUPS,rt.HUMANUP_M1_PPO_LR)
    params=humanup_m1_unflatten_pytree('params',tpl_params,cp4_arrays,xp=jp)
    ppo_opt=humanup_m1_unflatten_pytree('ppo_opt',tpl_ppo,cp4_arrays,xp=jp)
    hist_opt=humanup_m1_unflatten_pytree('hist_opt',tpl_hist,cp4_arrays,xp=jp)
    param_sha=rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(params)))
    need(param_sha==HUMANUP_M1_PPO_P2_CP4_PARAM_SHA,'M1_PPO_P2_CP4_PARAM_HASH')
    for k in ('norm_mean','norm_var','norm_count','reg_scale','control_counter','rma_counter',
              'rng_key','opt_key','unroll','ppo_updates','hist_updates'):
        need(k in cp4_arrays,f'M1_PPO_P2_CP4_KEY:{k}')
    nm=np.asarray(cp4_arrays['norm_mean']);nv=np.asarray(cp4_arrays['norm_var'])
    nc=np.asarray(cp4_arrays['norm_count']);reg=np.asarray(cp4_arrays['reg_scale'])
    ctrl_cnt=np.asarray(cp4_arrays['control_counter']);rma_cnt=np.asarray(cp4_arrays['rma_counter'])
    rng_k=np.asarray(cp4_arrays['rng_key']);opt_k=np.asarray(cp4_arrays['opt_key'])
    unroll=int(cp4_arrays['unroll']);ppo_u=int(cp4_arrays['ppo_updates']);hist_u=int(cp4_arrays['hist_updates'])
    need(nm.shape==(868,) and nm.dtype==np.float32 and np.isfinite(nm).all(),'M1_PPO_P2_NORM_MEAN')
    need(nv.shape==(868,) and nv.dtype==np.float32 and np.isfinite(nv).all() and bool(np.all(nv>0.)),'M1_PPO_P2_NORM_VAR')
    need(nc.shape==() and nc.dtype==np.float32 and float(nc)==5251073.0,'M1_PPO_P2_NORM_COUNT')
    need(reg.shape==() and reg.dtype==np.float32 and np.isfinite(reg) and .8<=float(reg)<=2.,'M1_PPO_P2_REG_SCALE')
    need(int(ppo_opt['step'])==400 and ppo_u==400,'M1_PPO_P2_PPO_STEP')
    need(int(hist_opt['step'])==20 and hist_u==20,'M1_PPO_P2_HIST_STEP')
    need(unroll==20 and int(ctrl_cnt)==640 and int(rma_cnt)==21,'M1_PPO_P2_COUNTERS')
    need(rng_k.shape==(2,) and rng_k.dtype==np.uint32 and opt_k.shape==(2,) and opt_k.dtype==np.uint32,'M1_PPO_P2_KEYS')
    # Cross-check curriculum snapshot parity with CP4; restore term_heights for regularization continuity.
    need('term_heights' in csr_arrays and 'control_counter' in csr_arrays and 'reg_scale' in csr_arrays and 'rng_key' in csr_arrays,'M1_PPO_P2_CSR_KEYS')
    th=np.asarray(csr_arrays['term_heights'])
    need(th.shape==(rt.HUMANUP_M1_PPO_ENVS,) and th.dtype==np.float32 and np.isfinite(th).all(),'M1_PPO_P2_TERM_HEIGHTS')
    need(int(csr_arrays['control_counter'])==int(ctrl_cnt) and np.array_equal(np.asarray(csr_arrays['reg_scale']),reg)
         and np.array_equal(np.asarray(csr_arrays['rng_key']),rng_k),'M1_PPO_P2_CSR_PARITY')
    return dict(params=params,ppo_opt=ppo_opt,hist_opt=hist_opt,
        norm_mean=jp.asarray(nm,jp.float32),norm_var=jp.asarray(nv,jp.float32),norm_count=jp.asarray(nc,jp.float32),
        reg_scale=jp.asarray(reg,jp.float32),term_heights=jp.asarray(th,jp.float32),
        control_counter=jp.asarray(int(ctrl_cnt),jp.int32),rma_counter=jp.asarray(int(rma_cnt),jp.int32),
        rng_key=jp.asarray(rng_k,jp.uint32),opt_key=jp.asarray(opt_k,jp.uint32),
        global_iter_start=unroll,ppo_updates_start=ppo_u,hist_updates_start=hist_u,param_sha256=param_sha)


def humanup_m1_ppo_p2_preflight_prior(path,expected_p1_run_sha,expected_r5_sha,expected_model_sha,expected_source_sha):
    """Authenticate a completed P2 8192x32 CP4 warm-start zero-optimizer preflight archive."""
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<64*1024**2,'M1_PPO_P2_PREFLIGHT_FILE')
    raw=path.read_bytes();files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P2_PREFLIGHT_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_PPO_P2_PREFLIGHT_SIZE')
                files[member.name]=tf.extractfile(member).read()
    comp_keys=[k for k in files if k.endswith('/complete.json') and 'iarl_humanup_m1_ppo_p2_check_' in k]
    need(len(comp_keys)==1,'M1_PPO_P2_PREFLIGHT_SLOT')
    prefix=comp_keys[0].rsplit('/',1)[0]
    for req in ('plan.json','complete.json','preflight_report.json','model.json','source_contract.json'):
        need(prefix+'/'+req in files,'M1_PPO_P2_PREFLIGHT_MISSING:'+req)
    plan=json.loads(files[prefix+'/plan.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    report=json.loads(files[prefix+'/preflight_report.json'])
    plan_sha=rt.sha(files[prefix+'/plan.json'])
    need(plan['schema']=='IARL_HUMANUP_M1_PPO_P2_PREFLIGHT_1'
         and complete['plan_sha256']==plan_sha
         and complete['status']=='GO_REVIEW_M1_PPO_P2_TRAINING'
         and complete['optimizer_updates']==0 and not complete['training_authorized']
         and plan['prior_m1_p1_run']['archive']['sha256']==expected_p1_run_sha
         and plan['prior_m1_r5']['archive']['sha256']==expected_r5_sha
         and rt.sha(files[prefix+'/model.json'])==expected_model_sha
         and rt.sha(files[prefix+'/source_contract.json'])==expected_source_sha
         and report['valid'] and report['finite'] and report['params_unchanged']
         and report['parameter_sha256']==HUMANUP_M1_PPO_P2_CP4_PARAM_SHA
         and report['optimizer_updates']==0 and not report['technical_fault']
         and report['same_history_ratio_abs_error']<=1e-5
         and report['det_mean_parity_abs_error']<=1e-6
         and report['num_envs']==rt.HUMANUP_M1_PPO_ENVS and report['rollout_len']==rt.HUMANUP_M1_PPO_ROLLOUT,
         'M1_PPO_P2_PREFLIGHT_CONTRACT')
    return dict(archive=pin(raw),plan_sha256=plan_sha,complete_sha256=rt.sha(files[prefix+'/complete.json']),
        preflight_report_sha256=rt.sha(files[prefix+'/preflight_report.json']),
        source=plan['source'],sps=report.get('sps'),unroll_wall_s=report.get('unroll_wall_s'),
        estimated_20_unroll_s=report.get('estimated_20_unroll_s'),optimizer_updates=0)


def humanup_m1_ppo_p2_early_hold_step(consecutive,u_sum):
    """Pre-declared P2 scientific early-HOLD rule: 2 consecutive unrolls with
    fallen fatal rate > 7.5% AND zero valid nonfatal early progress (root_z>=0.08 & head_z>=0.13).
    """
    f=u_sum['fallen']
    fatal_rate=float(f['fatal'])/max(int(f['transitions']),1)
    nf=f.get('nonfatal',{})
    early_cnt=int(nf.get('early_progress_count',0))
    triggered=(fatal_rate>rt.HUMANUP_M1_P2_EARLY_FATAL_RATE) and (early_cnt==0)
    nxt=(consecutive+1) if triggered else 0
    return nxt,dict(fallen_fatal_rate=fatal_rate,early_progress_count=early_cnt,
        triggered_this_unroll=triggered,consecutive_high_fatal=nxt,
        should_hold=(nxt>=rt.HUMANUP_M1_P2_EARLY_CONSECUTIVE))


def humanup_m1_ppo_p2_eval_status(eval_report):
    """Classify end-of-P2 independent evaluation against frozen decision gates.
    Never promotes scientific_recovery automatically; separates technical/milestone/recovery claims.
    """
    priv=eval_report['privileged'];hist=eval_report['history']
    pg=priv['decision_gates'];hg=hist['decision_gates']
    first_getup=bool(pg['first_actual_getup_met'] or hg['first_actual_getup_met'])
    motion_prog=bool(pg['motion_discovery_progress_met'])
    stand_prog=bool(pg['standing_progress_met'])
    f_nf_max=max(float(priv['fallen_det']['nf_max_root_z']),float(priv['fallen_stoch']['nf_max_root_z']))
    f_support=int(priv['fallen_det']['bilateral_controls'])+int(priv['fallen_det']['single_foot_controls'])+int(
        priv['fallen_stoch']['bilateral_episode_count'])+int(priv['fallen_stoch']['single_foot_episode_count'])
    stuck_flat=(f_nf_max<rt.HUMANUP_M1_P2_EARLY_ROOT_Z) and (f_support==0)
    if first_getup:status='P2_COMPLETE_REVIEW_FIRST_GETUP'
    elif motion_prog or stand_prog or not stuck_flat:status='P2_COMPLETE_REVIEW_SCIENCE'
    else:status='HOLD_MOTION_DISCOVERY'
    return status,dict(privileged=pg,history=hg,first_actual_getup_witness=first_getup,
        motion_discovery_progress=motion_prog,standing_progress=stand_prog,
        fallen_nf_max_root_z=f_nf_max,fallen_support_witnesses=f_support,stuck_flat=stuck_flat)


def humanup_m1_ppo_p2(args,*,mode='plan'):
    """M1-PPO-P2 CP4 warm-start + posture-decoupled exploration preflight (--plan/--check, 0 updates)
    and separately authorized pilot (--run-plan/--run, 8192x640, +400 PPO / +20 DAgger Adam updates).
    """
    import time, warnings
    need(mode in ('plan','check','run-plan','run'),'M1_PPO_P2_MODE')
    expected_len=dict(plan=5,check=6,**{'run-plan':6,'run':7})[mode]
    need(len(args)==expected_len,
         'M1_PPO_P2_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE M1_P1_RUN_ARCHIVE [P2_PREFLIGHT_ARCHIVE] [DIGEST]')
    r5_ev,bank_r5,anchor,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    p1_ev,cp4_raw,csr_raw,bank_p1,treatment_p1,p1_model,p1_source,p1_plan=humanup_m1_ppo_p2_prior(args[4])
    need(all(np.array_equal(bank_r5[k],bank_p1[k]) for k in bank_r5)
         and treatment_r5==treatment_p1
         and rt.canonical(r5_model)==rt.canonical(p1_model)
         and rt.canonical(r5_source)==rt.canonical(p1_source),'M1_PPO_P2_R5_P1_DRIFT')
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_PPO_P2_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_PPO_P2_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_PPO_P2_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_PPO_P2_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_PPO_P2_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
    mj,m,binding=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source)
    need(rt.canonical(binding)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_PPO_P2_MODEL_DRIFT')
    active_binding,active_treatment=humanup_m1_r43_treatment(binding)
    need(active_treatment==treatment_r5,'M1_PPO_P2_TREATMENT_DRIFT')
    model_raw=rt.canonical(binding);source_raw=rt.canonical(source)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_raw),flush=True)
    # Validate CP4 pytree + parameter SHA even in --plan/--run-plan (pure CPU/host verification, 0 physics).
    cp4_state=humanup_m1_ppo_p2_load_cp4(cp4_raw,csr_raw,jax,jp)
    schedule_spec=[dict(local_unrolls=[lo+1,hi+1],global_iterations=[20+lo,20+hi],
        fallen_std_scale=fs,standing_std_scale=rt.HUMANUP_M1_P2_STANDING_STD_SCALE,phase=ph)
        for lo,hi,fs,ph in rt.HUMANUP_M1_P2_FALLEN_STD_SCHEDULE]
    resume_contract=dict(
        mode='warm_start_learner_and_curriculum_from_cp4_with_fresh_canonical_bank_episode_boundary',
        full_physical_state_resume=False,
        reason='collector_state_resume.npz lacks full MJX Data and obs_norm cache for bit-exact physics resume',
        cp4_sha256=HUMANUP_M1_PPO_P2_CP4_SHA,cp4_param_sha256=HUMANUP_M1_PPO_P2_CP4_PARAM_SHA,
        collector_snapshot_sha256=HUMANUP_M1_PPO_P2_CSR_SHA,
        ppo_adam_step_start=400,hist_adam_step_start=20,
        ppo_lr_start=float(cp4_state['ppo_opt']['lr']),hist_lr_start=float(cp4_state['hist_opt']['lr']),
        control_counter_start=640,rma_counter_start=21,global_iteration_start=20,
        reg_scale_start=float(cp4_state['reg_scale']),term_heights_restored=True,
        normalizer_resume_mode='continue_cp4_stats_no_startup_double_count',
        normalizer_count_start=5251073.0,startup_normalizer_samples=0,
        expected_normalizer_count_end=10493953.0)
    conditioning_contract=dict(
        mean_conditioning='preserved_exact_P1: alpha_mean=0.10+0.90*clip((up-0.65)/0.25,0,1); effective_mean=(1-alpha_mean)*anchor+alpha_mean*source_mean',
        std_conditioning='posture_decoupled: alpha_std=(1-b)*fallen_std_scale+b*0.25; effective_std=alpha_std*source_std',
        anchor_source='R43 admitted legal anchor (unchanged across strata, no hidden lane ID)',
        schedule_frozen_pre_run=schedule_spec,
        schedule_update_boundary='between unrolls only, never between collect and optimizer update')
    source_pins={f:rt.receipt(rt.ROOT/f) for f in ('research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py','research/active_recovery/terrain_runtime.py')}
    common=dict(source=head,launcher_sha256=launcher,prior_m1_r5=r5_ev,prior_m1_p1_run=p1_ev,evidence=evidence,
        native=native,model_receipt_sha256=rt.sha(model_raw),source_contract_sha256=rt.sha(source_raw),
        treatment=active_treatment,clock=binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        seed=rt.HUMANUP_M1_SEED,num_envs=rt.HUMANUP_M1_PPO_ENVS,rollout_len=rt.HUMANUP_M1_PPO_ROLLOUT,
        episode_horizon=rt.HUMANUP_M1_TIMEOUT,epochs=rt.HUMANUP_M1_PPO_EPOCHS,
        minibatches=rt.HUMANUP_M1_PPO_MINIBATCHES,microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,
        desired_kl=rt.HUMANUP_M1_PPO_KL_TARGET,max_grad_norm=rt.HUMANUP_M1_PPO_MAX_GRAD_NORM,
        dagger_update_freq=rt.HUMANUP_M1_PPO_DAGGER_FREQ,
        resume_contract=resume_contract,conditioning_contract=conditioning_contract,
        early_hold=dict(fallen_fatal_rate_gt=rt.HUMANUP_M1_P2_EARLY_FATAL_RATE,
            consecutive_unrolls=rt.HUMANUP_M1_P2_EARLY_CONSECUTIVE,
            early_progress_root_z_m=rt.HUMANUP_M1_P2_EARLY_ROOT_Z,
            early_progress_head_z_m=rt.HUMANUP_M1_P2_EARLY_HEAD_Z),
        source_pins=source_pins)
    if mode in ('plan','check'):
        plan=dict(schema='IARL_HUMANUP_M1_PPO_P2_PREFLIGHT_1',**common,
            unrolls=1,transitions=rt.HUMANUP_M1_PPO_ENVS*rt.HUMANUP_M1_PPO_ROLLOUT,
            preflight_phase=schedule_spec[0],optimizer_updates=0,ppo_updates=0,history_updates=0,
            training_authorized=False,scientific_recovery=False,
            scope='P2 bounded 8192x32 CP4 warm-start collector (phase U1_U2_015) + GAE + ratio/mean parity + 1 PPO & 1 DAgger minibatch grad; ZERO optimizer updates')
        digest=rt.sha(rt.canonical(plan))
        print('IARL_HUMANUP_M1_P2_PLAN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=PPO_P2_PREFLIGHT_CP4_WARMSTART_8192X32_ZERO_OPTIMIZER',flush=True)
        if mode=='plan':return
        need(args[5]==digest,'M1_PPO_P2_CHECK_DIGEST')
        slot=rt.STORAGE/('iarl_humanup_m1_ppo_p2_check_'+digest);slot.mkdir(mode=0o700)
        rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
        rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank_r5)
    else:
        preflight_ev=humanup_m1_ppo_p2_preflight_prior(
            args[5],p1_ev['archive']['sha256'],r5_ev['archive']['sha256'],rt.sha(model_raw),rt.sha(source_raw))
        plan=dict(schema='IARL_HUMANUP_M1_PPO_P2_TRAIN_1',**common,
            prior_preflight=preflight_ev,
            unrolls=rt.HUMANUP_M1_PPO_UNROLLS,
            controls_per_lane=rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_ROLLOUT,
            additional_transitions=rt.HUMANUP_M1_PPO_ENVS*rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_ROLLOUT,
            cumulative_transitions=5242880+rt.HUMANUP_M1_PPO_ENVS*rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_ROLLOUT,
            checkpoints=list(rt.HUMANUP_M1_PPO_CHECKPOINTS),
            additional_ppo_updates=400,additional_history_updates=20,additional_optimizer_updates=420,
            cumulative_ppo_updates=800,cumulative_history_updates=40,cumulative_optimizer_updates=840,
            rma_counter_end=42,global_iteration_range=[20,39],
            optimizer_accounting='CP4 warm-start (400 PPO/20 hist/counter 21) + 20 unrolls (global 20=history+DAgger, 21..39=privileged): +400 PPO / +20 hist = +420 updates -> cumulative 800/40/840, counter 21->42',
            training_authorized=True,scientific_recovery=False,
            eval_scope='primary P2 final distribution (fallen 0.25 / standing 0.25) + conditional P1 std comparison (fallen 0.10 / standing 1.0) on same final checkpoint if walltime < 6900s; det + 16 stoch x fallen/standing x privileged/history, 500 controls, 0 optimizer, 0 assistance')
        digest=rt.sha(rt.canonical(plan))
        print('IARL_HUMANUP_M1_P2_RUN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=PPO_P2_PILOT_CP4_WARMSTART_8192X640_400_PPO_20_HIST_UPDATES',flush=True)
        if mode=='run-plan':return
        need(args[6]==digest,'M1_PPO_P2_RUN_DIGEST')
        slot=rt.STORAGE/('iarl_humanup_m1_ppo_p2_run_'+digest);slot.mkdir(mode=0o700)
        rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
        rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank_r5)

    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank_r5,active_binding,humanup_m1_world_contact,
            HUMANUP_M1_R2_GATES,r5=True)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        keys5=humanup_m1_key_bank(jax,jp)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5=jax.jit(task.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_PPO_P2_TEMPLATE_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()

        # Fresh canonical bank episode boundary at P2 start; curriculum & normalizer warm-started from CP4.
        n_envs=rt.HUMANUP_M1_PPO_ENVS;r_len=rt.HUMANUP_M1_PPO_ROLLOUT
        lane_ids=jp.arange(n_envs,dtype=jp.int32)
        rng_key=cp4_state['rng_key']
        rng_key,k_init=jax.random.split(rng_key,2)
        _,init_stand_frac=tr.humanup_m1_curriculum(jp,cp4_state['reg_scale'],cp4_state['term_heights'],cp4_state['control_counter'])
        init_fallen_draws=jax.random.randint(k_init,(n_envs,),0,4,dtype=jp.int32)
        init_idx=rt.humanup_m1_reset_indices(jp,lane_ids,init_stand_frac,n_envs,init_fallen_draws)
        init_stand=init_idx==4
        init_env=jax.tree_util.tree_map(
            lambda f,s:jp.where(init_stand.reshape((n_envs,)+(1,)*f.ndim),
                jp.broadcast_to(s[None],(n_envs,)+s.shape),
                jp.broadcast_to(f[None],(n_envs,)+f.shape)) if hasattr(f,'ndim') else f,
            fallen_tpl,standing_tpl)
        init_env=init_env.replace(info={**init_env.info,'m1_index':init_idx})
        # Normalize startup obs with restored CP4 stats (0 startup double-count samples).
        obs_n=tr.humanup_m1_normalize(jp,init_env.obs,cp4_state['norm_mean'],cp4_state['norm_var'])
        cstate=dict(env_state=init_env,obs_norm=obs_n,
            norm_mean=cp4_state['norm_mean'],norm_var=cp4_state['norm_var'],norm_count=cp4_state['norm_count'],
            reg_scale=cp4_state['reg_scale'],term_heights=cp4_state['term_heights'],
            control_counter=cp4_state['control_counter'],episode_ticks=jp.zeros((n_envs,),jp.int32),
            bilat_dwell=jp.zeros((n_envs,),jp.int32),rng_key=rng_key)
        params=cp4_state['params']
        def param_digest(p):
            return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
        init_param_sha=param_digest(params)
        need(init_param_sha==HUMANUP_M1_PPO_P2_CP4_PARAM_SHA,'M1_PPO_P2_RESTORE_PARAM_PARITY')
        collector=rt.humanup_m1_production_collector(jax,jp,task,fallen_tpl,standing_tpl,anchor,gates_run,
            num_envs=n_envs,rollout_len=r_len,decoupled=True)

        def build_flat(rollout):
            valid=jp.ones((r_len,n_envs),jp.bool_)
            ret,adv,raw_adv=rt.humanup_m1_gae(jp,rollout['reward'],rollout['value'],rollout['next_value'],
                rollout['done'],rollout['timeout'],valid)
            flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in rollout.items()}
            flat.update(returns=ret.reshape(-1),adv=adv.reshape(-1),valid=valid.reshape(-1))
            return flat,raw_adv

        if mode=='check':
            status='HOLD_P2_PREFLIGHT_COLLECT'
            f_s,s_s,ph=rt.humanup_m1_p2_std_scales(0)
            # Verify deterministic mean equivalence P2 vs P1 at CP4 startup.
            sm0,_,_,_=rt.humanup_m1_rma_apply_flag(jax,jp,params,obs_n[:64],jp.asarray(False))
            b1,a1=rt.humanup_m1_condition(jp,init_env.obs[:64],jp.asarray(anchor,jp.float32))
            b2,am2,_=rt.humanup_m1_condition_decoupled(jp,init_env.obs[:64],jp.asarray(anchor,jp.float32),f_s,s_s)
            det_mean_err=float(np.max(np.abs(np.asarray((b2+am2*sm0)-(b1+a1*sm0)))))
            t0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                cstate,rollout,telem=collector(cstate,params,jp.asarray(True),
                    jp.asarray(f_s,jp.float32),jp.asarray(s_s,jp.float32))
                jax.block_until_ready(rollout['reward'])
            t_collect=time.monotonic()-t0
            record_warnings('preflight_collect',cw)
            flat,raw_adv=build_flat(rollout)
            del rollout
            unroll_summary=humanup_m1_summarize_unroll(telem,raw_adv,0,t_collect,n_envs,r_len,joints=active_binding['joints'])
            # Verify same-actor (history=True) recomputed logp/ratio==1 under decoupled (alpha_mean, alpha_std).
            h_mean,_,_,_=rt.humanup_m1_rma_apply_flag(jax,jp,params,flat['obs'][:2048],jp.asarray(True))
            eff_m=flat['condition_bias'][:2048]+flat['condition_alpha_mean'][:2048]*h_mean
            eff_s=flat['condition_alpha_std'][:2048]*params['std']
            re_lp,_=rt.humanup_m1_gaussian(jp,eff_m,eff_s,flat['raw'][:2048])
            same_ratio_err=float(np.max(np.abs(np.exp(np.asarray(re_lp-flat['logp'][:2048]))-1.)))
            mb_size=(n_envs*r_len)//rt.HUMANUP_M1_PPO_MINIBATCHES
            idx0=jp.arange(mb_size,dtype=jp.int32)
            t1=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                ppo_grad_fn=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                    jax,jp,p,fb,ix,cp4_state['rma_counter'],mode='ppo',microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES))
                hist_grad_fn=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                    jax,jp,p,fb,ix,cp4_state['rma_counter'],mode='history',microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES))
                p_loss,p_parts,p_g=ppo_grad_fn(params,flat,idx0)
                h_loss,h_parts,h_g=hist_grad_fn(params,flat,idx0)
                jax.block_until_ready(h_loss)
            t_grad=time.monotonic()-t1
            record_warnings('preflight_grad',cw)
            def gnorm(tree):
                return float(np.sqrt(sum(np.sum(np.asarray(x,dtype=np.float64)**2) for x in jax.tree_util.tree_leaves(tree))))
            pnorm={k:gnorm(v) for k,v in p_g.items()};hnorm={k:gnorm(v) for k,v in h_g.items()}
            finite=all(np.isfinite(np.asarray(x)).all() for x in [p_loss,h_loss,
                *jax.tree_util.tree_leaves(p_g),*jax.tree_util.tree_leaves(h_g),
                *p_parts.values(),*h_parts.values(),raw_adv])
            unchanged=(param_digest(params)==init_param_sha)
            tech=unroll_summary['technical_fault']
            good=bool(finite and unchanged and not tech and det_mean_err<=1e-6 and same_ratio_err<=1e-5
                and pnorm['actor']>0 and pnorm['critic']>0 and pnorm['std']>0
                and pnorm['history']==0 and hnorm['history']>0 and all(hnorm[k]==0 for k in hnorm if k!='history'))
            est_20=float(rt.HUMANUP_M1_PPO_UNROLLS*(t_collect+10.*t_grad))
            preflight_report=dict(valid=good,finite=finite,params_unchanged=unchanged,
                parameter_sha256=init_param_sha,technical_fault=tech,optimizer_updates=0,
                phase=ph,fallen_std_scale=f_s,standing_std_scale=s_s,
                det_mean_parity_abs_error=det_mean_err,same_history_ratio_abs_error=same_ratio_err,
                normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_after=float(cstate['norm_count']),
                num_envs=n_envs,rollout_len=r_len,transitions=n_envs*r_len,minibatch_size=mb_size,
                microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,
                unroll_wall_s=float(t_collect),grad_wall_s=float(t_grad),
                sps=float((n_envs*r_len)/max(t_collect,1e-6)),estimated_20_unroll_s=est_20,
                ppo_loss=float(p_loss) if finite else None,history_loss=float(h_loss) if finite else None,
                parts={k:float(v) for k,v in p_parts.items()} if finite else {},
                ppo_grad_norm=pnorm,history_grad_norm=hnorm,
                unroll_summary=unroll_summary,warning_count=len(warn_records),warning_origins=warn_records[:32])
            rt.record(slot/'preflight_report.json',preflight_report)
            status='GO_REVIEW_M1_PPO_P2_TRAINING' if good else ('HOLD_PREFLIGHT_TECHNICAL' if tech else 'HOLD_PREFLIGHT_GRADIENT')
            rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,optimizer_updates=0,
                training_authorized=False,scientific_recovery=False,preflight=preflight_report))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return

        # mode == 'run': Separately authorized M1-PPO-P2 8192x640 pilot warm-started from CP4.
        ppo_opt=cp4_state['ppo_opt']
        hist_opt=cp4_state['hist_opt']
        rma_counter=cp4_state['rma_counter']
        opt_key=cp4_state['opt_key']
        ppo_updates_cum=cp4_state['ppo_updates_start']
        hist_updates_cum=cp4_state['hist_updates_start']
        global_start=cp4_state['global_iter_start']
        ppo_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_ppo_update(jax,jp,p,o,fb,k,c))
        dag_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_dagger_update(jax,jp,p,o,fb,k,c))
        unroll_logs=[];checkpoints={};status='HOLD_P2_RUNNING';consec_high_fatal=0
        t_start=time.monotonic()
        def pack_checkpoint(u1,name):
            arrays={}
            humanup_m1_flatten_pytree('params',params,arrays)
            humanup_m1_flatten_pytree('ppo_opt',ppo_opt,arrays)
            humanup_m1_flatten_pytree('hist_opt',hist_opt,arrays)
            arrays.update(norm_mean=np.asarray(cstate['norm_mean']),norm_var=np.asarray(cstate['norm_var']),
                norm_count=np.asarray(cstate['norm_count']),reg_scale=np.asarray(cstate['reg_scale']),
                control_counter=np.asarray(cstate['control_counter']),rma_counter=np.asarray(rma_counter),
                rng_key=np.asarray(cstate['rng_key']),opt_key=np.asarray(opt_key),
                unroll=np.asarray(global_start+u1,np.int32),local_unroll=np.asarray(u1,np.int32),
                ppo_updates=np.asarray(ppo_updates_cum,np.int32),hist_updates=np.asarray(hist_updates_cum,np.int32))
            return humanup_m1_save_checkpoint(slot,name,arrays)

        for u in range(rt.HUMANUP_M1_PPO_UNROLLS):
            global_it=global_start+u
            use_hist=(global_it%rt.HUMANUP_M1_PPO_DAGGER_FREQ==0)
            f_s,s_s,phase=rt.humanup_m1_p2_std_scales(u)
            tu0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                cstate,rollout,telem=collector(cstate,params,jp.asarray(use_hist),
                    jp.asarray(f_s,jp.float32),jp.asarray(s_s,jp.float32))
                jax.block_until_ready(rollout['reward'])
            t_col=time.monotonic()-tu0
            record_warnings(f'unroll_{u}_collect',cw)
            flat,raw_adv=build_flat(rollout)
            del rollout
            u_sum=humanup_m1_summarize_unroll(telem,raw_adv,u,t_col,n_envs,r_len,joints=active_binding['joints'])
            u_sum.update(global_iteration=global_it,phase=phase,fallen_std_scale=f_s,standing_std_scale=s_s)
            if u_sum['technical_fault'] or not bool(np.isfinite(np.asarray(raw_adv)).all()):
                unroll_logs.append(u_sum);status='HOLD_PPO_TECHNICAL';break
            opt_key,k_ppo,k_dag=jax.random.split(opt_key,3)
            tu1=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                params,ppo_opt,rma_counter,pm=ppo_step_jit(params,ppo_opt,flat,k_ppo,rma_counter)
                jax.block_until_ready(pm['loss'])
                ppo_updates_cum+=int(pm['updates'])
                hm=None
                if use_hist:
                    params,hist_opt,rma_counter,hm=dag_step_jit(params,hist_opt,flat,k_dag,rma_counter)
                    jax.block_until_ready(hm['hist_loss'])
                    hist_updates_cum+=int(hm['updates'])
            t_upd=time.monotonic()-tu1
            record_warnings(f'unroll_{u}_update',cw)
            del flat
            p_finite=all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params))
            m_finite=all(np.isfinite(np.asarray(v)).all() for v in pm.values()) and (
                hm is None or all(np.isfinite(np.asarray(v)).all() for v in hm.values()))
            std_np=np.asarray(params['std'])
            consec_high_fatal,eh_info=humanup_m1_ppo_p2_early_hold_step(consec_high_fatal,u_sum)
            u_sum.update(
                history_actor=use_hist,update_wall_s=float(t_upd),
                ppo_updates_cum=ppo_updates_cum,hist_updates_cum=hist_updates_cum,
                rma_counter=int(rma_counter),early_hold=eh_info,
                ppo_metrics={k:float(v) for k,v in pm.items()},
                hist_metrics={k:float(v) for k,v in hm.items()} if hm is not None else None,
                action_std=dict(min=float(std_np.min()),mean=float(std_np.mean()),max=float(std_np.max())),
                normalizer_count=float(cstate['norm_count']),
                regularization_scale=float(cstate['reg_scale']),
                param_sha256=param_digest(params),finite=bool(p_finite and m_finite))
            unroll_logs.append(u_sum)
            nf_f=u_sum['fallen']['nonfatal'];nf_s=u_sum['standing']['nonfatal']
            print(f'IARL_M1_P2_UNROLL {u+1}/{rt.HUMANUP_M1_PPO_UNROLLS} g={global_it} ph={phase} '
                  f'ppo={ppo_updates_cum} hist={hist_updates_cum} sps={u_sum["sps"]:.0f} '
                  f'f_fat={u_sum["fallen"]["fatal_rate"]*100:.2f}% f_nfrz={nf_f["max_root_z"]:.3f} '
                  f's_len={u_sum["standing"]["mean_done_ep_len"] or 0:.1f} '
                  f'lr={float(pm["lr_after"]):.2e} kl={float(pm["kl_mean"]):.4f}',flush=True)
            if not (p_finite and m_finite):
                status='HOLD_PPO_NONFINITE';break
            u1=u+1
            if u1 in rt.HUMANUP_M1_PPO_CHECKPOINTS:
                cp_idx=rt.HUMANUP_M1_PPO_CHECKPOINTS.index(u1)+1
                cum_ctrl=640+u1*r_len;cum_trans=5242880+u1*r_len*n_envs
                cp_name=f'p2_cp{cp_idx}_{cum_ctrl:04d}_{cum_trans}.npz'
                checkpoints[f'P2_CP{cp_idx}']=dict(file=cp_name,local_unroll=u1,global_unroll=global_start+u1,
                    controls_per_lane_cum=cum_ctrl,transitions_cum=cum_trans,
                    ppo_updates_cum=ppo_updates_cum,hist_updates_cum=hist_updates_cum,
                    param_sha256=u_sum['param_sha256'],receipt=pack_checkpoint(u1,cp_name))
            if eh_info['should_hold']:
                if u1 not in rt.HUMANUP_M1_PPO_CHECKPOINTS:
                    eh_name=f'p2_early_hold_u{u1:02d}.npz'
                    checkpoints['P2_EARLY_HOLD']=dict(file=eh_name,local_unroll=u1,global_unroll=global_start+u1,
                        param_sha256=u_sum['param_sha256'],receipt=pack_checkpoint(u1,eh_name))
                status='HOLD_P2_EARLY_HIGH_FATAL_NO_PROGRESS';break
        else:
            es=cstate['env_state']
            resume_arrays=dict(
                qpos=np.asarray(es.data.qpos),qvel=np.asarray(es.data.qvel),ctrl=np.asarray(es.data.ctrl),
                time=np.asarray(es.data.time),m1_tick=np.asarray(es.info['m1_tick']),
                m1_index=np.asarray(es.info['m1_index']),m1_history=np.asarray(es.info['m1_history']),
                m1_raw=np.asarray(es.info['m1_raw']),m1_clipped=np.asarray(es.info['m1_clipped']),
                m1_last_qd=np.asarray(es.info['m1_last_qd']),m1_last_force=np.asarray(es.info['m1_last_force']),
                m1_last_height=np.asarray(es.info['m1_last_height']),m1_last_torque=np.asarray(es.info['m1_last_torque']),
                m1_chatter_run=np.asarray(es.info['m1_chatter_run']),episode_steps=np.asarray(es.info['steps']),
                episode_ticks=np.asarray(cstate['episode_ticks']),bilat_dwell=np.asarray(cstate['bilat_dwell']),
                term_heights=np.asarray(cstate['term_heights']),
                control_counter=np.asarray(cstate['control_counter']),reg_scale=np.asarray(cstate['reg_scale']),
                rng_key=np.asarray(cstate['rng_key']))
            resume_receipt=humanup_m1_save_checkpoint(slot,'p2_collector_state_resume.npz',resume_arrays)
            del collector;jax.clear_caches()
            # Primary independent evaluation under final P2 distribution (0.25 / 0.25).
            eval_p2=rt.humanup_m1_evaluate_policy(jax,jp,task,fallen_tpl,standing_tpl,anchor,params,
                cstate['norm_mean'],cstate['norm_var'],HUMANUP_M1_R2_GATES,
                fallen_std_scale=.25,standing_std_scale=rt.HUMANUP_M1_P2_STANDING_STD_SCALE)
            rt.record(slot/'eval_report.json',eval_p2)
            # Conditional secondary comparison under P1 std conditioning (0.10 / 1.0) on same checkpoint.
            eval_p1_std=None
            if (time.monotonic()-t_start)<6900.:
                jax.clear_caches()
                eval_p1_std=rt.humanup_m1_evaluate_policy(jax,jp,task,fallen_tpl,standing_tpl,anchor,params,
                    cstate['norm_mean'],cstate['norm_var'],HUMANUP_M1_R2_GATES)
                rt.record(slot/'eval_report_p1_std.json',eval_p1_std)
            status,gate_summary=humanup_m1_ppo_p2_eval_status(eval_p2)
            rt.record(slot/'training_metrics.json',dict(unrolls=unroll_logs,checkpoints=checkpoints,
                collector_resume=resume_receipt,decision_gates=gate_summary,
                normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_end=float(cstate['norm_count']),
                total_wall_s=float(time.monotonic()-t_start),
                warning_count=len(warn_records),warning_origins=warn_records[:64]))
            rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,
                additional_ppo_updates=ppo_updates_cum-cp4_state['ppo_updates_start'],
                additional_history_updates=hist_updates_cum-cp4_state['hist_updates_start'],
                additional_optimizer_updates=(ppo_updates_cum-cp4_state['ppo_updates_start'])+(hist_updates_cum-cp4_state['hist_updates_start']),
                cumulative_ppo_updates=ppo_updates_cum,cumulative_history_updates=hist_updates_cum,
                cumulative_optimizer_updates=ppo_updates_cum+hist_updates_cum,
                rma_counter=int(rma_counter),
                additional_transitions=len(unroll_logs)*n_envs*r_len,
                cumulative_transitions=5242880+len(unroll_logs)*n_envs*r_len,
                normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_end=float(cstate['norm_count']),
                checkpoints=checkpoints,collector_resume=resume_receipt,decision_gates=gate_summary,
                eval_summary={k:{kk:vv for kk,vv in v.items() if kk!='episodes'} for k,v in eval_p2.items()},
                eval_p1_std_summary=({k:{kk:vv for kk,vv in v.items() if kk!='episodes'} for k,v in eval_p1_std.items()} if eval_p1_std is not None else None),
                training_authorized=True,scientific_recovery=False,
                unique_reset_states=2,warning_count=len(warn_records)))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return
        # Early HOLD or technical stop inside training loop
        rt.record(slot/'training_metrics.json',dict(unrolls=unroll_logs,checkpoints=checkpoints,
            normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_end=float(cstate['norm_count']),
            total_wall_s=float(time.monotonic()-t_start),warning_count=len(warn_records),warning_origins=warn_records[:64]))
        rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,
            additional_ppo_updates=ppo_updates_cum-cp4_state['ppo_updates_start'],
            additional_history_updates=hist_updates_cum-cp4_state['hist_updates_start'],
            additional_optimizer_updates=(ppo_updates_cum-cp4_state['ppo_updates_start'])+(hist_updates_cum-cp4_state['hist_updates_start']),
            cumulative_ppo_updates=ppo_updates_cum,cumulative_history_updates=hist_updates_cum,
            cumulative_optimizer_updates=ppo_updates_cum+hist_updates_cum,
            rma_counter=int(rma_counter),
            additional_transitions=len(unroll_logs)*n_envs*r_len,
            cumulative_transitions=5242880+len(unroll_logs)*n_envs*r_len,
            normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_end=float(cstate['norm_count']),
            checkpoints=checkpoints,training_authorized=True,scientific_recovery=False,warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,optimizer_updates=0,
            training_authorized=(mode=='run'),scientific_recovery=False,warning_count=len(warn_records)))
        raise


HUMANUP_M1_PPO_P3_PARENT='1ecdbedff28df83230dcb2b82560f666323d583f'
HUMANUP_M1_PPO_P3_REV_PARENT='ee45f5e272d418cd785d9256124ea2ae56d66664'
HUMANUP_M1_PPO_P3_TREATMENT_MODE='B_DIRECT_CP4_PRIOR_RESIDUAL'
HUMANUP_M1_PPO_P3_P2_CHECK_SIZE=23176
HUMANUP_M1_PPO_P3_P2_CHECK_SHA='21419f964d24915b7bef5639ca2d97f5ece9524cb1be7066242d01e863058fa9'
HUMANUP_M1_PPO_P3_P2_CHECK_DIGEST='f37a16ebd7eefb7fe41b51872c9540605cffb793f6ffe01c11e481c954defb87'
HUMANUP_M1_PPO_P3_P2_RUN_SIZE=9112196
HUMANUP_M1_PPO_P3_P2_RUN_SHA='7cceea7f2d9d438312485433be2d94a6104a1023e8a6803d1f17a6c0a05fc0e2'
HUMANUP_M1_PPO_P3_P2_RUN_DIGEST='681ca2fda12c1ea360bd9e20f876671cc9f16874adb56bfef8d4938933adae21'
HUMANUP_M1_PPO_P3_P2_HOLD_SHA='6696d0404036f5faafa1654e461c4a6e09e967a0aca5f2c5ba7e14f168b90574'
HUMANUP_M1_PPO_P3_P2_HOLD_PARAM_SHA='c7fcf11d67b68cce7aaa28fef29018b292d634b812b4ee6df3bbb24db4e7da50'
HUMANUP_M1_PPO_P3_PREV_CHECK_SIZE=702442
HUMANUP_M1_PPO_P3_PREV_CHECK_SHA='0d6d618e5b8f2d98d1149d3241928ebdb83ec1ce8843a07ac7cd31c01ffc9c5a'
HUMANUP_M1_PPO_P3_PREV_CHECK_DIGEST='4eed27221332c55c6155f195045704fea7ba7e8e61549b311e5ecc95c20ee7f3'
HUMANUP_M1_PPO_P3_PREV_CHECK_COMPLETE_SHA='e7a2949b370282ae84b889c4ecba611e71c675da623388863ad9e255e145b22b'
HUMANUP_M1_PPO_P3_PREV_CHECK_TRACE_SHA='557ea2b43cfdc16a09ba7d49e73f93094b921a5061a7712605228b2c5629bea6'
HUMANUP_M1_PPO_P3_PREV_CHECK_PREFLIGHT_SHA='353cdaa217415d80c5a807d3a51184d6245125d0d45047a3a03ff359f5fe3251'
HUMANUP_M1_PPO_P3_PREV_CHECK_INIT_PARAM_SHA='980db6c3947f0f828a298c291cde129dbdc0acfc15ee38b9427f6b45abd8139b'


def humanup_m1_ppo_p3_prior_check_evidence(prev_check_path,expected_model_sha,expected_source_sha):
    """Authenticate consumed AlFvzL5z M1-PPO-P3 check archive as CONSUMED TECHNICAL PASS /
    SCIENTIFIC TRAINING NO-GO (historical matched A/B/C reference; NEVER authorizes training).
    """
    path=Path(prev_check_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_PPO_P3_PREV_CHECK_SIZE,
         'M1_PPO_P3_PREV_CHECK_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_PPO_P3_PREV_CHECK_SHA,'M1_PPO_P3_PREV_CHECK_HASH')
    prefix='iarl_humanup_m1_ppo_p3_check_'+HUMANUP_M1_PPO_P3_PREV_CHECK_DIGEST
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P3_PREV_CHECK_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_PPO_P3_PREV_CHECK_SIZE')
                files[member.name]=tf.extractfile(member).read()
    for req in ('plan.json','complete.json','probe_report.json','probe_traces.npz',
                'preflight_report.json','model.json','source_contract.json'):
        need(prefix+'/'+req in files,'M1_PPO_P3_PREV_CHECK_MISSING:'+req)
    need(rt.sha(files[prefix+'/plan.json'])==HUMANUP_M1_PPO_P3_PREV_CHECK_DIGEST,'M1_PPO_P3_PREV_CHECK_PLAN_PIN')
    need(rt.sha(files[prefix+'/complete.json'])==HUMANUP_M1_PPO_P3_PREV_CHECK_COMPLETE_SHA,'M1_PPO_P3_PREV_CHECK_COMPLETE_PIN')
    need(rt.sha(files[prefix+'/probe_traces.npz'])==HUMANUP_M1_PPO_P3_PREV_CHECK_TRACE_SHA,'M1_PPO_P3_PREV_CHECK_TRACE_PIN')
    need(rt.sha(files[prefix+'/preflight_report.json'])==HUMANUP_M1_PPO_P3_PREV_CHECK_PREFLIGHT_SHA,'M1_PPO_P3_PREV_CHECK_PREFLIGHT_PIN')
    need(rt.sha(files[prefix+'/model.json'])==expected_model_sha,'M1_PPO_P3_PREV_CHECK_MODEL_PIN')
    need(rt.sha(files[prefix+'/source_contract.json'])==expected_source_sha,'M1_PPO_P3_PREV_CHECK_SOURCE_PIN')
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    probe=json.loads(files[prefix+'/probe_report.json'])
    pref=json.loads(files[prefix+'/preflight_report.json'])
    need(plan['source']==HUMANUP_M1_PPO_P3_REV_PARENT
         and plan['init_param_sha256']==HUMANUP_M1_PPO_P3_PREV_CHECK_INIT_PARAM_SHA
         and plan['probe']['crn_seed']==rt.HUMANUP_M1_SEED+310
         and comp['optimizer_updates']==0 and not comp['training_authorized']
         and pref['optimizer_updates']==0 and not pref['technical_fault']
         and set(probe['arms'].keys())=={'A','B','C'},'M1_PPO_P3_PREV_CHECK_CONTRACT')
    abc_ref={k:dict(
        fallen_fatal_rate=probe['arms'][k]['fallen']['fatal_rate'],
        fallen_joint_fault=probe['arms'][k]['fallen']['joint_fault'],
        fallen_mean_done_ep_len=probe['arms'][k]['fallen']['mean_done_ep_len'],
        fallen_nf_max_root_z=probe['arms'][k]['fallen']['nf_max_root_z'],
        fallen_target_clamp_any_rate=probe['arms'][k]['fallen']['target_clamp_any_rate'],
        standing_fatal_rate=probe['arms'][k]['standing']['fatal_rate'],
        standing_joint_fault=probe['arms'][k]['standing']['joint_fault'],
        standing_nf_bilateral_rate=probe['arms'][k]['standing']['nf_bilateral_rate'],
        standing_max_bilat_dwell=probe['arms'][k]['standing']['max_bilat_dwell'])
        for k in ('A','B','C')}
    return dict(
        archive=pin(raw),plan_sha256=HUMANUP_M1_PPO_P3_PREV_CHECK_DIGEST,
        complete_sha256=HUMANUP_M1_PPO_P3_PREV_CHECK_COMPLETE_SHA,
        probe_traces_sha256=HUMANUP_M1_PPO_P3_PREV_CHECK_TRACE_SHA,
        preflight_report_sha256=HUMANUP_M1_PPO_P3_PREV_CHECK_PREFLIGHT_SHA,
        source=plan['source'],crn_seed=plan['probe']['crn_seed'],
        selected_arm_old=probe['selected_arm'],init_param_sha256=plan['init_param_sha256'],
        disposition='CONSUMED_TECHNICAL_PASS_SCIENTIFIC_TRAINING_NO_GO',
        used_as_parent=False,authorizes_training=False,historical_abc_reference=abc_ref)


def humanup_m1_p3_admission_gate(summary,*,is_probe=False):
    """Pre-declared learning-opportunity admission gate for revised M1-PPO-P3 preflight
    (applied identically to Block 1 5,120 controls and Block 2 262,144 controls):
      - technical_fault == False
      - fallen_fatal_rate <= 0.10
      - standing_fatal_rate <= 0.07
      - standing valid nonfatal bilateral_support_rate >= 0.50
      - fallen action_spread_rms >= 0.01 (non-degenerate exploration)
    """
    tech=bool(summary.get('technical_fault',True))
    f=summary['fallen'];s=summary['standing']
    f_fat=float(f['fatal_rate'])
    s_fat=float(s['fatal_rate'])
    if is_probe:
        s_bilat=float(s['nf_bilateral_rate'])
        f_spread=float(f['action_spread_rms'])
    else:
        s_bilat=float((s.get('nonfatal') or {}).get('bilateral_support_rate') or 0.)
        f_spread=float(f.get('mean_action_spread_rms') or 0.)
    checks=dict(
        no_technical_fault=not tech,
        fallen_fatal_le_10pct=(f_fat<=rt.HUMANUP_M1_P3_ADMIT_FALLEN_FATAL),
        standing_fatal_le_7pct=(s_fat<=rt.HUMANUP_M1_P3_ADMIT_STANDING_FATAL),
        standing_bilateral_ge_50pct=(s_bilat>=rt.HUMANUP_M1_P3_ADMIT_STANDING_BILAT),
        fallen_spread_ge_001=(f_spread>=.01))
    passed=all(checks.values())
    return passed,dict(passed=passed,checks=checks,fallen_fatal_rate=f_fat,standing_fatal_rate=s_fat,
        standing_nf_bilateral_rate=s_bilat,fallen_action_spread_rms=f_spread)


def humanup_m1_ppo_p3_p2_evidence(p2_run_path):
    """Authenticate consumed M1-PPO-P2 HOLD archive for provenance only (NEVER used as training parent)."""
    path=Path(p2_run_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_PPO_P3_P2_RUN_SIZE,'M1_PPO_P3_P2_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_PPO_P3_P2_RUN_SHA,'M1_PPO_P3_P2_HASH')
    prefix='iarl_humanup_m1_ppo_p2_run_'+HUMANUP_M1_PPO_P3_P2_RUN_DIGEST
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P3_P2_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_PPO_P3_P2_SIZE')
                files[member.name]=tf.extractfile(member).read()
    for req in ('plan.json','complete.json','p2_early_hold_u04.npz'):
        need(prefix+'/'+req in files,'M1_PPO_P3_P2_MISSING:'+req)
    need(rt.sha(files[prefix+'/plan.json'])==HUMANUP_M1_PPO_P3_P2_RUN_DIGEST,'M1_PPO_P3_P2_PLAN_PIN')
    need(rt.sha(files[prefix+'/p2_early_hold_u04.npz'])==HUMANUP_M1_PPO_P3_P2_HOLD_SHA,'M1_PPO_P3_P2_HOLD_PIN')
    comp=json.loads(files[prefix+'/complete.json'])
    need(comp['status']=='HOLD_P2_EARLY_HIGH_FATAL_NO_PROGRESS'
         and comp['checkpoints']['P2_EARLY_HOLD']['param_sha256']==HUMANUP_M1_PPO_P3_P2_HOLD_PARAM_SHA,'M1_PPO_P3_P2_CONTRACT')
    return dict(archive=pin(raw),plan_sha256=HUMANUP_M1_PPO_P3_P2_RUN_DIGEST,
        status=comp['status'],used_as_parent=False,
        p2_hold_sha256=HUMANUP_M1_PPO_P3_P2_HOLD_SHA,p2_hold_param_sha256=HUMANUP_M1_PPO_P3_P2_HOLD_PARAM_SHA)


def humanup_m1_p3_select_arm(arm_reports):
    """Pre-declared deterministic quantitative selection between B (direct Gaussian)
    and C (feasibility-aware monotone latent Gaussian) on matched CRN probe.
    Never selects by reward alone; B preferred by default unless C delivers material
    feasibility AND fatal reduction without sacrificing valid motion or standing stability.
    """
    any_tech=any(arm_reports[k]['technical_fault'] for k in ('A','B','C'))
    if any_tech:
        return None,'HOLD_P3_PROBE_TECHNICAL',dict(any_technical_fault=True,reason='technical fault in matched probe')
    def viable(rep):
        f=rep['fallen'];s=rep['standing']
        return bool(f['valid_nonfatal_controls']>=int(.50*f['transitions'])
            and s['valid_nonfatal_controls']>=int(.50*s['transitions'])
            and f['action_spread_rms']>=.01)
    vb=viable(arm_reports['B']);vc=viable(arm_reports['C'])
    if not vb and not vc:
        return None,'HOLD_P3_PROBE_NO_VIABLE_ARM',dict(viable_B=False,viable_C=False,
            reason='neither B nor C met >=50% valid nonfatal controls in both strata + nonzero fallen action spread')
    if vb and not vc:
        return 'B','SELECTED_B_ONLY_VIABLE',dict(viable_B=True,viable_C=False,selected='B')
    if vc and not vb:
        return 'C','SELECTED_C_ONLY_VIABLE',dict(viable_B=False,viable_C=True,selected='C')
    B=arm_reports['B'];C=arm_reports['C']
    clamp_delta=B['overall_target_clamp_any_rate']-C['overall_target_clamp_any_rate']
    f_fatal_delta=B['fallen']['fatal_rate']-C['fallen']['fatal_rate']
    s_fatal_delta=B['standing']['fatal_rate']-C['standing']['fatal_rate']
    clamp_reduction=(clamp_delta>=.15)
    fatal_reduction=(f_fatal_delta>=.01) or (s_fatal_delta>=.02)
    no_motion_loss=(C['fallen']['nf_max_root_z']>=B['fallen']['nf_max_root_z']-.005) and (
        C['fallen']['action_spread_rms']>=.70*B['fallen']['action_spread_rms'])
    no_standing_loss=(C['standing']['fatal_rate']<=B['standing']['fatal_rate']+.01) and (
        C['standing']['nf_bilateral_rate']>=B['standing']['nf_bilateral_rate']-.02)
    choose_c=bool(clamp_reduction and fatal_reduction and no_motion_loss and no_standing_loss)
    arm='C' if choose_c else 'B'
    return arm,('SELECTED_C_FEASIBILITY_AND_FATAL_GAIN' if choose_c else 'SELECTED_B_DEFAULT_NO_MATERIAL_C_ADVANTAGE'),dict(
        viable_B=True,viable_C=True,selected=arm,
        clamp_delta=clamp_delta,fallen_fatal_delta=f_fatal_delta,standing_fatal_delta=s_fatal_delta,
        clamp_reduction=clamp_reduction,fatal_reduction=fatal_reduction,
        no_motion_loss=no_motion_loss,no_standing_loss=no_standing_loss)


def humanup_m1_p3_scientific_hold_step(consecutive,u_sum,local_unroll):
    """Pre-declared P3 scientific hold (revised Section 5):
    7.5% fallen fatal rate is a diagnostic warning only (NOT auto-stop).
    Starting at local U6 (u>=5, after 100+ PPO updates; kept unless owner approves U5),
    triggers HOLD_P3_SEVERE_FATAL_NO_PROGRESS only if 4 consecutive unrolls all have:
      fallen_fatal_rate > 0.15
      AND nonfatal early_progress_count == 0 (root_z>=0.08 & head_z>=0.13)
      AND nonfatal max_up < 0.60
      AND nonfatal max_bilat_dwell < 5
      AND nonfatal single_foot_support_rate < 0.01 (strict predicate excluding other-ground contact).
    Raw any_foot_loaded_rate is diagnostic-only and NEVER bypasses scientific hold.
    """
    f=u_sum['fallen'];nf=f.get('nonfatal',{})
    fatal_rate=float(f['fatal'])/max(int(f['transitions']),1)
    warn_75=(fatal_rate>rt.HUMANUP_M1_P2_EARLY_FATAL_RATE)
    early_cnt=int(nf.get('early_progress_count',0))
    nf_max_up=float(nf.get('max_up') or 0.)
    nf_max_bilat_dwell=int(nf.get('max_bilat_dwell') or 0)
    nf_single_foot=float(nf.get('single_foot_support_rate') or 0.)
    any_foot_diag=float(nf.get('any_foot_loaded_rate') or 0.)
    severe=(local_unroll>=rt.HUMANUP_M1_P3_SEVERE_MIN_UNROLL and
        fatal_rate>rt.HUMANUP_M1_P3_SEVERE_FATAL_RATE and
        early_cnt==0 and nf_max_up<.60 and
        nf_max_bilat_dwell<rt.HUMANUP_M1_P3_SEVERE_BILAT_DWELL and
        nf_single_foot<rt.HUMANUP_M1_P3_SEVERE_SINGLE_FOOT)
    nxt=(consecutive+1) if severe else 0
    return nxt,dict(fallen_fatal_rate=fatal_rate,fallen_fatal_warn_gt_7_5pct=warn_75,
        early_progress_count=early_cnt,nf_max_up=nf_max_up,
        nf_max_bilat_dwell=nf_max_bilat_dwell,nf_single_foot_support_rate=nf_single_foot,
        nf_any_foot_loaded_rate_diag_only=any_foot_diag,
        severe_triggered=severe,consecutive_severe=nxt,
        should_hold=(nxt>=rt.HUMANUP_M1_P3_SEVERE_CONSECUTIVE))


def humanup_m1_p3_eval_status(eval_report):
    """Fail-closed end-of-P3 evaluator classification.
    Any technical fault in ANY lane -> HOLD_P3_EVAL_TECHNICAL (never promotes success).
    """
    priv=eval_report['privileged'];hist=eval_report['history']
    pg=priv['decision_gates'];hg=hist['decision_gates']
    any_tech=bool(pg.get('any_technical_fault',False) or hg.get('any_technical_fault',False) or
        any(not e['technical_ok'] for a in (priv,hist) for e in a.get('episodes',[])))
    if any_tech:
        return 'HOLD_P3_EVAL_TECHNICAL',dict(any_technical_fault=True,privileged=pg,history=hg,
            first_actual_getup_witness=False,motion_discovery_progress=False,standing_progress=False)
    status,summary=humanup_m1_ppo_p2_eval_status(eval_report)
    status=status.replace('P2_COMPLETE_','P3_COMPLETE_')
    summary['any_technical_fault']=False
    return status,summary


def humanup_m1_p3_pack_eval_traces(eval_report,raw_traces,*,arm,digest,param_sha):
    """Pack compact full-state pre-reset trajectories for all get-up witnesses, deterministic lanes,
    best valid fallen lift, and up to 2 illustrative failure lanes per actor (for Stage II reproduction).
    """
    arrays={};index=[]
    trace_keys=('qpos','qvel','time','latent_z','a_env','executed_target','torque',
        'root_z','head_z','up','foot_load','other_load','active','valid','fatal','timeout','bilat','upright_bilat')
    for actor in ('privileged','history'):
        eps=eval_report[actor]['episodes']
        tr_d=raw_traces[actor]
        picked=[]
        def add_lane(lane,tag):
            if lane not in [x[0] for x in picked]:picked.append((lane,tag))
        for e in eps:
            if e['unsupported_fallen_to_standing']:add_lane(e['lane'],'getup_witness')
        # Deterministic fallen & standing
        for e in eps:
            if e['deterministic']:add_lane(e['lane'],f'{e["stratum"]}_det')
        # Best valid-lift stochastic fallen
        f_st=[e for e in eps if e['stratum']=='fallen' and not e['deterministic']]
        if f_st:
            best=max(f_st,key=lambda e:e['nf_max_root_z'])
            add_lane(best['lane'],'fallen_best_lift')
        # Up to 2 illustrative failures (1 fallen fatal, 1 standing fatal if present)
        for st_name in ('fallen','standing'):
            fails=[e for e in eps if e['stratum']==st_name and e['fatal']]
            if fails:add_lane(fails[0]['lane'],f'{st_name}_failure_sample')
        for lane,tag in picked:
            e=eps[lane];surv=max(1,int(e['survival_controls']))
            pfx=f'{actor}_lane{lane:02d}_{tag}'
            for k in trace_keys:
                if k in tr_d:arrays[f'{pfx}__{k}']=np.asarray(tr_d[k][:surv,lane])
            if 'a_env' in tr_d:
                arrays[f'{pfx}__raw_clipped']=np.clip(np.asarray(tr_d['a_env'][:surv,lane]),-10.,10.).astype(np.float32)
            index.append(dict(key_prefix=pfx,actor=actor,eval_seed=rt.HUMANUP_M1_SEED+99+(1 if actor=='history' else 0),
                lane=lane,tag=tag,stratum=e['stratum'],
                deterministic=e['deterministic'],arm=arm,plan_sha256=digest,param_sha256=param_sha,
                survival_controls=e['survival_controls'],fatal=e['fatal'],timeout=e['timeout'],
                technical_ok=e['technical_ok'],nf_max_root_z=e['nf_max_root_z'],
                max_upright_bilateral_dwell=e['max_upright_bilateral_dwell'],
                unsupported_fallen_to_standing=e['unsupported_fallen_to_standing']))
    return arrays,index


def humanup_m1_ppo_p3_preflight_prior(path,expected_p1_run_sha,expected_r5_sha,expected_model_sha,expected_source_sha,
        *,expected_cp4_head_sha=None,expected_init_param_sha=None,expected_source_pins=None):
    """Authenticate a completed REVISED P3 integrated preflight archive
    (IARL_HUMANUP_M1_PPO_P3_PREFLIGHT_2: corrected B Block 1 5,120 + Block 2 8192x32, 0 updates).
    Rejects stale AlFvzL5z (PREFLIGHT_1), wrong treatment/head/source, failed Block 1/2 admission,
    or nonzero optimizer updates.
    """
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<64*1024**2,'M1_PPO_P3_PREFLIGHT_FILE')
    raw=path.read_bytes();files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P3_PREFLIGHT_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_PPO_P3_PREFLIGHT_SIZE')
                files[member.name]=tf.extractfile(member).read()
    comp_keys=[k for k in files if k.endswith('/complete.json') and 'iarl_humanup_m1_ppo_p3_check_' in k]
    need(len(comp_keys)==1,'M1_PPO_P3_PREFLIGHT_SLOT')
    prefix=comp_keys[0].rsplit('/',1)[0]
    for req in ('plan.json','complete.json','probe_report.json','preflight_report.json','model.json','source_contract.json'):
        need(prefix+'/'+req in files,'M1_PPO_P3_PREFLIGHT_MISSING:'+req)
    plan=json.loads(files[prefix+'/plan.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    probe=json.loads(files[prefix+'/probe_report.json'])
    report=json.loads(files[prefix+'/preflight_report.json'])
    plan_sha=rt.sha(files[prefix+'/plan.json'])
    arm=probe.get('selected_arm')
    b1_rep=(probe.get('arms') or {}).get('B_prior')
    b1_ok,_=humanup_m1_p3_admission_gate(b1_rep,is_probe=True) if isinstance(b1_rep,dict) else (False,{})
    b2_sum=report.get('unroll_summary')
    b2_ok,_=humanup_m1_p3_admission_gate(b2_sum,is_probe=False) if isinstance(b2_sum,dict) else (False,{})
    need(plan.get('schema')=='IARL_HUMANUP_M1_PPO_P3_PREFLIGHT_2'
         and plan.get('treatment_mode')==HUMANUP_M1_PPO_P3_TREATMENT_MODE
         and complete.get('plan_sha256')==plan_sha
         and complete.get('status')=='GO_REVIEW_M1_PPO_P3_TRAINING'
         and complete.get('optimizer_updates')==0 and not complete.get('training_authorized')
         and probe.get('optimizer_updates')==0
         and arm=='B' and report.get('selected_arm')=='B'
         and (probe.get('block1_admission') or {}).get('passed') is True and b1_ok
         and (report.get('block2_admission') or {}).get('passed') is True and b2_ok
         and plan['prior_m1_p1_run']['archive']['sha256']==expected_p1_run_sha
         and plan['prior_m1_r5']['archive']['sha256']==expected_r5_sha
         and (plan.get('prior_m1_p3_prev_check') or {}).get('archive',{}).get('sha256')==HUMANUP_M1_PPO_P3_PREV_CHECK_SHA
         and rt.sha(files[prefix+'/model.json'])==expected_model_sha
         and rt.sha(files[prefix+'/source_contract.json'])==expected_source_sha
         and report.get('valid') and report.get('finite')
         and report.get('params_unchanged') and report.get('prior_head_unchanged')
         and report.get('parameter_sha256')==plan.get('init_param_sha256')
         and report.get('cp4_head_sha256')==plan.get('cp4_head_sha256')
         and report.get('optimizer_updates')==0 and not report.get('technical_fault')
         and float(report.get('same_history_ratio_abs_error',1.))<=1e-5
         and float(report.get('same_privileged_ratio_abs_error',1.))<=1e-5
         and float(report.get('same_privileged_kl_abs_error',1.))<=1e-4
         and float(report.get('max_init_mean_parity_abs_error',1.))<=1e-5
         and report.get('num_envs')==rt.HUMANUP_M1_PPO_ENVS and report.get('rollout_len')==rt.HUMANUP_M1_PPO_ROLLOUT
         and (expected_cp4_head_sha is None or plan.get('cp4_head_sha256')==expected_cp4_head_sha)
         and (expected_init_param_sha is None or plan.get('init_param_sha256')==expected_init_param_sha)
         and (expected_source_pins is None or plan.get('source_pins')==expected_source_pins),
         'M1_PPO_P3_PREFLIGHT_CONTRACT')
    return dict(archive=pin(raw),plan_sha256=plan_sha,complete_sha256=rt.sha(files[prefix+'/complete.json']),
        probe_report_sha256=rt.sha(files[prefix+'/probe_report.json']),
        preflight_report_sha256=rt.sha(files[prefix+'/preflight_report.json']),
        selected_arm=arm,treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,
        cp4_head_sha256=plan['cp4_head_sha256'],init_param_sha256=plan['init_param_sha256'],
        source=plan['source'],sps=report.get('sps'),unroll_wall_s=report.get('unroll_wall_s'),
        grad_wall_s=report.get('grad_wall_s'),grad_warm_mb_wall_s=report.get('grad_warm_mb_wall_s'),
        conservative_20_unroll_s=report.get('conservative_20_unroll_s'),
        max_unrolls_under_7200s=report.get('max_unrolls_under_7200s'),optimizer_updates=0)


def humanup_m1_ppo_p3(args,*,mode='plan'):
    """P1 — HumanUP Recovery Teacher PPO / Stage I / M1-PPO-P3 (revised B-direct with CP4 fallen prior):
    Preserves CP4 fallen prior mean via frozen old_head(h) at b=0, keeps standing mean=0 at b=1,
    grants full 1:1 learnable authority to zero-initialized residual head + trainable trunk.
    --plan/--check: authenticates consumed AlFvzL5z + Block 1 corrected B (5,120) + Block 2 (8192x32, 0 updates).
    --run-plan/--run: separately authorized continuous 8192x640 pilot for corrected B.
    """
    import math, time, warnings
    need(mode in ('plan','check','run-plan','run'),'M1_PPO_P3_MODE')
    expected_len=dict(plan=5,check=6,**{'run-plan':6,'run':7})[mode]
    need(len(args)==expected_len,
         'M1_PPO_P3_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE M1_P1_RUN_ARCHIVE [P3_PREFLIGHT_ARCHIVE] [DIGEST]')
    r5_ev,bank_r5,anchor,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    p1_ev,cp4_raw,csr_raw,bank_p1,treatment_p1,p1_model,p1_source,p1_plan=humanup_m1_ppo_p2_prior(args[4])
    need(all(np.array_equal(bank_r5[k],bank_p1[k]) for k in bank_r5)
         and treatment_r5==treatment_p1
         and rt.canonical(r5_model)==rt.canonical(p1_model)
         and rt.canonical(r5_source)==rt.canonical(p1_source),'M1_PPO_P3_R5_P1_DRIFT')
    p2_path=os.environ.get('IARL_HUMANUP_M1_P2_RUN_ARCHIVE','').strip()
    p2_ev=humanup_m1_ppo_p3_p2_evidence(p2_path) if p2_path else dict(
        archive_sha256=HUMANUP_M1_PPO_P3_P2_RUN_SHA,plan_sha256=HUMANUP_M1_PPO_P3_P2_RUN_DIGEST,
        status='HOLD_P2_EARLY_HIGH_FATAL_NO_PROGRESS',used_as_parent=False,authenticated_locally=False)
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_PPO_P3_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_PPO_P3_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_PPO_P3_REV_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_PPO_P3_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_PPO_P3_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
    mj,m,binding=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source)
    need(rt.canonical(binding)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_PPO_P3_MODEL_DRIFT')
    active_binding,active_treatment=humanup_m1_r43_treatment(binding)
    need(active_treatment==treatment_r5,'M1_PPO_P3_TREATMENT_DRIFT')
    model_raw=rt.canonical(binding);source_raw=rt.canonical(source)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_raw),flush=True)
    # Authenticate consumed AlFvzL5z P3 check archive (fail-closed if missing; never fabricate receipt).
    prev_p3_path=os.environ.get('IARL_HUMANUP_M1_P3_PREV_CHECK_ARCHIVE','').strip()
    need(bool(prev_p3_path),'M1_PPO_P3_PREV_CHECK_ARCHIVE_REQUIRED')
    prev_p3_ev=humanup_m1_ppo_p3_prior_check_evidence(prev_p3_path,rt.sha(model_raw),rt.sha(source_raw))
    # Authenticate CP4, extract frozen CP4 prior head, and build deterministic zero-residual partial init (0 physics).
    cp4_state=humanup_m1_ppo_p2_load_cp4(cp4_raw,csr_raw,jax,jp)
    prior_head=rt.humanup_m1_p3_extract_cp4_head(jp,cp4_state['params'])
    def head_digest(h):
        return rt.sha(np.asarray(h['w'],np.float32).tobytes()+np.asarray(h['b'],np.float32).tobytes())
    cp4_head_sha=head_digest(prior_head)
    init_params=rt.humanup_m1_p3_partial_init(jax,jp,cp4_state['params'],
        jax.random.PRNGKey(rt.HUMANUP_M1_P3_INIT_SEED),zero_head=True)
    def param_digest(p):
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
    init_param_sha=param_digest(init_params)
    partial_init_contract=dict(
        roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I / M1-PPO-P3',
        mode='partial_warm_start_from_p1_cp4_with_frozen_cp4_prior_head_and_zero_residual',
        copied_from_cp4=['params.priv','params.history','params.actor[:3]','normalizer (mean, var, count=5251073)'],
        frozen_prior_constants=dict(name='cp4_prior_head (actor[3] w,b)',sha256=cp4_head_sha,
            adam_owned=False,note='constant readout over trainable trunk h(obs); NEVER updated by Adam'),
        freshly_initialized=['params.actor[3] (W_res=0, bias_res=0 exact)','params.critic (fan-in)','params.std (=1.0)',
            'ppo_opt (Adam step=0, lr=2e-4)','hist_opt (Adam step=0, lr=2e-4)'],
        init_seed=rt.HUMANUP_M1_P3_INIT_SEED,init_param_sha256=init_param_sha,
        cp4_param_sha256=HUMANUP_M1_PPO_P2_CP4_PARAM_SHA,cp4_head_sha256=cp4_head_sha,
        local_counters_start=dict(local_iteration=0,local_rma_counter=0,local_control_counter=0,
            local_transitions=0,local_ppo_updates=0,local_hist_updates=0),
        inherited_history=dict(p1_transitions=5242880,p1_norm_count=5251073.0,startup_normalizer_samples=0,
            cp4_reg_scale_observed=float(cp4_state['reg_scale']),p1_control_counter=640),
        curriculum_start=dict(reg_scale=1.0,standing_fraction_initial=0.20,term_heights='zeros(8192)',
            note='fresh local Stage I curriculum with inherited normalizer stats; no double-advance'))
    action_contract=dict(
        treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,
        selected_arm='B',
        center='center = 0.9*(1-b)*R43_anchor (NO interior margin clipping); up=cos(roll)*cos(pitch); b=clip((up-0.65)/0.25,0,1)',
        latent_distribution='mu_z = (1-b)*0.1*old_head(h) + residual(h); sigma = ((1-b)*0.15 + b*0.25)*source_std; z ~ Normal(mu_z, sigma); full 1:1 learnable residual authority (NO 0.1 attenuation on residual)',
        arm_B='direct Gaussian: a_env = center + z -> humanup_m1_action (existing raw clip +-10 & target clamp)',
        init_parity='at b=0 & W_res=0,b_res=0: effective raw mean == 0.9*anchor + 0.1*CP4_head(h) (exact A/CP4 mean parity); at b=1: effective raw mean == 0 (q_default, no knee bias)',
        abi='a_env enters task.step (obs raw_action, history FIFO, action_rate reward, PD); collector stores latent_z, condition_b, condition_sigma_scale, mean, std, logp; PPORMA recomputes mu_z from stored b + current h + frozen old_head + trainable residual')
    source_pins={f:rt.receipt(rt.ROOT/f) for f in ('research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py','research/active_recovery/terrain_runtime.py')}
    common=dict(roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I / M1-PPO-P3',
        treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,selected_arm='B',
        source=head,launcher_sha256=launcher,prior_m1_r5=r5_ev,prior_m1_p1_run=p1_ev,
        prior_m1_p2_hold=p2_ev,prior_m1_p3_prev_check=prev_p3_ev,
        evidence=evidence,native=native,
        model_receipt_sha256=rt.sha(model_raw),source_contract_sha256=rt.sha(source_raw),
        treatment=active_treatment,clock=binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        seed=rt.HUMANUP_M1_SEED,init_param_sha256=init_param_sha,cp4_head_sha256=cp4_head_sha,
        num_envs=rt.HUMANUP_M1_PPO_ENVS,rollout_len=rt.HUMANUP_M1_PPO_ROLLOUT,
        episode_horizon=rt.HUMANUP_M1_TIMEOUT,epochs=rt.HUMANUP_M1_PPO_EPOCHS,
        minibatches=rt.HUMANUP_M1_PPO_MINIBATCHES,microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,
        lr=rt.HUMANUP_M1_PPO_LR,desired_kl=rt.HUMANUP_M1_PPO_KL_TARGET,
        max_grad_norm=rt.HUMANUP_M1_PPO_MAX_GRAD_NORM,dagger_update_freq=rt.HUMANUP_M1_PPO_DAGGER_FREQ,
        partial_init_contract=partial_init_contract,action_contract=action_contract,
        source_pins=source_pins)
    if mode in ('plan','check'):
        b1_ctrl=(rt.HUMANUP_M1_P3_PROBE_FALLEN+rt.HUMANUP_M1_P3_PROBE_STANDING)*rt.HUMANUP_M1_P3_PROBE_HORIZON
        b2_ctrl=rt.HUMANUP_M1_PPO_ENVS*rt.HUMANUP_M1_PPO_ROLLOUT
        plan=dict(schema='IARL_HUMANUP_M1_PPO_P3_PREFLIGHT_2',**common,
            probe=dict(arms=['B_prior'],fallen_lanes=rt.HUMANUP_M1_P3_PROBE_FALLEN,
                standing_lanes=rt.HUMANUP_M1_P3_PROBE_STANDING,horizon=rt.HUMANUP_M1_P3_PROBE_HORIZON,
                max_dispatched_controls=b1_ctrl,crn_seed=rt.HUMANUP_M1_SEED+310,
                note='corrected B only (no A/C re-run; historical A/B/C reference authenticated from AlFvzL5z)'),
            admission_gates=dict(
                fallen_fatal_le=rt.HUMANUP_M1_P3_ADMIT_FALLEN_FATAL,
                standing_fatal_le=rt.HUMANUP_M1_P3_ADMIT_STANDING_FATAL,
                standing_nf_bilateral_ge=rt.HUMANUP_M1_P3_ADMIT_STANDING_BILAT,
                fallen_action_spread_ge=.01,
                max_init_mean_parity_abs_error_le=1e-5,
                same_actor_ratio_abs_error_le=1e-5,
                zero_technical_faults=True),
            admission_transitions=b2_ctrl,
            max_total_dispatched_controls=b1_ctrl+b2_ctrl,
            optimizer_updates=0,training_authorized=False,scientific_recovery=False,
            scope='Revised P3 integrated preflight (corrected B only): (1) Block 1 64+16x64=5,120 CRN probe + admission gate; (2) Block 2 8192x32=262,144 collector + init/ratio parity + PPO/DAgger gradients + admission gate; ZERO optimizer updates')
        digest=rt.sha(rt.canonical(plan))
        print('IARL_HUMANUP_M1_P3_PLAN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_M1_PPO_P3_REVISED_B_PRIOR_PREFLIGHT_5120_AND_8192X32_ZERO_OPTIMIZER',flush=True)
        if mode=='plan':return
        need(args[5]==digest,'M1_PPO_P3_CHECK_DIGEST')
        slot=rt.STORAGE/('iarl_humanup_m1_ppo_p3_check_'+digest);slot.mkdir(mode=0o700)
        rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
        rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank_r5)
    else:
        preflight_ev=humanup_m1_ppo_p3_preflight_prior(
            args[5],p1_ev['archive']['sha256'],r5_ev['archive']['sha256'],rt.sha(model_raw),rt.sha(source_raw),
            expected_cp4_head_sha=cp4_head_sha,expected_init_param_sha=init_param_sha,
            expected_source_pins=source_pins)
        selected_arm='B'
        est_20=preflight_ev.get('conservative_20_unroll_s')
        max_u=preflight_ev.get('max_unrolls_under_7200s')
        plan=dict(schema='IARL_HUMANUP_M1_PPO_P3_TRAIN_2',**common,
            prior_preflight=preflight_ev,
            unrolls=rt.HUMANUP_M1_PPO_UNROLLS,
            controls_per_lane=rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_ROLLOUT,
            transitions=rt.HUMANUP_M1_PPO_ENVS*rt.HUMANUP_M1_PPO_UNROLLS*rt.HUMANUP_M1_PPO_ROLLOUT,
            checkpoints=list(rt.HUMANUP_M1_PPO_CHECKPOINTS),
            ppo_updates=400,history_updates=20,total_optimizer_updates=420,
            local_rma_counter_range=[0,21],
            budget_diagnostics=dict(conservative_20_unroll_wall_s=est_20,max_unrolls_under_7200s=max_u,
                fits_7200s=(est_20 is not None and est_20<=7200.),hard_watchdog_s=7200),
            scientific_hold=dict(warn_fallen_fatal_rate_gt=rt.HUMANUP_M1_P2_EARLY_FATAL_RATE,
                severe_min_unroll_idx=rt.HUMANUP_M1_P3_SEVERE_MIN_UNROLL,
                severe_consecutive_unrolls=rt.HUMANUP_M1_P3_SEVERE_CONSECUTIVE,
                severe_fallen_fatal_rate_gt=rt.HUMANUP_M1_P3_SEVERE_FATAL_RATE,
                require_zero_early_progress=True,require_nf_max_up_lt=.60,
                require_nf_max_bilat_dwell_lt=rt.HUMANUP_M1_P3_SEVERE_BILAT_DWELL,
                require_nf_single_foot_lt=rt.HUMANUP_M1_P3_SEVERE_SINGLE_FOOT,
                any_foot_loaded_diagnostic_only=True),
            training_authorized=True,scientific_recovery=False,
            eval_scope='primary eval on final P3 checkpoint under corrected B_DIRECT_CP4_PRIOR_RESIDUAL mapping: det + 16 stoch x fallen/standing x privileged/history, 500 controls, 0 optimizer/assistance, fail-closed on ANY technical lane fault, raw trajectory export for Stage II reproduction')
        digest=rt.sha(rt.canonical(plan))
        print('IARL_HUMANUP_M1_P3_RUN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_M1_PPO_P3_PILOT_B_PRIOR_8192X640_400_PPO_20_HIST',flush=True)
        if mode=='run-plan':return
        need(args[6]==digest,'M1_PPO_P3_RUN_DIGEST')
        slot=rt.STORAGE/('iarl_humanup_m1_ppo_p3_run_'+digest);slot.mkdir(mode=0o700)
        rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
        rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank_r5)

    status='HOLD_TECHNICAL';warn_records=[]
    ppo_updates_cum=0;hist_updates_cum=0;transitions_done=0;unroll_logs=[];checkpoints={}
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank_r5,active_binding,humanup_m1_world_contact,
            HUMANUP_M1_R2_GATES,r5=True)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        keys5=humanup_m1_key_bank(jax,jp)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5=jax.jit(task.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_PPO_P3_TEMPLATE_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()

        n_envs=rt.HUMANUP_M1_PPO_ENVS;r_len=rt.HUMANUP_M1_PPO_ROLLOUT
        def make_fresh_cstate():
            lane_ids=jp.arange(n_envs,dtype=jp.int32)
            rk=jax.random.PRNGKey(rt.HUMANUP_M1_SEED+320)
            rk,k_init=jax.random.split(rk,2)
            init_fallen_draws=jax.random.randint(k_init,(n_envs,),0,4,dtype=jp.int32)
            init_idx=rt.humanup_m1_reset_indices(jp,lane_ids,jp.asarray(.20,jp.float32),n_envs,init_fallen_draws)
            init_stand=init_idx==4
            init_env=jax.tree_util.tree_map(
                lambda f,s:jp.where(init_stand.reshape((n_envs,)+(1,)*f.ndim),
                    jp.broadcast_to(s[None],(n_envs,)+s.shape),
                    jp.broadcast_to(f[None],(n_envs,)+f.shape)) if hasattr(f,'ndim') else f,
                fallen_tpl,standing_tpl)
            init_env=init_env.replace(info={**init_env.info,'m1_index':init_idx})
            obs_n=tr.humanup_m1_normalize(jp,init_env.obs,cp4_state['norm_mean'],cp4_state['norm_var'])
            return dict(env_state=init_env,obs_norm=obs_n,
                norm_mean=cp4_state['norm_mean'],norm_var=cp4_state['norm_var'],norm_count=cp4_state['norm_count'],
                reg_scale=jp.asarray(1.,jp.float32),term_heights=jp.zeros((n_envs,),jp.float32),
                control_counter=jp.asarray(0,jp.int32),episode_ticks=jp.zeros((n_envs,),jp.int32),
                bilat_dwell=jp.zeros((n_envs,),jp.int32),rng_key=rk)

        def build_flat(rollout):
            valid=jp.ones((r_len,n_envs),jp.bool_)
            ret,adv,raw_adv=rt.humanup_m1_gae(jp,rollout['reward'],rollout['value'],rollout['next_value'],
                rollout['done'],rollout['timeout'],valid)
            flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in rollout.items()}
            flat.update(returns=ret.reshape(-1),adv=adv.reshape(-1),valid=valid.reshape(-1))
            return flat,raw_adv

        if mode=='check':
            # Pre-physics init mean parity check on actual fallen & standing templates (privileged & history).
            raw_pair=jp.stack([fallen_tpl.obs,standing_tpl.obs],axis=0)
            obs_pair_n=tr.humanup_m1_normalize(jp,raw_pair,cp4_state['norm_mean'],cp4_state['norm_var'])
            b_p,c_p,_=rt.humanup_m1_p3_prior_condition(jp,raw_pair,jp.asarray(anchor,jp.float32))
            bias_a,am_a,_=rt.humanup_m1_condition_decoupled(jp,raw_pair,jp.asarray(anchor,jp.float32),
                rt.HUMANUP_M1_P3_FALLEN_STD,rt.HUMANUP_M1_P3_STANDING_STD)
            init_parity={}
            for aname,uh in (('privileged',False),('history',True)):
                res_p,old_p,_,_,_=rt.humanup_m1_rma_apply_prior(jax,jp,init_params,obs_pair_n,jp.asarray(uh),prior_head)
                cp4_m,_,_,_=rt.humanup_m1_rma_apply_flag(jax,jp,cp4_state['params'],obs_pair_n,jp.asarray(uh))
                eff_b=np.asarray(c_p+(1.-b_p)*.1*old_p+res_p)
                eff_a=np.asarray(bias_a+am_a*cp4_m)
                init_parity[f'fallen_{aname}_vs_cp4_abs_err']=float(np.max(np.abs(eff_b[0]-eff_a[0])))
                init_parity[f'standing_{aname}_vs_zero_abs_err']=float(np.max(np.abs(eff_b[1])))
            max_init_parity_err=float(max(init_parity.values()))
            # Block 1: Corrected B ONLY (64 fallen + 16 standing x 64 controls = 5,120 controls, CRN seed 2602233).
            status='HOLD_P3_BLOCK1'
            tp0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                arm_reports,probe_traces=rt.humanup_m1_p3_probe(jax,jp,task,fallen_tpl,standing_tpl,
                    anchor,active_binding['limits'],gates_run,cp4_state['params'],init_params,
                    cp4_state['norm_mean'],cp4_state['norm_var'],joints=active_binding['joints'],
                    prior_head=prior_head,arms=('B_prior',))
            t_probe=time.monotonic()-tp0
            record_warnings('probe_b_prior',cw)
            trace_receipt=humanup_m1_save_checkpoint(slot,'probe_traces.npz',probe_traces)
            b1_rep=arm_reports['B_prior']
            b1_ok,b1_gate=humanup_m1_p3_admission_gate(b1_rep,is_probe=True)
            b1_ok=bool(b1_ok and max_init_parity_err<=1e-5)
            b1_gate['max_init_mean_parity_abs_error']=max_init_parity_err
            b1_gate['init_mean_parity']=init_parity
            b1_gate['passed']=b1_ok
            probe_report=dict(wall_s=float(t_probe),arms=arm_reports,selected_arm='B',
                treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,
                block1_admission=b1_gate,historical_abc_reference=prev_p3_ev['historical_abc_reference'],
                trace=trace_receipt,optimizer_updates=0,
                init_param_sha256=init_param_sha,cp4_head_sha256=cp4_head_sha)
            rt.record(slot/'probe_report.json',probe_report)
            if not b1_ok:
                status='HOLD_P3_BLOCK1_TECHNICAL' if b1_rep['technical_fault'] else 'HOLD_P3_BLOCK1_ADMISSION'
                rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,selected_arm='B',
                    treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,optimizer_updates=0,
                    training_authorized=False,scientific_recovery=False,probe=probe_report,
                    warning_count=len(warn_records)))
                print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
                return
            jax.clear_caches()
            # Block 2: Corrected B actual 8192x32 PPO admission (ZERO optimizer updates).
            status='HOLD_P3_PREFLIGHT_COLLECT'
            cstate=make_fresh_cstate()
            collector=rt.humanup_m1_production_collector(jax,jp,task,fallen_tpl,standing_tpl,anchor,gates_run,
                num_envs=n_envs,rollout_len=r_len,p3_arm='B',prior_head=prior_head)
            t0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                cstate,rollout,telem=collector(cstate,init_params,jp.asarray(True))
                jax.block_until_ready(rollout['reward'])
            t_collect=time.monotonic()-t0
            record_warnings('preflight_collect',cw)
            flat,raw_adv=build_flat(rollout)
            del rollout
            unroll_summary=humanup_m1_summarize_unroll(telem,raw_adv,0,t_collect,n_envs,r_len,joints=active_binding['joints'])
            # Verify same-actor latent z logp/ratio == 1 for BOTH history AND privileged!
            h_res,h_old,_,_,_=rt.humanup_m1_rma_apply_prior(jax,jp,init_params,flat['obs'][:2048],jp.asarray(True),prior_head)
            h_mu=(1.-flat['condition_b'][:2048])*.1*h_old+h_res
            eff_s=flat['condition_sigma_scale'][:2048]*init_params['std']
            re_lp_h,_=rt.humanup_m1_gaussian(jp,h_mu,eff_s,flat['latent_z'][:2048])
            same_hist_ratio_err=float(np.max(np.abs(np.exp(np.asarray(re_lp_h-flat['logp'][:2048]))-1.)))
            # Privileged same-actor parity on 2048 rows: direct apply_prior vs JITted rma_losses path
            p_res,p_old,_,_,_=rt.humanup_m1_rma_apply_prior(jax,jp,init_params,flat['obs'][:2048],jp.asarray(False),prior_head)
            p_mu=(1.-flat['condition_b'][:2048])*.1*p_old+p_res
            p_lp,_=rt.humanup_m1_gaussian(jp,p_mu,eff_s,flat['latent_z'][:2048])
            p_res2,p_old2,_,_,_=jax.jit(lambda p,o:rt.humanup_m1_rma_apply_prior(jax,jp,p,o,jp.asarray(False),prior_head))(
                init_params,flat['obs'][:2048])
            p_mu2=(1.-flat['condition_b'][:2048])*.1*p_old2+p_res2
            p_lp2,_=rt.humanup_m1_gaussian(jp,p_mu2,eff_s,flat['latent_z'][:2048])
            same_priv_ratio_err=float(np.max(np.abs(np.exp(np.asarray(p_lp2-p_lp))-1.)))
            p_sub={k:v[:2048] for k,v in flat.items()}
            p_sub.update(mean=p_mu,std=eff_s,logp=p_lp)
            _,_,p_chk=rt.humanup_m1_rma_losses(jax,jp,init_params,p_sub,jp.asarray(0,jp.int32),prior_head=prior_head)
            same_priv_kl_err=float(abs(float(p_chk['kl'])-23.*math.log(1.+1e-5)))
            mb_size=(n_envs*r_len)//rt.HUMANUP_M1_PPO_MINIBATCHES
            idx0=jp.arange(mb_size,dtype=jp.int32)
            t1=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                ppo_grad_fn=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                    jax,jp,p,fb,ix,jp.asarray(0,jp.int32),mode='ppo',
                    microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,prior_head=prior_head))
                hist_grad_fn=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                    jax,jp,p,fb,ix,jp.asarray(0,jp.int32),mode='history',
                    microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,prior_head=prior_head))
                p_loss,p_parts,p_g=ppo_grad_fn(init_params,flat,idx0)
                h_loss,h_parts,h_g=hist_grad_fn(init_params,flat,idx0)
                jax.block_until_ready(h_loss)
                t_gw0=time.monotonic()
                p_loss_w,_,_=ppo_grad_fn(init_params,flat,idx0)
                jax.block_until_ready(p_loss_w)
                t_grad_warm=time.monotonic()-t_gw0
            t_grad=time.monotonic()-t1
            record_warnings('preflight_grad',cw)
            def gnorm(tree):
                return float(np.sqrt(sum(np.sum(np.asarray(x,dtype=np.float64)**2) for x in jax.tree_util.tree_leaves(tree))))
            pnorm={k:gnorm(v) for k,v in p_g.items()};hnorm={k:gnorm(v) for k,v in h_g.items()}
            pnorm['actor_trunk']=gnorm(p_g['actor'][:3]);pnorm['actor_residual_head']=gnorm(p_g['actor'][3])
            finite=all(np.isfinite(np.asarray(x)).all() for x in [p_loss,h_loss,
                *jax.tree_util.tree_leaves(p_g),*jax.tree_util.tree_leaves(h_g),
                *p_parts.values(),*h_parts.values(),raw_adv])
            unchanged=(param_digest(init_params)==init_param_sha)
            head_unchanged=(head_digest(prior_head)==cp4_head_sha)
            tech=unroll_summary['technical_fault']
            b2_ok,b2_gate=humanup_m1_p3_admission_gate(unroll_summary,is_probe=False)
            grad_ok=bool(finite and unchanged and head_unchanged and not tech
                and max_init_parity_err<=1e-5 and same_hist_ratio_err<=1e-5
                and same_priv_ratio_err<=1e-5 and same_priv_kl_err<=1e-4
                and pnorm['actor']>0 and pnorm['actor_trunk']>0 and pnorm['actor_residual_head']>0
                and pnorm['critic']>0 and pnorm['std']>0
                and pnorm['history']==0 and hnorm['history']>0 and all(hnorm[k]==0 for k in hnorm if k!='history'))
            good=bool(grad_ok and b2_ok)
            meas_sps=float((n_envs*r_len)/max(t_collect,1e-6))
            steady_est_unroll_s=max(float((n_envs*r_len)/970.),t_collect-40.)+20.*float(t_grad_warm)
            cons_20_s=float(300.+20.*steady_est_unroll_s)
            max_u_7200=int(max(0,(7200.-300.)//max(steady_est_unroll_s,1.)))
            preflight_report=dict(valid=good,grad_ok=grad_ok,finite=finite,
                params_unchanged=unchanged,prior_head_unchanged=head_unchanged,
                selected_arm='B',treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,
                parameter_sha256=init_param_sha,cp4_head_sha256=cp4_head_sha,
                technical_fault=tech,optimizer_updates=0,
                max_init_mean_parity_abs_error=max_init_parity_err,init_mean_parity=init_parity,
                same_history_ratio_abs_error=same_hist_ratio_err,
                same_privileged_ratio_abs_error=same_priv_ratio_err,
                same_privileged_kl_abs_error=same_priv_kl_err,
                block2_admission=b2_gate,
                normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_after=float(cstate['norm_count']),
                num_envs=n_envs,rollout_len=r_len,transitions=n_envs*r_len,minibatch_size=mb_size,
                microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES,
                unroll_wall_s=float(t_collect),grad_wall_s=float(t_grad),grad_warm_mb_wall_s=float(t_grad_warm),sps=meas_sps,
                conservative_per_unroll_s=float(steady_est_unroll_s),
                conservative_20_unroll_s=cons_20_s,max_unrolls_under_7200s=max_u_7200,
                ppo_loss=float(p_loss) if finite else None,history_loss=float(h_loss) if finite else None,
                parts={k:float(v) for k,v in p_parts.items()} if finite else {},
                ppo_grad_norm=pnorm,history_grad_norm=hnorm,
                unroll_summary=unroll_summary,warning_count=len(warn_records),warning_origins=warn_records[:32])
            rt.record(slot/'preflight_report.json',preflight_report)
            if good:status='GO_REVIEW_M1_PPO_P3_TRAINING'
            elif tech:status='HOLD_PREFLIGHT_TECHNICAL'
            elif not grad_ok:status='HOLD_PREFLIGHT_GRADIENT'
            else:status='HOLD_PREFLIGHT_ADMISSION'
            rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,selected_arm='B',
                treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,cp4_head_sha256=cp4_head_sha,
                optimizer_updates=0,training_authorized=False,scientific_recovery=False,
                probe=probe_report,preflight=preflight_report,warning_count=len(warn_records)))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return

        # mode == 'run': Separately authorized continuous 8192x640 pilot for corrected B.
        cstate=make_fresh_cstate()
        params=init_params
        ppo_opt=rt.humanup_m1_adam_init(jax,jp,params,rt.HUMANUP_M1_PPO_GROUPS,rt.HUMANUP_M1_PPO_LR)
        hist_opt=rt.humanup_m1_adam_init(jax,jp,params,rt.HUMANUP_M1_HIST_GROUPS,rt.HUMANUP_M1_PPO_LR)
        rma_counter=jp.asarray(0,jp.int32)
        opt_key=jax.random.PRNGKey(rt.HUMANUP_M1_SEED+350)
        collector=rt.humanup_m1_production_collector(jax,jp,task,fallen_tpl,standing_tpl,anchor,gates_run,
            num_envs=n_envs,rollout_len=r_len,p3_arm='B',prior_head=prior_head)
        ppo_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_ppo_update(jax,jp,p,o,fb,k,c,prior_head=prior_head))
        dag_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_dagger_update(jax,jp,p,o,fb,k,c,prior_head=prior_head))
        status='HOLD_P3_RUNNING';consec_severe=0;t_start=time.monotonic()
        def pack_checkpoint(u1,name):
            arrays={}
            humanup_m1_flatten_pytree('params',params,arrays)
            humanup_m1_flatten_pytree('ppo_opt',ppo_opt,arrays)
            humanup_m1_flatten_pytree('hist_opt',hist_opt,arrays)
            arrays.update(
                cp4_prior_head__w=np.asarray(prior_head['w'],np.float32),
                cp4_prior_head__b=np.asarray(prior_head['b'],np.float32),
                norm_mean=np.asarray(cstate['norm_mean']),norm_var=np.asarray(cstate['norm_var']),
                norm_count=np.asarray(cstate['norm_count']),reg_scale=np.asarray(cstate['reg_scale']),
                control_counter=np.asarray(cstate['control_counter']),rma_counter=np.asarray(rma_counter),
                rng_key=np.asarray(cstate['rng_key']),opt_key=np.asarray(opt_key),
                unroll=np.asarray(u1,np.int32),ppo_updates=np.asarray(ppo_updates_cum,np.int32),
                hist_updates=np.asarray(hist_updates_cum,np.int32))
            return humanup_m1_save_checkpoint(slot,name,arrays)

        for u in range(rt.HUMANUP_M1_PPO_UNROLLS):
            use_hist=(u%rt.HUMANUP_M1_PPO_DAGGER_FREQ==0)
            tu0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                cstate,rollout,telem=collector(cstate,params,jp.asarray(use_hist))
                jax.block_until_ready(rollout['reward'])
            t_col=time.monotonic()-tu0
            record_warnings(f'unroll_{u}_collect',cw)
            transitions_done+=n_envs*r_len
            flat,raw_adv=build_flat(rollout)
            del rollout
            u_sum=humanup_m1_summarize_unroll(telem,raw_adv,u,t_col,n_envs,r_len,joints=active_binding['joints'])
            u_sum['selected_arm']='B';u_sum['treatment_mode']=HUMANUP_M1_PPO_P3_TREATMENT_MODE
            if u_sum['technical_fault'] or not bool(np.isfinite(np.asarray(raw_adv)).all()):
                unroll_logs.append(u_sum);status='HOLD_PPO_TECHNICAL';break
            opt_key,k_ppo,k_dag=jax.random.split(opt_key,3)
            tu1=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                params,ppo_opt,rma_counter,pm=ppo_step_jit(params,ppo_opt,flat,k_ppo,rma_counter)
                jax.block_until_ready(pm['loss'])
                ppo_updates_cum+=int(pm['updates'])
                hm=None
                if use_hist:
                    params,hist_opt,rma_counter,hm=dag_step_jit(params,hist_opt,flat,k_dag,rma_counter)
                    jax.block_until_ready(hm['hist_loss'])
                    hist_updates_cum+=int(hm['updates'])
            t_upd=time.monotonic()-tu1
            record_warnings(f'unroll_{u}_update',cw)
            del flat
            p_finite=all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params))
            m_finite=all(np.isfinite(np.asarray(v)).all() for v in pm.values()) and (
                hm is None or all(np.isfinite(np.asarray(v)).all() for v in hm.values()))
            std_np=np.asarray(params['std'])
            consec_severe,sh_info=humanup_m1_p3_scientific_hold_step(consec_severe,u_sum,u)
            u_sum.update(
                history_actor=use_hist,update_wall_s=float(t_upd),
                ppo_updates_cum=ppo_updates_cum,hist_updates_cum=hist_updates_cum,
                rma_counter=int(rma_counter),scientific_hold=sh_info,
                ppo_metrics={k:float(v) for k,v in pm.items()},
                hist_metrics={k:float(v) for k,v in hm.items()} if hm is not None else None,
                action_std=dict(min=float(std_np.min()),mean=float(std_np.mean()),max=float(std_np.max())),
                normalizer_count=float(cstate['norm_count']),
                regularization_scale=float(cstate['reg_scale']),
                param_sha256=param_digest(params),cp4_head_sha256=cp4_head_sha,
                finite=bool(p_finite and m_finite))
            unroll_logs.append(u_sum)
            nf_f=u_sum['fallen']['nonfatal']
            print(f'IARL_M1_P3_UNROLL {u+1}/{rt.HUMANUP_M1_PPO_UNROLLS} arm=B_prior '
                  f'ppo={ppo_updates_cum} hist={hist_updates_cum} sps={u_sum["sps"]:.0f} '
                  f'f_fat={u_sum["fallen"]["fatal_rate"]*100:.2f}% f_nfrz={nf_f["max_root_z"]:.3f} '
                  f's_len={u_sum["standing"]["mean_done_ep_len"] or 0:.1f} '
                  f'lr={float(pm["lr_after"]):.2e} kl={float(pm["kl_mean"]):.4f}',flush=True)
            if not (p_finite and m_finite):
                status='HOLD_PPO_NONFINITE';break
            u1=u+1
            if u1 in rt.HUMANUP_M1_PPO_CHECKPOINTS:
                cp_idx=rt.HUMANUP_M1_PPO_CHECKPOINTS.index(u1)+1
                cp_ctrl=u1*r_len;cp_trans=cp_ctrl*n_envs
                cp_name=f'p3_cp{cp_idx}_{cp_ctrl:04d}_{cp_trans}.npz'
                checkpoints[f'P3_CP{cp_idx}']=dict(file=cp_name,unroll=u1,controls_per_lane=cp_ctrl,
                    transitions=cp_trans,ppo_updates=ppo_updates_cum,hist_updates=hist_updates_cum,
                    param_sha256=u_sum['param_sha256'],cp4_head_sha256=cp4_head_sha,
                    treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,receipt=pack_checkpoint(u1,cp_name))
            if sh_info['should_hold']:
                if u1 not in rt.HUMANUP_M1_PPO_CHECKPOINTS:
                    sh_name=f'p3_severe_hold_u{u1:02d}.npz'
                    checkpoints['P3_SEVERE_HOLD']=dict(file=sh_name,unroll=u1,
                        param_sha256=u_sum['param_sha256'],cp4_head_sha256=cp4_head_sha,
                        treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,receipt=pack_checkpoint(u1,sh_name))
                status='HOLD_P3_SEVERE_FATAL_NO_PROGRESS';break
        else:
            # Durable final collector resume snapshot BEFORE evaluation.
            es=cstate['env_state']
            resume_arrays=dict(
                qpos=np.asarray(es.data.qpos),qvel=np.asarray(es.data.qvel),ctrl=np.asarray(es.data.ctrl),
                time=np.asarray(es.data.time),m1_tick=np.asarray(es.info['m1_tick']),
                m1_index=np.asarray(es.info['m1_index']),m1_history=np.asarray(es.info['m1_history']),
                m1_raw=np.asarray(es.info['m1_raw']),m1_clipped=np.asarray(es.info['m1_clipped']),
                m1_last_qd=np.asarray(es.info['m1_last_qd']),m1_last_force=np.asarray(es.info['m1_last_force']),
                m1_last_height=np.asarray(es.info['m1_last_height']),m1_last_torque=np.asarray(es.info['m1_last_torque']),
                m1_chatter_run=np.asarray(es.info['m1_chatter_run']),episode_steps=np.asarray(es.info['steps']),
                episode_ticks=np.asarray(cstate['episode_ticks']),bilat_dwell=np.asarray(cstate['bilat_dwell']),
                term_heights=np.asarray(cstate['term_heights']),
                control_counter=np.asarray(cstate['control_counter']),reg_scale=np.asarray(cstate['reg_scale']),
                rng_key=np.asarray(cstate['rng_key']))
            resume_receipt=humanup_m1_save_checkpoint(slot,'p3_collector_state_resume.npz',resume_arrays)
            del collector;jax.clear_caches()
            # Primary durable evaluation under trained B_DIRECT_CP4_PRIOR_RESIDUAL mapping + raw trajectory export.
            eval_p3,raw_traces=rt.humanup_m1_evaluate_policy(jax,jp,task,fallen_tpl,standing_tpl,anchor,params,
                cstate['norm_mean'],cstate['norm_var'],HUMANUP_M1_R2_GATES,
                p3_arm='B',prior_head=prior_head,capture_traces=True)
            rt.record(slot/'eval_report.json',eval_p3)
            traj_arrays,traj_index=humanup_m1_p3_pack_eval_traces(eval_p3,raw_traces,
                arm='B_prior',digest=digest,param_sha=param_digest(params))
            traj_receipt=humanup_m1_save_checkpoint(slot,'eval_trajectories.npz',traj_arrays)
            rt.record(slot/'eval_trajectories_index.json',dict(receipt=traj_receipt,
                treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,cp4_head_sha256=cp4_head_sha,
                trajectories=traj_index))
            status,gate_summary=humanup_m1_p3_eval_status(eval_p3)
            rt.record(slot/'training_metrics.json',dict(selected_arm='B',
                treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,cp4_head_sha256=cp4_head_sha,
                unrolls=unroll_logs,checkpoints=checkpoints,collector_resume=resume_receipt,
                eval_trajectories=traj_receipt,decision_gates=gate_summary,
                normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_end=float(cstate['norm_count']),
                total_wall_s=float(time.monotonic()-t_start),
                warning_count=len(warn_records),warning_origins=warn_records[:64]))
            rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,selected_arm='B',
                treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,cp4_head_sha256=cp4_head_sha,
                roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I / M1-PPO-P3',
                ppo_updates=ppo_updates_cum,history_updates=hist_updates_cum,
                optimizer_updates=ppo_updates_cum+hist_updates_cum,local_rma_counter=int(rma_counter),
                transitions=transitions_done,
                normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_end=float(cstate['norm_count']),
                checkpoints=checkpoints,collector_resume=resume_receipt,eval_trajectories=traj_receipt,
                decision_gates=gate_summary,
                eval_summary={k:{kk:vv for kk,vv in v.items() if kk!='episodes'} for k,v in eval_p3.items()},
                training_authorized=True,scientific_recovery=False,
                unique_reset_states=2,warning_count=len(warn_records)))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return
        # Early HOLD or technical stop inside training loop (records ACTUAL updates & transitions).
        rt.record(slot/'training_metrics.json',dict(selected_arm='B',
            treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,cp4_head_sha256=cp4_head_sha,
            unrolls=unroll_logs,checkpoints=checkpoints,normalizer_count_start=float(cp4_state['norm_count']),
            normalizer_count_end=float(cstate['norm_count']),
            total_wall_s=float(time.monotonic()-t_start),warning_count=len(warn_records),warning_origins=warn_records[:64]))
        rt.record(slot/'complete.json',dict(status=status,plan_sha256=digest,selected_arm='B',
            treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,cp4_head_sha256=cp4_head_sha,
            roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I / M1-PPO-P3',
            ppo_updates=ppo_updates_cum,history_updates=hist_updates_cum,
            optimizer_updates=ppo_updates_cum+hist_updates_cum,local_rma_counter=int(rma_counter),
            transitions=transitions_done,
            normalizer_count_start=float(cp4_state['norm_count']),normalizer_count_end=float(cstate['norm_count']),
            checkpoints=checkpoints,training_authorized=True,scientific_recovery=False,warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        # Correctness fix (Section 5): record ACTUAL optimizer updates & transitions executed before exception!
        rt.record(slot/'complete.json',dict(status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,cp4_head_sha256=cp4_head_sha,
            ppo_updates=ppo_updates_cum,history_updates=hist_updates_cum,
            optimizer_updates=ppo_updates_cum+hist_updates_cum,transitions=transitions_done,
            checkpoints=checkpoints,training_authorized=(mode=='run'),scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


# Stage I — Actuator-targeted exploration check (HELD, 0 optimizer updates, parent = final P3 CP4)
HUMANUP_M1_PPO_P3_ACT_PARENT='eb5eed9a90dcb7d43fcbc5b431097d96b2f977b3'
HUMANUP_M1_PPO_P3_RUN_SIZE=63228361
HUMANUP_M1_PPO_P3_RUN_SHA='b0c61670db43b743d7cca4795e920f397547752087d2a4597c07f06b8175f29f'
HUMANUP_M1_PPO_P3_RUN_DIGEST='865219dda21b69a7aab8ed1940e7ca823af19fe660121178ddcbf32b99d34740'
HUMANUP_M1_PPO_P3_RUN_COMPLETE_SHA='83de59db7c8efd75473ba954521e0dac3c3cfbf7a239d303d58b1bcb754b042b'
HUMANUP_M1_PPO_P3_RUN_CP4_SHA='24f0beba85a487147f026b9b304f8599810277d51a1426f7d1999b30229bd3c9'
HUMANUP_M1_PPO_P3_RUN_CP4_PARAM_SHA='97b532aa53d3d3fbf7df117c226ed865b276730a193bc26938003692dd238f1a'
HUMANUP_M1_PPO_P3_RUN_PRIOR_HEAD_SHA='c5a2546d956428449a9139cb03649a138e891b6a5092b796c7a03d44a702be59'
HUMANUP_M1_PPO_P3_RUN_CSR_SHA='9558ec8514561feb6bc6cfc6c352eacdfebea3d08a8eb2293a8be3471d6ac184'
HUMANUP_M1_PPO_P3_RUN_BANK_SHA='de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99'
HUMANUP_M1_PPO_P3_RUN_MODEL_SHA='118fd146adcc6e67c853b1076e1d0f564b08359ccf820e1c8a91ee8e0369c517'
HUMANUP_M1_PPO_P3_RUN_SOURCE_SHA='7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075'
HUMANUP_M1_PPO_P3_RUN_TREATMENT_SHA='e66de5fef1d42c06806906054ee0ab21ad2f1784526a36ef64108e4e8ab63b2f'
HUMANUP_M1_PPO_P3_RUN_EVAL_TRAJ_SHA='894330d97f13050e8817afbef0d44e0f7992ffe80b91d44d5ad975ccbb792826'
HUMANUP_M1_PPO_P3_RUN_EVAL_REP_SHA='a9972ee96852f240bbb64c312b9c69b4ff20937eb0c3745fa612120949dee310'
HUMANUP_M1_PPO_P3_RUN_METRICS_SHA='92d6f2cacb05e5846b422f252786df6f85584478b939ddcf7f23d9f8bdef68b1'


def humanup_m1_ppo_p3_run_prior(p3_run_path):
    """Authenticate consumed P3 run archive iarl_humanup_m1_ppo_p3_run_a6IICtSh.tar.gz
    (HOLD_MOTION_DISCOVERY) and extract its final 104-key P3 CP4 checkpoint + reset bank.
    Never accepts P1 CP4 or P2 HOLD as substitute; never uses allow_pickle=True.
    """
    path=Path(p3_run_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_PPO_P3_RUN_SIZE,
         'M1_PPO_P3_RUN_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_PPO_P3_RUN_SHA,'M1_PPO_P3_RUN_HASH')
    prefix='iarl_humanup_m1_ppo_p3_run_'+HUMANUP_M1_PPO_P3_RUN_DIGEST
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_PPO_P3_RUN_UNSAFE')
            if member.isfile():
                need(member.size<64*1024**2,'M1_PPO_P3_RUN_MEMBER_SIZE')
                files[member.name]=tf.extractfile(member).read()
    expected_pins={
        'plan.json':HUMANUP_M1_PPO_P3_RUN_DIGEST,
        'complete.json':HUMANUP_M1_PPO_P3_RUN_COMPLETE_SHA,
        'p3_cp4_0640_5242880.npz':HUMANUP_M1_PPO_P3_RUN_CP4_SHA,
        'p3_collector_state_resume.npz':HUMANUP_M1_PPO_P3_RUN_CSR_SHA,
        'teacher_reset_bank.npz':HUMANUP_M1_PPO_P3_RUN_BANK_SHA,
        'model.json':HUMANUP_M1_PPO_P3_RUN_MODEL_SHA,
        'source_contract.json':HUMANUP_M1_PPO_P3_RUN_SOURCE_SHA,
        'control_treatment.json':HUMANUP_M1_PPO_P3_RUN_TREATMENT_SHA,
        'eval_trajectories.npz':HUMANUP_M1_PPO_P3_RUN_EVAL_TRAJ_SHA,
        'eval_report.json':HUMANUP_M1_PPO_P3_RUN_EVAL_REP_SHA,
        'training_metrics.json':HUMANUP_M1_PPO_P3_RUN_METRICS_SHA}
    for req,hpin in expected_pins.items():
        key=prefix+'/'+req
        need(key in files and rt.sha(files[key])==hpin,'M1_PPO_P3_RUN_PIN:'+req)
    plan=json.loads(files[prefix+'/plan.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    model=json.loads(files[prefix+'/model.json'])
    source=json.loads(files[prefix+'/source_contract.json'])
    treatment=json.loads(files[prefix+'/control_treatment.json'])
    need(plan.get('schema')=='IARL_HUMANUP_M1_PPO_P3_TRAIN_2'
         and plan.get('source')==HUMANUP_M1_PPO_P3_ACT_PARENT
         and plan.get('treatment_mode')==HUMANUP_M1_PPO_P3_TREATMENT_MODE
         and complete.get('plan_sha256')==HUMANUP_M1_PPO_P3_RUN_DIGEST
         and complete.get('status')=='HOLD_MOTION_DISCOVERY'
         and complete.get('ppo_updates')==400 and complete.get('history_updates')==20
         and complete.get('local_rma_counter')==21 and complete.get('transitions')==5242880
         and not complete.get('scientific_recovery')
         and complete['checkpoints']['P3_CP4']['param_sha256']==HUMANUP_M1_PPO_P3_RUN_CP4_PARAM_SHA
         and complete['checkpoints']['P3_CP4']['cp4_head_sha256']==HUMANUP_M1_PPO_P3_RUN_PRIOR_HEAD_SHA,
         'M1_PPO_P3_RUN_CONTRACT')
    with np.load(io.BytesIO(files[prefix+'/p3_cp4_0640_5242880.npz']),allow_pickle=False) as z:
        cp4={k:np.array(z[k]) for k in z.files}
    need(len(cp4)==104,'M1_PPO_P3_CP4_KEY_COUNT')
    with np.load(io.BytesIO(files[prefix+'/teacher_reset_bank.npz']),allow_pickle=False) as z:
        bank={k:np.array(z[k]) for k in z.files}
    evidence=dict(
        archive=pin(raw),source=HUMANUP_M1_PPO_P3_ACT_PARENT,
        plan_sha256=HUMANUP_M1_PPO_P3_RUN_DIGEST,
        complete_sha256=HUMANUP_M1_PPO_P3_RUN_COMPLETE_SHA,
        cp4_sha256=HUMANUP_M1_PPO_P3_RUN_CP4_SHA,
        cp4_param_sha256=HUMANUP_M1_PPO_P3_RUN_CP4_PARAM_SHA,
        prior_head_sha256=HUMANUP_M1_PPO_P3_RUN_PRIOR_HEAD_SHA,
        collector_resume_sha256=HUMANUP_M1_PPO_P3_RUN_CSR_SHA,
        bank_sha256=HUMANUP_M1_PPO_P3_RUN_BANK_SHA,
        model_sha256=HUMANUP_M1_PPO_P3_RUN_MODEL_SHA,
        source_contract_sha256=HUMANUP_M1_PPO_P3_RUN_SOURCE_SHA,
        treatment_sha256=HUMANUP_M1_PPO_P3_RUN_TREATMENT_SHA,
        eval_trajectories_sha256=HUMANUP_M1_PPO_P3_RUN_EVAL_TRAJ_SHA,
        eval_report_sha256=HUMANUP_M1_PPO_P3_RUN_EVAL_REP_SHA,
        training_metrics_sha256=HUMANUP_M1_PPO_P3_RUN_METRICS_SHA,
        status=complete['status'],transitions=5242880,
        ppo_updates=400,history_updates=20,rma_counter=21,
        scientific_recovery=False,consumed=True)
    return evidence,cp4,bank,treatment,model,source,plan


def humanup_m1_ppo_p3_load_cp4(cp4_arrays,jax,jp):
    """Restore frozen final P3 CP4 checkpoint (104-key NPZ) with strict pin verification:
    trained params (including unchanged params['std'] > 0), frozen P1 CP4 prior head,
    normalizer (mean, var > 0, count == 10493953.0), reg_scale, and Adam/RMA counter integrity.
    """
    need(len(cp4_arrays)==104,'M1_PPO_P3_CP4_SCHEMA_COUNT')
    for k,v in cp4_arrays.items():
        arr=np.asarray(v)
        if np.issubdtype(arr.dtype,np.floating):
            need(bool(np.isfinite(arr).all()),'M1_PPO_P3_CP4_FINITE:'+k)
    tpl_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_SEED+1))
    tpl_ppo=rt.humanup_m1_adam_init(jax,jp,tpl_params,rt.HUMANUP_M1_PPO_GROUPS,rt.HUMANUP_M1_PPO_LR)
    tpl_hist=rt.humanup_m1_adam_init(jax,jp,tpl_params,rt.HUMANUP_M1_HIST_GROUPS,rt.HUMANUP_M1_PPO_LR)
    params=humanup_m1_unflatten_pytree('params',tpl_params,cp4_arrays,xp=jp)
    ppo_opt=humanup_m1_unflatten_pytree('ppo_opt',tpl_ppo,cp4_arrays,xp=jp)
    hist_opt=humanup_m1_unflatten_pytree('hist_opt',tpl_hist,cp4_arrays,xp=jp)
    param_sha=rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(params)))
    need(param_sha==HUMANUP_M1_PPO_P3_RUN_CP4_PARAM_SHA,'M1_PPO_P3_CP4_PARAM_HASH')
    std_np=np.asarray(params['std'],dtype=np.float32)
    need(std_np.shape==(23,) and bool(np.isfinite(std_np).all()) and bool(np.all(std_np>0.)),
         'M1_PPO_P3_CP4_STD_POSITIVE')
    for k in ('cp4_prior_head__w','cp4_prior_head__b','norm_mean','norm_var','norm_count',
              'reg_scale','control_counter','rma_counter','rng_key','opt_key','unroll',
              'ppo_updates','hist_updates'):
        need(k in cp4_arrays,'M1_PPO_P3_CP4_KEY:'+k)
    hw=np.asarray(cp4_arrays['cp4_prior_head__w']);hb=np.asarray(cp4_arrays['cp4_prior_head__b'])
    need(hw.shape==(128,23) and hw.dtype==np.float32 and hb.shape==(23,) and hb.dtype==np.float32,
         'M1_PPO_P3_CP4_HEAD_SHAPE')
    head_sha=rt.sha(hw.tobytes()+hb.tobytes())
    need(head_sha==HUMANUP_M1_PPO_P3_RUN_PRIOR_HEAD_SHA,'M1_PPO_P3_CP4_HEAD_HASH')
    nm=np.asarray(cp4_arrays['norm_mean']);nv=np.asarray(cp4_arrays['norm_var'])
    nc=np.asarray(cp4_arrays['norm_count']);reg=np.asarray(cp4_arrays['reg_scale'])
    ctrl_cnt=int(cp4_arrays['control_counter']);rma_cnt=int(cp4_arrays['rma_counter'])
    unroll=int(cp4_arrays['unroll']);ppo_u=int(cp4_arrays['ppo_updates']);hist_u=int(cp4_arrays['hist_updates'])
    need(nm.shape==(868,) and nm.dtype==np.float32 and bool(np.isfinite(nm).all()),'M1_PPO_P3_CP4_NORM_MEAN')
    need(nv.shape==(868,) and nv.dtype==np.float32 and bool(np.isfinite(nv).all()) and bool(np.all(nv>0.)),
         'M1_PPO_P3_CP4_NORM_VAR')
    need(nc.shape==() and nc.dtype==np.float32 and float(nc)==10493953.0,'M1_PPO_P3_CP4_NORM_COUNT')
    need(reg.shape==() and reg.dtype==np.float32 and bool(np.isfinite(reg)) and .8<=float(reg)<=2.,
         'M1_PPO_P3_CP4_REG_SCALE')
    need(int(ppo_opt['step'])==400 and ppo_u==400 and int(hist_opt['step'])==20 and hist_u==20
         and unroll==20 and ctrl_cnt==640 and rma_cnt==21,'M1_PPO_P3_CP4_COUNTERS')
    return dict(
        params=params,
        prior_head=dict(w=jp.asarray(hw,jp.float32),b=jp.asarray(hb,jp.float32)),
        norm_mean=jp.asarray(nm,jp.float32),norm_var=jp.asarray(nv,jp.float32),norm_count=jp.asarray(nc,jp.float32),
        reg_scale=jp.asarray(reg,jp.float32),
        param_sha256=param_sha,prior_head_sha256=head_sha,
        norm_sha256=rt.sha(nm.tobytes()+nv.tobytes()+nc.tobytes()+reg.tobytes()),
        ppo_updates=ppo_u,hist_updates=hist_u,rma_counter=rma_cnt,
        control_counter=ctrl_cnt,unroll=unroll,
        std_summary=dict(min=float(std_np.min()),mean=float(std_np.mean()),max=float(std_np.max()),
            vector=[float(x) for x in std_np]))


def humanup_m1_p3_paired_score(probe_out,*,frozen_state_verified=True):
    """Prospective pre-declared scorer for Stage I actuator-targeted exploration check.
    Evaluates ALL n_fallen_pairs (failures = no witness, never excluded) on first-episode E and M
    simultaneous >=3-control dwell witnesses, paired A-only/B-only/both/neither contingency +
    exact two-sided McNemar p-value, TECH gate, and relative safety of B vs A.
    Strict fail-closed status precedence:
      1) HOLD_TECHNICAL
      2) HOLD_RELATIVE_SAFETY
      3) GO_REVIEW_STAGE_I_TRAINING (progress_tag = EARLY | MICRO; never authorizes training)
      4) HOLD_NO_VALID_PROGRESS (progress_tag = NONE)
    """
    import math
    def mcnemar_exact_p(a_only,b_only):
        n=int(a_only+b_only)
        if n<=0:return 1.
        k=int(min(a_only,b_only))
        if n<=1000:
            tail=sum(math.comb(n,i) for i in range(k+1))/float(1<<n)
        else:
            log2=math.log(2.)
            tail=sum(math.exp(math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)-n*log2) for i in range(k+1))
        return float(min(1.,2.*tail))
    def contingency(a_flag,b_flag):
        a=np.asarray(a_flag,dtype=bool);b=np.asarray(b_flag,dtype=bool)
        n=int(a.size)
        both=int(np.sum(a&b));a_only=int(np.sum(a&~b))
        b_only=int(np.sum((~a)&b));neither=int(np.sum((~a)&(~b)))
        a_tot=both+a_only;b_tot=both+b_only
        denom=max(n,1)
        return dict(n_pairs=n,both=both,a_only=a_only,b_only=b_only,neither=neither,
            a_total=a_tot,b_total=b_tot,b_minus_a=b_only-a_only,
            a_rate=float(a_tot/denom),b_rate=float(b_tot/denom),
            rate_diff=float((b_tot-a_tot)/denom),
            mcnemar_exact_p=mcnemar_exact_p(a_only,b_only))

    pr=probe_out['pair_records']
    nf_pairs=int(probe_out['n_fallen_pairs'])
    e_tbl=contingency(pr['a_ep1_e_dwell3'][:nf_pairs],pr['b_ep1_e_dwell3'][:nf_pairs])
    m_tbl=contingency(pr['a_ep1_m_dwell3'][:nf_pairs],pr['b_ep1_m_dwell3'][:nf_pairs])
    e1_tbl=contingency(pr['a_ep1_e_hits'][:nf_pairs]>0,pr['b_ep1_e_hits'][:nf_pairs]>0)
    m1_tbl=contingency(pr['a_ep1_m_hits'][:nf_pairs]>0,pr['b_ep1_m_hits'][:nf_pairs]>0)

    early_pass=bool(e_tbl['b_only']>=5 and (e_tbl['b_only']-e_tbl['a_only'])>=5)
    e_no_regression=bool(e_tbl['b_total']>=e_tbl['a_total'])
    micro_pass=bool((not early_pass) and m_tbl['b_only']>=5 and (m_tbl['b_only']-m_tbl['a_only'])>=5 and e_no_regression)
    progress_pass=bool(early_pass or micro_pass)
    a_alone_motion=bool(e_tbl['a_only']>=5 or m_tbl['a_only']>=5)

    tech_checks=dict(
        zero_step_technical_fault=(not bool(probe_out.get('technical_fault',True))),
        partition_conservation_ok=bool(probe_out.get('partition_conservation_ok',False)),
        standing_tick0_parity_ok=bool(probe_out.get('standing_tick0_parity_ok',False)),
        frozen_state_verified=bool(frozen_state_verified),
        pair_init_and_crn_verified=bool(probe_out.get('pair_init_and_crn_verified',False)),
        clock_and_substeps_verified=bool(probe_out.get('clock_and_substeps_verified',False)),
        dispatched_controls_exact=bool(probe_out.get('dispatched_controls_exact',False)))
    tech_ok=all(tech_checks.values())

    cells=probe_out['cells']
    af=cells['A_fallen'];bf=cells['B_fallen']
    ast=cells['A_standing'];bst=cells['B_standing']
    ff_a=float(af['fatal_rate']);ff_b=float(bf['fatal_rate'])
    sf_a=float(ast['fatal_rate']);sf_b=float(bst['fatal_rate'])
    sb_a=float(ast['nf_bilateral_rate']);sb_b=float(bst['nf_bilateral_rate'])
    safety_checks=dict(
        fallen_fatal_rel_le_plus_003=(ff_b<=ff_a+.03+1e-12),
        fallen_fatal_abs_le_010=(ff_b<=.10+1e-12),
        standing_fatal_rel_le_plus_001=(sf_b<=sf_a+.01+1e-12),
        standing_nf_bilateral_ge_minus_002=(sb_b>=sb_a-.02-1e-12))
    relative_safety_ok=all(safety_checks.values())

    if not tech_ok:
        status='HOLD_TECHNICAL';progress_tag='NONE'
        reason='technical invariant breach (fail-closed)'
    elif not relative_safety_ok:
        status='HOLD_RELATIVE_SAFETY'
        progress_tag='EARLY' if early_pass else ('MICRO' if micro_pass else 'NONE')
        reason='relative safety tolerance exceeded by candidate B'
    elif progress_pass:
        status='GO_REVIEW_STAGE_I_TRAINING'
        progress_tag='EARLY' if early_pass else 'MICRO'
        reason='technical PASS + relative safety PASS + paired physical progress witness (trace review & separate owner training GO required)'
    else:
        status='HOLD_NO_VALID_PROGRESS';progress_tag='NONE'
        reason=('A-only motion detected without B advantage; report A, do not force B'
            if a_alone_motion else 'no predeclared paired E/M physical progress advantage for B over A')

    return dict(
        status=status,progress_tag=progress_tag,reason=reason,
        training_authorized=False,scientific_recovery=False,
        tech_ok=tech_ok,tech_checks=tech_checks,
        relative_safety_ok=relative_safety_ok,
        relative_safety=dict(
            checks=safety_checks,
            fallen_fatal_A=ff_a,fallen_fatal_B=ff_b,fallen_fatal_diff=ff_b-ff_a,
            standing_fatal_A=sf_a,standing_fatal_B=sf_b,standing_fatal_diff=sf_b-sf_a,
            standing_nf_bilateral_A=sb_a,standing_nf_bilateral_B=sb_b,standing_nf_bilateral_diff=sb_b-sb_a),
        progress=dict(
            early_pass=early_pass,micro_pass=micro_pass,e_no_regression=e_no_regression,
            progress_pass=progress_pass,a_alone_motion_flag=a_alone_motion,
            E_dwell3=e_tbl,M_dwell3=m_tbl,E_any_1ctrl=e1_tbl,M_any_1ctrl=m1_tbl))


def humanup_m1_ppo_p3_actuator_check(args,*,mode='plan'):
    """P1 — HumanUP Recovery Teacher PPO / Stage I — Actuator-targeted exploration check.
    HELD paired CRN check (0 optimizer/DAgger/normalizer updates) comparing Arm A (isotropic 0.15)
    vs Arm B (14/9 actuator-targeted 0.25/0.15) on frozen final P3 CP4 (a6IICtSh).
    Supports --plan and --check ONLY; training code remains HOLD pending review + separate owner GO.
    """
    import time, warnings
    need(mode in ('plan','check'),'M1_PPO_P3_ACT_MODE')
    expected_len=5 if mode=='plan' else 6
    need(len(args)==expected_len,
         'M1_PPO_P3_ACT_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE M1_P3_RUN_ARCHIVE [DIGEST]')
    r5_ev,bank_r5,anchor,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    p3_ev,p3_cp4_raw,bank_p3,treatment_p3,p3_model,p3_source,p3_plan=humanup_m1_ppo_p3_run_prior(args[4])
    need(all(np.array_equal(bank_r5[k],bank_p3[k]) for k in bank_r5)
         and treatment_r5==treatment_p3
         and rt.canonical(r5_model)==rt.canonical(p3_model)
         and rt.canonical(r5_source)==rt.canonical(p3_source),'M1_PPO_P3_ACT_R5_P3_DRIFT')
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_PPO_P3_ACT_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_PPO_P3_ACT_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_PPO_P3_ACT_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_PPO_P3_ACT_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_PPO_P3_ACT_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
    mj,m,binding=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source)
    need(rt.canonical(binding)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_PPO_P3_ACT_MODEL_DRIFT')
    active_binding,active_treatment=humanup_m1_r43_treatment(binding)
    need(active_treatment==treatment_r5,'M1_PPO_P3_ACT_TREATMENT_DRIFT')
    model_raw=rt.canonical(binding);source_raw=rt.canonical(source)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_raw),flush=True)

    cp4_state=humanup_m1_ppo_p3_load_cp4(p3_cp4_raw,jax,jp)
    b_scale_vec,_,_,scale_meta=rt.humanup_m1_p3_actuator_scale_vector(active_binding['joints'])
    body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,m,active_binding)

    def param_digest(p):
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
    def head_digest(h):
        return rt.sha(np.asarray(h['w'],np.float32).tobytes()+np.asarray(h['b'],np.float32).tobytes())
    def norm_digest(nm,nv,nc,rg):
        return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()
            +np.asarray(nc,np.float32).tobytes()+np.asarray(rg,np.float32).tobytes())

    source_pins={f:rt.receipt(rt.ROOT/f) for f in (
        'research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py',
        'research/active_recovery/terrain_runtime.py')}
    n_f_pairs=rt.HUMANUP_M1_P3_ACT_FALLEN_PAIRS
    n_s_pairs=rt.HUMANUP_M1_P3_ACT_STANDING_PAIRS
    n_pairs=n_f_pairs+n_s_pairs
    n_lanes=2*n_pairs
    horizon=rt.HUMANUP_M1_P3_ACT_HORIZON
    chunk_len=rt.HUMANUP_M1_P3_ACT_CHUNK
    max_controls=n_lanes*horizon
    plan=dict(
        schema='IARL_HUMANUP_M1_PPO_P3_ACTUATOR_CHECK_1',
        roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — Actuator-targeted exploration check',
        treatment_mode=HUMANUP_M1_PPO_P3_TREATMENT_MODE,
        hypothesis='Selective exploration of actuator reserve (14 hip/shoulder/elbow @ 0.25 vs 9 knee/ankle/waist @ 0.15) increases valid useful whole-body motion vs isotropic 0.15 baseline on frozen P3 CP4',
        source=head,launcher_sha256=launcher,source_pins=source_pins,
        prior_m1_r5=r5_ev,prior_m1_p3_run=p3_ev,evidence=evidence,native=native,
        model_receipt_sha256=rt.sha(model_raw),source_contract_sha256=rt.sha(source_raw),
        treatment=active_treatment,clock=binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        parent_checkpoint=dict(
            name='p3_cp4_0640_5242880.npz',
            param_sha256=cp4_state['param_sha256'],
            prior_head_sha256=cp4_state['prior_head_sha256'],
            norm_sha256=cp4_state['norm_sha256'],
            norm_count=float(cp4_state['norm_count']),
            reg_scale=float(cp4_state['reg_scale']),
            std_summary=cp4_state['std_summary'],
            frozen=True),
        scale_contract=dict(
            arm_A_fallen_std_scale=float(rt.HUMANUP_M1_P3_FALLEN_STD),
            arm_B_fallen_std_scale=scale_meta,
            standing_std_scale=float(rt.HUMANUP_M1_P3_STANDING_STD),
            local_adaptation_not_source_exact=True,
            cap_unchanged=True),
        body_ground_partition=body_group_manifest,
        paired_probe=dict(
            actor='privileged',
            vectorized_batch_lanes=n_lanes,
            total_pairs=n_pairs,fallen_pairs=n_f_pairs,standing_pairs=n_s_pairs,
            fallen_lanes=2*n_f_pairs,standing_lanes=2*n_s_pairs,
            horizon_controls_per_lane=horizon,chunk_controls=chunk_len,chunks=horizon//chunk_len,
            blanket_reset_at_32=False,
            max_dispatched_controls=max_controls,
            max_actual_native_substeps=20*max_controls,
            crn_seed=int(rt.HUMANUP_M1_P3_ACT_CRN_SEED),
            unique_physical_reset_states=2),
        prospective_scorer=dict(
            e_root_z_ge=float(rt.HUMANUP_M1_P2_EARLY_ROOT_Z),
            e_head_z_ge=float(rt.HUMANUP_M1_P2_EARLY_HEAD_Z),
            m_root_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA),
            m_head_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA),
            simultaneous_dwell_controls=int(rt.HUMANUP_M1_P3_ACT_DWELL_CONTROLS),
            min_b_only_pairs=5,min_b_minus_a_pairs=5,
            micro_requires_no_e_regression=True,
            relative_safety=dict(
                fallen_fatal_rel_tol=.03,fallen_fatal_abs_cap=.10,
                standing_fatal_rel_tol=.01,standing_nf_bilateral_rel_tol=.02)),
        resource_contract=dict(
            watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
            max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
        optimizer_updates=0,normalizer_updates=0,
        training_code_status='HOLD',training_authorized=False,scientific_recovery=False)
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_M1_P3_ACT_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_ACTUATOR_EXPLORATION_CHECK_4096PAIRS_64CTRL_ZERO_OPTIMIZER',flush=True)
    if mode=='plan':return
    need(args[5]==digest,'M1_PPO_P3_ACT_CHECK_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_m1_ppo_p3_act_check_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
    rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank_r5)

    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank_r5,active_binding,humanup_m1_world_contact,
            HUMANUP_M1_R2_GATES,r5=True,body_group_ids=body_group_ids)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        keys5=humanup_m1_key_bank(jax,jp)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5=jax.jit(task.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_PPO_P3_ACT_TEMPLATE_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()

        t0=time.monotonic()
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            probe_out=rt.humanup_m1_p3_paired_actuator_probe(
                jax,jp,task,fallen_tpl,standing_tpl,anchor,active_binding['limits'],gates_run,
                cp4_state['params'],cp4_state['prior_head'],
                cp4_state['norm_mean'],cp4_state['norm_var'],cp4_state['reg_scale'],b_scale_vec,
                n_fallen_pairs=n_f_pairs,n_standing_pairs=n_s_pairs,
                horizon=horizon,chunk_len=chunk_len,seed=rt.HUMANUP_M1_P3_ACT_CRN_SEED,
                joints=active_binding['joints'])
        t_probe=float(time.monotonic()-t0)
        record_warnings('paired_actuator_probe',cw)

        frozen_ok=bool(
            param_digest(cp4_state['params'])==cp4_state['param_sha256']
            and head_digest(cp4_state['prior_head'])==cp4_state['prior_head_sha256']
            and norm_digest(cp4_state['norm_mean'],cp4_state['norm_var'],cp4_state['norm_count'],cp4_state['reg_scale'])==cp4_state['norm_sha256'])
        score=humanup_m1_p3_paired_score(probe_out,frozen_state_verified=frozen_ok)
        status=score['status']

        ep1_receipt=humanup_m1_save_checkpoint(slot,'paired_first_episode.npz',probe_out['pair_records'])
        traces_receipt=humanup_m1_save_checkpoint(slot,'matched_traces.npz',probe_out['matched_traces'])
        rt.record(slot/'matched_traces_index.json',dict(
            receipt=traces_receipt,crn_seed=int(rt.HUMANUP_M1_P3_ACT_CRN_SEED),
            reset_witness=probe_out['reset_witness'],
            body_ground_groups=list(rt.HUMANUP_M1_GROUND_LOAD_GROUPS),
            traces=probe_out['matched_traces_index']))
        probe_report=dict(
            schema='IARL_HUMANUP_M1_PPO_P3_ACTUATOR_CHECK_REPORT_1',
            roadmap_stage=plan['roadmap_stage'],
            plan_sha256=digest,
            wall_s=t_probe,
            effective_sps=float(probe_out['dispatched_controls']/max(t_probe,1e-6)),
            dispatched_controls=probe_out['dispatched_controls'],
            expected_dispatched_controls=probe_out['expected_dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            max_allowed_substeps=probe_out['max_allowed_substeps'],
            crn_seed=probe_out['crn_seed'],
            frozen_state_verified=frozen_ok,
            technical_fault=probe_out['technical_fault'],
            raw_step_technical_fault=probe_out['raw_step_technical_fault'],
            partition_errors=probe_out['partition_errors'],
            standing_tick0_parity_ok=probe_out['standing_tick0_parity_ok'],
            standing_tick0_max_abs_a_env=probe_out['standing_tick0_max_abs_a_env'],
            standing_tick0_max_abs_qpos=probe_out['standing_tick0_max_abs_qpos'],
            reset_witness=probe_out['reset_witness'],
            decision=score,
            cells=probe_out['cells'],
            paired_first_episode=ep1_receipt,
            matched_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records),warning_origins=warn_records[:64])
        rt.record(slot/'paired_probe_report.json',probe_report)
        rt.record(slot/'complete.json',dict(
            status=status,progress_tag=score['progress_tag'],reason=score['reason'],
            plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],
            parent_cp4_param_sha256=cp4_state['param_sha256'],
            parent_prior_head_sha256=cp4_state['prior_head_sha256'],
            dispatched_controls=probe_out['dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            wall_s=t_probe,
            decision=score,
            paired_probe_report=rt.receipt(slot/'paired_probe_report.json'),
            paired_first_episode=ep1_receipt,
            matched_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(
            status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


# P1 Stage I — HumanUP Environment Mapping (Candidate B ONLY, Direct Gaussian, 0 optimizer)
HUMANUP_M1_S1_ENV_PARENT='1673b10e5e1cbb8a533dc6af859721a915c845fb'
HUMANUP_M1_ACT_CHECK_SIZE=666475
HUMANUP_M1_ACT_CHECK_SHA='3f01924333cb4ddb81dbfdcfb11252d1b04a538e21538d4b0edb5a3fda1fa81c'
HUMANUP_M1_ACT_CHECK_DIGEST='3d1a492086e3198bb49af04bd1f175bbb889d16c9951c44de831aa59d1ec656c'
HUMANUP_M1_ACT_CHECK_REPORT_SHA='d66b0a95a58f81cabe67cbc884fe308fa8bce4688631901f75368f65cd9d742a'
HUMANUP_M1_ACT_CHECK_COMPLETE_SHA='4392647fb9924ae61de5f9d234f24c6acdb4319c075bb111edf629e67ebfc8d3'
HUMANUP_M1_S1_ENV_MIN_RECOVERED_LANES=5
HUMANUP_M1_S1_ENV_MIN_MOTION_LANES=5
HUMANUP_M1_S1_ENV_HARD_COLLAPSE_LE5_RATE=.90
HUMANUP_M1_S1_ENV_HARD_JOINT_SYS_RATE=.25


def humanup_m1_act_check_historical_ref(act_check_path,expected_model_sha,expected_source_sha):
    """Authenticate consumed actuator-targeted exploration check archive (wP9JR4A7) as
    descriptive historical reference ONLY (preserving HOLD_TECHNICAL verbatim; NEVER rewrites
    HOLD to PASS and NEVER serves as a matched counterfactual for the new direct-Gaussian check).
    """
    path=Path(act_check_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_ACT_CHECK_SIZE,
         'M1_ACT_CHECK_HIST_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_ACT_CHECK_SHA,'M1_ACT_CHECK_HIST_HASH')
    prefix='iarl_humanup_m1_ppo_p3_act_check_'+HUMANUP_M1_ACT_CHECK_DIGEST
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_ACT_CHECK_HIST_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_ACT_CHECK_HIST_MEMBER_SIZE')
                files[member.name]=tf.extractfile(member).read()
    for req,hpin in (('plan.json',HUMANUP_M1_ACT_CHECK_DIGEST),
                     ('complete.json',HUMANUP_M1_ACT_CHECK_COMPLETE_SHA),
                     ('paired_probe_report.json',HUMANUP_M1_ACT_CHECK_REPORT_SHA),
                     ('model.json',expected_model_sha),
                     ('source_contract.json',expected_source_sha)):
        key=prefix+'/'+req
        need(key in files and rt.sha(files[key])==hpin,'M1_ACT_CHECK_HIST_PIN:'+req)
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/paired_probe_report.json'])
    need(plan.get('source')==HUMANUP_M1_S1_ENV_PARENT
         and comp.get('status')=='HOLD_TECHNICAL'
         and comp.get('plan_sha256')==HUMANUP_M1_ACT_CHECK_DIGEST
         and comp.get('optimizer_updates')==0 and not comp.get('training_authorized'),'M1_ACT_CHECK_HIST_CONTRACT')
    # Verify NPZ members finite & allow_pickle=False
    for npz_req in ('paired_first_episode.npz','matched_traces.npz'):
        need(prefix+'/'+npz_req in files,'M1_ACT_CHECK_HIST_MISSING:'+npz_req)
        with np.load(io.BytesIO(files[prefix+'/'+npz_req]),allow_pickle=False) as z:
            for k in z.files:
                arr=np.asarray(z[k])
                if np.issubdtype(arr.dtype,np.floating):
                    need(bool(np.isfinite(arr).all()),'M1_ACT_CHECK_HIST_FINITE:'+npz_req+':'+k)
    af=rep['cells']['A_fallen'];bf=rep['cells']['B_fallen']
    return dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_ACT_CHECK_DIGEST,
        complete_sha256=HUMANUP_M1_ACT_CHECK_COMPLETE_SHA,
        paired_probe_report_sha256=HUMANUP_M1_ACT_CHECK_REPORT_SHA,
        status='HOLD_TECHNICAL',standing_tick0_max_abs_qpos=rep.get('standing_tick0_max_abs_qpos'),
        standing_tick0_max_abs_a_env=rep.get('standing_tick0_max_abs_a_env'),
        descriptive_historical_reference_not_matched_counterfactual=True,
        historical_summary=dict(
            A_fallen_fatal_rate=af['fatal_rate'],B_fallen_fatal_rate=bf['fatal_rate'],
            A_fallen_joint_fault=af['fault_causes']['joint_fault'],B_fallen_joint_fault=bf['fault_causes']['joint_fault'],
            A_fallen_ep1_survived_64=af['first_episode']['survived_full_horizon_count'],
            B_fallen_ep1_survived_64=bf['first_episode']['survived_full_horizon_count'],
            A_fallen_ep1_max_root_z=af['first_episode']['max_nf_max_root_z'],
            B_fallen_ep1_max_root_z=bf['first_episode']['max_nf_max_root_z']))


def humanup_m1_stage1_env_map_score(probe_out,*,frozen_state_verified=True):
    """Prospective pre-declared decision scorer for P1 Stage I — HumanUP Environment Mapping
    (Candidate B ONLY, direct Gaussian, 0 optimizer updates).
    Strict fail-closed precedence (training_authorized=False, scientific_recovery=False ALWAYS):
      1) HOLD_TECHNICAL (any technical/conservation/clock/accounting/frozen/B-only ABI fault)
      2) HOLD_HARD_FAULT_DOMINATED (early hard physical collapse or systematic severe joint abort)
      3) GO_REVIEW_STAGE_I_TRAINING (evidence_tag = EARLY | MICRO | OPPORTUNITY_ONLY)
      4) HOLD_ENVIRONMENT_NO_PROGRESS (insufficient recovered opportunity and no E/M lift)
    Never uses paired McNemar or legacy P3 relative safety deltas; separates source-learning vs
    legacy-strict E/M witnesses.
    """
    tech_checks=dict(
        zero_step_technical_fault=(not bool(probe_out.get('technical_fault',True))),
        partition_conservation_ok=bool(probe_out.get('partition_conservation_ok',False)),
        reset_abi_verified=bool(probe_out.get('reset_abi_verified',False)),
        clock_and_substeps_verified=bool(probe_out.get('clock_and_substeps_verified',False)),
        dispatched_controls_exact=bool(probe_out.get('dispatched_controls_exact',False)),
        frozen_state_verified=bool(frozen_state_verified),
        candidate_b_only_verified=(probe_out.get('mode')=='CANDIDATE_B_ONLY_HUMANUP_ENV_MAPPING'))
    tech_ok=all(tech_checks.values())

    f=probe_out['strata']['fallen'];s=probe_out['strata']['standing']
    f_ep1=f['first_episode']
    opp_all=f_ep1['recovered_opportunities']['all_old_triggers']
    opp_jnt=f_ep1['recovered_opportunities']['joint_only_first']
    opp_tim=f_ep1['recovered_opportunities']['timing_only_first']
    ms_src=f_ep1['milestones_source_learning_valid']
    ms_leg=f_ep1['milestones_legacy_strict_valid']
    ms_only=f_ep1['milestones_source_only_admitted_residual']
    dpl_rew=f['dof_pos_limits_reward']

    sustained_ge3=int(opp_all['sustained_ge3_post_trigger_lanes'])
    e_src=int(ms_src['E_dwell3_lanes']);m_src=int(ms_src['M_dwell3_lanes'])
    e_leg=int(ms_leg['E_dwell3_lanes']);m_leg=int(ms_leg['M_dwell3_lanes'])
    ep1_med=f_ep1['survival_controls_dist']['median']
    h_le5_rate=float(f_ep1['hard_phys_abort_le5_rate'])
    h_jnt_rate=float(f_ep1['hard_joint_abort_rate'])

    hard_collapse=bool((ep1_med is not None and ep1_med<=5. and h_le5_rate>=HUMANUP_M1_S1_ENV_HARD_COLLAPSE_LE5_RATE))
    hard_joint_sys=bool(h_jnt_rate>=HUMANUP_M1_S1_ENV_HARD_JOINT_SYS_RATE)
    no_hard_dom=not (hard_collapse or hard_joint_sys)
    learning_signal_ok=bool(dpl_rew['unscaled_raw_max']>=0. and f['controls']['completed_20sub']>0)

    if not tech_ok:
        status='HOLD_TECHNICAL';tag='NONE'
        reason='technical integrity or accounting invariant breach (fail-closed)'
    elif not no_hard_dom:
        status='HOLD_HARD_FAULT_DOMINATED';tag='NONE'
        reason=('systematic hard joint abort rate >= 25% of fallen first episodes'
            if hard_joint_sys else 'hard physical aborts dominate initial exposure (median<=5 & >=90% hard abort <=5 controls)')
    elif e_src>=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES:
        status='GO_REVIEW_STAGE_I_TRAINING';tag='EARLY'
        reason='technical PASS + >=5 unique fallen lanes sustained E (dwell>=3) under Stage I env mapping (review source-only vs legacy-strict traces; training_authorized=False)'
    elif m_src>=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES:
        status='GO_REVIEW_STAGE_I_TRAINING';tag='MICRO'
        reason='technical PASS + >=5 unique fallen lanes sustained M (dwell>=3) under Stage I env mapping (review source-only vs legacy-strict traces; training_authorized=False)'
    elif sustained_ge3>=HUMANUP_M1_S1_ENV_MIN_RECOVERED_LANES and learning_signal_ok:
        status='GO_REVIEW_STAGE_I_TRAINING';tag='OPPORTUNITY_ONLY'
        reason='technical PASS + >=5 unique fallen lanes sustained >=3 valid controls after old-would-stop triggers with active learning signal (no random-policy E/M lift; send for Owner/ChatGPT decision on small fresh direct-Gaussian PPO pilot)'
    else:
        status='HOLD_ENVIRONMENT_NO_PROGRESS';tag='NONE'
        reason='insufficient recovered post-trigger opportunity (<5 unique fallen lanes sustaining >=3 valid controls) and <5 E/M lanes'

    return dict(
        status=status,evidence_tag=tag,reason=reason,
        training_authorized=False,scientific_recovery=False,
        tech_ok=tech_ok,tech_checks=tech_checks,
        hard_fault_screen=dict(
            passed=no_hard_dom,hard_collapse_le5=hard_collapse,hard_joint_systematic=hard_joint_sys,
            fallen_ep1_median_survival=ep1_med,fallen_hard_abort_le5_rate=h_le5_rate,
            fallen_hard_joint_abort_rate=h_jnt_rate,
            hard_collapse_le5_threshold=HUMANUP_M1_S1_ENV_HARD_COLLAPSE_LE5_RATE,
            hard_joint_sys_threshold=HUMANUP_M1_S1_ENV_HARD_JOINT_SYS_RATE),
        recovered_opportunities=dict(
            min_lanes_screen=HUMANUP_M1_S1_ENV_MIN_RECOVERED_LANES,
            all_old_triggers=opp_all,joint_only_first=opp_jnt,timing_only_first=opp_tim),
        motion_witnesses=dict(
            min_lanes_screen=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES,
            source_learning_valid=ms_src,legacy_strict_valid=ms_leg,
            source_only_admitted_residual=ms_only),
        standing_summary=dict(
            ep1_median_survival=s['first_episode']['survival_controls_dist']['median'],
            ep1_survived_full_horizon_lanes=s['first_episode']['survived_full_horizon_lanes'],
            controls_fatal_rate=s['controls']['fatal_rate'],
            nf_bilateral_rate=s['nf_bilateral_rate'],
            max_bilat_dwell=s['max_bilat_dwell'],
            hard_abort_causes=s['hard_abort_causes'],
            source_boundary_terminal=s['controls']['source_boundary_terminal']))


def humanup_m1_stage1_env_map_check(args,*,mode='plan'):
    """P1 — HumanUP Recovery Teacher PPO / Stage I — HumanUP Environment Mapping (Candidate B ONLY).
    Tests isolated Stage I simulation semantics:
      (i) task termination evaluated once at control boundary (substep 20),
      (ii) small finite joint-limit numerical residuals within simulation-only envelope continue
           and incur existing source dof_pos_limits reward instead of immediate fatal.
    Uses fresh direct Gaussian policy (std=1.0, NO anchor/conditioning/CP4 prior), 8,192 B-only
    lanes (6,554 fallen + 1,638 standing) x 64 controls (2x32), ZERO optimizer/normalizer updates.
    Supports --plan and --check ONLY; training remains HOLD pending review + separate owner GO.
    """
    import time, warnings
    need(mode in ('plan','check'),'M1_S1_ENV_MODE')
    expected_len=5 if mode=='plan' else 6
    need(len(args)==expected_len,
         'M1_S1_ENV_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE ACT_CHECK_ARCHIVE [DIGEST]')
    r5_ev,bank_r5,_,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_S1_ENV_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_S1_ENV_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_S1_ENV_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_S1_ENV_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_S1_ENV_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
    mj,m,binding=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source)
    need(rt.canonical(binding)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_S1_ENV_MODEL_DRIFT')
    active_binding,active_treatment=humanup_m1_r43_treatment(binding)
    need(active_treatment==treatment_r5,'M1_S1_ENV_TREATMENT_DRIFT')
    model_raw=rt.canonical(binding);source_raw=rt.canonical(source)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_raw),flush=True)

    # Authenticate consumed wP9JR4A7 actuator check archive (historical descriptive reference ONLY; HOLD_TECHNICAL preserved)
    act_hist_ev=humanup_m1_act_check_historical_ref(args[4],rt.sha(model_raw),rt.sha(source_raw))
    # Compute simulation-only per-joint hard-abort envelope & 7-group ground-only contact partition
    joint_abort_vec,joint_envelope_manifest=rt.humanup_m1_stage1_joint_envelope(
        active_binding['joints'],active_binding['limits'])
    body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,m,active_binding)

    # Fresh source-compatible direct Gaussian RMA initialization (NO CP4 weights, NO anchor/prior/conditioning!)
    init_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
    norm_mean=jp.zeros((868,),jp.float32);norm_var=jp.ones((868,),jp.float32);norm_count=jp.asarray(0.,jp.float32)
    def param_digest(p):
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
    def norm_digest(nm,nv,nc):
        return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()+np.asarray(nc,np.float32).tobytes())
    init_param_sha=param_digest(init_params)
    init_norm_sha=norm_digest(norm_mean,norm_var,norm_count)

    source_pins={f:rt.receipt(rt.ROOT/f) for f in (
        'research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py',
        'research/active_recovery/terrain_runtime.py')}
    source_mapping_ledger=[
        dict(upstream='base/humanoid.py L140-170',
             local_before='terrain_runtime.py humanup_m1_native_environment step(): substep scan aborts on task root checks & >0.00025 rad joint excess',
             local_after='isolated stage1_env_mapping=True mode: 20x1ms PD+torque clip recomputed every substep; task terminal checked once at step 20; hard safety/technical/severe gates still abort immediately',
             intentionally_retained='local q_target hard-range clamp (humanup_m1_action L1697) retained for this targeted check; R43 shoulder yaw Kd=5 retained; PhysX!=MJX contact solver'),
        dict(upstream='base/humanoid.py L279-290, L367-381 & g1waist/g1waist_up.py L187, L572-581',
             local_before='measure() merged root_speed>2.5 | root_z not in [0,1.2] into substep w[fault]',
             local_after='source task boundary (world root_speed>2.5 | root_z<0 | root_z>1.2) evaluated once at substep 20; severe sanity hard gate (>10 m/s, <-0.25 or >3.0 m) remains immediate substep abort; old substep task predicate logged in shadow',
             intentionally_retained='EpisodeWrapper truncates at tick==500 vs upstream >500; local 3mm ground penetration, 0m guard, 8-edge chatter remain immediate substep hard gates'),
        dict(upstream='base/legged_robot.py L565-574, L660-697 & g1waist/g1waist_up.py L824-833',
             local_before='measure() treated any actual joint excess >0.00025 rad as immediate physical fatal',
             local_after='finite compliant residuals <= min(0.020 rad, 0.015*span) continue through substeps and incur existing source dof_pos_limits reward (-5*0.02*reg_scale*sum(max(soft_lo-q,0)+max(q-soft_hi,0))) at boundary; excess > hard_abort_vec aborts immediately; 0.00025 rad retained as strict shadow',
             intentionally_retained='24 source reward weights/formulas unchanged (terrain_recovery.py unchanged); physical joint limits & effort*0.8 caps unchanged; local q_target clamp retained'),
        dict(upstream='g1waist/g1waist_up.py Stage I reset & PPORMA direct Gaussian init',
             local_before='P3 used CP4 warm-start + R43 anchor + frozen CP4 prior head + sigma_scale 0.15/0.25',
             local_after='fresh source-compatible RMA init (seed 2602323, std=1.0), fresh frozen normalizer (mean=0, var=1, count=0), direct Gaussian a_raw=mu_theta(obs)+std*eps, 8,192 B-only lanes (6,554 fallen + 1,638 standing)',
             intentionally_retained='authenticated R43/R5 reset bank (2 unique physical states: 4 fallen aliases + 1 standing); no held-out fall generalization claim')]

    n_f=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN
    n_s=rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING
    n_lanes=n_f+n_s
    horizon=rt.HUMANUP_M1_STAGE1_ENV_MAP_HORIZON
    chunk_len=rt.HUMANUP_M1_STAGE1_ENV_MAP_CHUNK
    max_controls=n_lanes*horizon
    plan=dict(
        schema='IARL_HUMANUP_M1_STAGE1_ENV_MAP_B_CHECK_1',
        roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — HumanUP Environment Mapping',
        mode='CANDIDATE_B_ONLY_HUMANUP_ENV_MAPPING',
        candidate_a_included=False,
        hypothesis='Decoupling control-boundary task termination and admitting small finite MuJoCo compliant joint-limit residuals via existing source dof_pos_limits reward recovers usable movement opportunities that old strict substep termination discarded, without technical or severe physical violations',
        source=head,launcher_sha256=launcher,source_pins=source_pins,
        prior_m1_r5=r5_ev,prior_act_check_historical_ref=act_hist_ev,
        evidence=evidence,native=native,
        model_receipt_sha256=rt.sha(model_raw),source_contract_sha256=rt.sha(source_raw),
        treatment=active_treatment,clock=binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        source_mapping_ledger=source_mapping_ledger,
        joint_envelope=joint_envelope_manifest,
        body_ground_partition=body_group_manifest,
        policy_contract=dict(
            kind='fresh_source_compatible_direct_gaussian_rma',
            actor='privileged',init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
            init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
            normalizer_init='zeros(868)/ones(868)/count=0.0 (frozen, 0 updates)',
            source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
            anchor_used=False,cp4_prior_used=False,posture_conditioning_used=False,
            per_actuator_std_scaling_used=False,hidden_lane_id_used=False),
        check_design=dict(
            candidate_b_only=True,
            vectorized_batch_lanes=n_lanes,fallen_lanes=n_f,standing_lanes=n_s,
            horizon_controls_per_lane=horizon,chunk_controls=chunk_len,chunks=horizon//chunk_len,
            blanket_reset_at_32=False,episode_timeout_controls=rt.HUMANUP_M1_TIMEOUT,
            max_dispatched_controls=max_controls,max_actual_native_substeps=20*max_controls,
            rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            unique_physical_reset_states=2),
        prospective_decision_rules=dict(
            e_root_z_ge=float(rt.HUMANUP_M1_P2_EARLY_ROOT_Z),e_head_z_ge=float(rt.HUMANUP_M1_P2_EARLY_HEAD_Z),
            m_root_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA),
            m_head_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA),
            dwell_controls=int(rt.HUMANUP_M1_P3_ACT_DWELL_CONTROLS),
            min_recovered_post_trigger_lanes=HUMANUP_M1_S1_ENV_MIN_RECOVERED_LANES,
            min_motion_witness_lanes=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES,
            hard_collapse_le5_rate_hold=HUMANUP_M1_S1_ENV_HARD_COLLAPSE_LE5_RATE,
            hard_joint_systematic_rate_hold=HUMANUP_M1_S1_ENV_HARD_JOINT_SYS_RATE,
            source_vs_legacy_strict_separated=True,
            statuses=['HOLD_TECHNICAL','HOLD_HARD_FAULT_DOMINATED','GO_REVIEW_STAGE_I_TRAINING','HOLD_ENVIRONMENT_NO_PROGRESS']),
        resource_contract=dict(
            watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
            max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
        optimizer_updates=0,normalizer_updates=0,
        training_code_status='HOLD',training_authorized=False,scientific_recovery=False)
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_M1_S1_ENV_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_HUMANUP_ENV_MAPPING_B_ONLY_8192X64_DIRECT_GAUSSIAN_ZERO_OPTIMIZER',flush=True)
    if mode=='plan':return
    need(args[5]==digest,'M1_S1_ENV_CHECK_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_m1_s1_env_check_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_raw)
    rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',bank_r5)

    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m,bank_r5,active_binding,humanup_m1_world_contact,
            HUMANUP_M1_R2_GATES,r5=True,body_group_ids=body_group_ids,
            stage1_env_mapping=True,joint_abort_vec=joint_abort_vec)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        keys5=humanup_m1_key_bank(jax,jp)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5=jax.jit(task.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_S1_ENV_TEMPLATE_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()

        t0=time.monotonic()
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            probe_out=rt.humanup_m1_stage1_env_map_probe(
                jax,jp,task,fallen_tpl,standing_tpl,active_binding['limits'],gates_run,
                init_params,norm_mean,norm_var,joint_abort_vec,
                n_fallen=n_f,n_standing=n_s,horizon=horizon,chunk_len=chunk_len,
                seed=rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,joints=active_binding['joints'])
        t_probe=float(time.monotonic()-t0)
        record_warnings('stage1_env_map_probe',cw)

        frozen_ok=bool(param_digest(init_params)==init_param_sha
            and norm_digest(norm_mean,norm_var,norm_count)==init_norm_sha)
        score=humanup_m1_stage1_env_map_score(probe_out,frozen_state_verified=frozen_ok)
        status=score['status']

        ep1_receipt=humanup_m1_save_checkpoint(slot,'env_map_first_episode.npz',probe_out['first_episode_records'])
        traces_receipt=humanup_m1_save_checkpoint(slot,'env_map_witness_traces.npz',probe_out['witness_traces'])
        rt.record(slot/'env_map_witness_index.json',dict(
            receipt=traces_receipt,rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            init_policy_witness=probe_out['init_policy_witness'],
            reset_witness=probe_out['reset_witness'],
            body_ground_groups=list(rt.HUMANUP_M1_GROUND_LOAD_GROUPS),
            traces=probe_out['witness_traces_index']))
        report=dict(
            schema='IARL_HUMANUP_M1_STAGE1_ENV_MAP_B_REPORT_1',
            roadmap_stage=plan['roadmap_stage'],mode=probe_out['mode'],
            plan_sha256=digest,wall_s=t_probe,
            effective_sps=float(probe_out['dispatched_controls']/max(t_probe,1e-6)),
            dispatched_controls=probe_out['dispatched_controls'],
            expected_dispatched_controls=probe_out['expected_dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            max_allowed_substeps=probe_out['max_allowed_substeps'],
            init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
            rollout_seed=probe_out['rollout_seed'],
            init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
            init_policy_witness=probe_out['init_policy_witness'],
            frozen_state_verified=frozen_ok,
            technical_fault=probe_out['technical_fault'],
            raw_step_technical_fault=probe_out['raw_step_technical_fault'],
            partition_errors=probe_out['partition_errors'],
            reset_witness=probe_out['reset_witness'],
            decision=score,strata=probe_out['strata'],
            first_episode_records=ep1_receipt,witness_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records),warning_origins=warn_records[:64])
        rt.record(slot/'env_map_report.json',report)
        rt.record(slot/'complete.json',dict(
            status=status,evidence_tag=score['evidence_tag'],reason=score['reason'],
            plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],mode=probe_out['mode'],
            init_param_sha256=init_param_sha,
            dispatched_controls=probe_out['dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            wall_s=t_probe,decision=score,
            env_map_report=rt.receipt(slot/'env_map_report.json'),
            first_episode_records=ep1_receipt,witness_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(
            status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


# P1 Stage I — Hard-fault mapping (Candidate B ONLY, Direct Gaussian, 0 optimizer)
HUMANUP_M1_S1_HF_PARENT='f893f81daaa47a86e185da7fef193cd78daa8198'
HUMANUP_M1_S1_ENV_BASE_SIZE=1787350
HUMANUP_M1_S1_ENV_BASE_SHA='7f4e74df30efed8e4417c2d2d2f333cdbe6804bdf788d0d74cc88cedf464895f'
HUMANUP_M1_S1_ENV_BASE_DIGEST='92a2b843ac1244e4ba3f25cf12d08d519d7fd0d4815a9d1d645f62ca7c694dd8'
HUMANUP_M1_S1_ENV_BASE_COMPLETE_SHA='95ce6c67af6a00fffbf4d1653c27edf9bef784e49eb59fe454de553aeac03d96'
HUMANUP_M1_S1_ENV_BASE_REPORT_SHA='964583e20aa172ba6f7609904e79b4ed4f5191f7b752761549585330514a2d13'
HUMANUP_M1_S1_HF_MIN_FALLEN_MEDIAN_NF=10.0
HUMANUP_M1_S1_HF_MIN_FALLEN_GE32_RATE=.10
HUMANUP_M1_S1_HF_MIN_STANDING_MEDIAN=3.0
HUMANUP_M1_S1_HF_MIGRATION_HARD_RATE=.25


def humanup_m1_s1_env_baseline_ref(u0_path,expected_model_sha,expected_source_sha):
    """Authenticate consumed Stage I env-mapping baseline B archive (u0fBB4dq) as descriptive
    historical reference ONLY (preserving HOLD_HARD_FAULT_DOMINATED verbatim; NEVER rewrites
    HOLD to PASS and NEVER claims matched causal counterfactual decomposition).
    """
    path=Path(u0_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_ENV_BASE_SIZE,
         'M1_S1_HF_BASE_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_ENV_BASE_SHA,'M1_S1_HF_BASE_HASH')
    prefix='iarl_humanup_m1_s1_env_check_'+HUMANUP_M1_S1_ENV_BASE_DIGEST
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_S1_HF_BASE_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_S1_HF_BASE_MEMBER_SIZE')
                files[member.name]=tf.extractfile(member).read()
    for req,hpin in (('plan.json',HUMANUP_M1_S1_ENV_BASE_DIGEST),
                     ('complete.json',HUMANUP_M1_S1_ENV_BASE_COMPLETE_SHA),
                     ('env_map_report.json',HUMANUP_M1_S1_ENV_BASE_REPORT_SHA),
                     ('model.json',expected_model_sha),
                     ('source_contract.json',expected_source_sha)):
        key=prefix+'/'+req
        need(key in files and rt.sha(files[key])==hpin,'M1_S1_HF_BASE_PIN:'+req)
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/env_map_report.json'])
    need(plan.get('source')==HUMANUP_M1_S1_HF_PARENT
         and comp.get('status')=='HOLD_HARD_FAULT_DOMINATED'
         and comp.get('plan_sha256')==HUMANUP_M1_S1_ENV_BASE_DIGEST
         and comp.get('optimizer_updates')==0 and not comp.get('training_authorized')
         and not rep.get('technical_fault',True),'M1_S1_HF_BASE_CONTRACT')
    for npz_req in ('env_map_first_episode.npz','env_map_witness_traces.npz','teacher_reset_bank.npz'):
        need(prefix+'/'+npz_req in files,'M1_S1_HF_BASE_MISSING:'+npz_req)
        with np.load(io.BytesIO(files[prefix+'/'+npz_req]),allow_pickle=False) as z:
            for k in z.files:
                arr=np.asarray(z[k])
                if np.issubdtype(arr.dtype,np.floating):
                    need(bool(np.isfinite(arr).all()),'M1_S1_HF_BASE_FINITE:'+npz_req+':'+k)
    fb=rep['strata']['fallen'];sb=rep['strata']['standing']
    return dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_S1_ENV_BASE_DIGEST,
        complete_sha256=HUMANUP_M1_S1_ENV_BASE_COMPLETE_SHA,
        report_sha256=HUMANUP_M1_S1_ENV_BASE_REPORT_SHA,
        status='HOLD_HARD_FAULT_DOMINATED',
        descriptive_historical_reference_not_causal_counterfactual=True,
        baseline_summary=dict(
            wall_s=rep['wall_s'],dispatched_controls=rep['dispatched_controls'],
            actual_mjx_substeps=rep['actual_mjx_substeps'],
            fallen_ep1_median=fb['first_episode']['survival_controls_dist']['median'],
            fallen_ep1_le5_lanes=fb['first_episode']['hard_phys_abort_le5_lanes'],
            fallen_ep1_pen_lanes=fb['first_episode']['hard_pen_abort_lanes'],
            fallen_ep1_joint_lanes=fb['first_episode']['hard_joint_abort_lanes'],
            fallen_ep1_guard_lanes=fb['first_episode']['hard_guard_abort_lanes'],
            fallen_controls_fatal_rate=fb['controls']['fatal_rate'],
            standing_ep1_median=sb['first_episode']['survival_controls_dist']['median'],
            standing_controls_fatal_rate=sb['controls']['fatal_rate']))


def humanup_m1_stage1_hf_map_score(probe_out,*,frozen_state_verified=True,mapping_evidence_ok=True):
    """Prospective pre-declared decision scorer for P1 Stage I — Hard-fault mapping
    (Candidate B ONLY, direct Gaussian, 0 optimizer updates).
    Strict fail-closed precedence (training_authorized=False, scientific_recovery=False ALWAYS):
      1) HOLD_TECHNICAL (any technical/conservation/clock/accounting/frozen/mapping-evidence/LF0-invalid breach)
      2) HOLD_HARD_FAULT_DOMINATED (early collapse median<=5 & >=90% hard<=5, OR >=25% hard joint/self/chatter/severe_root)
      3) GO_REVIEW_STAGE_I_TRAINING:
           - EARLY: >=5 fallen lanes sustain E dwell>=3
           - MICRO: >=5 fallen lanes sustain M dwell>=3
           - OPPORTUNITY_ONLY: fallen ep1 completed nonterminal median >=10 (>=200ms) AND
             >=10% fallen survive >=32 completed nonterminal controls (>=640ms) AND standing ep1
             median >=3.0 AND active learning signal
      4) HOLD_ENVIRONMENT_NO_PROGRESS (report continuous survival curve & cause; no auto-retry)
    """
    f=probe_out['strata']['fallen'];s=probe_out['strata']['standing']
    tech_checks=dict(
        zero_step_technical_fault=(not bool(probe_out.get('technical_fault',True))),
        partition_conservation_ok=bool(probe_out.get('partition_conservation_ok',False)),
        reset_abi_verified=bool(probe_out.get('reset_abi_verified',False)),
        clock_and_substeps_verified=bool(probe_out.get('clock_and_substeps_verified',False)),
        dispatched_controls_exact=bool(probe_out.get('dispatched_controls_exact',False)),
        frozen_state_verified=bool(frozen_state_verified),
        mapping_evidence_ok=bool(mapping_evidence_ok),
        candidate_b_hf_mode_verified=(probe_out.get('mode')=='CANDIDATE_B_ONLY_STAGE1_HARD_FAULT_MAPPING'))
    tech_ok=all(tech_checks.values())

    f_ep1=f['first_episode'];s_ep1=s['first_episode']
    ms_src=f_ep1['milestones_source_learning_valid']
    ms_leg=f_ep1['milestones_legacy_strict_valid']
    dpl_rew=f['dof_pos_limits_reward']

    e_src=int(ms_src['E_dwell3_lanes']);m_src=int(ms_src['M_dwell3_lanes'])
    ep1_med=f_ep1['survival_controls_dist']['median']
    ep1_nf_med=f_ep1['valid_nonfatal_controls_dist']['median']
    ge32_rate=float(f_ep1['nf_survival_curve']['ge_32']['rate'])
    st_med=s_ep1['survival_controls_dist']['median']

    h_le5_rate=float(f_ep1['hard_phys_abort_le5_rate'])
    h_jnt_rate=float(f_ep1['hard_joint_abort_rate'])
    h_self_rate=float(f_ep1.get('hard_self_abort_rate',0.))
    h_cht_rate=float(f_ep1.get('hard_chatter_abort_rate',0.))
    h_sroot_rate=float(f_ep1.get('hard_severe_root_abort_rate',0.))

    hard_collapse=bool(ep1_med is not None and ep1_med<=5. and h_le5_rate>=HUMANUP_M1_S1_ENV_HARD_COLLAPSE_LE5_RATE)
    hard_joint_sys=bool(h_jnt_rate>=HUMANUP_M1_S1_ENV_HARD_JOINT_SYS_RATE)
    hard_self_mig=bool(h_self_rate>=HUMANUP_M1_S1_HF_MIGRATION_HARD_RATE)
    hard_cht_mig=bool(h_cht_rate>=HUMANUP_M1_S1_HF_MIGRATION_HARD_RATE)
    hard_sroot_mig=bool(h_sroot_rate>=HUMANUP_M1_S1_HF_MIGRATION_HARD_RATE)
    no_hard_dom=not (hard_collapse or hard_joint_sys or hard_self_mig or hard_cht_mig or hard_sroot_mig)

    learning_signal_available=bool(dpl_rew['unscaled_raw_max']>=0. and f['controls']['completed_20sub']>0)
    standing_ok=bool(st_med is not None and st_med>=HUMANUP_M1_S1_HF_MIN_STANDING_MEDIAN)
    eng_opp_ok=bool(
        ep1_nf_med is not None and ep1_nf_med>=HUMANUP_M1_S1_HF_MIN_FALLEN_MEDIAN_NF
        and ge32_rate>=HUMANUP_M1_S1_HF_MIN_FALLEN_GE32_RATE
        and standing_ok and learning_signal_available)

    if not tech_ok:
        status='HOLD_TECHNICAL';tag='NONE'
        reason='technical integrity, LF0 constraint validity, mapping proof, or accounting breach (fail-closed)'
    elif not no_hard_dom:
        status='HOLD_HARD_FAULT_DOMINATED';tag='NONE'
        if hard_joint_sys:reason='systematic hard joint abort rate >= 25% of fallen first episodes'
        elif hard_self_mig:reason='hard failure migrated to mapped self-collision (>= 25% of fallen first episodes)'
        elif hard_cht_mig:reason='hard failure migrated to actuator chatter (>= 25% of fallen first episodes)'
        elif hard_sroot_mig:reason='hard failure migrated to severe root sanity (>= 25% of fallen first episodes)'
        else:reason='hard physical aborts dominate initial exposure (median<=5 & >=90% hard abort <=5 controls)'
    elif e_src>=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES:
        status='GO_REVIEW_STAGE_I_TRAINING';tag='EARLY'
        reason='technical PASS + >=5 unique fallen lanes sustained E (dwell>=3) under Stage I hard-fault mapping (legacy strict UNKNOWN due to remapped guard pairs; training_authorized=False)'
    elif m_src>=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES:
        status='GO_REVIEW_STAGE_I_TRAINING';tag='MICRO'
        reason='technical PASS + >=5 unique fallen lanes sustained M (dwell>=3) under Stage I hard-fault mapping (legacy strict UNKNOWN due to remapped guard pairs; training_authorized=False)'
    elif eng_opp_ok:
        status='GO_REVIEW_STAGE_I_TRAINING';tag='OPPORTUNITY_ONLY'
        reason='technical PASS + fallen ep1 nonfatal median>=10 (>=200ms) & >=10% survive>=32 (>=640ms) with active learning signal & non-collapsed standing (send for Owner/ChatGPT PPO pilot review; training_authorized=False)'
    else:
        status='HOLD_ENVIRONMENT_NO_PROGRESS';tag='NONE'
        reason='below engineering opportunity screen (fallen nf median<10 or >=32 rate<10% or standing collapsed) and <5 E/M lanes'

    return dict(
        status=status,evidence_tag=tag,reason=reason,
        training_authorized=False,scientific_recovery=False,
        tech_ok=tech_ok,tech_checks=tech_checks,
        hard_fault_screen=dict(
            passed=no_hard_dom,hard_collapse_le5=hard_collapse,
            hard_joint_systematic=hard_joint_sys,hard_self_migration=hard_self_mig,
            hard_chatter_migration=hard_cht_mig,hard_severe_root_migration=hard_sroot_mig,
            fallen_ep1_median_survival=ep1_med,fallen_ep1_nf_median=ep1_nf_med,
            fallen_ep1_nf_ge32_rate=ge32_rate,fallen_hard_abort_le5_rate=h_le5_rate,
            fallen_hard_joint_abort_rate=h_jnt_rate,fallen_hard_self_abort_rate=h_self_rate,
            fallen_hard_chatter_abort_rate=h_cht_rate,fallen_hard_severe_root_abort_rate=h_sroot_rate),
        engineering_opportunity_screen=dict(
            passed=eng_opp_ok,
            min_fallen_nf_median=HUMANUP_M1_S1_HF_MIN_FALLEN_MEDIAN_NF,
            min_fallen_nf_ge32_rate=HUMANUP_M1_S1_HF_MIN_FALLEN_GE32_RATE,
            min_standing_ep1_median=HUMANUP_M1_S1_HF_MIN_STANDING_MEDIAN,
            standing_ok=standing_ok,
            learning_signal_available=learning_signal_available,
            learning_signal_note='availability check only (nonnegative dof_pos_limits raw max & completed 20-substep rows); NOT learned discrimination (0 SGD updates)',
            nf_survival_curve=f_ep1['nf_survival_curve']),
        technical_attribution_summary=dict(
            fallen_ep1_tech_fault_lanes=int(f_ep1.get('hard_tech_fault_lanes',0)),
            fallen_ep1_tech_only_lanes=int(f_ep1.get('tech_fault_only_lanes',0)),
            standing_ep1_tech_fault_lanes=int(s_ep1.get('hard_tech_fault_lanes',0)),
            standing_ep1_tech_only_lanes=int(s_ep1.get('tech_fault_only_lanes',0)),
            fallen_tech_cause_bit_counts=f_ep1.get('tech_cause_bit_counts',{}),
            standing_tech_cause_bit_counts=s_ep1.get('tech_cause_bit_counts',{})),
        motion_witnesses=dict(
            min_lanes_screen=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES,
            source_learning_valid=ms_src,legacy_strict_valid=ms_leg),
        standing_summary=dict(
            ep1_median_survival=st_med,
            ep1_nf_median=s_ep1['valid_nonfatal_controls_dist']['median'],
            ep1_survived_full_horizon_lanes=s_ep1['survived_full_horizon_lanes'],
            controls_fatal_rate=s['controls']['fatal_rate'],
            nf_bilateral_rate=s['nf_bilateral_rate'],max_bilat_dwell=s['max_bilat_dwell'],
            hard_abort_causes=s['hard_abort_causes'],
            source_boundary_terminal=s['controls']['source_boundary_terminal']))


def humanup_m1_stage1_hf_map_check(args,*,mode='plan'):
    """P1 — HumanUP Recovery Teacher PPO / Stage I — Hard-fault mapping (Candidate B ONLY).
    Combined isolated Stage I candidate testing three concrete physical/mapping hypotheses:
      (A) Ground penetration: LF0-inspired static reset audit (NO-OP if within 3mm, else minimal Z-only)
          + isolated floor-pair solref=[0.010, 1.0] on the 15 physical floor capsule pairs (exact 3mm
          enforced gate preserved + LF0-R8 contact load/unloaded/invalid diagnostics).
      (B) Hard joint limit: verified 23/23 range equality + isolated solreflimit=[0.010, 1.0] on the 23
          limited hinge joints (only if baseline == [0.020, 1.0]); preserves eps_i envelope, 0.00025 shadow,
          exact source dof_pos_limits reward, q_target clamp, and caps.
      (C) Forbidden contact: exhaustive 8/8 cross-side foot/shin source self-pair coverage proof ->
          omits only the 3 redundant legacy CP3 guard pairs, preserves physical condim=3 self-collision
          with conservative 3mm overlap cap + LF0 validity check, and logs legacy geometric shadow
          (marking legacy_strict_valid=UNKNOWN_LEGACY_GUARD_PAIR_REMOVED, never fake strict PASS).
    8,192 B-only lanes (6,554 fallen + 1,638 standing) x 64 controls (2x32), fresh direct Gaussian
    (init_seed=2602323, rollout_seed=2602333, std=1.0), ZERO optimizer/normalizer updates.
    Supports --plan and --check ONLY; training remains HOLD pending review + separate owner GO.
    """
    import time, warnings
    need(mode in ('plan','check'),'M1_S1_HF_MODE')
    expected_len=5 if mode=='plan' else 6
    need(len(args)==expected_len,
         'M1_S1_HF_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE U0_BASE_ARCHIVE [DIGEST]')
    r5_ev,bank_r5,_,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_S1_HF_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_S1_HF_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_S1_HF_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_S1_HF_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_S1_HF_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)

    # 1) Compile & authenticate exact unmodified baseline model first (proves baseline == r5_model & u0fBB4dq)
    mj,m_base,binding_base=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,m1_stage1_hf_map=False)
    need(rt.canonical(binding_base)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_S1_HF_BASE_MODEL_DRIFT')
    base_model_raw=rt.canonical(binding_base);source_raw=rt.canonical(source)
    u0_hist_ev=humanup_m1_s1_env_baseline_ref(args[4],rt.sha(base_model_raw),rt.sha(source_raw))
    del m_base

    # 2) Compile isolated Stage I hard-fault mapping candidate model (fails closed on unexpected base jnt_solref or incomplete guard coverage!)
    mj,m_hf,binding_hf=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,m1_stage1_hf_map=True)
    need(bool(binding_hf.get('stage1_hf_map')) and bool(binding_hf.get('guard_self_coverage_verified')),
         'M1_S1_HF_MODEL_CONTRACT')
    _,base_treatment=humanup_m1_r43_treatment(binding_base)
    need(base_treatment==treatment_r5,'M1_S1_HF_BASE_TREATMENT_DRIFT')
    active_binding,active_treatment=humanup_m1_r43_treatment(binding_hf)
    need({k:v for k,v in active_treatment.items() if k!='effective_binding_sha256'}==
         {k:v for k,v in treatment_r5.items() if k!='effective_binding_sha256'},'M1_S1_HF_TREATMENT_DRIFT')
    model_hf_raw=rt.canonical(binding_hf)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_hf_raw),flush=True)

    # Compute exact model array digest diff vs unmodified baseline model
    arr_diff={}
    for ak,hf_pin in binding_hf['model_arrays'].items():
        base_pin=binding_base['model_arrays'].get(ak)
        if base_pin is None:
            arr_diff[ak]=dict(status='NEW_PIN_IN_CANDIDATE',candidate=hf_pin)
        elif base_pin!=hf_pin:
            arr_diff[ak]=dict(status='CHANGED',baseline=base_pin,candidate=hf_pin)
    unchanged_arrs=sorted(k for k in binding_base['model_arrays'] if k not in arr_diff)

    # 3) Static CPU FK reset geometry audit & conditional minimal root-Z-only repair (0 dynamics steps; NO-OP if within 3mm!)
    active_bank,reset_audit=tr.humanup_m1_audit_and_repair_reset_bank(
        mj,m_hf,bank_r5,active_binding,pen_gate_m=float(HUMANUP_M1_R2_GATES['contact_penetration_m']))

    # 4) Envelope, 7-group ground partition, and fresh source-compatible direct Gaussian RMA init (identical seeds to u0fBB4dq)
    joint_abort_vec,joint_envelope_manifest=rt.humanup_m1_stage1_joint_envelope(
        active_binding['joints'],active_binding['limits'])
    body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,m_hf,active_binding)
    init_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
    norm_mean=jp.zeros((868,),jp.float32);norm_var=jp.ones((868,),jp.float32);norm_count=jp.asarray(0.,jp.float32)
    def param_digest(p):
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
    def norm_digest(nm,nv,nc):
        return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()+np.asarray(nc,np.float32).tobytes())
    init_param_sha=param_digest(init_params)
    init_norm_sha=norm_digest(norm_mean,norm_var,norm_count)

    source_pins={f:rt.receipt(rt.ROOT/f) for f in (
        'research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py',
        'research/active_recovery/terrain_runtime.py')}
    source_mapping_ledger=[
        dict(axis='A_ground_penetration',
             upstream='PhysX contact_offset=0.01m, rest_offset=0, TGS pos4 vel0 (NOT allowed geometric penetration; no PhysX<->MJX equivalence claimed)',
             local_before='15 floor capsule pairs inherited default MJX solref=[0.020, 1.0]; 3mm hard gate caused 99.0% fallen ep1 pen abort (u0fBB4dq)',
             local_after='static LF0-style reset FK audit (NO-OP if within 3mm, minimal Z-only if violated) + isolated Stage-I floor-pair solref=[0.010, 1.0] (~4x normal stiffness / ~2x damping hypothesis); exact 3mm enforced gate retained + LF0-R8 contact class telemetry',
             intentionally_retained='3mm enforced ground penetration gate unchanged; solimp/friction/geometry/margin/gap/timestep/integrator unchanged; no global geom default edit'),
        dict(axis='B_hard_joint_limit',
             upstream='base/legged_robot.py L565-574 soft_dof_pos_limit=0.95 & g1waist_up.py L824-833 dof_pos_limits (-5*0.02*reg*excess on actual q); URDF 23 ranges equal model (max diff 2.22e-16)',
             local_before='23 limited hinge joints inherited default jnt_solref=[0.020, 1.0]; eps_i=min(0.020, 0.015*span) hard abort + 0.00025 shadow',
             local_after='pre-override verified base jnt_solref==[0.020, 1.0] -> isolated Stage-I 23-hinge solreflimit=[0.010, 1.0] (testable MJX numerical hypothesis); active efc_type==3 limit force telemetry added',
             intentionally_retained='23 mechanical ranges, eps_i envelope, 0.00025 shadow, exact source dof_pos_limits reward, local q_target clamp, effort*0.8 caps, Kp/Kd unchanged'),
        dict(axis='C_forbidden_contact',
             upstream='g1waist_up.py L187 termination_contact_names=[] (nonfoot ground support permitted; Isaac collision filter unverified)',
             local_before='3 legacy CP3 condim=1 guard pairs [[22,42],[22,37],[17,42]] (left/right foot box & shin capsule) killed immediately on any dist<0',
             local_after='exhaustive 8/8 cross-side foot/shin source active capsule self-pair coverage proven -> 3 redundant legacy physical guard pairs omitted in isolated Stage I candidate; 97 condim=3 source self-pairs retained with conservative 3mm overlap cap + LF0-R8 valid/separating constraint check on the 8 mapped pairs; pure geometric shadow logged (legacy_strict_valid=UNKNOWN_LEGACY_GUARD_PAIR_REMOVED)',
             intentionally_retained='3mm mapped self-overlap cap is a conservative simulation-only adaptation (not hardware certification); legacy CP3/locomotion/qualification paths unchanged; all nonfoot floor contacts remain permitted')]

    n_f=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN
    n_s=rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING
    n_lanes=n_f+n_s
    horizon=rt.HUMANUP_M1_STAGE1_ENV_MAP_HORIZON
    chunk_len=rt.HUMANUP_M1_STAGE1_ENV_MAP_CHUNK
    max_controls=n_lanes*horizon
    plan=dict(
        schema='IARL_HUMANUP_M1_STAGE1_HF_MAP_B_CHECK_1',
        roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — Hard-fault mapping',
        mode='CANDIDATE_B_ONLY_STAGE1_HARD_FAULT_MAPPING',
        candidate_a_included=False,
        hypothesis='Combining (A) LF0-verified reset + isolated floor-pair solref=[0.010,1.0] under retained 3mm gate, (B) isolated 23-hinge solreflimit=[0.010,1.0] under retained mechanical ranges/eps_i, and (C) remapping the 3 redundant CP3 guards to the 8 proven source foot/shin self-pairs with 3mm cap + LF0 validity check reduces hard-fault collapse and unlocks usable Stage I trajectories without technical instability',
        source=head,launcher_sha256=launcher,source_pins=source_pins,
        prior_m1_r5=r5_ev,prior_s1_env_baseline_ref=u0_hist_ev,
        evidence=evidence,native=native,
        baseline_model_receipt_sha256=rt.sha(base_model_raw),
        model_receipt_sha256=rt.sha(model_hf_raw),
        source_contract_sha256=rt.sha(source_raw),
        model_array_diff_vs_baseline=arr_diff,
        model_arrays_unchanged_count=len(unchanged_arrs),
        reset_geometry_audit=reset_audit,
        treatment=active_treatment,clock=binding_hf['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        solver_options=binding_hf['solver_options'],
        source_mapping_ledger=source_mapping_ledger,
        joint_envelope=joint_envelope_manifest,
        joint_audit_table=binding_hf['joint_audit_table'],
        guard_mapping_ledger=binding_hf['guard_mapping_ledger'],
        body_ground_partition=body_group_manifest,
        policy_contract=dict(
            kind='fresh_source_compatible_direct_gaussian_rma',
            actor='privileged',init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
            init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
            normalizer_init='zeros(868)/ones(868)/count=0.0 (frozen, 0 updates)',
            source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
            anchor_used=False,cp4_prior_used=False,posture_conditioning_used=False,
            per_actuator_std_scaling_used=False,hidden_lane_id_used=False),
        check_design=dict(
            candidate_b_only=True,
            vectorized_batch_lanes=n_lanes,fallen_lanes=n_f,standing_lanes=n_s,
            horizon_controls_per_lane=horizon,chunk_controls=chunk_len,chunks=horizon//chunk_len,
            blanket_reset_at_32=False,episode_timeout_controls=rt.HUMANUP_M1_TIMEOUT,
            max_dispatched_controls=max_controls,max_actual_native_substeps=20*max_controls,
            rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            unique_physical_reset_states=2),
        prospective_decision_rules=dict(
            e_root_z_ge=float(rt.HUMANUP_M1_P2_EARLY_ROOT_Z),e_head_z_ge=float(rt.HUMANUP_M1_P2_EARLY_HEAD_Z),
            m_root_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA),
            m_head_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA),
            dwell_controls=int(rt.HUMANUP_M1_P3_ACT_DWELL_CONTROLS),
            min_fallen_nf_median_controls=HUMANUP_M1_S1_HF_MIN_FALLEN_MEDIAN_NF,
            min_fallen_nf_ge32_rate=HUMANUP_M1_S1_HF_MIN_FALLEN_GE32_RATE,
            min_standing_ep1_median=HUMANUP_M1_S1_HF_MIN_STANDING_MEDIAN,
            min_motion_witness_lanes=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES,
            hard_collapse_le5_rate_hold=HUMANUP_M1_S1_ENV_HARD_COLLAPSE_LE5_RATE,
            hard_migration_rate_hold=HUMANUP_M1_S1_HF_MIGRATION_HARD_RATE,
            legacy_strict_status='UNKNOWN_LEGACY_GUARD_PAIR_REMOVED',
            statuses=['HOLD_TECHNICAL','HOLD_HARD_FAULT_DOMINATED','GO_REVIEW_STAGE_I_TRAINING','HOLD_ENVIRONMENT_NO_PROGRESS']),
        resource_contract=dict(
            watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
            max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
        optimizer_updates=0,normalizer_updates=0,
        training_code_status='HOLD',training_authorized=False,scientific_recovery=False)
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_M1_S1_HF_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_HARD_FAULT_MAPPING_B_ONLY_8192X64_DIRECT_GAUSSIAN_ZERO_OPTIMIZER',flush=True)
    if mode=='plan':return
    need(args[5]==digest,'M1_S1_HF_CHECK_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_m1_s1_hf_check_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_hf_raw)
    rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',active_bank)

    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m_hf,active_bank,active_binding,humanup_m1_world_contact,
            HUMANUP_M1_R2_GATES,r5=True,body_group_ids=body_group_ids,
            stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,stage1_hf_map=True)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        keys5=humanup_m1_key_bank(jax,jp)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5=jax.jit(task.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_S1_HF_TEMPLATE_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()

        t0=time.monotonic()
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            probe_out=rt.humanup_m1_stage1_env_map_probe(
                jax,jp,task,fallen_tpl,standing_tpl,active_binding['limits'],gates_run,
                init_params,norm_mean,norm_var,joint_abort_vec,
                n_fallen=n_f,n_standing=n_s,horizon=horizon,chunk_len=chunk_len,
                seed=rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,joints=active_binding['joints'],
                stage1_hf_map=True,ground_prim_names=[p['name'] for p in active_binding['primitives']])
        t_probe=float(time.monotonic()-t0)
        record_warnings('stage1_hf_map_probe',cw)

        frozen_ok=bool(param_digest(init_params)==init_param_sha
            and norm_digest(norm_mean,norm_var,norm_count)==init_norm_sha)
        score=humanup_m1_stage1_hf_map_score(
            probe_out,frozen_state_verified=frozen_ok,
            mapping_evidence_ok=bool(binding_hf.get('guard_self_coverage_verified')))
        status=score['status']

        ep1_receipt=humanup_m1_save_checkpoint(slot,'env_map_first_episode.npz',probe_out['first_episode_records'])
        traces_receipt=humanup_m1_save_checkpoint(slot,'env_map_witness_traces.npz',probe_out['witness_traces'])
        rt.record(slot/'env_map_witness_index.json',dict(
            receipt=traces_receipt,rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            init_policy_witness=probe_out['init_policy_witness'],
            reset_witness=probe_out['reset_witness'],
            reset_geometry_audit=reset_audit,
            body_ground_groups=list(rt.HUMANUP_M1_GROUND_LOAD_GROUPS),
            traces=probe_out['witness_traces_index']))
        report=dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF_MAP_B_REPORT_1',
            roadmap_stage=plan['roadmap_stage'],mode=probe_out['mode'],
            plan_sha256=digest,wall_s=t_probe,
            effective_sps=float(probe_out['dispatched_controls']/max(t_probe,1e-6)),
            dispatched_controls=probe_out['dispatched_controls'],
            expected_dispatched_controls=probe_out['expected_dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            max_allowed_substeps=probe_out['max_allowed_substeps'],
            init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
            rollout_seed=probe_out['rollout_seed'],
            init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
            init_policy_witness=probe_out['init_policy_witness'],
            reset_geometry_audit=reset_audit,
            frozen_state_verified=frozen_ok,
            technical_fault=probe_out['technical_fault'],
            raw_step_technical_fault=probe_out['raw_step_technical_fault'],
            partition_errors=probe_out['partition_errors'],
            reset_witness=probe_out['reset_witness'],
            baseline_u0_descriptive_ref=u0_hist_ev['baseline_summary'],
            decision=score,strata=probe_out['strata'],
            first_episode_records=ep1_receipt,witness_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records),warning_origins=warn_records[:64])
        rt.record(slot/'env_map_report.json',report)
        rt.record(slot/'complete.json',dict(
            status=status,evidence_tag=score['evidence_tag'],reason=score['reason'],
            plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],mode=probe_out['mode'],
            init_param_sha256=init_param_sha,
            dispatched_controls=probe_out['dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            wall_s=t_probe,decision=score,
            env_map_report=rt.receipt(slot/'env_map_report.json'),
            first_episode_records=ep1_receipt,witness_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(
            status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


# P1 Stage I — Candidate B continuation: LF0 contact-proof reuse, technical attribution & bounded matched solver diagnostic
HUMANUP_M1_S1_HF2_PARENT='8411d9b37fd1c37da0771b6be293c7bd4937c355'
HUMANUP_M1_S1_HF_PREV_SIZE=2118520
HUMANUP_M1_S1_HF_PREV_SHA='23410bac9d933189c0a0d33e0b2658d9717db2d9814193f40ad523d3f61ec5c4'
HUMANUP_M1_S1_HF_PREV_DIGEST='80f3b13b4397347cfa8105a4abe33a2a2471bb5124e5d08553be35ea69009128'
HUMANUP_M1_S1_HF_PREV_COMPLETE_SHA='48473ddeb8c2c3b22b9c3b91f4433cabb35dfaf64456aba33ac9959b5e240695'
HUMANUP_M1_S1_HF_PREV_REPORT_SHA='a255b25bef5014a52668fe951fa1e3e0c0cd7a429fd50688c9df7d333fd21b58'
HUMANUP_M1_S1_HF_PREV_MODEL_SHA='925e8ce60f477da8bf62f9ef70665c0838e40ee3b1d6b788bbb399481dd5b2ae'
HUMANUP_M1_S1_HF_PREV_BANK_SHA='de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99'


def humanup_m1_s1_hf_prev_ref(dhs_path,expected_hf_model_sha,expected_source_sha):
    """Authenticate consumed Stage I hard-fault mapping archive (dHSmTsxu) as historical
    reference ONLY (preserving HOLD_TECHNICAL verbatim; NEVER rewrites HOLD to PASS).
    Also extracts its authenticated env_map_first_episode.npz arrays for exact Block 1
    8-lane iter3 replay parity comparison.
    """
    path=Path(dhs_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_HF_PREV_SIZE,
         'M1_S1_HF2_PREV_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_HF_PREV_SHA,'M1_S1_HF2_PREV_HASH')
    prefix='iarl_humanup_m1_s1_hf_check_'+HUMANUP_M1_S1_HF_PREV_DIGEST
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_S1_HF2_PREV_UNSAFE')
            if member.isfile():
                need(member.size<32*1024**2,'M1_S1_HF2_PREV_MEMBER_SIZE')
                files[member.name]=tf.extractfile(member).read()
    for req,hpin in (('plan.json',HUMANUP_M1_S1_HF_PREV_DIGEST),
                     ('complete.json',HUMANUP_M1_S1_HF_PREV_COMPLETE_SHA),
                     ('env_map_report.json',HUMANUP_M1_S1_HF_PREV_REPORT_SHA),
                     ('model.json',expected_hf_model_sha),
                     ('source_contract.json',expected_source_sha),
                     ('teacher_reset_bank.npz',HUMANUP_M1_S1_HF_PREV_BANK_SHA)):
        key=prefix+'/'+req
        need(key in files and rt.sha(files[key])==hpin,'M1_S1_HF2_PREV_PIN:'+req)
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/env_map_report.json'])
    need(plan.get('source')==HUMANUP_M1_S1_HF2_PARENT
         and comp.get('status')=='HOLD_TECHNICAL'
         and comp.get('plan_sha256')==HUMANUP_M1_S1_HF_PREV_DIGEST
         and comp.get('optimizer_updates')==0 and not comp.get('training_authorized')
         and bool(rep.get('raw_step_technical_fault',False)),'M1_S1_HF2_PREV_CONTRACT')
    ep1_ref={}
    for npz_req in ('env_map_first_episode.npz','env_map_witness_traces.npz','teacher_reset_bank.npz'):
        need(prefix+'/'+npz_req in files,'M1_S1_HF2_PREV_MISSING:'+npz_req)
        with np.load(io.BytesIO(files[prefix+'/'+npz_req]),allow_pickle=False) as z:
            for k in z.files:
                arr=np.asarray(z[k])
                if np.issubdtype(arr.dtype,np.floating):
                    need(bool(np.isfinite(arr).all()),'M1_S1_HF2_PREV_FINITE:'+npz_req+':'+k)
                if npz_req=='env_map_first_episode.npz' and k in (
                        'ep1_len','ep1_substeps','ep1_fatal','ep1_final_reason',
                        'ep1_min_ground_gap','ep1_max_joint_excess','ep1_min_mapped_self_gap'):
                    ep1_ref[k]=arr.copy()
    fb=rep['strata']['fallen'];sb=rep['strata']['standing']
    # Independent reproduction of the 7 tech-only ep1 lanes (fatal & ep1_final_reason==0 under old schema)
    tech_only_old_ids=np.flatnonzero(ep1_ref['ep1_fatal']&(ep1_ref['ep1_final_reason']==0)).tolist()
    ref_ev=dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_S1_HF_PREV_DIGEST,
        complete_sha256=HUMANUP_M1_S1_HF_PREV_COMPLETE_SHA,
        report_sha256=HUMANUP_M1_S1_HF_PREV_REPORT_SHA,
        model_sha256=HUMANUP_M1_S1_HF_PREV_MODEL_SHA,
        bank_sha256=HUMANUP_M1_S1_HF_PREV_BANK_SHA,
        status='HOLD_TECHNICAL',
        historical_reference_preserved_verbatim=True,
        observed_old_schema_tech_only_ep1_lane_ids=[int(x) for x in tech_only_old_ids],
        summary=dict(
            wall_s=rep['wall_s'],dispatched_controls=rep['dispatched_controls'],
            actual_mjx_substeps=rep['actual_mjx_substeps'],
            fallen_valid_nonfatal=fb['controls']['valid_nonfatal'],
            fallen_ep1_nf_controls=fb['first_episode']['valid_nonfatal_controls'],
            fallen_ep1_pen_lanes=fb['first_episode']['hard_pen_abort_lanes'],
            fallen_ep1_joint_lanes=fb['first_episode']['hard_joint_abort_lanes'],
            fallen_ep1_m_dwell3=fb['first_episode']['milestones_source_learning_valid']['M_dwell3_lanes'],
            fallen_ep1_e_dwell3=fb['first_episode']['milestones_source_learning_valid']['E_dwell3_lanes'],
            standing_ep1_joint_lanes=sb['first_episode']['hard_joint_abort_lanes'],
            standing_ep1_median=sb['first_episode']['survival_controls_dist']['median']))
    return ref_ev,ep1_ref


def humanup_m1_stage1_hf_v2_check(args,*,mode='plan'):
    """P1 — HumanUP Recovery Teacher PPO / Stage I — Candidate B continuation (P0 + P1 + P2):
      - P0: Exact LF0-R8/R11 same-state contact-constraint proof (strict MJX 3.2.7 dist < includemargin,
            dim1 type==5 & dim3 pyramidal type==6, non-overlapping address check, exact zero rows,
            J*qacc - aref >= 0, rel_vn & row_mean sign consistency -> classes 0/1/2/3/4; old heuristic
            kept as same-state shadow ONLY; NO blanket ignore of floor invalid), plus ep1_final_reason
            code 9 (tech_fault_only), 9-bit m1_tech_cause_bits, auto-selected tech witnesses, and
            pre-integration applied torque vs post-forward endpoint force labeling.
      - P1 Block 1 (Bounded Diagnostic): 8 targeted lanes [3194, 7424, 1117, 2, 3426, 7293, 6578, 18]
            x 18 controls x 20 substeps x 2 arms (iter3 reference vs iter8 isolated solver ablation;
            all other model/reset/policy/RNG params byte-identical; strict stop at hard gate).
      - P1 Block 2 (Fixed Full Check): 8,192 B-only lanes (6,554 fallen + 1,638 standing) x 64 controls
            on the FIXED iterations=3 Candidate B model (NEVER auto-selecting iter8!), 0 optimizer/
            normalizer updates, fresh direct Gaussian std=1.0 (init_seed=2602323, rollout_seed=2602333).
      - P2: Exact LF0 analytic capsule-capsule clearance for all 8 mapped foot/shin pairs, 15-axis SAT
            legacy proxy clearly labeled approximate, explicit UNKNOWN (-1 / ep1_legacy_strict_known=False)
            for omitted legacy strict arrays & removal of false legacy witness tags, learning_signal_available.
    Supports --plan and --check SHA256 ONLY; training_authorized=False, scientific_recovery=False ALWAYS.
    """
    import functools, time, warnings
    need(mode in ('plan','check'),'M1_S1_HF2_MODE')
    expected_len=6 if mode=='plan' else 7
    need(len(args)==expected_len,
         'M1_S1_HF2_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE U0_BASE_ARCHIVE DHS_PREV_ARCHIVE [DIGEST]')
    r5_ev,bank_r5,_,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_S1_HF2_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_S1_HF2_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_S1_HF2_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_S1_HF2_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_S1_HF2_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)

    # 1) Authenticate unmodified baseline model == R5 & u0fBB4dq
    mj,m_base,binding_base=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,m1_stage1_hf_map=False)
    need(rt.canonical(binding_base)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_S1_HF2_BASE_MODEL_DRIFT')
    base_model_raw=rt.canonical(binding_base);source_raw=rt.canonical(source)
    u0_hist_ev=humanup_m1_s1_env_baseline_ref(args[4],rt.sha(base_model_raw),rt.sha(source_raw))
    del m_base

    # 2) Compile fixed Candidate B model (iterations=3, ls_iterations=5) & verify exact parity with dHSmTsxu!
    mj,m_hf,binding_hf=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,m1_stage1_hf_map=True)
    need(bool(binding_hf.get('stage1_hf_map')) and bool(binding_hf.get('guard_self_coverage_verified')),
         'M1_S1_HF2_MODEL_CONTRACT')
    need(int(m_hf.opt.iterations)==3 and int(m_hf.opt.ls_iterations)==5 and int(m_hf.opt.cone)==0,
         'M1_S1_HF2_SOLVER_BASE_ABI')
    _,base_treatment=humanup_m1_r43_treatment(binding_base)
    need(base_treatment==treatment_r5,'M1_S1_HF2_BASE_TREATMENT_DRIFT')
    active_binding,active_treatment=humanup_m1_r43_treatment(binding_hf)
    need({k:v for k,v in active_treatment.items() if k!='effective_binding_sha256'}==
         {k:v for k,v in treatment_r5.items() if k!='effective_binding_sha256'},'M1_S1_HF2_TREATMENT_DRIFT')
    model_hf_raw=rt.canonical(binding_hf)
    need(rt.sha(model_hf_raw)==HUMANUP_M1_S1_HF_PREV_MODEL_SHA,'M1_S1_HF2_MODEL_DRIFT_VS_DHS')
    dhs_hist_ev,dhs_ep1_ref=humanup_m1_s1_hf_prev_ref(args[5],rt.sha(model_hf_raw),rt.sha(source_raw))
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_hf_raw),flush=True)

    # 3) Compile isolated Block 1 diagnostic arm iter8 (ONLY opt.iterations 3->8 changed; every model array identical)
    _,m_hf_iter8,binding_hf8=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,m1_stage1_hf_map=True)
    need(binding_hf8['model_arrays']==binding_hf['model_arrays'],'M1_S1_HF2_ITER8_ARRAY_PARITY')
    m_hf_iter8.opt.iterations=int(rt.HUMANUP_M1_S1_HF2_DIAG_ALT_ITERS)
    need(int(m_hf_iter8.opt.iterations)==8 and int(m_hf_iter8.opt.ls_iterations)==5 and int(m_hf_iter8.opt.cone)==0,
         'M1_S1_HF2_ITER8_SOLVER_ABI')
    iter8_solver_opts={**binding_hf['solver_options'],'iterations':int(m_hf_iter8.opt.iterations)}

    # 4) Static reset audit (NO-OP; bank byte-identical to R5 & dHSmTsxu), envelope, body groups, fresh frozen RMA
    active_bank,reset_audit=tr.humanup_m1_audit_and_repair_reset_bank(
        mj,m_hf,bank_r5,active_binding,pen_gate_m=float(HUMANUP_M1_R2_GATES['contact_penetration_m']))
    need((not reset_audit['correction_applied']) and reset_audit['byte_identical_to_parent'],'M1_S1_HF2_RESET_BANK_UNMODIFIED')
    joint_abort_vec,joint_envelope_manifest=rt.humanup_m1_stage1_joint_envelope(
        active_binding['joints'],active_binding['limits'])
    body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,m_hf,active_binding)
    init_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
    norm_mean=jp.zeros((868,),jp.float32);norm_var=jp.ones((868,),jp.float32);norm_count=jp.asarray(0.,jp.float32)
    def param_digest(p):
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
    def norm_digest(nm,nv,nc):
        return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()+np.asarray(nc,np.float32).tobytes())
    init_param_sha=param_digest(init_params)
    init_norm_sha=norm_digest(norm_mean,norm_var,norm_count)

    source_pins={f:rt.receipt(rt.ROOT/f) for f in (
        'research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py',
        'research/active_recovery/terrain_runtime.py')}
    n_f=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN
    n_s=rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING
    n_lanes=n_f+n_s
    horizon=rt.HUMANUP_M1_STAGE1_ENV_MAP_HORIZON
    chunk_len=rt.HUMANUP_M1_STAGE1_ENV_MAP_CHUNK
    max_controls=n_lanes*horizon
    diag_lanes=list(rt.HUMANUP_M1_S1_HF2_DIAG_LANES)
    diag_max_ctrl=int(rt.HUMANUP_M1_S1_HF2_DIAG_MAX_CTRL)

    plan=dict(
        schema='IARL_HUMANUP_M1_STAGE1_HF_V2_CHECK_1',
        roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — Candidate B continuation (P0/P1/P2)',
        mode='CANDIDATE_B_ONLY_STAGE1_HARD_FAULT_MAPPING',
        candidate_a_included=False,
        hypothesis='Reusing exact LF0-R8/R11 same-state contact constraint proofs (strict dist<includemargin, dim1/dim3 pyramidal, classes 0/1/2/3/4, fail-closed floor/self/other invalid, ep1_final_reason code 9) resolves technical attribution cleanly; Block 1 isolates solver iterations 3->8 on 8 matched target lanes (diagnostic only); Block 2 evaluates the FIXED iterations=3 Candidate B model under exact P0/P2 instrumentation with 0 optimizer updates',
        source=head,launcher_sha256=launcher,source_pins=source_pins,
        prior_m1_r5=r5_ev,prior_s1_env_baseline_ref=u0_hist_ev,prior_s1_hf_prev_ref=dhs_hist_ev,
        evidence=evidence,native=native,
        baseline_model_receipt_sha256=rt.sha(base_model_raw),
        model_receipt_sha256=rt.sha(model_hf_raw),
        source_contract_sha256=rt.sha(source_raw),
        reset_geometry_audit=reset_audit,
        treatment=active_treatment,clock=binding_hf['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        solver_options_fixed_block2=binding_hf['solver_options'],
        solver_options_diag_iter8=iter8_solver_opts,
        lf0_reuse_provenance=dict(
            lf0_commit='d9d2ebf690b3f6cf29d97bb4770b7f89646c1cb4',
            native_binding_blob='828562c2e20e66f6ad9b57302658d86cb76801a7',
            reset_geometry_blob='c516668172734eb360d61847c7f972201b06fd6c',
            active_boundary='strict dist < includemargin (pinned MJX 3.2.7; exact dist == includemargin tracked separately)',
            supported_condims='dim=1 (type=5, 1 row) and dim=3 pyramidal cone=0 (type=6, 4 rows); unsupported fails closed',
            zero_load_classes='class 2 (LF0-R8 separating: exact 0 rows, J*qacc-aref>=0, rel_vn>=0 & row_mean>=0) and class 4 (LF0-R11 approaching: exact 0 rows, J*qacc-aref>=0, rel_vn<0 & row_mean<0)',
            floor_invalid_blanket_ignore_removed=True,
            zero_load_waives_hard_3mm_pen=False,
            zero_load_counts_as_positive_foot_support=False,
            ep1_tech_reason_code=9,
            tech_cause_bits=list(rt.HUMANUP_M1_TECH_CAUSE_BITS)),
        joint_envelope=joint_envelope_manifest,
        joint_audit_table=binding_hf['joint_audit_table'],
        guard_mapping_ledger=binding_hf['guard_mapping_ledger'],
        body_ground_partition=body_group_manifest,
        policy_contract=dict(
            kind='fresh_source_compatible_direct_gaussian_rma',
            actor='privileged',init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
            init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
            normalizer_init='zeros(868)/ones(868)/count=0.0 (frozen, 0 updates)',
            source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
            anchor_used=False,cp4_prior_used=False,posture_conditioning_used=False,
            per_actuator_std_scaling_used=False,hidden_lane_id_used=False),
        block1_bounded_matched_diagnostic=dict(
            purpose='1ms causal attribution of tech faults, dynamic foot impact, waist-pitch hard-joint events, and analytic vs MJX self-contact clearance; isolated Newton iterations 3->8 ablation',
            target_lanes=diag_lanes,
            max_controls_per_lane=diag_max_ctrl,
            arms=['iter3','iter8'],
            max_dispatched_controls_per_arm=len(diag_lanes)*diag_max_ctrl,
            max_dispatched_controls_total=2*len(diag_lanes)*diag_max_ctrl,
            max_actual_native_substeps_total=2*20*len(diag_lanes)*diag_max_ctrl,
            rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            auto_select_iter8_for_block2=False),
        block2_fixed_full_check=dict(
            model_fixed_iterations=3,model_fixed_ls_iterations=5,
            auto_selected_from_block1=False,
            candidate_b_only=True,
            vectorized_batch_lanes=n_lanes,fallen_lanes=n_f,standing_lanes=n_s,
            horizon_controls_per_lane=horizon,chunk_controls=chunk_len,chunks=horizon//chunk_len,
            blanket_reset_at_32=False,episode_timeout_controls=rt.HUMANUP_M1_TIMEOUT,
            max_dispatched_controls=max_controls,max_actual_native_substeps=20*max_controls,
            rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            unique_physical_reset_states=2),
        prospective_decision_rules=dict(
            e_root_z_ge=float(rt.HUMANUP_M1_P2_EARLY_ROOT_Z),e_head_z_ge=float(rt.HUMANUP_M1_P2_EARLY_HEAD_Z),
            m_root_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_ROOT_DELTA),
            m_head_z_delta_m=float(rt.HUMANUP_M1_P3_ACT_MICRO_HEAD_DELTA),
            dwell_controls=int(rt.HUMANUP_M1_P3_ACT_DWELL_CONTROLS),
            min_fallen_nf_median_controls=HUMANUP_M1_S1_HF_MIN_FALLEN_MEDIAN_NF,
            min_fallen_nf_ge32_rate=HUMANUP_M1_S1_HF_MIN_FALLEN_GE32_RATE,
            min_standing_ep1_median=HUMANUP_M1_S1_HF_MIN_STANDING_MEDIAN,
            min_motion_witness_lanes=HUMANUP_M1_S1_ENV_MIN_MOTION_LANES,
            hard_collapse_le5_rate_hold=HUMANUP_M1_S1_ENV_HARD_COLLAPSE_LE5_RATE,
            hard_migration_rate_hold=HUMANUP_M1_S1_HF_MIGRATION_HARD_RATE,
            legacy_strict_status='UNKNOWN_LEGACY_GUARD_PAIR_REMOVED',
            statuses=['HOLD_TECHNICAL','HOLD_HARD_FAULT_DOMINATED','GO_REVIEW_STAGE_I_TRAINING','HOLD_ENVIRONMENT_NO_PROGRESS']),
        resource_contract=dict(
            watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
            max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
        optimizer_updates=0,normalizer_updates=0,
        training_code_status='HOLD',training_authorized=False,scientific_recovery=False)
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_M1_S1_HF2_PLAN_SHA256='+digest,flush=True)
    print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_HF_V2_LF0_PROOF_MATCHED_DIAG_AND_FIXED_8192X64_ZERO_OPTIMIZER',flush=True)
    if mode=='plan':return
    need(args[6]==digest,'M1_S1_HF2_CHECK_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_m1_s1_hf2_check_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_hf_raw)
    rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',active_bank)

    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        contact_decode_strict=functools.partial(humanup_m1_world_contact,strict_lt=True)
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        keys5=humanup_m1_key_bank(jax,jp)
        gp_names=[p['name'] for p in active_binding['primitives']]

        # --- BLOCK 1: Bounded 8-lane matched 1ms attribution & iter3 vs iter8 solver diagnostic ---
        t_b1_0=time.monotonic()
        arms_tasks={}
        for aname,m_arm in (('iter3',m_hf),('iter8',m_hf_iter8)):
            env_d,_=rt.humanup_m1_native_environment(jax,jp,mjx,m_arm,active_bank,active_binding,contact_decode_strict,
                HUMANUP_M1_R2_GATES,diagnostic=True,r5=True,body_group_ids=body_group_ids,
                stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,stage1_hf_map=True)
            task_d=episode(vmap(env_d),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                tpl5_d=jax.jit(task_d.reset)(keys5)
            record_warnings('diag_reset_'+aname,cw)
            need(np.array_equal(np.asarray(tpl5_d.info['m1_index']),np.arange(5)),'M1_S1_HF2_DIAG_TPL_IDX_'+aname)
            f_d=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5_d)
            s_d=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5_d)
            arms_tasks[aname]=(task_d,f_d,s_d)
            del tpl5_d
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            diag_out=rt.humanup_m1_stage1_hf_matched_diag(
                jax,jp,arms_tasks,init_params,norm_mean,norm_var,active_binding['limits'],gates_run,
                target_lanes=diag_lanes,n_fallen=n_f,n_standing=n_s,
                max_controls=diag_max_ctrl,chunk_len=chunk_len,n_chunks=horizon//chunk_len,
                seed=rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,
                joints=active_binding['joints'],dhs_ep1_ref=dhs_ep1_ref,ground_prim_names=gp_names)
        t_b1=float(time.monotonic()-t_b1_0)
        record_warnings('block1_matched_diag',cw)
        diag_traces_receipt=humanup_m1_save_checkpoint(slot,'hf_matched_diag_traces.npz',diag_out['traces'])
        diag_report={k:v for k,v in diag_out.items() if k!='traces'}
        diag_report.update(wall_s=t_b1,traces_receipt=diag_traces_receipt,
                           solver_options_iter3=binding_hf['solver_options'],
                           solver_options_iter8=iter8_solver_opts)
        rt.record(slot/'hf_matched_diag_report.json',diag_report)
        diag_report_receipt=rt.receipt(slot/'hf_matched_diag_report.json')
        del arms_tasks,diag_out;jax.clear_caches()

        # --- BLOCK 2: Fixed 8,192 x 64 Candidate B check on FIXED iterations=3 model ---
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m_hf,active_bank,active_binding,contact_decode_strict,
            HUMANUP_M1_R2_GATES,r5=True,body_group_ids=body_group_ids,
            stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,stage1_hf_map=True)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5=jax.jit(task.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_S1_HF2_TEMPLATE_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()

        t0=time.monotonic()
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            probe_out=rt.humanup_m1_stage1_env_map_probe(
                jax,jp,task,fallen_tpl,standing_tpl,active_binding['limits'],gates_run,
                init_params,norm_mean,norm_var,joint_abort_vec,
                n_fallen=n_f,n_standing=n_s,horizon=horizon,chunk_len=chunk_len,
                seed=rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,joints=active_binding['joints'],
                stage1_hf_map=True,ground_prim_names=gp_names)
        t_probe=float(time.monotonic()-t0)
        record_warnings('block2_stage1_hf_map_probe',cw)

        frozen_ok=bool(param_digest(init_params)==init_param_sha
            and norm_digest(norm_mean,norm_var,norm_count)==init_norm_sha)
        score=humanup_m1_stage1_hf_map_score(
            probe_out,frozen_state_verified=frozen_ok,
            mapping_evidence_ok=bool(binding_hf.get('guard_self_coverage_verified')))
        status=score['status']

        ep1_receipt=humanup_m1_save_checkpoint(slot,'env_map_first_episode.npz',probe_out['first_episode_records'])
        traces_receipt=humanup_m1_save_checkpoint(slot,'env_map_witness_traces.npz',probe_out['witness_traces'])
        rt.record(slot/'env_map_witness_index.json',dict(
            receipt=traces_receipt,rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            init_policy_witness=probe_out['init_policy_witness'],
            reset_witness=probe_out['reset_witness'],
            reset_geometry_audit=reset_audit,
            body_ground_groups=list(rt.HUMANUP_M1_GROUND_LOAD_GROUPS),
            traces=probe_out['witness_traces_index']))
        report=dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF_V2_REPORT_1',
            roadmap_stage=plan['roadmap_stage'],mode=probe_out['mode'],
            plan_sha256=digest,
            block1_wall_s=t_b1,wall_s=t_probe,total_wall_s=float(t_b1+t_probe),
            effective_sps=float(probe_out['dispatched_controls']/max(t_probe,1e-6)),
            dispatched_controls=probe_out['dispatched_controls'],
            expected_dispatched_controls=probe_out['expected_dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            max_allowed_substeps=probe_out['max_allowed_substeps'],
            block1_matched_diag=dict(
                report=diag_report_receipt,traces=diag_traces_receipt,
                arm_accounting=diag_report['arm_accounting']),
            init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
            rollout_seed=probe_out['rollout_seed'],
            init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
            init_policy_witness=probe_out['init_policy_witness'],
            reset_geometry_audit=reset_audit,
            frozen_state_verified=frozen_ok,
            technical_fault=probe_out['technical_fault'],
            raw_step_technical_fault=probe_out['raw_step_technical_fault'],
            partition_errors=probe_out['partition_errors'],
            reset_witness=probe_out['reset_witness'],
            baseline_u0_descriptive_ref=u0_hist_ev['baseline_summary'],
            prior_dhs_historical_ref=dhs_hist_ev['summary'],
            decision=score,strata=probe_out['strata'],
            first_episode_records=ep1_receipt,witness_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records),warning_origins=warn_records[:64])
        rt.record(slot/'env_map_report.json',report)
        rt.record(slot/'complete.json',dict(
            status=status,evidence_tag=score['evidence_tag'],reason=score['reason'],
            plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],mode=probe_out['mode'],
            init_param_sha256=init_param_sha,
            dispatched_controls=probe_out['dispatched_controls'],
            actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            block1_wall_s=t_b1,wall_s=t_probe,decision=score,
            hf_matched_diag_report=diag_report_receipt,
            hf_matched_diag_traces=diag_traces_receipt,
            env_map_report=rt.receipt(slot/'env_map_report.json'),
            first_episode_records=ep1_receipt,witness_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(
            status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


# P1 Stage I — HF3: Dynamic Contact & Joint-Limit Response Correction
# Authenticated real HF2 archive (iarl_humanup_m1_s1_hf2_check_KwHuvg11.tar.gz)
HUMANUP_M1_S1_HF3_PARENT='3f9eaf283b00aca57c377e1132ed14b8fad26f75'
HUMANUP_M1_S1_HF2_REF_SIZE=10381155
HUMANUP_M1_S1_HF2_REF_SHA='3865e86509883a140cf0e2a2eeba8bd6881c3e7070f38f1c1237d263859f4cc0'
HUMANUP_M1_S1_HF2_REF_DIGEST='acf2d3e8554973d53d9a65dbdc422a6e0b7724f3e0f64c5924299abd383f1ccf'
HUMANUP_M1_S1_HF2_REF_COMPLETE_SHA='5249a6e3e7823ec984c2d17a195850c22fb313668d97b3c978cda6e78c2de758'
HUMANUP_M1_S1_HF2_REF_REPORT_SHA='d291e7451f5f747ff28fd0c7099b1305233ef51c6dc90592b35bae657f33fa2a'
HUMANUP_M1_S1_HF2_REF_DIAG_SHA='7ddd51ae3673a8f928895a14677a39c880b70126074db62e5e003b5461679d62'
HUMANUP_M1_S1_HF2_REF_MODEL_SHA='925e8ce60f477da8bf62f9ef70665c0838e40ee3b1d6b788bbb399481dd5b2ae'
HUMANUP_M1_S1_HF2_REF_BANK_SHA='de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99'
HUMANUP_M1_S1_HF2_REF_EP1_SHA='62ec1d1aa2d552e50929ea8e47336807d3c62de7749198712b9fe1fca4af813a'


def humanup_m1_s1_hf2_ref(kw_path,expected_hf_model_sha,expected_source_sha):
    """Authenticate completed Stage I HF2 archive (KwHuvg11) as immutable baseline reference
    (preserving status=HOLD_HARD_FAULT_DOMINATED verbatim; technical_fault=False; 0 updates).
    Uses safe tar reader + NPZ allow_pickle=False + finite/shape checks.
    Extracts env_map_first_episode.npz arrays for exact 14-lane HF2 reference parity.
    """
    path=Path(kw_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_HF2_REF_SIZE,
         'M1_S1_HF3_HF2_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_HF2_REF_SHA,'M1_S1_HF3_HF2_HASH')
    prefix='iarl_humanup_m1_s1_hf2_check_'+HUMANUP_M1_S1_HF2_REF_DIGEST
    need_files={
        prefix+'/plan.json':HUMANUP_M1_S1_HF2_REF_DIGEST,
        prefix+'/complete.json':HUMANUP_M1_S1_HF2_REF_COMPLETE_SHA,
        prefix+'/env_map_report.json':HUMANUP_M1_S1_HF2_REF_REPORT_SHA,
        prefix+'/hf_matched_diag_report.json':HUMANUP_M1_S1_HF2_REF_DIAG_SHA,
        prefix+'/model.json':expected_hf_model_sha,
        prefix+'/source_contract.json':expected_source_sha,
        prefix+'/teacher_reset_bank.npz':HUMANUP_M1_S1_HF2_REF_BANK_SHA,
        prefix+'/env_map_first_episode.npz':HUMANUP_M1_S1_HF2_REF_EP1_SHA,
    }
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_S1_HF3_HF2_UNSAFE')
            if member.isfile():
                need(member.size<160*1024**2,'M1_S1_HF3_HF2_MEMBER_SIZE')
                if member.name in need_files:
                    files[member.name]=tf.extractfile(member).read()
    for req_k,hpin in need_files.items():
        need(req_k in files and rt.sha(files[req_k])==hpin,'M1_S1_HF3_HF2_PIN:'+req_k.split('/')[-1])
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/env_map_report.json'])
    diag=json.loads(files[prefix+'/hf_matched_diag_report.json'])
    need(plan.get('source')==HUMANUP_M1_S1_HF3_PARENT
         and plan.get('schema')=='IARL_HUMANUP_M1_STAGE1_HF_V2_CHECK_1'
         and comp.get('status')=='HOLD_HARD_FAULT_DOMINATED'
         and comp.get('plan_sha256')==HUMANUP_M1_S1_HF2_REF_DIGEST
         and comp.get('optimizer_updates')==0 and not comp.get('training_authorized')
         and not bool(rep.get('technical_fault',True))
         and not bool(rep.get('raw_step_technical_fault',True)),'M1_S1_HF3_HF2_CONTRACT')
    ep1_ref={}
    for npz_req in ('env_map_first_episode.npz','teacher_reset_bank.npz'):
        with np.load(io.BytesIO(files[prefix+'/'+npz_req]),allow_pickle=False) as z:
            for k in z.files:
                arr=np.asarray(z[k])
                if np.issubdtype(arr.dtype,np.floating):
                    need(bool(np.isfinite(arr).all()),'M1_S1_HF3_HF2_FINITE:'+npz_req+':'+k)
                if npz_req=='env_map_first_episode.npz' and k in (
                        'ep1_len','ep1_nf_len','ep1_substeps','ep1_fatal','ep1_final_reason',
                        'ep1_min_ground_gap','ep1_max_joint_excess','ep1_min_mapped_self_gap',
                        'ep1_deepest_gidx'):
                    ep1_ref[k]=arr.copy()
    need(ep1_ref['ep1_len'].shape==(8192,),'M1_S1_HF3_HF2_EP1_SHAPE')
    fb=rep['strata']['fallen'];sb=rep['strata']['standing']
    ret_nf={int(lid):int(ep1_ref['ep1_nf_len'][lid]) for lid in rt.HUMANUP_M1_S1_HF3_RETENTION_LANES}
    ret_len={int(lid):int(ep1_ref['ep1_len'][lid]) for lid in rt.HUMANUP_M1_S1_HF3_RETENTION_LANES}
    ref_ev=dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_S1_HF2_REF_DIGEST,
        complete_sha256=HUMANUP_M1_S1_HF2_REF_COMPLETE_SHA,
        report_sha256=HUMANUP_M1_S1_HF2_REF_REPORT_SHA,
        diag_report_sha256=HUMANUP_M1_S1_HF2_REF_DIAG_SHA,
        model_sha256=HUMANUP_M1_S1_HF2_REF_MODEL_SHA,
        bank_sha256=HUMANUP_M1_S1_HF2_REF_BANK_SHA,
        ep1_sha256=HUMANUP_M1_S1_HF2_REF_EP1_SHA,
        status='HOLD_HARD_FAULT_DOMINATED',
        technical_fault=False,
        historical_reference_preserved_verbatim=True,
        retention_lanes_raw_nf_len=ret_nf,
        retention_lanes_raw_ep1_len=ret_len,
        summary=dict(
            wall_s=rep['wall_s'],block1_wall_s=rep.get('block1_wall_s'),
            dispatched_controls=rep['dispatched_controls'],
            actual_mjx_substeps=rep['actual_mjx_substeps'],
            fallen_ep1_substeps_median=fb['first_episode']['substeps_dist']['median'],
            standing_ep1_substeps_median=sb['first_episode']['substeps_dist']['median'],
            fallen_ep1_nf_median=fb['first_episode']['valid_nonfatal_controls_dist']['median'],
            fallen_ep1_pen_lanes=fb['first_episode']['hard_pen_abort_lanes'],
            fallen_ep1_joint_lanes=fb['first_episode']['hard_joint_abort_lanes'],
            fallen_ep1_tech_lanes=fb['first_episode']['hard_tech_fault_lanes'],
            standing_ep1_joint_lanes=sb['first_episode']['hard_joint_abort_lanes'],
            standing_ep1_tech_lanes=sb['first_episode']['hard_tech_fault_lanes'],
            diag_lanes=diag.get('target_lanes',[])))
    return ref_ev,ep1_ref


def humanup_m1_stage1_hf3_matched_score(closed_out,fixed_out,*,frozen_state_verified=True):
    """Prospective fail-closed scorer for HF3 14-lane dual-mode matched verification
    (A_hf2 baseline vs B_foot_only vs C_waist_only vs D_combined across closed_loop and
    fixed_action_replay).
    - NEVER promotes to 8,192 population check or PPO training automatically
      (population_authorized=False, training_authorized=False, scientific_recovery=False ALWAYS).
    - Reports ALL worsened cases, censored outcomes, fault migrations, and B/C vs D interactions.
    - Returns one of:
        HOLD_TECHNICAL
        HOLD_MATCHED_REGRESSION_OR_INTERACTION
        GO_REVIEW_HF3_POPULATION
        HOLD_MATCHED_INSUFFICIENT_GAIN
    """
    exp_arms=('A_hf2','B_foot_only','C_waist_only','D_combined')
    exp_lanes=list(rt.HUMANUP_M1_S1_HF3_ALL_LANES)
    g_set=set(rt.HUMANUP_M1_S1_HF3_GROUND_LANES)
    j_set=set(rt.HUMANUP_M1_S1_HF3_JOINT_LANES)
    r_set=set(rt.HUMANUP_M1_S1_HF3_RETENTION_LANES)

    modes_ok=(closed_out.get('execution_mode')=='closed_loop'
        and fixed_out.get('execution_mode')=='fixed_action_replay'
        and closed_out.get('baseline_arm')=='A_hf2'
        and fixed_out.get('baseline_arm')=='A_hf2'
        and tuple(closed_out.get('arm_names',()))==exp_arms
        and tuple(fixed_out.get('arm_names',()))==exp_arms
        and list(closed_out.get('target_lanes',[]))==exp_lanes
        and list(fixed_out.get('target_lanes',[]))==exp_lanes)

    zero_tech=True;zero_ms_aneg=True;replay_parity_ok=True;replay_no_overrun=True;base_self_consistent=True
    for mname,mout in (('closed_loop',closed_out),('fixed_action_replay',fixed_out)):
        for lrec in mout.get('lanes',[]):
            cap_i=int(lrec.get('effective_cap',0))
            for aname in exp_arms:
                ar=lrec['arms'][aname]
                if int(ar.get('tech_bits',0))!=0:zero_tech=False
                if int(ar.get('ms_analytic_neg_no_contact_substeps_any',0))!=0:zero_ms_aneg=False
                if mname=='fixed_action_replay' and int(ar['ep1_len'])>cap_i:replay_no_overrun=False
            if mname=='fixed_action_replay':
                for aname in ('B_foot_only','C_waist_only','D_combined'):
                    p=lrec['paired_vs_baseline'][aname]
                    if (p['shared_controls_a_raw_max_abs_diff']>1e-6
                        or p['shared_controls_req_target_max_abs_diff']>1e-6
                        or p['shared_controls_exec_target_max_abs_diff']>1e-6):
                        replay_parity_ok=False
    if modes_ok:
        for cl,fl in zip(closed_out['lanes'],fixed_out['lanes']):
            ca=cl['arms']['A_hf2'];fa=fl['arms']['A_hf2']
            if ca['ep1_len']!=fa['ep1_len'] or ca['ep1_substeps']!=fa['ep1_substeps']:
                base_self_consistent=False

    tech_checks=dict(
        frozen_state_verified=bool(frozen_state_verified),
        modes_arms_lanes_verified=bool(modes_ok),
        zero_technical_faults_all_arms_modes=bool(zero_tech),
        zero_ms_pair_analytic_neg_no_contact=bool(zero_ms_aneg),
        fixed_replay_action_and_target_parity=bool(replay_parity_ok),
        fixed_replay_no_post_terminal_overrun=bool(replay_no_overrun),
        baseline_closed_vs_fixed_self_consistent=bool(base_self_consistent))
    tech_ok=all(tech_checks.values())

    def summarize_mode(mout):
        out={}
        for arm in ('B_foot_only','C_waist_only','D_combined'):
            g_imp=[];g_wors=[];g_sub_deltas=[];g_fg_deltas=[]
            j_imp=[];j_wors=[];j_sub_deltas=[];j_wp_deltas=[]
            r_reg=[];r_nf_deltas=[];r_sub_deltas=[]
            all_worsened=[];migrations=[];censored_lanes=[]
            other_j_wors=[];self_wors=[]
            for lrec in mout['lanes']:
                lid=int(lrec['lane_id'])
                p=lrec['paired_vs_baseline'][arm]
                ar=lrec['arms'][arm];ab=lrec['arms']['A_hf2']
                wf=p['worsened_flags'];mig=p['fault_migration']
                if ar['censored_at_hard_or_source_stop']:censored_lanes.append(lid)
                if mig['migrated'] or mig['new_fault'] or mig['resolved']:
                    migrations.append(dict(lane_id=lid,**mig))
                if any(wf.values()):
                    all_worsened.append(dict(lane_id=lid,flags={k:v for k,v in wf.items() if v}))
                if wf['worsened_other_joint_excess'] and ar['other_joints_excess_max_rad']>.010:
                    other_j_wors.append(lid)
                if wf['worsened_self_gap'] and ar['min_mapped_self_gap_m']<-.0015:
                    self_wors.append(lid)
                if lid in g_set:
                    g_sub_deltas.append(int(p['delta_ep1_substeps']))
                    g_fg_deltas.append(float(p['delta_foot_min_gap_m']))
                    if p['delta_foot_min_gap_m']>1e-4 or p['delta_ep1_substeps']>0 or mig['resolved']:
                        g_imp.append(lid)
                    if p['delta_ep1_nf_len']<0 or p['delta_ep1_substeps']<-1 or (p['delta_foot_min_gap_m']<-2e-4 and p['delta_ep1_substeps']<=0):
                        g_wors.append(lid)
                elif lid in j_set:
                    j_sub_deltas.append(int(p['delta_ep1_substeps']))
                    j_wp_deltas.append(float(p['delta_waist_pitch_excess_max_rad']))
                    if p['delta_waist_pitch_excess_max_rad']<-5e-4 or p['delta_ep1_substeps']>0 or mig['resolved']:
                        j_imp.append(lid)
                    if p['delta_ep1_nf_len']<0 or p['delta_ep1_substeps']<-1 or (p['delta_waist_pitch_excess_max_rad']>1e-3 and p['delta_ep1_substeps']<=0):
                        j_wors.append(lid)
                elif lid in r_set:
                    r_nf_deltas.append(int(p['delta_ep1_nf_len']))
                    r_sub_deltas.append(int(p['delta_ep1_substeps']))
                    if p['delta_ep1_nf_len']<-2 or mig['new_fault']:
                        r_reg.append(lid)
            out[arm]=dict(
                ground_improved_lanes=g_imp,ground_worsened_lanes=g_wors,
                ground_sum_delta_substeps=int(sum(g_sub_deltas)),
                ground_mean_delta_foot_gap_mm=float(1000.*np.mean(g_fg_deltas)) if g_fg_deltas else 0.,
                joint_improved_lanes=j_imp,joint_worsened_lanes=j_wors,
                joint_sum_delta_substeps=int(sum(j_sub_deltas)),
                joint_mean_delta_waist_excess_mrad=float(1000.*np.mean(j_wp_deltas)) if j_wp_deltas else 0.,
                retention_regressed_lanes=r_reg,
                retention_min_delta_nf_len=int(min(r_nf_deltas)) if r_nf_deltas else 0,
                retention_sum_delta_substeps=int(sum(r_sub_deltas)),
                other_joint_material_worsened_lanes=other_j_wors,
                self_contact_material_worsened_lanes=self_wors,
                all_worsened_cases=all_worsened,
                fault_migrations=migrations,
                censored_lanes=censored_lanes)
        return out

    s_cl=summarize_mode(closed_out) if modes_ok else {}
    s_fx=summarize_mode(fixed_out) if modes_ok else {}

    if not tech_ok:
        status='HOLD_TECHNICAL'
        reason='technical integrity, per-pair self-contact check, replay parity, or accounting breach (fail-closed)'
        interaction=dict(checked=False)
    else:
        b_cl,c_cl,d_cl=s_cl['B_foot_only'],s_cl['C_waist_only'],s_cl['D_combined']
        b_fx,c_fx,d_fx=s_fx['B_foot_only'],s_fx['C_waist_only'],s_fx['D_combined']
        b_ground_ok=bool(len(b_cl['ground_improved_lanes'])>=1 and len(b_fx['ground_improved_lanes'])>=1)
        c_joint_ok=bool(len(c_cl['joint_improved_lanes'])>=1 and len(c_fx['joint_improved_lanes'])>=1)
        d_ground_ok=bool(len(d_cl['ground_improved_lanes'])>=1 and len(d_fx['ground_improved_lanes'])>=1)
        d_joint_ok=bool(len(d_cl['joint_improved_lanes'])>=1 and len(d_fx['joint_improved_lanes'])>=1)
        d_ret_reg=bool(d_cl['retention_regressed_lanes'] or d_fx['retention_regressed_lanes'])
        d_net_reg=bool(
            d_cl['ground_sum_delta_substeps']<0 or d_cl['joint_sum_delta_substeps']<0
            or d_fx['ground_sum_delta_substeps']<0 or d_fx['joint_sum_delta_substeps']<0
            or d_cl['self_contact_material_worsened_lanes'] or d_fx['self_contact_material_worsened_lanes'])
        d_inter_reg=bool(
            (b_ground_ok and not d_ground_ok)
            or (c_joint_ok and not d_joint_ok)
            or (d_ret_reg and not (b_cl['retention_regressed_lanes'] or c_cl['retention_regressed_lanes'])))
        interaction=dict(
            checked=True,
            b_ground_gain_both_modes=b_ground_ok,
            c_joint_gain_both_modes=c_joint_ok,
            d_ground_gain_both_modes=d_ground_ok,
            d_joint_gain_both_modes=d_joint_ok,
            d_retention_regression=d_ret_reg,
            d_net_regression=d_net_reg,
            d_interaction_regression_vs_bc=d_inter_reg)
        if d_ret_reg or d_net_reg or d_inter_reg:
            status='HOLD_MATCHED_REGRESSION_OR_INTERACTION'
            if d_inter_reg:
                reason='D_combined regresses or loses B_foot_only/C_waist_only gains (HOLD and review interaction; do not promote)'
            elif d_ret_reg:
                reason='retention witness regression detected in D_combined (HOLD and review before any population check)'
            else:
                reason='net survival/self-contact regression detected in D_combined (HOLD)'
        elif d_ground_ok and d_joint_ok:
            status='GO_REVIEW_HF3_POPULATION'
            reason='technical PASS + D_combined improves ground foot contact and waist-pitch limit response across both closed_loop and fixed_action_replay without retention or B/C interaction regression (ready for Owner/Reviewer sign-off on separate 8,192x64 population check; population_authorized=False, training_authorized=False)'
        else:
            status='HOLD_MATCHED_INSUFFICIENT_GAIN'
            reason='technical PASS with no severe regression, but insufficient matched gain across both ground and joint witnesses (review whether conditional hf3_foot_dt05 or hf3_waist_m020 warrants a separate Owner-approved plan)'

    return dict(
        status=status,reason=reason,
        population_authorized=False,training_authorized=False,scientific_recovery=False,
        tech_ok=tech_ok,tech_checks=tech_checks,
        interaction_analysis=interaction,
        closed_loop_summary=s_cl,
        fixed_action_replay_summary=s_fx)


# P1 Stage I — HF4: HF3 Rebase — Contact Response & Whole-Body Load Continuity
# Authenticated real HF3 archive (iarl_humanup_m1_s1_hf3_check_Pz6bTdbm.tar.gz)
HUMANUP_M1_S1_HF4_PARENT='b2df39c438505cf572901664dd7c52f35cffe823'
HUMANUP_M1_S1_HF3_REF_SIZE=32108059
HUMANUP_M1_S1_HF3_REF_SHA='b88349b0d8bb3c7cbb71d2ef69403a5284b273a0aa6a6976999150879667d8dd'
HUMANUP_M1_S1_HF3_REF_DIGEST='8476b01c0c25b2a9c78cd71ac242bd028a4c2595d7612beb5cd3070ed0e196e3'
HUMANUP_M1_S1_HF3_REF_COMPLETE_SHA='2f2064c65ac8c60e5fe4334f56f8a3bfda8c82ea039401f86def12761ba29f3e'
HUMANUP_M1_S1_HF3_REF_REPORT_SHA='23ce5d8145eceda9f04a294b1a2f4390357445995fa78bc30837a94286446855'
HUMANUP_M1_S1_HF3_REF_TRACES_SHA='5cff14600c08e0659d9cc2855ce606f935f3f995c6495701130c2457cb37f417'
HUMANUP_M1_S1_HF3_REF_ARM_MODELS_SHA='666be66067947716eb28db828970266224ab1dc26387b193f390d534222bec31'
HUMANUP_M1_S1_HF3_REF_MODEL_A_SHA='925e8ce60f477da8bf62f9ef70665c0838e40ee3b1d6b788bbb399481dd5b2ae'
HUMANUP_M1_S1_HF3_REF_D_MODEL_SHA='310a8af2c817007aaa55fd02b843bc1c108fef55f701cc0b9c4bea67a384c59a'
HUMANUP_M1_S1_HF3_REF_BANK_SHA='de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99'

HUMANUP_M1_S1_HF4_CRITERIA=dict(
    lane7698_min_nf_len_closed_loop=41,
    lane7698_hf2_matched_nf_len=43,
    lane7698_peak_normal_max_ratio_vs_d=.95,
    lane7698_root_z_max_drop_m=.010,
    lane7953_max_nf_drop_vs_d=2,
    foot_hard_lanes_max_nf_drop_vs_d=0,
    foot_hard_lanes_max_substep_drop_vs_d=2,
    initial_fallen_min_substeps_preserved=100,
    upper_min_repaired_lanes_per_group=1,
    upper_repaired_min_substep_gain=10,
    upper_group_min_median_substep_delta=1,
    upper_common_prefix_gap_gain_m=1e-4,
    upper_max_earlier_substep_drop_vs_d=1,
    d_survivor_lanes_required_nf_len=18,
    lane18_max_substep_drop_vs_d=1,
    joint_common_prefix_materiality_report_rad=5e-4,
    d_repro_a_raw_max_abs_diff=1e-5,
)


def humanup_m1_s1_hf3_ref(hf3_path,expected_d_model_sha,expected_hf2_model_sha,expected_source_sha):
    """Authenticate completed Stage I HF3 archive (Pz6bTdbm) as immutable baseline reference
    (preserving status=HOLD_MATCHED_REGRESSION_OR_INTERACTION verbatim; technical PASS; 0 updates).
    Uses safe tar reader + NPZ allow_pickle=False + finite checks.
    Binds D_combined raw model SHA256 from hf3_arm_models.json (NOT model.json which is HF2 A),
    and extracts archived A_hf2/D_combined per-lane summaries + D closed-loop a_raw traces for
    same-run D reproduction verification.
    """
    path=Path(hf3_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_HF3_REF_SIZE,
         'M1_S1_HF4_HF3_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_HF3_REF_SHA,'M1_S1_HF4_HF3_HASH')
    prefix='iarl_humanup_m1_s1_hf3_check_'+HUMANUP_M1_S1_HF3_REF_DIGEST
    need_files={
        prefix+'/plan.json':HUMANUP_M1_S1_HF3_REF_DIGEST,
        prefix+'/complete.json':HUMANUP_M1_S1_HF3_REF_COMPLETE_SHA,
        prefix+'/hf3_matched_report.json':HUMANUP_M1_S1_HF3_REF_REPORT_SHA,
        prefix+'/hf3_matched_traces.npz':HUMANUP_M1_S1_HF3_REF_TRACES_SHA,
        prefix+'/hf3_arm_models.json':HUMANUP_M1_S1_HF3_REF_ARM_MODELS_SHA,
        prefix+'/model.json':expected_hf2_model_sha,
        prefix+'/source_contract.json':expected_source_sha,
        prefix+'/teacher_reset_bank.npz':HUMANUP_M1_S1_HF3_REF_BANK_SHA,
    }
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_S1_HF4_HF3_UNSAFE')
            if member.isfile():
                need(member.size<256*1024**2,'M1_S1_HF4_HF3_MEMBER_SIZE')
                if member.name in need_files:
                    files[member.name]=tf.extractfile(member).read()
    for req_k,hpin in need_files.items():
        need(req_k in files and rt.sha(files[req_k])==hpin,'M1_S1_HF4_HF3_PIN:'+req_k.split('/')[-1])
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/hf3_matched_report.json'])
    arms=json.loads(files[prefix+'/hf3_arm_models.json'])
    need(plan.get('source')==HUMANUP_M1_S1_HF4_PARENT
         and plan.get('schema')=='IARL_HUMANUP_M1_STAGE1_HF3_MATCHED_CHECK_1'
         and comp.get('status')=='HOLD_MATCHED_REGRESSION_OR_INTERACTION'
         and comp.get('plan_sha256')==HUMANUP_M1_S1_HF3_REF_DIGEST
         and comp.get('optimizer_updates')==0 and not comp.get('training_authorized')
         and not comp.get('population_authorized')
         and bool(comp.get('decision',{}).get('tech_ok',False))
         and arms.get('arm_model_receipt_sha256',{}).get('A_hf2')==expected_hf2_model_sha
         and arms.get('arm_model_receipt_sha256',{}).get('D_combined')==expected_d_model_sha,
         'M1_S1_HF4_HF3_CONTRACT')
    d_a_raw={}
    with np.load(io.BytesIO(files[prefix+'/teacher_reset_bank.npz']),allow_pickle=False) as zb:
        for k in zb.files:
            arr=np.asarray(zb[k])
            if np.issubdtype(arr.dtype,np.floating):
                need(bool(np.isfinite(arr).all()),'M1_S1_HF4_HF3_BANK_FINITE:'+k)
    with np.load(io.BytesIO(files[prefix+'/hf3_matched_traces.npz']),allow_pickle=False) as zt:
        for lid in rt.HUMANUP_M1_S1_HF3_ALL_LANES:
            ak=f'closed_loop__lane{int(lid):04d}_D_combined__ctrl_a_raw'
            need(ak in zt.files,'M1_S1_HF4_HF3_TRACE_MISSING:'+ak)
            arr=np.asarray(zt[ak],dtype=np.float32)
            need(arr.ndim==2 and arr.shape[1]==23 and bool(np.isfinite(arr).all()),'M1_S1_HF4_HF3_TRACE_ABI:'+ak)
            d_a_raw[int(lid)]=arr.copy()
    cl_lanes={int(l['lane_id']):l for l in rep['closed_loop']['lanes']}
    need(set(cl_lanes.keys())==set(rt.HUMANUP_M1_S1_HF3_ALL_LANES),'M1_S1_HF4_HF3_LANES')
    archived_lanes={}
    for lid in rt.HUMANUP_M1_S1_HF3_ALL_LANES:
        lr=cl_lanes[int(lid)]
        archived_lanes[int(lid)]=dict(
            A_hf2={k:lr['arms']['A_hf2'][k] for k in ('ep1_len','ep1_nf_len','ep1_substeps','final_reason','final_reason_name','min_ground_gap_m','foot_min_gap_m')},
            D_combined={k:lr['arms']['D_combined'][k] for k in ('ep1_len','ep1_nf_len','ep1_substeps','final_reason','final_reason_name','min_ground_gap_m','foot_min_gap_m')})
    ref_ev=dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_S1_HF3_REF_DIGEST,
        complete_sha256=HUMANUP_M1_S1_HF3_REF_COMPLETE_SHA,
        report_sha256=HUMANUP_M1_S1_HF3_REF_REPORT_SHA,
        traces_sha256=HUMANUP_M1_S1_HF3_REF_TRACES_SHA,
        arm_models_sha256=HUMANUP_M1_S1_HF3_REF_ARM_MODELS_SHA,
        model_a_sha256=HUMANUP_M1_S1_HF3_REF_MODEL_A_SHA,
        model_d_sha256=HUMANUP_M1_S1_HF3_REF_D_MODEL_SHA,
        bank_sha256=HUMANUP_M1_S1_HF3_REF_BANK_SHA,
        status='HOLD_MATCHED_REGRESSION_OR_INTERACTION',
        tech_ok=True,
        historical_reference_preserved_verbatim=True,
        total_active_controls_executed=int(comp['total_active_controls_executed']),
        total_actual_mjx_substeps=int(comp['total_actual_mjx_substeps']),
        wall_s=float(comp['wall_s']),
        archived_closed_loop_lanes=archived_lanes)
    return ref_ev,dict(lanes=archived_lanes,d_a_raw=d_a_raw)


def humanup_m1_stage1_hf4_matched_score(closed_out,fixed_out,*,hf3_archived=None,d_repro_summary=None,frozen_state_verified=True):
    """Prospective fail-closed scorer for HF4 14-lane dual-mode matched verification rebased on
    D_combined (hf3_combined) vs E_foot (hf4_foot_moderate) vs F_upper (hf4_upper_support) vs
    G_combined (hf4_combined).
    - Separates equal-exposure common_prefix_response from extended/censored trajectory outcomes.
    - Scores E_foot, F_upper, and G_combined independently; checks G interaction against E/F.
    - NEVER auto-selects G or auto-authorizes population check / PPO training
      (population_authorized=False, training_authorized=False, scientific_recovery=False ALWAYS).
    """
    crit=HUMANUP_M1_S1_HF4_CRITERIA
    exp_arms=('D_combined','E_foot','F_upper','G_combined')
    cand_arms=('E_foot','F_upper','G_combined')
    exp_lanes=list(rt.HUMANUP_M1_S1_HF3_ALL_LANES)
    torso_lanes=tuple(rt.HUMANUP_M1_S1_HF4_TORSO_LANES)
    shoulder_lanes=tuple(rt.HUMANUP_M1_S1_HF4_SHOULDER_LANES)
    surv_lanes=tuple(rt.HUMANUP_M1_S1_HF4_D_SURVIVOR_LANES)
    foot_hard_lanes=tuple(rt.HUMANUP_M1_S1_HF4_FOOT_HARD_LANES)
    init_fallen_lanes=(0,1)

    modes_ok=(closed_out.get('execution_mode')=='closed_loop'
        and fixed_out.get('execution_mode')=='fixed_action_replay'
        and closed_out.get('baseline_arm')=='D_combined'
        and fixed_out.get('baseline_arm')=='D_combined'
        and tuple(closed_out.get('arm_names',()))==exp_arms
        and tuple(fixed_out.get('arm_names',()))==exp_arms
        and list(closed_out.get('target_lanes',[]))==exp_lanes
        and list(fixed_out.get('target_lanes',[]))==exp_lanes)

    zero_tech=True;zero_ms_aneg=True;replay_parity_ok=True;replay_no_overrun=True
    base_self_consistent=True;common_prefix_ok=True
    for mname,mout in (('closed_loop',closed_out),('fixed_action_replay',fixed_out)):
        for lrec in mout.get('lanes',[]):
            cap_i=int(lrec.get('effective_cap',0))
            for aname in exp_arms:
                ar=lrec['arms'][aname]
                if int(ar.get('tech_bits',0))!=0:zero_tech=False
                if int(ar.get('ms_analytic_neg_no_contact_substeps_any',0))!=0:zero_ms_aneg=False
                if mname=='fixed_action_replay' and int(ar['ep1_len'])>cap_i:replay_no_overrun=False
            for aname in cand_arms:
                p=lrec['paired_vs_baseline'][aname]
                cpr=p.get('common_prefix_response')
                if not (isinstance(cpr,dict) and int(cpr.get('substeps',0))>0
                        and 'baseline' in cpr and 'candidate' in cpr):
                    common_prefix_ok=False
                if mname=='fixed_action_replay':
                    if (p['shared_controls_a_raw_max_abs_diff']>1e-6
                        or p['shared_controls_req_target_max_abs_diff']>1e-6
                        or p['shared_controls_exec_target_max_abs_diff']>1e-6):
                        replay_parity_ok=False
    if modes_ok:
        for cl,fl in zip(closed_out['lanes'],fixed_out['lanes']):
            cd=cl['arms']['D_combined'];fd=fl['arms']['D_combined']
            if cd['ep1_len']!=fd['ep1_len'] or cd['ep1_substeps']!=fd['ep1_substeps'] or cd['final_reason']!=fd['final_reason']:
                base_self_consistent=False
    d_repro_ok=True if d_repro_summary is None else bool(d_repro_summary.get('exact_match',False))

    tech_checks=dict(
        frozen_state_verified=bool(frozen_state_verified),
        modes_arms_lanes_verified=bool(modes_ok),
        zero_technical_faults_all_arms_modes=bool(zero_tech),
        zero_ms_pair_analytic_neg_no_contact=bool(zero_ms_aneg),
        common_prefix_response_present_all_pairs=bool(common_prefix_ok),
        fixed_replay_action_and_target_parity=bool(replay_parity_ok),
        fixed_replay_no_post_terminal_overrun=bool(replay_no_overrun),
        baseline_d_closed_vs_fixed_self_consistent=bool(base_self_consistent),
        d_closed_loop_reproduction_vs_hf3_archive=bool(d_repro_ok))
    tech_ok=all(tech_checks.values())

    if not tech_ok:
        return dict(
            status='HOLD_TECHNICAL',
            reason='technical integrity, common-prefix telemetry, replay parity, D reproduction, or accounting breach (fail-closed)',
            recommended_candidate_for_review=None,
            population_authorized=False,training_authorized=False,scientific_recovery=False,
            tech_ok=False,tech_checks=tech_checks,
            criteria=dict(crit),d_reproduction=d_repro_summary,
            per_arm={},interaction_analysis=dict(checked=False))

    cl_by={int(l['lane_id']):l for l in closed_out['lanes']}
    fx_by={int(l['lane_id']):l for l in fixed_out['lanes']}
    hf3_lanes=(hf3_archived.get('lanes',{}) if isinstance(hf3_archived,dict) else {})

    def eval_arm(arm):
        # 1) Foot & standing retention (7698, 7953, 6489, 1901, 0, 1)
        l7698_cl=cl_by[7698];l7698_fx=fx_by[7698]
        a7698_cl=l7698_cl['arms'][arm];d7698_cl=l7698_cl['arms']['D_combined']
        p7698_cl=l7698_cl['paired_vs_baseline'][arm];p7698_fx=l7698_fx['paired_vs_baseline'][arm]
        cpr7698_cl=p7698_cl['common_prefix_response'];cpr7698_fx=p7698_fx['common_prefix_response']
        def _7698_phys_ok(cpr):
            b0,c0=cpr['baseline'],cpr['candidate']
            peak_ratio=(float(c0['foot_peak_normal_bw']/b0['foot_peak_normal_bw'])
                if b0['foot_peak_normal_bw']>1e-9 else 1.0)
            peak_ok=peak_ratio<=crit['lane7698_peak_normal_max_ratio_vs_d']
            late_b=b0.get('late_support_fraction');late_c=c0.get('late_support_fraction')
            cont_ok=bool(
                (late_b is not None and late_c is not None and late_c>late_b+1e-6)
                or (c0['longest_low_support_ms']<b0['longest_low_support_ms']-1e-6)
                or (c0['foot_endpoint_integral_ns']>b0['foot_endpoint_integral_ns']+1e-6))
            rz_ok=bool(c0['root_z_final_m']>=b0['root_z_final_m']-crit['lane7698_root_z_max_drop_m'])
            return dict(ok=bool(peak_ok and cont_ok and rz_ok),peak_ratio=peak_ratio,
                        peak_ok=peak_ok,continuity_ok=cont_ok,root_z_ok=rz_ok,
                        base_peak_bw=b0['foot_peak_normal_bw'],cand_peak_bw=c0['foot_peak_normal_bw'],
                        base_late_support=late_b,cand_late_support=late_c,
                        base_low_supp_ms=b0['longest_low_support_ms'],cand_low_supp_ms=c0['longest_low_support_ms'],
                        base_root_z_m=b0['root_z_final_m'],cand_root_z_m=c0['root_z_final_m'])
        f7698_cl=_7698_phys_ok(cpr7698_cl);f7698_fx=_7698_phys_ok(cpr7698_fx)
        reclaim_7698_nf=bool(a7698_cl['ep1_nf_len']>=crit['lane7698_min_nf_len_closed_loop'])
        no_early_hard_7698=bool(not (a7698_cl['final_reason_name'] in ('hard_pen','hard_joint','hard_self')
                                     and a7698_cl['ep1_nf_len']<crit['lane7698_min_nf_len_closed_loop'])
                                and l7698_fx['paired_vs_baseline'][arm]['delta_ep1_substeps']>=-crit['foot_hard_lanes_max_substep_drop_vs_d'])
        # Lane 7953 uses same-run D (820ms / 40 NF) as long reference
        a7953_cl=cl_by[7953]['arms'][arm];d7953_cl=cl_by[7953]['arms']['D_combined']
        ok_7953=bool(a7953_cl['ep1_nf_len']>=d7953_cl['ep1_nf_len']-crit['lane7953_max_nf_drop_vs_d']
                     and fx_by[7953]['paired_vs_baseline'][arm]['delta_ep1_substeps']>=-crit['foot_hard_lanes_max_substep_drop_vs_d'])
        # Foot hard-pen lanes 6489/1901 & initial fallen 0/1
        fh_reg=[]
        for lid in foot_hard_lanes:
            pcl=cl_by[lid]['paired_vs_baseline'][arm];pfx=fx_by[lid]['paired_vs_baseline'][arm]
            if (pcl['delta_ep1_nf_len']<-crit['foot_hard_lanes_max_nf_drop_vs_d']
                or pcl['delta_ep1_substeps']<-crit['foot_hard_lanes_max_substep_drop_vs_d']
                or pfx['delta_ep1_substeps']<-crit['foot_hard_lanes_max_substep_drop_vs_d']):
                fh_reg.append(lid)
        init_reg=[]
        for lid in init_fallen_lanes:
            acl=cl_by[lid]['arms'][arm]
            if (acl['ep1_substeps']<crit['initial_fallen_min_substeps_preserved']
                and cl_by[lid]['paired_vs_baseline'][arm]['delta_ep1_substeps']<-crit['foot_hard_lanes_max_substep_drop_vs_d']):
                init_reg.append(lid)
        foot_gain=bool(reclaim_7698_nf and no_early_hard_7698 and f7698_cl['ok'] and f7698_fx['ok']
                       and ok_7953 and (not fh_reg) and (not init_reg))
        foot_regressed=bool((not ok_7953) or bool(fh_reg) or bool(init_reg)
                            or (a7698_cl['ep1_nf_len']<d7698_cl['ep1_nf_len']-2))

        # 2) Upper support: torso (0,1117,2,3194) and shoulder (1,3426,18)
        def _eval_upper_group(lanes_g,prim_name):
            repaired=[];earlier=[];deltas_cl=[];deltas_fx=[];gap_gain_cl=[];gap_gain_fx=[]
            for lid in lanes_g:
                pcl=cl_by[lid]['paired_vs_baseline'][arm];pfx=fx_by[lid]['paired_vs_baseline'][arm]
                ds_cl=int(pcl['delta_ep1_substeps']);ds_fx=int(pfx['delta_ep1_substeps'])
                deltas_cl.append(ds_cl);deltas_fx.append(ds_fx)
                if (ds_cl>=crit['upper_repaired_min_substep_gain']
                    or pcl['delta_ep1_nf_len']>=1 or pcl['fault_migration']['resolved']):
                    repaired.append(lid)
                if ds_cl<-crit['upper_max_earlier_substep_drop_vs_d'] or ds_fx<-crit['upper_max_earlier_substep_drop_vs_d']:
                    earlier.append(lid)
                g_b_cl=pcl['common_prefix_response']['baseline']['upper_min_gap_m'][prim_name]
                g_c_cl=pcl['common_prefix_response']['candidate']['upper_min_gap_m'][prim_name]
                if g_c_cl-g_b_cl>crit['upper_common_prefix_gap_gain_m']:gap_gain_cl.append(lid)
                g_b_fx=pfx['common_prefix_response']['baseline']['upper_min_gap_m'][prim_name]
                g_c_fx=pfx['common_prefix_response']['candidate']['upper_min_gap_m'][prim_name]
                if g_c_fx-g_b_fx>crit['upper_common_prefix_gap_gain_m']:gap_gain_fx.append(lid)
            med_cl=float(np.median(deltas_cl)) if deltas_cl else 0.
            ok_g=bool(len(repaired)>=crit['upper_min_repaired_lanes_per_group']
                      and med_cl>=crit['upper_group_min_median_substep_delta']
                      and len(gap_gain_cl)>=1 and len(gap_gain_fx)>=1
                      and len(earlier)==0)
            return dict(ok=ok_g,repaired_lanes=repaired,earlier_hard_fault_lanes=earlier,
                        median_delta_substeps_cl=med_cl,deltas_substeps_cl=deltas_cl,deltas_substeps_fx=deltas_fx,
                        common_prefix_gap_improved_cl=gap_gain_cl,common_prefix_gap_improved_fx=gap_gain_fx)
        torso_eval=_eval_upper_group(torso_lanes,'m1_torso_link_0')
        shoulder_eval=_eval_upper_group(shoulder_lanes,'m1_right_shoulder_yaw_link_0')
        upper_gain=bool(torso_eval['ok'] and shoulder_eval['ok'])
        upper_regressed=bool(torso_eval['earlier_hard_fault_lanes'] or shoulder_eval['earlier_hard_fault_lanes'])

        # 3) Joint survivors (7424,7293,6578), lane 18, same-time 23-joint materiality, lane1 ankle, 3194/6578 self
        lost_survivors=[]
        for lid in surv_lanes:
            acl=cl_by[lid]['arms'][arm];afx=fx_by[lid]['arms'][arm]
            if (acl['ep1_nf_len']<crit['d_survivor_lanes_required_nf_len']
                or acl['censored_at_hard_or_source_stop'] or afx['censored_at_hard_or_source_stop']):
                lost_survivors.append(lid)
        a18_cl=cl_by[18]['arms'][arm];p18_cl=cl_by[18]['paired_vs_baseline'][arm];p18_fx=fx_by[18]['paired_vs_baseline'][arm]
        lane18_ok=bool(a18_cl['final_reason_name']!='hard_joint'
                       and p18_cl['delta_ep1_substeps']>=-crit['lane18_max_substep_drop_vs_d']
                       and p18_fx['delta_ep1_substeps']>=-crit['lane18_max_substep_drop_vs_d'])
        new_hard_joint=[];new_hard_self=[];earlier_any_hard=[]
        joint_mat_reports=[];migrations=[]
        for lid in exp_lanes:
            for mname,by_m in (('closed_loop',cl_by),('fixed_action_replay',fx_by)):
                lr=by_m[lid];ar=lr['arms'][arm];ad=lr['arms']['D_combined'];p=lr['paired_vs_baseline'][arm]
                mig=p['fault_migration']
                if mname=='closed_loop' and (mig['migrated'] or mig['new_fault'] or mig['resolved']):
                    migrations.append(dict(lane_id=lid,**mig))
                if ar['final_reason_name']=='hard_joint' and ad['final_reason_name']!='hard_joint':
                    new_hard_joint.append((mname,lid))
                if ar['final_reason_name']=='hard_self' and ad['final_reason_name']!='hard_self':
                    new_hard_self.append((mname,lid))
                if (ar['final_reason_name'] in ('hard_pen','hard_joint','hard_self','hard_chatter','hard_sroot')
                    and p['delta_ep1_substeps']<-crit['foot_hard_lanes_max_substep_drop_vs_d']):
                    earlier_any_hard.append((mname,lid,int(p['delta_ep1_substeps']),ar['final_reason_name']))
                cpr=p['common_prefix_response']
                jb=np.asarray(cpr['baseline']['joint_excess_max_rad_23'])
                jc=np.asarray(cpr['candidate']['joint_excess_max_rad_23'])
                dj=jc-jb
                mx_i=int(np.argmax(dj))
                if float(dj[mx_i])>crit['joint_common_prefix_materiality_report_rad']:
                    joint_mat_reports.append(dict(mode=mname,lane_id=lid,joint_idx=mx_i,
                        delta_common_prefix_rad=float(dj[mx_i]),base_rad=float(jb[mx_i]),cand_rad=float(jc[mx_i])))

        # Explicit witness inspections (1117, 3426, lane1 ankle, 3194 self, 6578 positive self gap)
        def _w_delta_vs_hf2(lid):
            a_hf2=hf3_lanes.get(lid,{}).get('A_hf2')
            d_sub=cl_by[lid]['arms']['D_combined']['ep1_substeps']
            c_sub=cl_by[lid]['arms'][arm]['ep1_substeps']
            return dict(cand_substeps=c_sub,d_substeps=d_sub,delta_vs_d=c_sub-d_sub,
                        hf2_matched_substeps=(a_hf2['ep1_substeps'] if a_hf2 else None),
                        delta_vs_hf2=(c_sub-a_hf2['ep1_substeps'] if a_hf2 else None))
        cpr1=cl_by[1]['paired_vs_baseline'][arm]['common_prefix_response']
        cpr3194=cl_by[3194]['paired_vs_baseline'][arm]['common_prefix_response']
        cpr6578=cl_by[6578]['paired_vs_baseline'][arm]['common_prefix_response']
        special_witnesses=dict(
            lane1117_recovery=_w_delta_vs_hf2(1117),
            lane3426_recovery=_w_delta_vs_hf2(3426),
            lane1_ankle_common_vs_whole=dict(
                common_prefix_substeps=cpr1['substeps'],
                common_prefix_ankle_max_base_rad=float(max(cpr1['baseline']['joint_excess_max_rad_23'][i] for i in (4,5,10,11))),
                common_prefix_ankle_max_cand_rad=float(max(cpr1['candidate']['joint_excess_max_rad_23'][i] for i in (4,5,10,11))),
                whole_traj_ankle_max_cand_rad=cl_by[1]['arms'][arm]['ankle_excess_max_rad']),
            lane3194_self_overlap=dict(
                common_prefix_min_self_base_m=cpr3194['baseline']['min_mapped_self_gap_m'],
                common_prefix_min_self_cand_m=cpr3194['candidate']['min_mapped_self_gap_m'],
                whole_traj_min_self_cand_m=cl_by[3194]['arms'][arm]['min_mapped_self_analytic_gap_m'],
                within_3mm_hard_gate=bool(cl_by[3194]['arms'][arm]['min_mapped_self_gap_m']>=-.003)),
            lane6578_positive_self_clearance=dict(
                common_prefix_min_self_base_m=cpr6578['baseline']['min_mapped_self_gap_m'],
                common_prefix_min_self_cand_m=cpr6578['candidate']['min_mapped_self_gap_m'],
                positive_clearance_only_not_collision=bool(cpr6578['candidate']['min_mapped_self_gap_m']>0.)),
            lane7953_reference_note=dict(
                same_run_d_nf_len=d7953_cl['ep1_nf_len'],same_run_d_substeps=d7953_cl['ep1_substeps'],
                cand_nf_len=a7953_cl['ep1_nf_len'],cand_substeps=a7953_cl['ep1_substeps'],
                hf2_matched_substeps=(hf3_lanes.get(7953,{}).get('A_hf2',{}).get('ep1_substeps')),
                note='D (820ms/40 NF) is long matched reference; 8192-lane population history is descriptive only'))

        joint_ok=bool((not lost_survivors) and lane18_ok and (not new_hard_joint) and (not new_hard_self))
        any_regression=bool(foot_regressed or upper_regressed or (not joint_ok) or bool(earlier_any_hard))
        return dict(
            foot_gain=foot_gain,upper_gain=upper_gain,joint_preserved=joint_ok,
            any_regression=any_regression,
            lane7698=dict(reclaim_nf_ok=reclaim_7698_nf,no_early_hard=no_early_hard_7698,
                          cand_nf_len=a7698_cl['ep1_nf_len'],d_nf_len=d7698_cl['ep1_nf_len'],
                          closed_loop_common_prefix=f7698_cl,fixed_replay_common_prefix=f7698_fx),
            lane7953_ok=ok_7953,foot_hard_regressed_lanes=fh_reg,initial_fallen_regressed_lanes=init_reg,
            torso_group=torso_eval,shoulder_group=shoulder_eval,
            lost_d_survivors=lost_survivors,lane18_ok=lane18_ok,
            new_hard_joint=new_hard_joint,new_hard_self=new_hard_self,earlier_hard_faults=earlier_any_hard,
            common_prefix_joint_materiality_gt_0p5mrad=joint_mat_reports,
            fault_migrations_closed_loop=migrations,
            special_witnesses=special_witnesses)

    per_arm={a:eval_arm(a) for a in cand_arms}
    ev_e,ev_f,ev_g=per_arm['E_foot'],per_arm['F_upper'],per_arm['G_combined']
    g_inter_reg=bool(
        (ev_e['foot_gain'] and not ev_g['foot_gain'])
        or (ev_f['upper_gain'] and not ev_g['upper_gain'])
        or (ev_g['any_regression'] and not (ev_e['any_regression'] and ev_f['any_regression'])))
    interaction=dict(
        checked=True,
        e_foot_gain=ev_e['foot_gain'],e_any_regression=ev_e['any_regression'],
        f_upper_gain=ev_f['upper_gain'],f_any_regression=ev_f['any_regression'],
        g_foot_gain=ev_g['foot_gain'],g_upper_gain=ev_g['upper_gain'],
        g_joint_preserved=ev_g['joint_preserved'],g_any_regression=ev_g['any_regression'],
        g_interaction_regression_vs_ef=g_inter_reg)

    if ev_g['any_regression'] or g_inter_reg:
        status='HOLD_MATCHED_REGRESSION_OR_INTERACTION';rec_cand=None
        if g_inter_reg:
            reason='G_combined regresses or loses isolated E_foot/F_upper gains (HOLD and review interaction; do not auto-select G)'
        else:
            reason='regression detected in G_combined vs D_combined (lost survivor, earlier hard fault, or 7953/foot-hard regression; HOLD)'
    elif ev_g['foot_gain'] and ev_g['upper_gain'] and ev_g['joint_preserved']:
        status='GO_REVIEW_HF4_POPULATION';rec_cand='G_combined'
        reason='technical PASS + G_combined satisfies predeclared Foot (7698 reclaim + common-prefix load/peak/root), Upper (torso & shoulder groups), and Joint/Survivor criteria across closed_loop and fixed_action_replay without regression/interaction (ready for Owner/Reviewer sign-off on separate 8,192x64 population check; population_authorized=False, training_authorized=False)'
    elif ev_e['foot_gain'] and (not ev_e['any_regression']) and ev_e['joint_preserved'] and (not ev_f['upper_gain']):
        status='HOLD_MATCHED_INSUFFICIENT_GAIN';rec_cand='E_foot_partial_only'
        reason='technical PASS: E_foot achieved foot criteria without regression, but upper-support gain not met (review whether isolated E_foot or follow-up upper diagnostic is warranted; no auto-promotion)'
    elif ev_f['upper_gain'] and (not ev_f['any_regression']) and ev_f['joint_preserved'] and (not ev_e['foot_gain']):
        status='HOLD_MATCHED_INSUFFICIENT_GAIN';rec_cand='F_upper_partial_only'
        reason='technical PASS: F_upper achieved upper-support criteria without regression, but foot/7698 criteria not met (review whether conditional 0.5ms foot diagnostic or F_upper review is warranted; no auto-promotion)'
    else:
        status='HOLD_MATCHED_INSUFFICIENT_GAIN';rec_cand=None
        reason='technical PASS with no severe G regression, but predeclared Foot and Upper criteria not simultaneously satisfied (retain evidence; no parameter sweep; review conditional 0.5ms foot diagnostic only if high-speed foot impact remains)'

    return dict(
        status=status,reason=reason,
        recommended_candidate_for_review=rec_cand,
        population_authorized=False,training_authorized=False,scientific_recovery=False,
        tech_ok=True,tech_checks=tech_checks,
        criteria=dict(crit),d_reproduction=d_repro_summary,
        per_arm=per_arm,interaction_analysis=interaction)


def humanup_m1_stage1_hf3_check(args,*,mode='plan',revision='hf3'):
    """P1 — HumanUP Recovery Teacher PPO / Stage I — Matched Contact & Joint-Limit Response Check.
    Supports revision='hf3' (default, 100% preserved legacy HF3 behavior: A_hf2/B_foot_only/C_waist_only/D_combined)
    and revision='hf4' (HF3 rebase: D_combined/E_foot/F_upper/G_combined with same-time common_prefix_response,
    compact per-named-upper-pair contact telemetry, and authenticated Pz6bTdbm D reproduction check).
    ZERO 8,192 population run, ZERO conditional auto-trigger, ZERO optimizer/normalizer updates.
    Supports --plan and --check SHA256 ONLY; population_authorized=False, training_authorized=False ALWAYS.
    """
    import functools, time, warnings
    need(mode in ('plan','check'),'M1_S1_HF3_MODE')
    need(revision in ('hf3','hf4'),'M1_S1_HF_REVISION:'+str(revision))
    is_hf4=(revision=='hf4')
    tag='M1_S1_HF4' if is_hf4 else 'M1_S1_HF3'
    if is_hf4:
        expected_len=7 if mode=='plan' else 8
        need(len(args)==expected_len,
             'M1_S1_HF4_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE U0_BASE_ARCHIVE HF2_ARCHIVE HF3_ARCHIVE [DIGEST]')
        req_parent=HUMANUP_M1_S1_HF4_PARENT
        arm_prof_spec=rt.HUMANUP_M1_S1_HF4_ARM_PROFILES
        base_arm='D_combined'
    else:
        expected_len=6 if mode=='plan' else 7
        need(len(args)==expected_len,
             'M1_S1_HF3_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE U0_BASE_ARCHIVE HF2_ARCHIVE [DIGEST]')
        req_parent=HUMANUP_M1_S1_HF3_PARENT
        arm_prof_spec=rt.HUMANUP_M1_S1_HF3_ARM_PROFILES
        base_arm='A_hf2'
    r5_ev,bank_r5,_,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,tag+'_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),tag+'_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',req_parent,head],cwd=rt.ROOT).returncode==0,
         tag+'_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),tag+'_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)

    # 1) Authenticate unmodified baseline model == R5 & u0fBB4dq
    mj,m_base,binding_base=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,m1_stage1_hf_map=False)
    need(rt.canonical(binding_base)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),tag+'_BASE_MODEL_DRIFT')
    base_model_raw=rt.canonical(binding_base);source_raw=rt.canonical(source)
    u0_hist_ev=humanup_m1_s1_env_baseline_ref(args[4],rt.sha(base_model_raw),rt.sha(source_raw))
    _,base_treatment=humanup_m1_r43_treatment(binding_base)
    need(base_treatment==treatment_r5,tag+'_BASE_TREATMENT_DRIFT')
    del m_base

    # 2) Compile & verify all 4 explicit matched arms
    arm_models={};raw_arm_bindings={};arm_bindings={};arm_treatments={};arm_model_shas={};arm_array_diffs={}
    for aname,pname in arm_prof_spec:
        _,m_a,b_a=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,
                             m1_stage1_hf_map=True,m1_stage1_hf_profile=pname)
        need(bool(b_a.get('stage1_hf_map')) and bool(b_a.get('guard_self_coverage_verified')),
             tag+'_ARM_CONTRACT_'+aname)
        need(int(m_a.opt.iterations)==3 and int(m_a.opt.ls_iterations)==5 and int(m_a.opt.cone)==0
             and abs(float(m_a.opt.timestep)-tr.HUMANUP_M1_PHYSICS_DT)<1e-12,tag+'_ARM_SOLVER_ABI_'+aname)
        act_b,act_t=humanup_m1_r43_treatment(b_a)
        need({k:v for k,v in act_t.items() if k!='effective_binding_sha256'}==
             {k:v for k,v in treatment_r5.items() if k!='effective_binding_sha256'},tag+'_ARM_TREATMENT_'+aname)
        arm_models[aname]=m_a;raw_arm_bindings[aname]=b_a
        arm_bindings[aname]=act_b;arm_treatments[aname]=act_t
        arm_model_shas[aname]=rt.sha(rt.canonical(b_a))

    model_base_arm_raw=rt.canonical(raw_arm_bindings[base_arm])
    if is_hf4:
        need(arm_model_shas['D_combined']==HUMANUP_M1_S1_HF3_REF_D_MODEL_SHA,'M1_S1_HF4_ARM_D_DRIFT_VS_HF3')
        hf2_hist_ev,hf2_ep1_ref=humanup_m1_s1_hf2_ref(args[5],HUMANUP_M1_S1_HF2_REF_MODEL_SHA,rt.sha(source_raw))
        hf3_hist_ev,hf3_archived=humanup_m1_s1_hf3_ref(args[6],arm_model_shas['D_combined'],
                                                       HUMANUP_M1_S1_HF2_REF_MODEL_SHA,rt.sha(source_raw))
        print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+arm_model_shas['D_combined'],flush=True)
        base_arrs=raw_arm_bindings['D_combined']['model_arrays']
        d_solref=np.asarray(arm_models['D_combined'].pair_solref)
        for aname,exp_rows in (('E_foot',4),('F_upper',3),('G_combined',7)):
            rb_a=raw_arm_bindings[aname]
            changed={k:dict(hf3_d=base_arrs[k],arm=rb_a['model_arrays'][k])
                     for k in base_arrs if rb_a['model_arrays'][k]!=base_arrs[k]}
            need(set(changed.keys())=={'pair_solref'},'M1_S1_HF4_ARRAY_SCOPE_'+aname)
            row_diff_ids=np.flatnonzero(np.any(~np.isclose(np.asarray(arm_models[aname].pair_solref),d_solref,atol=1e-12,rtol=0),axis=1)).tolist()
            f_ids=list(rb_a.get('foot_floor_pair_ids') or [])
            u_ids=list(rb_a.get('upper_floor_pair_ids') or [])
            exp_id_set=set(f_ids if aname=='E_foot' else (u_ids if aname=='F_upper' else f_ids+u_ids))
            need(len(row_diff_ids)==exp_rows and set(row_diff_ids)==exp_id_set,'M1_S1_HF4_ROW_SCOPE_'+aname)
            arm_array_diffs[aname]=dict(
                changed_arrays=changed,
                unchanged_arrays_count=len(base_arrs)-len(changed),
                changed_pair_solref_row_count=len(row_diff_ids),
                changed_pair_solref_row_ids=[int(x) for x in row_diff_ids],
                foot_floor_pair_ids=rb_a.get('foot_floor_pair_ids'),
                foot_floor_pair_names=rb_a.get('foot_floor_pair_names'),
                foot_floor_solref=rb_a.get('foot_floor_solref'),
                upper_floor_pair_ids=rb_a.get('upper_floor_pair_ids'),
                upper_floor_pair_names=rb_a.get('upper_floor_pair_names'),
                upper_floor_solref=rb_a.get('upper_floor_solref'),
                remaining_floor_pair_ids=rb_a.get('remaining_floor_pair_ids'),
                other_floor_solref=rb_a.get('other_floor_solref'),
                waist_pitch_joint_id=rb_a.get('waist_pitch_joint_id'),
                waist_pitch_solreflimit=rb_a.get('waist_pitch_solreflimit'),
                waist_pitch_margin_rad=rb_a.get('waist_pitch_margin_rad'))
    else:
        need(arm_model_shas['A_hf2']==HUMANUP_M1_S1_HF2_REF_MODEL_SHA,'M1_S1_HF3_ARM_A_DRIFT_VS_HF2')
        hf2_hist_ev,hf2_ep1_ref=humanup_m1_s1_hf2_ref(args[5],arm_model_shas['A_hf2'],rt.sha(source_raw))
        hf3_hist_ev=None;hf3_archived=None
        print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+arm_model_shas['A_hf2'],flush=True)
        base_arrs=raw_arm_bindings['A_hf2']['model_arrays']
        expected_changed_keys={
            'B_foot_only':{'pair_solref'},
            'C_waist_only':{'jnt_solref','jnt_margin'},
            'D_combined':{'pair_solref','jnt_solref','jnt_margin'},
        }
        for aname in ('B_foot_only','C_waist_only','D_combined'):
            rb_a=raw_arm_bindings[aname]
            changed={k:dict(hf2=base_arrs[k],arm=rb_a['model_arrays'][k])
                     for k in base_arrs if rb_a['model_arrays'][k]!=base_arrs[k]}
            need(set(changed.keys())==expected_changed_keys[aname],'M1_S1_HF3_ARRAY_SCOPE_'+aname)
            arm_array_diffs[aname]=dict(
                changed_arrays=changed,
                unchanged_arrays_count=len(base_arrs)-len(changed),
                foot_floor_pair_ids=rb_a.get('foot_floor_pair_ids'),
                foot_floor_pair_names=rb_a.get('foot_floor_pair_names'),
                foot_floor_solref=rb_a.get('foot_floor_solref'),
                other_floor_solref=rb_a.get('other_floor_solref'),
                waist_pitch_joint_id=rb_a.get('waist_pitch_joint_id'),
                waist_pitch_solreflimit=rb_a.get('waist_pitch_solreflimit'),
                waist_pitch_margin_rad=rb_a.get('waist_pitch_margin_rad'))

    # 3) Static reset bank audit (NO-OP; byte-identical to R5 & KwHuvg11 & Pz6bTdbm), envelope, body groups, fresh frozen RMA
    active_binding=arm_bindings[base_arm];active_treatment=arm_treatments[base_arm]
    active_bank,reset_audit=tr.humanup_m1_audit_and_repair_reset_bank(
        mj,arm_models[base_arm],bank_r5,active_binding,pen_gate_m=float(HUMANUP_M1_R2_GATES['contact_penetration_m']))
    need((not reset_audit['correction_applied']) and reset_audit['byte_identical_to_parent'],tag+'_RESET_BANK_UNMODIFIED')
    joint_abort_vec,joint_envelope_manifest=rt.humanup_m1_stage1_joint_envelope(
        active_binding['joints'],active_binding['limits'])
    body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,arm_models[base_arm],active_binding)
    init_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
    norm_mean=jp.zeros((868,),jp.float32);norm_var=jp.ones((868,),jp.float32);norm_count=jp.asarray(0.,jp.float32)
    def param_digest(p):
        return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
    def norm_digest(nm,nv,nc):
        return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()+np.asarray(nc,np.float32).tobytes())
    init_param_sha=param_digest(init_params)
    init_norm_sha=norm_digest(norm_mean,norm_var,norm_count)

    source_pins={f:rt.receipt(rt.ROOT/f) for f in (
        'research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py',
        'research/active_recovery/terrain_runtime.py')}
    n_f=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN
    n_s=rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING
    chunk_len=rt.HUMANUP_M1_STAGE1_ENV_MAP_CHUNK
    all_lanes=list(rt.HUMANUP_M1_S1_HF3_ALL_LANES)
    lane_horizons=list(rt.HUMANUP_M1_S1_HF3_LANE_HORIZONS)
    max_ctrl=max(lane_horizons)
    per_arm_cap=sum(lane_horizons)
    core_cap_mode=4*sum(min(h,rt.HUMANUP_M1_S1_HF3_CORE_CTRL) for h in lane_horizons)
    supp_cap_mode=4*sum(max(h-rt.HUMANUP_M1_S1_HF3_CORE_CTRL,0) for h in lane_horizons)
    total_cap_mode=4*per_arm_cap

    if is_hf4:
        plan=dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF4_MATCHED_CHECK_1',
            roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — HF4 Contact Response & Whole-Body Load Continuity',
            mode='HF4_14_LANE_DUAL_MODE_MATCHED_VERIFICATION',
            hypothesis='Rebasing on HF3 D_combined (waist 5ms/0.015rad locked): P0 moderate foot timeconst 4ms->6ms (E_foot) reduces peak foot load/rebound and restores lane 7698 support continuity without losing foot penetration gains; P1 upper-support 10ms->7ms on ONLY m1_torso_link_0 and bilateral m1_{left,right}_shoulder_yaw_link_0 (F_upper) extends supine torso & shoulder-yaw survival without earlier hard faults; G_combined preserves both gains without regression or adverse interaction',
            source=head,launcher_sha256=launcher,source_pins=source_pins,
            prior_m1_r5=r5_ev,prior_s1_env_baseline_ref=u0_hist_ev,
            prior_s1_hf2_ref=hf2_hist_ev,prior_s1_hf3_ref=hf3_hist_ev,
            evidence=evidence,native=native,
            baseline_unmodified_model_sha256=rt.sha(base_model_raw),
            source_contract_sha256=rt.sha(source_raw),
            arm_profiles=dict(arm_prof_spec),
            arm_model_receipt_sha256=arm_model_shas,
            arm_model_array_diffs_vs_d=arm_array_diffs,
            conditional_branches_held=dict(
                hf3_foot_dt05=dict(enabled=False,auto_trigger=False,spec=tr.HUMANUP_M1_STAGE1_HF3_PROFILES['hf3_foot_dt05']),
                hf3_waist_m020=dict(enabled=False,auto_trigger=False,spec=tr.HUMANUP_M1_STAGE1_HF3_PROFILES['hf3_waist_m020']),
                population_8192x64=dict(enabled=False,auto_trigger=False,requires='separate Owner/Reviewer GO after HF4 matched review')),
            reset_geometry_audit=reset_audit,
            treatment=active_treatment,clock=active_binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
            solver_options=active_binding['solver_options'],
            bodyweight_n=float(active_binding['bodyweight_n']),
            joint_envelope=joint_envelope_manifest,
            body_ground_partition=body_group_manifest,
            per_pair_self_diagnostic_fix='ms_pair_analytic_neg_no_contact evaluated per pair (8,) before reduction; inactive negative pair A is never masked by active pair B',
            upper_pair_telemetry_contract='compact per-named-pair detected/active/normal/rel_vn on m1_torso_link_0, m1_left_shoulder_yaw_link_0, m1_right_shoulder_yaw_link_0 reusing LF0 contact proof',
            policy_contract=dict(
                kind='fresh_source_compatible_direct_gaussian_rma',
                actor='privileged',init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
                init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
                normalizer_init='zeros(868)/ones(868)/count=0.0 (frozen, 0 updates)',
                source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
                anchor_used=False,cp4_prior_used=False,posture_conditioning_used=False,
                per_actuator_std_scaling_used=False,hidden_lane_id_used=False),
            matched_design=dict(
                arms=[a for a,_ in arm_prof_spec],
                baseline_arm='D_combined',
                torso_failure_lanes=list(rt.HUMANUP_M1_S1_HF4_TORSO_LANES),
                shoulder_failure_lanes=list(rt.HUMANUP_M1_S1_HF4_SHOULDER_LANES),
                d_survivor_lanes=list(rt.HUMANUP_M1_S1_HF4_D_SURVIVOR_LANES),
                foot_hard_lanes=list(rt.HUMANUP_M1_S1_HF4_FOOT_HARD_LANES),
                standing_retention_lanes=list(rt.HUMANUP_M1_S1_HF4_STANDING_RETENTION_LANES),
                all_lanes=all_lanes,
                lane_horizons=lane_horizons,
                execution_modes=['closed_loop','fixed_action_replay'],
                common_prefix_bodyweight_n=float(active_binding['bodyweight_n']),
                rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
                core_controls_cap_per_mode=core_cap_mode,
                supplementary_retention_controls_cap_per_mode=supp_cap_mode,
                total_controls_cap_per_mode=total_cap_mode,
                total_controls_cap_both_modes=2*total_cap_mode,
                max_substeps_per_mode=20*total_cap_mode,
                max_substeps_both_modes=40*total_cap_mode,
                censoring_policy='strict stop at first hard/source terminal or per-lane horizon; fixed_action_replay stops at baseline D ep1_len (zero post-terminal replay); zero auto-reset'),
            prospective_decision_rules=dict(
                statuses=['HOLD_TECHNICAL','HOLD_MATCHED_REGRESSION_OR_INTERACTION','GO_REVIEW_HF4_POPULATION','HOLD_MATCHED_INSUFFICIENT_GAIN'],
                criteria=dict(HUMANUP_M1_S1_HF4_CRITERIA),
                auto_promote_to_population=False,
                auto_select_combined=False),
            resource_contract=dict(
                watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
                max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
            optimizer_updates=0,normalizer_updates=0,
            population_authorized=False,training_code_status='HOLD',
            training_authorized=False,scientific_recovery=False)
    else:
        plan=dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF3_MATCHED_CHECK_1',
            roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — HF3 Dynamic Contact & Joint-Limit Response Correction',
            mode='HF3_14_LANE_DUAL_MODE_MATCHED_VERIFICATION',
            hypothesis='P0 foot-only contact response (4 explicit foot-floor pairs solref 10ms->4ms, dampratio=1) reduces dynamic foot penetration without instability/rebound regression; P1 waist-only limit response (waist_pitch_joint margin 0->0.015rad & solreflimit 10ms->5ms) reduces waist-pitch excess without losing torso mobility or causing standing/retention regression; D_combined preserves both gains without adverse interaction',
            source=head,launcher_sha256=launcher,source_pins=source_pins,
            prior_m1_r5=r5_ev,prior_s1_env_baseline_ref=u0_hist_ev,prior_s1_hf2_ref=hf2_hist_ev,
            evidence=evidence,native=native,
            baseline_unmodified_model_sha256=rt.sha(base_model_raw),
            source_contract_sha256=rt.sha(source_raw),
            arm_profiles=dict(arm_prof_spec),
            arm_model_receipt_sha256=arm_model_shas,
            arm_model_array_diffs_vs_hf2=arm_array_diffs,
            conditional_branches_held=dict(
                hf3_foot_dt05=dict(enabled=False,auto_trigger=False,spec=tr.HUMANUP_M1_STAGE1_HF3_PROFILES['hf3_foot_dt05']),
                hf3_waist_m020=dict(enabled=False,auto_trigger=False,spec=tr.HUMANUP_M1_STAGE1_HF3_PROFILES['hf3_waist_m020']),
                population_8192x64=dict(enabled=False,auto_trigger=False,requires='separate Owner/Reviewer GO after HF3 matched review')),
            reset_geometry_audit=reset_audit,
            treatment=active_treatment,clock=active_binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
            solver_options=active_binding['solver_options'],
            joint_envelope=joint_envelope_manifest,
            body_ground_partition=body_group_manifest,
            per_pair_self_diagnostic_fix='ms_pair_analytic_neg_no_contact evaluated per pair (8,) before reduction; inactive negative pair A is never masked by active pair B',
            policy_contract=dict(
                kind='fresh_source_compatible_direct_gaussian_rma',
                actor='privileged',init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
                init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
                normalizer_init='zeros(868)/ones(868)/count=0.0 (frozen, 0 updates)',
                source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
                anchor_used=False,cp4_prior_used=False,posture_conditioning_used=False,
                per_actuator_std_scaling_used=False,hidden_lane_id_used=False),
            matched_design=dict(
                arms=[a for a,_ in arm_prof_spec],
                baseline_arm='A_hf2',
                ground_witness_lanes=list(rt.HUMANUP_M1_S1_HF3_GROUND_LANES),
                joint_witness_lanes=list(rt.HUMANUP_M1_S1_HF3_JOINT_LANES),
                retention_witness_lanes=list(rt.HUMANUP_M1_S1_HF3_RETENTION_LANES),
                all_lanes=all_lanes,
                lane_horizons=lane_horizons,
                execution_modes=['closed_loop','fixed_action_replay'],
                rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
                core_controls_cap_per_mode=core_cap_mode,
                supplementary_retention_controls_cap_per_mode=supp_cap_mode,
                total_controls_cap_per_mode=total_cap_mode,
                total_controls_cap_both_modes=2*total_cap_mode,
                max_substeps_per_mode=20*total_cap_mode,
                max_substeps_both_modes=40*total_cap_mode,
                censoring_policy='strict stop at first hard/source terminal or per-lane horizon; fixed_action_replay stops at baseline ep1_len (zero post-terminal replay); zero auto-reset'),
            prospective_decision_rules=dict(
                statuses=['HOLD_TECHNICAL','HOLD_MATCHED_REGRESSION_OR_INTERACTION','GO_REVIEW_HF3_POPULATION','HOLD_MATCHED_INSUFFICIENT_GAIN'],
                auto_promote_to_population=False,
                auto_select_combined=False),
            resource_contract=dict(
                watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
                max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
            optimizer_updates=0,normalizer_updates=0,
            population_authorized=False,training_code_status='HOLD',
            training_authorized=False,scientific_recovery=False)
    digest=rt.sha(rt.canonical(plan))
    if is_hf4:
        print('IARL_HUMANUP_M1_S1_HF4_PLAN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_HF4_14LANE_DUAL_MODE_MATCHED_4ARMS_REBASED_ON_D_ZERO_OPTIMIZER',flush=True)
    else:
        print('IARL_HUMANUP_M1_S1_HF3_PLAN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE=P1_STAGE1_HF3_14LANE_DUAL_MODE_MATCHED_4ARMS_ZERO_OPTIMIZER',flush=True)
    if mode=='plan':return
    need(args[expected_len-1]==digest,tag+'_CHECK_DIGEST')
    slot_pfx='iarl_humanup_m1_s1_hf4_check_' if is_hf4 else 'iarl_humanup_m1_s1_hf3_check_'
    slot=rt.STORAGE/(slot_pfx+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_base_arm_raw)
    rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',active_bank)
    if is_hf4:
        rt.record(slot/'hf4_arm_models.json',dict(
            arm_profiles=plan['arm_profiles'],arm_model_receipt_sha256=arm_model_shas,
            arm_model_array_diffs_vs_d=arm_array_diffs))
    else:
        rt.record(slot/'hf3_arm_models.json',dict(
            arm_profiles=plan['arm_profiles'],arm_model_receipt_sha256=arm_model_shas,
            arm_model_array_diffs_vs_hf2=arm_array_diffs))

    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        contact_decode_strict=functools.partial(humanup_m1_world_contact,strict_lt=True)
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        keys5=humanup_m1_key_bank(jax,jp)
        gp_names=[p['name'] for p in active_binding['primitives']]

        t_setup_0=time.monotonic()
        arms_tasks={}
        for aname,_ in arm_prof_spec:
            env_d,_=rt.humanup_m1_native_environment(jax,jp,mjx,arm_models[aname],active_bank,arm_bindings[aname],
                contact_decode_strict,HUMANUP_M1_R2_GATES,diagnostic=True,r5=True,body_group_ids=body_group_ids,
                stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,stage1_hf_map=True)
            task_d=episode(vmap(env_d),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                tpl5_d=jax.jit(task_d.reset)(keys5)
            record_warnings('reset_'+aname,cw)
            need(np.array_equal(np.asarray(tpl5_d.info['m1_index']),np.arange(5)),tag+'_TPL_IDX_'+aname)
            f_d=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5_d)
            s_d=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5_d)
            arms_tasks[aname]=(task_d,f_d,s_d)
            del tpl5_d
        t_setup=float(time.monotonic()-t_setup_0)

        cp_bw=(float(active_binding['bodyweight_n']) if is_hf4 else None)
        # Mode 1: Closed-loop matched policy (all 4 arms in identical 14-lane batch & RNG stream)
        t_cl_0=time.monotonic()
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            closed_out=rt.humanup_m1_stage1_hf_matched_diag(
                jax,jp,arms_tasks,init_params,norm_mean,norm_var,active_binding['limits'],gates_run,
                target_lanes=all_lanes,n_fallen=n_f,n_standing=n_s,
                max_controls=max_ctrl,chunk_len=chunk_len,n_chunks=2,
                seed=rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,
                joints=active_binding['joints'],dhs_ep1_ref=hf2_ep1_ref,ground_prim_names=gp_names,
                execution_mode='closed_loop',baseline_arm=base_arm,
                lane_horizons=lane_horizons,compact_traces=True,return_raw_actions=True,
                common_prefix_bodyweight_n=cp_bw)
        t_cl=float(time.monotonic()-t_cl_0)
        record_warnings('closed_loop_matched',cw)
        jax.clear_caches()

        # Mode 2: Fixed-action replay of baseline arm's exact closed-loop raw actions within valid prefix ONLY
        t_fx_0=time.monotonic()
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            fixed_out=rt.humanup_m1_stage1_hf_matched_diag(
                jax,jp,arms_tasks,init_params,norm_mean,norm_var,active_binding['limits'],gates_run,
                target_lanes=all_lanes,n_fallen=n_f,n_standing=n_s,
                max_controls=max_ctrl,chunk_len=chunk_len,n_chunks=2,
                seed=rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,
                joints=active_binding['joints'],dhs_ep1_ref=hf2_ep1_ref,ground_prim_names=gp_names,
                execution_mode='fixed_action_replay',baseline_arm=base_arm,
                lane_horizons=lane_horizons,
                fixed_actions=closed_out['baseline_a_raw'],
                baseline_valid_controls=closed_out['baseline_ep1_len'],
                compact_traces=True,return_raw_actions=False,
                common_prefix_bodyweight_n=cp_bw)
        t_fx=float(time.monotonic()-t_fx_0)
        record_warnings('fixed_action_replay_matched',cw)
        del arms_tasks;jax.clear_caches()

        frozen_ok=bool(param_digest(init_params)==init_param_sha
            and norm_digest(norm_mean,norm_var,norm_count)==init_norm_sha)
        d_repro=None
        if is_hf4:
            # Verify same-run D_combined closed-loop reproduction against authenticated Pz6bTdbm report & action traces
            repro_lanes=[];all_repro_ok=True
            for li,lr in enumerate(closed_out['lanes']):
                lid=int(lr['lane_id']);d_now=lr['arms']['D_combined']
                d_arc=hf3_archived['lanes'][lid]['D_combined']
                a_arc=hf3_archived['d_a_raw'][lid]
                n_cmp=min(int(d_now['ep1_len']),int(a_arc.shape[0]))
                a_now=np.asarray(closed_out['baseline_a_raw'][:n_cmp,li],dtype=np.float32)
                a_diff=(float(np.max(np.abs(a_now-a_arc[:n_cmp]))) if n_cmp>0 else 0.0)
                ok_l=(int(d_now['ep1_len'])==int(d_arc['ep1_len'])
                      and int(d_now['ep1_substeps'])==int(d_arc['ep1_substeps'])
                      and int(d_now['final_reason'])==int(d_arc['final_reason'])
                      and a_diff<=HUMANUP_M1_S1_HF4_CRITERIA['d_repro_a_raw_max_abs_diff'])
                if not ok_l:all_repro_ok=False
                repro_lanes.append(dict(lane_id=lid,exact_match=ok_l,
                    now_ep1_len=int(d_now['ep1_len']),archived_ep1_len=int(d_arc['ep1_len']),
                    now_substeps=int(d_now['ep1_substeps']),archived_substeps=int(d_arc['ep1_substeps']),
                    now_reason=d_now['final_reason_name'],archived_reason=d_arc['final_reason_name'],
                    a_raw_max_abs_diff=a_diff))
            d_repro=dict(exact_match=all_repro_ok,lanes=repro_lanes)
            score=humanup_m1_stage1_hf4_matched_score(
                closed_out,fixed_out,hf3_archived=hf3_archived,
                d_repro_summary=d_repro,frozen_state_verified=frozen_ok)
        else:
            score=humanup_m1_stage1_hf3_matched_score(closed_out,fixed_out,frozen_state_verified=frozen_ok)
        status=score['status']

        merged_traces={}
        for tk,tv in closed_out['traces'].items():
            merged_traces['closed_loop__'+tk]=tv
        for tk,tv in fixed_out['traces'].items():
            merged_traces['fixed_action_replay__'+tk]=tv
        traces_name='hf4_matched_traces.npz' if is_hf4 else 'hf3_matched_traces.npz'
        traces_receipt=humanup_m1_save_checkpoint(slot,traces_name,merged_traces,compressed=True)
        del merged_traces

        tot_active_ctrls=(sum(v['active_controls_executed'] for v in closed_out['arm_accounting'].values())
            +sum(v['active_controls_executed'] for v in fixed_out['arm_accounting'].values()))
        tot_actual_subs=(sum(v['actual_mjx_substeps'] for v in closed_out['arm_accounting'].values())
            +sum(v['actual_mjx_substeps'] for v in fixed_out['arm_accounting'].values()))
        tot_wall=float(t_setup+t_cl+t_fx)

        rep_name='hf4_matched_report.json' if is_hf4 else 'hf3_matched_report.json'
        report=dict(
            schema=('IARL_HUMANUP_M1_STAGE1_HF4_MATCHED_REPORT_1' if is_hf4 else 'IARL_HUMANUP_M1_STAGE1_HF3_MATCHED_REPORT_1'),
            roadmap_stage=plan['roadmap_stage'],mode=plan['mode'],
            plan_sha256=digest,
            setup_wall_s=t_setup,closed_loop_wall_s=t_cl,fixed_action_replay_wall_s=t_fx,total_wall_s=tot_wall,
            total_active_controls_executed=int(tot_active_ctrls),
            total_actual_mjx_substeps=int(tot_actual_subs),
            budget_caps=dict(
                core_controls_per_mode=core_cap_mode,
                supplementary_retention_controls_per_mode=supp_cap_mode,
                total_controls_per_mode=total_cap_mode,
                total_controls_both_modes=2*total_cap_mode,
                max_substeps_both_modes=40*total_cap_mode),
            arm_profiles=plan['arm_profiles'],
            arm_model_receipt_sha256=arm_model_shas,
            **({'arm_model_array_diffs_vs_d':arm_array_diffs,
                'prior_hf3_archived_summary':{k:v for k,v in hf3_hist_ev.items() if k!='archived_closed_loop_lanes'},
                'd_closed_loop_reproduction':d_repro}
               if is_hf4 else {'arm_model_array_diffs_vs_hf2':arm_array_diffs}),
            prior_hf2_summary=hf2_hist_ev['summary'],
            retention_lanes_raw_hf2_nf_len=hf2_hist_ev['retention_lanes_raw_nf_len'],
            frozen_state_verified=frozen_ok,
            decision=score,
            closed_loop={k:v for k,v in closed_out.items() if k not in ('traces','baseline_a_raw','baseline_ep1_len')},
            fixed_action_replay={k:v for k,v in fixed_out.items() if k!='traces'},
            traces_receipt=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            population_authorized=False,training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records),warning_origins=warn_records[:64])
        rt.record(slot/rep_name,report)
        rep_receipt=rt.receipt(slot/rep_name)
        rt.record(slot/'complete.json',dict(
            status=status,reason=score['reason'],
            plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],mode=plan['mode'],
            init_param_sha256=init_param_sha,
            total_active_controls_executed=int(tot_active_ctrls),
            total_actual_mjx_substeps=int(tot_actual_subs),
            wall_s=tot_wall,decision=score,
            **({'hf4_matched_report':rep_receipt,'hf4_matched_traces':traces_receipt}
               if is_hf4 else {'hf3_matched_report':rep_receipt,'hf3_matched_traces':traces_receipt}),
            optimizer_updates=0,normalizer_updates=0,
            population_authorized=False,training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(
            status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],
            optimizer_updates=0,normalizer_updates=0,
            population_authorized=False,training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


def humanup_m1_stage1_hf3_pop_check(args,*,mode='plan'):
    """HELD separate 8,192 x 64 HF3 population check route (NOT wired into default launcher).
    Strictly gated on an authenticated HF3 matched verification archive with
    status == 'GO_REVIEW_HF3_POPULATION' and explicit non-conditional profile selection
    ('hf3_foot_only', 'hf3_waist_only', or 'hf3_combined').
    Reuses existing 8,192x64 probe (2x32 chunks, lane-local reset, 0 optimizer/normalizer updates)
    and existing HF admission scorer. training_authorized=False, scientific_recovery=False ALWAYS.
    """
    import functools, time, warnings
    need(mode in ('plan','check'),'M1_S1_HF3_POP_MODE')
    expected_len=8 if mode=='plan' else 9
    need(len(args)==expected_len,
         'M1_S1_HF3_POP_USAGE: R3 R2 HUMANUP M1_R5 U0_BASE HF2_ARCHIVE HF3_MATCHED_ARCHIVE PROFILE [DIGEST]')
    profile=str(args[7])
    need(profile in ('hf3_foot_only','hf3_waist_only','hf3_combined'),'M1_S1_HF3_POP_PROFILE:'+profile)
    # Fail-closed authentication of prior HF3 matched archive (must have GO_REVIEW_HF3_POPULATION!)
    m_path=Path(args[6])
    need(m_path.is_file() and not m_path.is_symlink(),'M1_S1_HF3_POP_MATCHED_FILE')
    m_raw=m_path.read_bytes()
    m_files={}
    with tarfile.open(fileobj=io.BytesIO(m_raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_S1_HF3_POP_MATCHED_UNSAFE')
            if member.isfile():
                need(member.size<256*1024**2,'M1_S1_HF3_POP_MATCHED_SIZE')
                if member.name.endswith('/complete.json') or member.name.endswith('/plan.json'):
                    m_files[member.name.split('/')[-1]]=tf.extractfile(member).read()
    need('complete.json' in m_files and 'plan.json' in m_files,'M1_S1_HF3_POP_MATCHED_MEMBERS')
    m_plan=json.loads(m_files['plan.json']);m_comp=json.loads(m_files['complete.json'])
    need(m_plan.get('schema')=='IARL_HUMANUP_M1_STAGE1_HF3_MATCHED_CHECK_1'
         and m_comp.get('status')=='GO_REVIEW_HF3_POPULATION'
         and m_comp.get('plan_sha256')==rt.sha(m_files['plan.json'])
         and m_comp.get('optimizer_updates')==0 and not m_comp.get('training_authorized'),
         'M1_S1_HF3_POP_MATCHED_ADMISSION_REQUIRED')

    r5_ev,bank_r5,_,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_S1_HF3_POP_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    need(rt.canonical(source)==rt.canonical(r5_source),'M1_S1_HF3_POP_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_S1_HF3_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_S1_HF3_POP_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_S1_HF3_POP_LAUNCHER')
    native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)

    mj,m_base,binding_base=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,m1_stage1_hf_map=False)
    need(rt.canonical(binding_base)==rt.canonical(r5_model) and
         rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_S1_HF3_POP_BASE_DRIFT')
    base_model_raw=rt.canonical(binding_base);source_raw=rt.canonical(source)
    u0_hist_ev=humanup_m1_s1_env_baseline_ref(args[4],rt.sha(base_model_raw),rt.sha(source_raw))
    hf2_hist_ev,_=humanup_m1_s1_hf2_ref(args[5],HUMANUP_M1_S1_HF2_REF_MODEL_SHA,rt.sha(source_raw))
    del m_base

    mj,m_cand,binding_cand=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,
                                      m1_stage1_hf_map=True,m1_stage1_hf_profile=profile)
    active_binding,active_treatment=humanup_m1_r43_treatment(binding_cand)
    need({k:v for k,v in active_treatment.items() if k!='effective_binding_sha256'}==
         {k:v for k,v in treatment_r5.items() if k!='effective_binding_sha256'},'M1_S1_HF3_POP_TREATMENT_DRIFT')
    model_cand_raw=rt.canonical(binding_cand)
    print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+rt.sha(model_cand_raw),flush=True)

    active_bank,reset_audit=tr.humanup_m1_audit_and_repair_reset_bank(
        mj,m_cand,bank_r5,active_binding,pen_gate_m=float(HUMANUP_M1_R2_GATES['contact_penetration_m']))
    need((not reset_audit['correction_applied']) and reset_audit['byte_identical_to_parent'],'M1_S1_HF3_POP_RESET_UNMODIFIED')
    joint_abort_vec,joint_envelope_manifest=rt.humanup_m1_stage1_joint_envelope(
        active_binding['joints'],active_binding['limits'])
    body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,m_cand,active_binding)
    init_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
    norm_mean=jp.zeros((868,),jp.float32);norm_var=jp.ones((868,),jp.float32);norm_count=jp.asarray(0.,jp.float32)
    def param_digest(p):return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
    def norm_digest(nm,nv,nc):
        return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()+np.asarray(nc,np.float32).tobytes())
    init_param_sha=param_digest(init_params);init_norm_sha=norm_digest(norm_mean,norm_var,norm_count)
    n_f=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN;n_s=rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING
    n_lanes=n_f+n_s;horizon=rt.HUMANUP_M1_STAGE1_ENV_MAP_HORIZON;chunk_len=rt.HUMANUP_M1_STAGE1_ENV_MAP_CHUNK
    max_controls=n_lanes*horizon
    plan=dict(
        schema='IARL_HUMANUP_M1_STAGE1_HF3_POP_CHECK_1',
        roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — HF3 Population Check (post-matched admission)',
        mode='CANDIDATE_B_ONLY_STAGE1_HARD_FAULT_MAPPING',
        selected_profile=profile,
        prior_hf3_matched=dict(archive=pin(m_raw),plan_sha256=m_comp['plan_sha256'],status=m_comp['status']),
        source=head,launcher_sha256=launcher,
        prior_m1_r5=r5_ev,prior_s1_env_baseline_ref=u0_hist_ev,prior_s1_hf2_ref=hf2_hist_ev,
        evidence=evidence,native=native,
        model_receipt_sha256=rt.sha(model_cand_raw),source_contract_sha256=rt.sha(source_raw),
        reset_geometry_audit=reset_audit,treatment=active_treatment,
        clock=active_binding['physics_clock'],gates=HUMANUP_M1_R2_GATES,
        joint_envelope=joint_envelope_manifest,body_ground_partition=body_group_manifest,
        init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
        check_design=dict(
            vectorized_batch_lanes=n_lanes,fallen_lanes=n_f,standing_lanes=n_s,
            horizon_controls_per_lane=horizon,chunk_controls=chunk_len,chunks=horizon//chunk_len,
            blanket_reset_at_32=False,episode_timeout_controls=rt.HUMANUP_M1_TIMEOUT,
            max_dispatched_controls=max_controls,max_actual_native_substeps=20*max_controls,
            rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED)),
        optimizer_updates=0,normalizer_updates=0,
        training_code_status='HOLD',training_authorized=False,scientific_recovery=False)
    digest=rt.sha(rt.canonical(plan))
    print('IARL_HUMANUP_M1_S1_HF3_POP_PLAN_SHA256='+digest,flush=True)
    if mode=='plan':return
    need(args[8]==digest,'M1_S1_HF3_POP_CHECK_DIGEST')
    slot=rt.STORAGE/('iarl_humanup_m1_s1_hf3_pop_check_'+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw);rt.write(slot/'model.json',model_cand_raw)
    rt.record(slot/'control_treatment.json',active_treatment);save_npz(slot,'teacher_reset_bank.npz',active_bank)
    status='HOLD_TECHNICAL';warn_records=[]
    try:
        contact_decode_strict=functools.partial(humanup_m1_world_contact,strict_lt=True)
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':active_binding['caps']}
        env,_=rt.humanup_m1_native_environment(jax,jp,mjx,m_cand,active_bank,active_binding,contact_decode_strict,
            HUMANUP_M1_R2_GATES,r5=True,body_group_ids=body_group_ids,
            stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,stage1_hf_map=True)
        task=episode(vmap(env),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        keys5=humanup_m1_key_bank(jax,jp)
        tpl5=jax.jit(task.reset)(keys5)
        need(np.array_equal(np.asarray(tpl5.info['m1_index']),np.arange(5)),'M1_S1_HF3_POP_TPL_IDX')
        fallen_tpl=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5)
        standing_tpl=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5)
        del tpl5;jax.clear_caches()
        t0=time.monotonic()
        probe_out=rt.humanup_m1_stage1_env_map_probe(
            jax,jp,task,fallen_tpl,standing_tpl,active_binding['limits'],gates_run,
            init_params,norm_mean,norm_var,joint_abort_vec,
            n_fallen=n_f,n_standing=n_s,horizon=horizon,chunk_len=chunk_len,
            seed=rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED,joints=active_binding['joints'],
            stage1_hf_map=True,ground_prim_names=[p['name'] for p in active_binding['primitives']])
        t_probe=float(time.monotonic()-t0)
        frozen_ok=bool(param_digest(init_params)==init_param_sha
            and norm_digest(norm_mean,norm_var,norm_count)==init_norm_sha)
        score=humanup_m1_stage1_hf_map_score(
            probe_out,frozen_state_verified=frozen_ok,
            mapping_evidence_ok=bool(binding_cand.get('guard_self_coverage_verified')))
        status=score['status']
        ep1_receipt=humanup_m1_save_checkpoint(slot,'env_map_first_episode.npz',probe_out['first_episode_records'])
        traces_receipt=humanup_m1_save_checkpoint(slot,'env_map_witness_traces.npz',probe_out['witness_traces'])
        rt.record(slot/'env_map_report.json',dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF3_POP_REPORT_1',plan_sha256=digest,selected_profile=profile,
            wall_s=t_probe,effective_sps=float(probe_out['dispatched_controls']/max(t_probe,1e-6)),
            dispatched_controls=probe_out['dispatched_controls'],actual_mjx_substeps=probe_out['actual_mjx_substeps'],
            prior_hf2_summary=hf2_hist_ev['summary'],frozen_state_verified=frozen_ok,
            decision=score,strata=probe_out['strata'],
            first_episode_records=ep1_receipt,witness_traces=traces_receipt,
            optimizer_updates=0,normalizer_updates=0,training_authorized=False,scientific_recovery=False))
        rt.record(slot/'complete.json',dict(
            status=status,evidence_tag=score['evidence_tag'],reason=score['reason'],
            plan_sha256=digest,selected_profile=profile,wall_s=t_probe,decision=score,
            env_map_report=rt.receipt(slot/'env_map_report.json'),
            optimizer_updates=0,normalizer_updates=0,training_authorized=False,scientific_recovery=False))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(
            status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,
            optimizer_updates=0,normalizer_updates=0,training_authorized=False,scientific_recovery=False))
        raise


# =============================================================================
# P1 Stage I — HF5: Environment Learning Semantics & Direct-Gaussian Admission
# =============================================================================
HUMANUP_M1_S1_HF5_PARENT='358893d10f14e3036ae895dcc83f19d7f9dcacaa'
HUMANUP_M1_S1_HF4_REF_SIZE=41316049
HUMANUP_M1_S1_HF4_REF_SHA='22b61884fc38a7891769e922c2cfe7cbb0fe849668fd74c84a98a2b3ca875af2'
HUMANUP_M1_S1_HF4_REF_DIGEST='97372d9e677d8390f8ea739675162d21f539423387bd18e23b1e8ba5ad7a8e6f'
HUMANUP_M1_S1_HF4_REF_COMPLETE_SHA='b82a5fae998a83f7386850248d61423c5b488448cd8821f30558c2d5dd78776c'
HUMANUP_M1_S1_HF4_REF_REPORT_SHA='756d1ac754865e392f2918e98c769a7906b5d5b29bf0f74ef34ae01b78ae1bb5'
HUMANUP_M1_S1_HF4_REF_TRACES_SHA='6fa3f861ca8d182922a2a0d9731a21d24facafc0d40201de9b884a528ab83ca2'
HUMANUP_M1_S1_HF4_REF_ARM_MODELS_SHA='a54244d96223215fa2fca8939392ea4d8450756bc738b7723452d7e7c647eda7'
HUMANUP_M1_S1_HF4_REF_MODEL_D_SHA='310a8af2c817007aaa55fd02b843bc1c108fef55f701cc0b9c4bea67a384c59a'
HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA='6b78eea0cd4ded04255b5d2c0220eaca8eccabe2a7e082a01108f58662846864'
HUMANUP_M1_S1_HF4_REF_BANK_SHA='de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99'
HUMANUP_M1_S1_HF5_INIT_PARAM_SHA='1504f1c2f570b4a2cb187ec3fdb5b15b19d6a2c4d62750cee550b28ba0724ceb'
HUMANUP_M1_S1_HF5_INIT_NORM_SHA='4f2881fe78612c9ae425029033d4a6e69e6f458fc6adcc50d1707392c8aadc06'
HUMANUP_M1_S1_HF5_P2_PARENT='659aee54a4fbbd318cf0c1463f1a26a8276548ae'
HUMANUP_M1_S1_HF5_P1_REF_SIZE=1080172
HUMANUP_M1_S1_HF5_P1_REF_SHA='31b4532f239d2d9c30b43857fb48280298a1acb6359a8021b5fcc7b385388c1c'
HUMANUP_M1_S1_HF5_P1_REF_DIGEST='d23a316de752601f936286ac06c814ea4b684f08fd3cdf4841d51811b4a88f93'
HUMANUP_M1_S1_HF5_P1_REF_COMPLETE_SHA='137bc5079d6b0199937ffca35d4e336b1523d1059dab0b56bb524a3aee8be731'
HUMANUP_M1_S1_HF5_P1_REF_REPORT_SHA='769e3bc65d0b3103c7b8cdd68326b803c5ab7db7e3e374be9db7aed51736bb83'
HUMANUP_M1_S1_HF5_P1_REF_TRACES_SHA='39684516b2dfbd78cf815c05983cef4cec2cc35d470dea0b58deb336a79ad4e1'
HUMANUP_M1_S1_HF5_FINAL_PARENT='075373a647782d6aa8c17104da69fbb70ceeefcf'
HUMANUP_M1_S1_HF5_P2_REF_SIZE=66530
HUMANUP_M1_S1_HF5_P2_REF_SHA='7aa0962851ca7e9aefd4456f233c71e0a1882c9216456c97acfc99965c387f8b'
HUMANUP_M1_S1_HF5_P2_REF_DIGEST='eec4cfc83a6ae93758cec3682f9869bdb161ff220e53afdf1b19c1e6627a23ce'
HUMANUP_M1_S1_HF5_P2_REF_COMPLETE_SHA='4aeb45af0804b6a854b4be5f92bcaa2df4bc3780e0c4ad01f6789a3e47c9619a'
HUMANUP_M1_S1_HF5_P2_REF_REPORT_SHA='d0c0a913dd65cf1a09fa0897bc0bf659d2b7b4b4545ade83ba87e6150fcefe4c'
HUMANUP_M1_S1_HF5_P2_REF_TRACES_SHA='145889bddcb6a8fc9a0f07eb59ed330b809e495523f506c501d88539321bc9c7'

HUMANUP_M1_S1_HF5_CRITERIA=dict(
    profile='hf4_upper_support',
    ground_gross_m=rt.HUMANUP_M1_S1_HF5_GROUND_GROSS_M,
    self_gross_m=rt.HUMANUP_M1_S1_HF5_SELF_GROSS_M,
    emergency_penalty=rt.HUMANUP_M1_S1_HF5_EMERGENCY_PENALTY,
    phase1_witness_lanes=list(rt.HUMANUP_M1_S1_HF5_WITNESS_LANES),
    phase1_min_foot_resolved_or_bounded=4,
    phase1_max_controls_per_witness=rt.HUMANUP_M1_S1_HF5_WITNESS_MAX_CTRL,
    phase1_extra_observation_ms=rt.HUMANUP_M1_S1_HF5_WITNESS_EXTRA_MS,
    phase1_bounded_last5ms_max_deepening_mm=.25,
    phase1_resolve_consec_substeps=3,
    phase2_num_envs=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN+rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING,
    phase2_n_fallen=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN,
    phase2_n_standing=rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING,
    phase2_rollout_len=rt.HUMANUP_M1_S1_HF5_POP_CTRL,
    phase2_fallen_min_ep1_nf_median=10.0,
    phase2_fallen_min_ep1_survive32_rate=0.10,
    phase2_gross_dominance_share_gt=0.50,
    phase2_gross_dominance_min_terminated_lanes=20,
    direct_gaussian_logp_max_abs_err=1e-4,
    direct_gaussian_ratio_max_abs_err=1e-4,
    direct_gaussian_kl_same_max_abs_err=1e-4,
    direct_gaussian_entropy_max_abs_err=1e-3,
    pure_grad_loss_parity_max_abs_err=1e-4)

HUMANUP_M1_S1_HF5_FINAL_CRITERIA=dict(
    **{k:v for k,v in HUMANUP_M1_S1_HF5_CRITERIA.items() if k!='profile'},
    profile='hf5_self_margin',
    parent_profile='hf4_upper_support',
    mapped_self_margin_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M,
    mapped_self_gap_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,
    mapped_self_includemargin_m=round(tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M-tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,6),
    mapped_self_pair_count=8,
    hf5_self_shadow_only=True,
    gross_dominance_denominator='stratum_population',
    gross_dominance_pop_rate_gt=0.50,
    anchor_dhe6ftpd_fallen_survive32_rate=4069./6554.,
    anchor_dhe6ftpd_standing_survive32_rate=764./1638.,
    anchor_dhe6ftpd_fallen_m_dwell3=988,
    anchor_dhe6ftpd_fallen_e_dwell3=189,
    material_review_survive32_drop_pp=0.05,
    material_review_milestone_rel_loss=0.20,
    material_review_dist_analytic_err_mm=2.0,
    material_review_severe_self_depth_mm=25.0)


def humanup_m1_s1_hf4_ref(hf4_path,expected_f_model_sha,expected_source_sha):
    """Authenticate consumed HF4 archive (UMl03psE) as immutable historical reference
    (preserving official status=HOLD_TECHNICAL verbatim; NEVER rewritten to PASS!).
    Uses safe tar reader + NPZ allow_pickle=False + finite checks.
    Binds F_upper raw model SHA256 (6b78eea0...) from hf4_arm_models.json (NOT model.json which is D!).
    Extracts the 7 F terminal witnesses (1, 2, 18, 6489, 1901, 3194, 1117) raw action sequences
    and shared-prefix trajectories for HF5 Phase 1 continuation.
    """
    path=Path(hf4_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_HF4_REF_SIZE,
         'M1_S1_HF5_HF4_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_HF4_REF_SHA,'M1_S1_HF5_HF4_HASH')
    prefix='iarl_humanup_m1_s1_hf4_check_'+HUMANUP_M1_S1_HF4_REF_DIGEST
    need_files={
        prefix+'/plan.json':HUMANUP_M1_S1_HF4_REF_DIGEST,
        prefix+'/complete.json':HUMANUP_M1_S1_HF4_REF_COMPLETE_SHA,
        prefix+'/hf4_matched_report.json':HUMANUP_M1_S1_HF4_REF_REPORT_SHA,
        prefix+'/hf4_matched_traces.npz':HUMANUP_M1_S1_HF4_REF_TRACES_SHA,
        prefix+'/hf4_arm_models.json':HUMANUP_M1_S1_HF4_REF_ARM_MODELS_SHA,
        prefix+'/model.json':HUMANUP_M1_S1_HF4_REF_MODEL_D_SHA,
        prefix+'/source_contract.json':expected_source_sha,
        prefix+'/teacher_reset_bank.npz':HUMANUP_M1_S1_HF4_REF_BANK_SHA,
    }
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_S1_HF5_HF4_UNSAFE')
            if member.isfile():
                need(member.size<256*1024**2,'M1_S1_HF5_HF4_MEMBER_SIZE')
                if member.name in need_files:
                    files[member.name]=tf.extractfile(member).read()
    for req_k,hpin in need_files.items():
        need(req_k in files and rt.sha(files[req_k])==hpin,'M1_S1_HF5_HF4_PIN:'+req_k.split('/')[-1])
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/hf4_matched_report.json'])
    arms=json.loads(files[prefix+'/hf4_arm_models.json'])
    need(plan.get('source')==HUMANUP_M1_S1_HF5_PARENT
         and plan.get('schema')=='IARL_HUMANUP_M1_STAGE1_HF4_MATCHED_CHECK_1'
         and comp.get('status')=='HOLD_TECHNICAL'
         and comp.get('plan_sha256')==HUMANUP_M1_S1_HF4_REF_DIGEST
         and comp.get('optimizer_updates')==0 and not comp.get('training_authorized')
         and not comp.get('population_authorized')
         and arms.get('arm_model_receipt_sha256',{}).get('D_combined')==HUMANUP_M1_S1_HF4_REF_MODEL_D_SHA
         and arms.get('arm_model_receipt_sha256',{}).get('F_upper')==expected_f_model_sha,
         'M1_S1_HF5_HF4_CONTRACT')
    with np.load(io.BytesIO(files[prefix+'/teacher_reset_bank.npz']),allow_pickle=False) as zb:
        for k in zb.files:
            arr=np.asarray(zb[k])
            if np.issubdtype(arr.dtype,np.floating):
                need(bool(np.isfinite(arr).all()),'M1_S1_HF5_HF4_BANK_FINITE:'+k)
    cl_lanes={int(l['lane_id']):l for l in rep['closed_loop']['lanes']}
    witnesses={};witness_meta={}
    with np.load(io.BytesIO(files[prefix+'/hf4_matched_traces.npz']),allow_pickle=False) as zt:
        for lid in rt.HUMANUP_M1_S1_HF5_WITNESS_LANES:
            need(int(lid) in cl_lanes,'M1_S1_HF5_HF4_WITNESS_MISSING:'+str(lid))
            lr=cl_lanes[int(lid)]
            fa=lr['arms']['F_upper']
            pfx_t=f'closed_loop__lane{int(lid):04d}_F_upper__'
            for req_t in ('ctrl_a_raw','valid_step','qpos','ground_gaps_15','mapped_self_analytic_8'):
                need((pfx_t+req_t) in zt.files,'M1_S1_HF5_HF4_TRACE_MISSING:'+pfx_t+req_t)
            a_raw=np.asarray(zt[pfx_t+'ctrl_a_raw'],dtype=np.float32)
            vs=np.asarray(zt[pfx_t+'valid_step']).reshape(-1).astype(bool)
            q_all=np.asarray(zt[pfx_t+'qpos'],dtype=np.float32).reshape(-1,30)
            gg_all=np.asarray(zt[pfx_t+'ground_gaps_15'],dtype=np.float32).reshape(-1,15)
            ms_all=np.asarray(zt[pfx_t+'mapped_self_analytic_8'],dtype=np.float32).reshape(-1,8)
            need(a_raw.ndim==2 and a_raw.shape[1]==23 and a_raw.shape[0]==int(fa['ep1_len'])
                 and int(vs.sum())==int(fa['ep1_substeps'])
                 and bool(np.isfinite(a_raw).all()) and bool(np.isfinite(q_all[vs]).all())
                 and bool(np.isfinite(gg_all[vs]).all()) and bool(np.isfinite(ms_all[vs]).all()),
                 'M1_S1_HF5_HF4_TRACE_ABI:'+str(lid))
            a_sha=rt.sha(a_raw.tobytes())
            witnesses[int(lid)]=dict(
                lane_id=int(lid),stratum=lr['stratum'],
                ep1_len=int(fa['ep1_len']),ep1_nf_len=int(fa['ep1_nf_len']),
                ep1_substeps=int(fa['ep1_substeps']),
                final_reason=int(fa['final_reason']),final_reason_name=str(fa['final_reason_name']),
                min_ground_gap_m=float(fa['min_ground_gap_m']),
                min_mapped_self_analytic_gap_m=float(fa['min_mapped_self_analytic_gap_m']),
                ctrl_a_raw=a_raw.copy(),ctrl_a_raw_sha256=a_sha,
                qpos_valid=q_all[vs].copy(),
                ground_gaps_valid=gg_all[vs].copy(),
                mapped_self_valid=ms_all[vs].copy())
            witness_meta[str(lid)]=dict(
                stratum=lr['stratum'],ep1_len=int(fa['ep1_len']),ep1_substeps=int(fa['ep1_substeps']),
                final_reason=int(fa['final_reason']),final_reason_name=str(fa['final_reason_name']),
                min_ground_gap_m=float(fa['min_ground_gap_m']),
                min_mapped_self_analytic_gap_m=float(fa['min_mapped_self_analytic_gap_m']),
                ctrl_a_raw_sha256=a_sha)
    d_repro_log=rep.get('d_closed_loop_reproduction',{})
    mismatched_d=[dict(lane_id=int(x['lane_id']),a_raw_max_abs_diff=float(x['a_raw_max_abs_diff']))
                  for x in d_repro_log.get('lanes',[]) if not x.get('exact_match',False)]
    ref_ev=dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_S1_HF4_REF_DIGEST,
        complete_sha256=HUMANUP_M1_S1_HF4_REF_COMPLETE_SHA,
        report_sha256=HUMANUP_M1_S1_HF4_REF_REPORT_SHA,
        traces_sha256=HUMANUP_M1_S1_HF4_REF_TRACES_SHA,
        arm_models_sha256=HUMANUP_M1_S1_HF4_REF_ARM_MODELS_SHA,
        model_d_sha256=HUMANUP_M1_S1_HF4_REF_MODEL_D_SHA,
        model_f_sha256=HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
        bank_sha256=HUMANUP_M1_S1_HF4_REF_BANK_SHA,
        official_status='HOLD_TECHNICAL',
        historical_hold_preserved_verbatim=True,
        archived_d_parity_note=dict(
            mismatched_lane_count=len(mismatched_d),mismatched_lanes=mismatched_d,
            note='HF4 official HOLD_TECHNICAL preserved; HF5 selects F provisionally from physical evidence without depending on D random action replay'),
        total_active_controls_executed=int(comp['total_active_controls_executed']),
        total_actual_mjx_substeps=int(comp['total_actual_mjx_substeps']),
        wall_s=float(comp['wall_s']),
        witness_f_metadata=witness_meta,
        bodyweight_n=float(plan['bodyweight_n']),
        init_param_sha256=str(plan['policy_contract']['init_param_sha256']),
        init_norm_sha256=str(plan['policy_contract']['init_norm_sha256']))
    return ref_ev,witnesses


def humanup_m1_s1_hf5_p1_ref(p1_path,expected_f_model_sha,expected_source_sha):
    """Authenticate consumed HF5 Phase 1 archive (sBcC0Kvu) as immutable historical evidence
    (preserving its historical status=HOLD_HF5_PHASE1_CONTINUATION verbatim; NEVER rewritten to PASS!)
    while verifying its 5/5 foot resolution, 0 technical faults, lane 3194 gross_self (6.401 mm),
    and lane 1117 gross_ground at left foot m1_left_ankle_roll_link_1 (8.594 mm, NOT shoulder)
    to support separate owner-approved HF5 Phase 2 direct admission.
    """
    path=Path(p1_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_HF5_P1_REF_SIZE,
         'M1_S1_HF5_P2_P1_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_HF5_P1_REF_SHA,'M1_S1_HF5_P2_P1_HASH')
    prefix='iarl_humanup_m1_s1_hf5_check_'+HUMANUP_M1_S1_HF5_P1_REF_DIGEST
    need_files={
        prefix+'/plan.json':HUMANUP_M1_S1_HF5_P1_REF_DIGEST,
        prefix+'/complete.json':HUMANUP_M1_S1_HF5_P1_REF_COMPLETE_SHA,
        prefix+'/hf5_check_report.json':HUMANUP_M1_S1_HF5_P1_REF_REPORT_SHA,
        prefix+'/hf5_witness_traces.npz':HUMANUP_M1_S1_HF5_P1_REF_TRACES_SHA,
        prefix+'/model.json':expected_f_model_sha,
        prefix+'/source_contract.json':expected_source_sha,
        prefix+'/teacher_reset_bank.npz':HUMANUP_M1_S1_HF4_REF_BANK_SHA,
    }
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk(),'M1_S1_HF5_P2_P1_UNSAFE')
            if member.isfile():
                need(member.size<256*1024**2,'M1_S1_HF5_P2_P1_MEMBER_SIZE')
                if member.name in need_files:
                    files[member.name]=tf.extractfile(member).read()
    for req_k,hpin in need_files.items():
        need(req_k in files and rt.sha(files[req_k])==hpin,'M1_S1_HF5_P2_P1_PIN:'+req_k.split('/')[-1])
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/hf5_check_report.json'])
    p1=rep.get('phase1',{})
    scr=p1.get('screen',{})
    by_id={int(w['lane_id']):w for w in p1.get('witnesses',[])}
    need(plan.get('source')==HUMANUP_M1_S1_HF5_P2_PARENT
         and plan.get('schema')=='IARL_HUMANUP_M1_STAGE1_HF5_CHECK_1'
         and comp.get('status')=='HOLD_HF5_PHASE1_CONTINUATION'
         and comp.get('plan_sha256')==HUMANUP_M1_S1_HF5_P1_REF_DIGEST
         and comp.get('optimizer_updates')==0 and comp.get('normalizer_updates')==0
         and not comp.get('training_authorized') and not comp.get('scientific_recovery')
         and rep.get('phase2') is None
         and rep.get('f_model_sha256')==expected_f_model_sha
         and rep.get('init_param_sha256')==HUMANUP_M1_S1_HF5_INIT_PARAM_SHA
         and rep.get('init_norm_sha256')==HUMANUP_M1_S1_HF5_INIT_NORM_SHA,
         'M1_S1_HF5_P2_P1_CONTRACT')
    need(bool(scr.get('tech_ok')) and scr.get('tech_fault_lanes')==[]
         and scr.get('parity_fail_lanes')==[]
         and scr.get('foot_resolved_lanes')==list(rt.HUMANUP_M1_S1_HF5_FOOT_WITNESS_LANES)
         and int(scr.get('foot_admitted_count',0))==5
         and 3194 in by_id and 1117 in by_id
         and by_id[3194].get('true_stop_reason')=='gross_self'
         and by_id[3194].get('peak_depth_geom_or_pair')=='m1_left_ankle_roll_link_1__m1_right_ankle_roll_link_0'
         and float(by_id[3194]['event']['peak_depth_mm'])>6.0
         and by_id[1117].get('true_stop_reason')=='gross_ground'
         and by_id[1117].get('peak_depth_geom_or_pair')=='m1_left_ankle_roll_link_1'
         and float(by_id[1117]['event']['peak_depth_mm'])>8.0,
         'M1_S1_HF5_P2_P1_EVIDENCE')
    p1_ref_ev=dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_S1_HF5_P1_REF_DIGEST,
        complete_sha256=HUMANUP_M1_S1_HF5_P1_REF_COMPLETE_SHA,
        report_sha256=HUMANUP_M1_S1_HF5_P1_REF_REPORT_SHA,
        traces_sha256=HUMANUP_M1_S1_HF5_P1_REF_TRACES_SHA,
        model_f_sha256=expected_f_model_sha,
        bank_sha256=HUMANUP_M1_S1_HF4_REF_BANK_SHA,
        official_status='HOLD_HF5_PHASE1_CONTINUATION',
        historical_hold_preserved_verbatim=True,
        owner_phase2_admission_basis=dict(
            foot_resolved_5_of_5=list(scr['foot_resolved_lanes']),
            zero_tech_fault=True,
            lane_3194_gross_self_mm=float(by_id[3194]['event']['peak_depth_mm']),
            lane_3194_pair=str(by_id[3194]['peak_depth_geom_or_pair']),
            lane_1117_gross_ground_mm=float(by_id[1117]['event']['peak_depth_mm']),
            lane_1117_geom=str(by_id[1117]['peak_depth_geom_or_pair']),
            lane_1117_is_left_foot_not_shoulder=True),
        total_controls_executed=int(comp['total_controls_executed']),
        total_substeps_executed=int(comp['total_substeps_executed']),
        phase1_wall_s=float(comp['phase1_wall_s']),
        init_param_sha256=str(rep['init_param_sha256']),
        init_norm_sha256=str(rep['init_norm_sha256']))
    return p1_ref_ev,p1


def humanup_m1_s1_hf5_p2_ref(p2_path,expected_f_model_sha,expected_source_sha):
    """Authenticate consumed HF5 Phase 2 population archive (Dhe6FtpD) as immutable historical evidence
    (preserving its historical status=HOLD_HARD_FAULT_DOMINATED verbatim; NEVER relabeled!).
    Verifies safe tar members, exact hashes, JSON/NPZ (allow_pickle=False), and recomputes raw
    ep1_reason_all / M / E counts directly from hf5_population_traces.npz (never trusting summary alone).
    """
    path=Path(p2_path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_HF5_P2_REF_SIZE,
         'M1_S1_HF5_FINAL_P2_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_HF5_P2_REF_SHA,'M1_S1_HF5_FINAL_P2_HASH')
    prefix='iarl_humanup_m1_s1_hf5_p2_check_'+HUMANUP_M1_S1_HF5_P2_REF_DIGEST
    need_files={
        prefix+'/plan.json':HUMANUP_M1_S1_HF5_P2_REF_DIGEST,
        prefix+'/complete.json':HUMANUP_M1_S1_HF5_P2_REF_COMPLETE_SHA,
        prefix+'/hf5_check_report.json':HUMANUP_M1_S1_HF5_P2_REF_REPORT_SHA,
        prefix+'/hf5_population_traces.npz':HUMANUP_M1_S1_HF5_P2_REF_TRACES_SHA,
        prefix+'/model.json':expected_f_model_sha,
        prefix+'/source_contract.json':expected_source_sha,
        prefix+'/teacher_reset_bank.npz':HUMANUP_M1_S1_HF4_REF_BANK_SHA,
    }
    files={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk()
                 and not member.ischr() and not member.isblk() and not member.isfifo(),
                 'M1_S1_HF5_FINAL_P2_UNSAFE')
            if member.isfile():
                need(member.size<256*1024**2,'M1_S1_HF5_FINAL_P2_MEMBER_SIZE')
                if member.name in need_files:
                    files[member.name]=tf.extractfile(member).read()
    for req_k,hpin in need_files.items():
        need(req_k in files and rt.sha(files[req_k])==hpin,'M1_S1_HF5_FINAL_P2_PIN:'+req_k.split('/')[-1])
    plan=json.loads(files[prefix+'/plan.json'])
    comp=json.loads(files[prefix+'/complete.json'])
    rep=json.loads(files[prefix+'/hf5_check_report.json'])
    p2=rep.get('phase2',{})
    need(plan.get('source')==HUMANUP_M1_S1_HF5_FINAL_PARENT
         and plan.get('schema')=='IARL_HUMANUP_M1_STAGE1_HF5_PHASE2_CHECK_1'
         and comp.get('status')=='HOLD_HARD_FAULT_DOMINATED'
         and comp.get('plan_sha256')==HUMANUP_M1_S1_HF5_P2_REF_DIGEST
         and comp.get('optimizer_updates')==0 and comp.get('normalizer_updates')==0
         and not comp.get('training_authorized') and not comp.get('scientific_recovery')
         and rep.get('f_model_sha256')==expected_f_model_sha
         and rep.get('init_param_sha256')==HUMANUP_M1_S1_HF5_INIT_PARAM_SHA
         and rep.get('init_norm_sha256')==HUMANUP_M1_S1_HF5_INIT_NORM_SHA
         and isinstance(p2,dict) and (not bool(p2.get('collector_technical_fault',True)))
         and bool(p2.get('pure_grad_check',{}).get('executed',False)),
         'M1_S1_HF5_FINAL_P2_CONTRACT')
    with np.load(io.BytesIO(files[prefix+'/teacher_reset_bank.npz']),allow_pickle=False) as zb:
        for k in zb.files:
            arr=np.asarray(zb[k])
            if np.issubdtype(arr.dtype,np.floating):
                need(bool(np.isfinite(arr).all()),'M1_S1_HF5_FINAL_P2_BANK_FINITE:'+k)
    with np.load(io.BytesIO(files[prefix+'/hf5_population_traces.npz']),allow_pickle=False) as zt:
        for k in ('ep1_reason_all','ep1_nf_len_all','ep1_m_dwell_all','ep1_e_dwell_all'):
            need(k in zt.files,'M1_S1_HF5_FINAL_P2_NPZ_MISSING:'+k)
        rsn=np.asarray(zt['ep1_reason_all'],dtype=np.int32)
        nf_l=np.asarray(zt['ep1_nf_len_all'],dtype=np.int32)
        mdw=np.asarray(zt['ep1_m_dwell_all'],dtype=np.int32)
        edw=np.asarray(zt['ep1_e_dwell_all'],dtype=np.int32)
        need(rsn.shape==(8192,) and nf_l.shape==(8192,) and mdw.shape==(8192,) and edw.shape==(8192,),
             'M1_S1_HF5_FINAL_P2_NPZ_SHAPE')
        fr=rsn[:6554];sr=rsn[6554:]
        f_cnt={c:int(np.sum(fr==c)) for c in range(8)}
        s_cnt={c:int(np.sum(sr==c)) for c in range(8)}
        f_m_any=int(np.sum(mdw[:6554]>=1));f_m_d3=int(np.sum(mdw[:6554]>=3))
        f_e_any=int(np.sum(edw[:6554]>=1));f_e_d3=int(np.sum(edw[:6554]>=3))
        need(f_cnt=={0:4069,1:0,2:115,3:2187,4:183,5:0,6:0,7:0}
             and s_cnt=={0:764,1:149,2:1,3:501,4:223,5:0,6:0,7:0}
             and f_m_any==2158 and f_m_d3==988 and f_e_any==474 and f_e_d3==189,
             'M1_S1_HF5_FINAL_P2_RAW_COUNTS_DRIFT')
    return dict(
        archive=pin(raw),source=plan['source'],plan_sha256=HUMANUP_M1_S1_HF5_P2_REF_DIGEST,
        complete_sha256=HUMANUP_M1_S1_HF5_P2_REF_COMPLETE_SHA,
        report_sha256=HUMANUP_M1_S1_HF5_P2_REF_REPORT_SHA,
        traces_sha256=HUMANUP_M1_S1_HF5_P2_REF_TRACES_SHA,
        model_f_sha256=expected_f_model_sha,
        bank_sha256=HUMANUP_M1_S1_HF4_REF_BANK_SHA,
        official_status='HOLD_HARD_FAULT_DOMINATED',
        historical_hold_preserved_verbatim=True,
        raw_verified_anchors=dict(
            fallen_lanes=6554,standing_lanes=1638,
            fallen_survive32=4069,fallen_survive32_rate=float(4069./6554.),
            standing_survive32=764,standing_survive32_rate=float(764./1638.),
            fallen_ep1_reasons=dict(alive_32=4069,source_fault=0,gross_ground=115,gross_self=2187,gross_joint=183,gross_root=0,timeout=0,tech_fault=0),
            standing_ep1_reasons=dict(alive_32=764,source_fault=149,gross_ground=1,gross_self=501,gross_joint=223,gross_root=0,timeout=0,tech_fault=0),
            fallen_m_any=f_m_any,fallen_m_dwell3=f_m_d3,fallen_e_any=f_e_any,fallen_e_dwell3=f_e_d3),
        total_controls_executed=int(comp['total_controls_executed']),
        total_substeps_executed=int(comp['total_substeps_executed']),
        wall_s=float(comp['wall_s']),
        init_param_sha256=str(rep['init_param_sha256']),
        init_norm_sha256=str(rep['init_norm_sha256']))


def humanup_m1_compare_compiled_models_f_vs_hf5(m_f,m_hf5,mapped_self_pair_indices,*,
        expected_margin_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M,
        expected_gap_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M):
    """Exact compiled MuJoCo model diff between parent Profile F (hf4_upper_support) and derived
    HF5 candidate (hf5_self_margin). Asserts bit-exact equality on ALL physics arrays EXCEPT
    pair_margin and pair_gap strictly on the exact 8 mapped cross-side self pairs.
    """
    idx_exp=sorted(int(i) for i in mapped_self_pair_indices)
    need(len(idx_exp)==8 and len(set(idx_exp))==8,'M1_S1_HF5_MODEL_DIFF_PAIR_IDX_LEN')
    for attr in ('npair','ngeom','nbody','njnt','nu','nv','nq'):
        need(int(getattr(m_f,attr))==int(getattr(m_hf5,attr)),'M1_S1_HF5_MODEL_DIFF_DIM:'+attr)
    for attr in ('timestep','iterations','ls_iterations','cone'):
        vf=float(getattr(m_f.opt,attr));vh=float(getattr(m_hf5.opt,attr))
        need(abs(vf-vh)<=1e-12,'M1_S1_HF5_MODEL_DIFF_OPT:'+attr)
    need(np.array_equal(np.asarray(m_f.opt.gravity),np.asarray(m_hf5.opt.gravity)),'M1_S1_HF5_MODEL_DIFF_GRAVITY')
    unchanged_attrs=(
        'geom_margin','geom_gap','geom_size','geom_pos','geom_quat','geom_bodyid','geom_type',
        'geom_contype','geom_conaffinity','geom_solref','geom_solimp','geom_friction',
        'pair_geom1','pair_geom2','pair_dim','pair_solref','pair_solimp','pair_friction',
        'jnt_limited','jnt_range','jnt_margin','jnt_solref','jnt_solimp',
        'actuator_gear','actuator_ctrlrange','actuator_forcerange','actuator_gainprm','actuator_biasprm',
        'body_mass','body_inertia','body_pos','body_ipos')
    checked=[]
    for attr in unchanged_attrs:
        if hasattr(m_f,attr) and hasattr(m_hf5,attr):
            need(np.array_equal(np.asarray(getattr(m_f,attr)),np.asarray(getattr(m_hf5,attr))),
                 'M1_S1_HF5_MODEL_DIFF_UNEXPECTED_CHANGE:'+attr)
            checked.append(attr)
    need(len(checked)==len(unchanged_attrs),'M1_S1_HF5_MODEL_DIFF_MISSING_ATTRS')
    pm_f=np.asarray(m_f.pair_margin,dtype=np.float64);pm_h=np.asarray(m_hf5.pair_margin,dtype=np.float64)
    pg_f=np.asarray(m_f.pair_gap,dtype=np.float64);pg_h=np.asarray(m_hf5.pair_gap,dtype=np.float64)
    need(pm_f.shape==pm_h.shape and pg_f.shape==pg_h.shape,'M1_S1_HF5_MODEL_DIFF_PAIR_SHAPE')
    diff_m=sorted(int(i) for i in np.flatnonzero(pm_f!=pm_h))
    diff_g=sorted(int(i) for i in np.flatnonzero(pg_f!=pg_h))
    need(diff_m==idx_exp and diff_g==idx_exp,'M1_S1_HF5_MODEL_DIFF_PAIR_ROWS')
    other_mask=np.ones((int(m_f.npair),),dtype=bool);other_mask[idx_exp]=False
    need(bool(np.all(pm_f==0.)) and bool(np.all(pg_f==0.))
         and bool(np.all(pm_h[other_mask]==0.)) and bool(np.all(pg_h[other_mask]==0.))
         and bool(np.allclose(pm_h[idx_exp],float(expected_margin_m),atol=1e-12,rtol=0.))
         and bool(np.allclose(pg_h[idx_exp],float(expected_gap_m),atol=1e-12,rtol=0.))
         and bool(np.allclose((pm_h-pg_h)[idx_exp],float(expected_margin_m-expected_gap_m),atol=1e-12,rtol=0.))
         and bool(np.all(np.asarray(m_hf5.geom_margin,dtype=np.float64)==0.))
         and bool(np.all(np.asarray(m_hf5.geom_gap,dtype=np.float64)==0.)),
         'M1_S1_HF5_MODEL_DIFF_PAIR_VALUES')
    return dict(
        verified=True,
        parent_profile='hf4_upper_support',derived_profile='hf5_self_margin',
        npair=int(m_f.npair),changed_arrays=['pair_margin','pair_gap'],
        changed_pair_indices=idx_exp,changed_pair_count=len(idx_exp),
        parent_pair_margin_m=0.,derived_pair_margin_m=float(expected_margin_m),
        parent_pair_gap_m=0.,derived_pair_gap_m=float(expected_gap_m),
        derived_includemargin_m=float(round(expected_margin_m-expected_gap_m,9)),
        unchanged_pair_count=int(np.sum(other_mask)),
        geom_margin_all_zero=True,geom_gap_all_zero=True,
        unchanged_arrays_checked=checked)


def humanup_m1_stage1_hf5_score(phase1_out,phase2_out=None,*,frozen_state_verified=True,
        f_model_verified=True,bank_verified=True,phase2_direct_admission=False):
    """Predeclared prospective fail-closed scorer for HF5 (Candidate F only, zero optimizer).
    Status precedence:
      1) HOLD_TECHNICAL: any Category A fault, parity/GAE/loss/grad/state/model/bank integrity failure,
         OR pure gradient check NOT executed / failed (mandatory before GO_REVIEW_HF5_PPO!).
      2) HOLD_HF5_PHASE1_CONTINUATION: Phase 1 screen did not admit Phase 2 (combined mode only;
         skipped when phase2_direct_admission=True on owner-approved verified Phase 1 evidence).
      3) HOLD_HARD_FAULT_DOMINATED: operational gross dominance (Category B gross > 50% of
         non-technical first-episode terminations in either stratum, min 20 terminated lanes);
         reports BOTH conditional termination share AND unconditional population rate explicitly.
      4) GO_REVIEW_HF5_PPO: technical PASS (incl. pure grad executed & passed) + Phase 1 evidence OK
         + NOT gross-dominated + fallen first-episode median >= 10 completed NF controls AND
         >= 10% fallen survive all 32 controls.
         (Eligible for independent review ONLY; training_authorized=False, scientific_recovery=False ALWAYS!)
      5) HOLD_MOTION_DISCOVERY: technical PASS + NOT gross-dominated, but fallen survival threshold
         not met (reports full M/E lift, dual gross rates, & load transfer evidence for reviewer).
    """
    crit=HUMANUP_M1_S1_HF5_CRITERIA
    p1_scr=(phase1_out.get('screen',{}) if isinstance(phase1_out,dict) else {})
    p1_tech_ok=bool(p1_scr.get('tech_ok',False))
    p1_admit=bool(p1_scr.get('admit_phase2',False))
    p1_foot_ok=(int(p1_scr.get('foot_admitted_count',0))>=int(crit['phase1_min_foot_resolved_or_bounded']))

    tech_checks=dict(
        f_model_verified=bool(f_model_verified),
        bank_verified=bool(bank_verified),
        frozen_state_verified=bool(frozen_state_verified),
        phase1_tech_and_parity_ok=p1_tech_ok)
    if phase2_direct_admission:
        tech_checks['phase1_foot_screen_ok']=p1_foot_ok

    if not all(tech_checks.values()):
        return dict(
            status='HOLD_TECHNICAL',
            reason='HF5 technical integrity failure in model/bank/state binding or Phase 1 witness evidence (fail-closed)',
            training_authorized=False,scientific_recovery=False,
            tech_ok=False,tech_checks=tech_checks,phase1_screen=p1_scr,criteria=dict(crit))

    if (not phase2_direct_admission) and (not p1_admit):
        return dict(
            status='HOLD_HF5_PHASE1_CONTINUATION',
            reason=str(p1_scr.get('reason','Phase 1 continuation screen did not admit Phase 2')),
            training_authorized=False,scientific_recovery=False,
            tech_ok=True,tech_checks=tech_checks,phase1_screen=p1_scr,criteria=dict(crit))

    if not isinstance(phase2_out,dict):
        tech_checks['phase2_present']=False
        return dict(
            status='HOLD_TECHNICAL',
            reason='Phase 2 admitted but Phase 2 population output is missing (fail-closed)',
            training_authorized=False,scientific_recovery=False,
            tech_ok=False,tech_checks=tech_checks,phase1_screen=p1_scr,criteria=dict(crit))

    dp=phase2_out.get('direct_gaussian_parity',{})
    gc=phase2_out.get('pure_grad_check',{})
    # Mandatory before GO_REVIEW_HF5_PPO: pure gradient check MUST actually execute and pass!
    grad_ok=(bool(gc.get('executed',False))
        and bool(gc.get('ppo_grad_finite',False)) and bool(gc.get('history_grad_finite',False))
        and int(gc.get('adam_updates',-1))==0 and int(gc.get('history_dagger_updates',-1))==0
        and float(gc.get('ppo_loss_parity_vs_full_mb',1.))<=crit['pure_grad_loss_parity_max_abs_err']
        and float(gc.get('history_loss_parity_vs_full_mb',1.))<=crit['pure_grad_loss_parity_max_abs_err'])
    tech_checks.update(
        phase2_collector_zero_tech=not bool(phase2_out.get('collector_technical_fault',True)),
        phase2_gae_finite=bool(phase2_out.get('gae_finite',False)),
        phase2_priv_mode_finite=bool(phase2_out.get('privileged_mode_forward_finite',False)),
        phase2_direct_gaussian_logp_ok=float(dp.get('logp_max_abs_err',1.))<=crit['direct_gaussian_logp_max_abs_err'],
        phase2_direct_gaussian_ratio_ok=float(dp.get('ratio_max_abs_err',1.))<=crit['direct_gaussian_ratio_max_abs_err'],
        phase2_direct_gaussian_kl_ok=float(dp.get('same_actor_kl_err',1.))<=crit['direct_gaussian_kl_same_max_abs_err'],
        phase2_direct_gaussian_entropy_ok=float(dp.get('entropy_err',1.))<=crit['direct_gaussian_entropy_max_abs_err'],
        phase2_zero_optimizer_and_norm_updates=(int(phase2_out.get('optimizer_updates',-1))==0
            and int(phase2_out.get('normalizer_updates',-1))==0
            and float(phase2_out.get('post_norm_count',-1.))==0.),
        phase2_pure_grad_executed=bool(gc.get('executed',False)),
        phase2_pure_grad_ok=grad_ok,
        phase2_disposable_norm_finite=bool(phase2_out.get('disposable_normalizer_reference',{}).get('obs_finite',False)))
    tech_ok=all(tech_checks.values())
    if not tech_ok:
        return dict(
            status='HOLD_TECHNICAL',
            reason='Phase 2 technical, direct-Gaussian logp/ratio/KL, GAE, mandatory pure-gradient, or frozen-state invariant breach (fail-closed)',
            training_authorized=False,scientific_recovery=False,
            tech_ok=False,tech_checks=tech_checks,phase1_screen=p1_scr,criteria=dict(crit))

    f_sum=phase2_out['fallen'];s_sum=phase2_out['standing']
    f_lanes=int(f_sum.get('lanes',crit['phase2_n_fallen']))
    s_lanes=int(s_sum.get('lanes',crit['phase2_n_standing']))
    f_gross_pop=float(f_sum.get('ep1_gross_rate_of_population',
                                float(f_sum['ep1_gross_terminations'])/max(f_lanes,1)))
    s_gross_pop=float(s_sum.get('ep1_gross_rate_of_population',
                                float(s_sum['ep1_gross_terminations'])/max(s_lanes,1)))
    f_gross_dom=bool(f_sum['ep1_terminated_non_tech']>=crit['phase2_gross_dominance_min_terminated_lanes']
                     and f_sum['ep1_gross_share_of_terminations']>crit['phase2_gross_dominance_share_gt'])
    s_gross_dom=bool(s_sum['ep1_terminated_non_tech']>=crit['phase2_gross_dominance_min_terminated_lanes']
                     and s_sum['ep1_gross_share_of_terminations']>crit['phase2_gross_dominance_share_gt'])
    f_med_ok=bool(float(f_sum['ep1_nf_median'])>=crit['phase2_fallen_min_ep1_nf_median'])
    f_s32_ok=bool(float(f_sum['ep1_survive_32_rate'])>=crit['phase2_fallen_min_ep1_survive32_rate'])
    pop_checks=dict(
        fallen_gross_dominated=f_gross_dom,standing_gross_dominated=s_gross_dom,
        fallen_ep1_gross_terminations=int(f_sum['ep1_gross_terminations']),
        fallen_ep1_terminated_non_tech=int(f_sum['ep1_terminated_non_tech']),
        fallen_ep1_gross_share_of_terminations=float(f_sum['ep1_gross_share_of_terminations']),
        fallen_ep1_gross_rate_of_population=f_gross_pop,
        fallen_population_lanes=f_lanes,
        standing_ep1_gross_terminations=int(s_sum['ep1_gross_terminations']),
        standing_ep1_terminated_non_tech=int(s_sum['ep1_terminated_non_tech']),
        standing_ep1_gross_share_of_terminations=float(s_sum['ep1_gross_share_of_terminations']),
        standing_ep1_gross_rate_of_population=s_gross_pop,
        standing_population_lanes=s_lanes,
        fallen_ep1_nf_median=float(f_sum['ep1_nf_median']),fallen_ep1_nf_median_ok=f_med_ok,
        fallen_ep1_survive32_rate=float(f_sum['ep1_survive_32_rate']),fallen_ep1_survive32_ok=f_s32_ok,
        fallen_m_any=int(f_sum['mechanical_milestones']['source_learning_valid']['m_any_lanes']),
        fallen_m_dwell3=int(f_sum['mechanical_milestones']['source_learning_valid']['m_dwell3_lanes']),
        fallen_e_any=int(f_sum['mechanical_milestones']['source_learning_valid']['e_any_lanes']),
        fallen_e_dwell3=int(f_sum['mechanical_milestones']['source_learning_valid']['e_dwell3_lanes']))

    gross_txt=(f"fallen gross={f_sum['ep1_gross_terminations']}/{f_sum['ep1_terminated_non_tech']} "
               f"({100.*f_sum['ep1_gross_share_of_terminations']:.2f}% of non-tech terminations; "
               f"{f_sum['ep1_gross_terminations']}/{f_lanes} = {100.*f_gross_pop:.2f}% of population); "
               f"standing gross={s_sum['ep1_gross_terminations']}/{s_sum['ep1_terminated_non_tech']} "
               f"({100.*s_sum['ep1_gross_share_of_terminations']:.2f}% of non-tech terminations; "
               f"{s_sum['ep1_gross_terminations']}/{s_lanes} = {100.*s_gross_pop:.2f}% of population)")

    if f_gross_dom or s_gross_dom:
        status='HOLD_HARD_FAULT_DOMINATED'
        reason=f"Operational Category B gross dominance (>50% of non-tech ep1 terminations with >=20 terminated): {gross_txt}"
    elif f_med_ok and f_s32_ok:
        status='GO_REVIEW_HF5_PPO'
        reason=(f"Technical PASS (incl. mandatory pure grad PASS) + Phase 1 evidence OK + NOT gross-dominated + "
                f"fallen ep1 NF median {f_sum['ep1_nf_median']:.2f}>=10 & survive32 {100.*f_sum['ep1_survive_32_rate']:.2f}%>=10% "
                f"[{gross_txt}] "
                f"(eligible for independent Reviewer/Owner PPO sign-off ONLY; training_authorized=False, scientific_recovery=False)")
    else:
        status='HOLD_MOTION_DISCOVERY'
        reason=(f"Technical PASS (incl. mandatory pure grad PASS) + Phase 1 evidence OK + NOT gross-dominated, "
                f"but fallen survival admission not met (ep1 NF median={f_sum['ep1_nf_median']:.2f} vs >=10, "
                f"survive32={100.*f_sum['ep1_survive_32_rate']:.2f}% vs >=10%) [{gross_txt}]; "
                f"M_dwell3={pop_checks['fallen_m_dwell3']}, E_dwell3={pop_checks['fallen_e_dwell3']}")
    return dict(
        status=status,reason=reason,
        training_authorized=False,scientific_recovery=False,
        tech_ok=True,tech_checks=tech_checks,
        phase2_direct_admission=bool(phase2_direct_admission),
        phase1_screen=p1_scr,population_checks=pop_checks,criteria=dict(crit))


def humanup_m1_stage1_hf5_final_score(phase1_out,phase2_out=None,*,frozen_state_verified=True,
        derived_model_verified=True,model_diff_verified=True,bank_verified=True,reset_audit_ok=True,
        anchor_p2_ref=None):
    """Opt-in population-denominator scorer for HF5 Completion (hf5_self_margin + self-shadow-only).
    Preserves legacy humanup_m1_stage1_hf5_score untouched and reports its conditional verdict
    side-by-side (informational ONLY; NEVER relabels prior HOLD receipts!).
    Decision precedence:
      1) HOLD_TECHNICAL: any model/diff/bank/reset/state/Phase1/collector/GAE/direct-Gaussian/pure-grad
         or self-shadow invariant breach (fail-closed).
      2) HOLD_HARD_FAULT_DOMINATED: operational population dominance (unique ep1 gross lanes / ALL
         stratum lanes > 50% in fallen OR standing).
      3) HOLD_MOTION_DISCOVERY: technical PASS & <=50% population gross, but low viability floors
         (fallen ep1 NF median < 10 or survive32 < 10%) OR adverse physical/motion evidence
         (collapsed motion M_dwell3==0 & E_dwell3==0, OR severe unresolved deepening self-overlap
         >25mm with zero 3mm resolution).
      4) GO_REVIEW_HF5_PPO: technical PASS + <=50% population gross + viability floors + credible
         motion exposure without adverse physical collapse (eligible for separate Reviewer/Owner
         PPO GO ONLY; training_authorized=False, scientific_recovery=False ALWAYS).
    Provisional Material Review Flags (vs Dhe6FtpD anchors) are ALWAYS surfaced transparently.
    """
    crit=HUMANUP_M1_S1_HF5_FINAL_CRITERIA
    p1_scr=(phase1_out.get('screen',{}) if isinstance(phase1_out,dict) else {})
    p1_tech_ok=bool(p1_scr.get('tech_ok',False))
    p1_foot_ok=(int(p1_scr.get('foot_admitted_count',0))>=int(crit['phase1_min_foot_resolved_or_bounded']))
    legacy_cmp=humanup_m1_stage1_hf5_score(
        phase1_out,phase2_out,frozen_state_verified=frozen_state_verified,
        f_model_verified=derived_model_verified,bank_verified=bank_verified,
        phase2_direct_admission=True)

    tech_checks=dict(
        derived_model_verified=bool(derived_model_verified),
        model_diff_vs_f_verified=bool(model_diff_verified),
        bank_verified=bool(bank_verified),
        reset_audit_ok=bool(reset_audit_ok),
        frozen_state_verified=bool(frozen_state_verified),
        phase1_tech_and_parity_ok=p1_tech_ok,
        phase1_foot_screen_ok=p1_foot_ok)
    if (not all(tech_checks.values())) or (not isinstance(phase2_out,dict)):
        if not isinstance(phase2_out,dict):tech_checks['phase2_present']=False
        return dict(
            status='HOLD_TECHNICAL',
            reason='HF5 completion technical integrity failure in derived model/diff/bank/reset/state or Phase 1/2 output (fail-closed)',
            training_authorized=False,scientific_recovery=False,
            tech_ok=False,tech_checks=tech_checks,
            legacy_conditional_scorer_comparison=dict(
                status=legacy_cmp['status'],reason=legacy_cmp['reason'],
                note='Old conditional >50%-of-terminations scorer reported side-by-side for transparency only'),
            criteria=dict(crit))

    dp=phase2_out.get('direct_gaussian_parity',{})
    gc=phase2_out.get('pure_grad_check',{})
    f_sum=phase2_out['fallen'];s_sum=phase2_out['standing']
    grad_ok=(bool(gc.get('executed',False))
        and bool(gc.get('ppo_grad_finite',False)) and bool(gc.get('history_grad_finite',False))
        and int(gc.get('adam_updates',-1))==0 and int(gc.get('history_dagger_updates',-1))==0
        and float(gc.get('ppo_loss_parity_vs_full_mb',1.))<=crit['pure_grad_loss_parity_max_abs_err']
        and float(gc.get('history_loss_parity_vs_full_mb',1.))<=crit['pure_grad_loss_parity_max_abs_err'])
    self_shadow_clean=(
        int(f_sum.get('ep1_reasons',{}).get('gross_self',-1))==0
        and int(s_sum.get('ep1_reasons',{}).get('gross_self',-1))==0
        and int(f_sum.get('all_controls',{}).get('gross_self',-1))==0
        and int(s_sum.get('all_controls',{}).get('gross_self',-1))==0)
    tech_checks.update(
        collector_zero_tech=not bool(phase2_out.get('collector_technical_fault',True)),
        gae_finite=bool(phase2_out.get('gae_finite',False)),
        priv_mode_finite=bool(phase2_out.get('privileged_mode_forward_finite',False)),
        direct_gaussian_logp_ok=float(dp.get('logp_max_abs_err',1.))<=crit['direct_gaussian_logp_max_abs_err'],
        direct_gaussian_ratio_ok=float(dp.get('ratio_max_abs_err',1.))<=crit['direct_gaussian_ratio_max_abs_err'],
        direct_gaussian_kl_ok=float(dp.get('same_actor_kl_err',1.))<=crit['direct_gaussian_kl_same_max_abs_err'],
        direct_gaussian_entropy_ok=float(dp.get('entropy_err',1.))<=crit['direct_gaussian_entropy_max_abs_err'],
        zero_optimizer_and_norm_updates=(int(phase2_out.get('optimizer_updates',-1))==0
            and int(phase2_out.get('normalizer_updates',-1))==0
            and float(phase2_out.get('post_norm_count',-1.))==0.),
        pure_grad_executed=bool(gc.get('executed',False)),
        pure_grad_ok=grad_ok,
        disposable_norm_finite=bool(phase2_out.get('disposable_normalizer_reference',{}).get('obs_finite',False)),
        self_shadow_no_hard_self_abort=self_shadow_clean)
    if not all(tech_checks.values()):
        return dict(
            status='HOLD_TECHNICAL',
            reason='HF5 completion technical, direct-Gaussian, GAE, mandatory pure-gradient, frozen-state, or self-shadow invariant breach (fail-closed)',
            training_authorized=False,scientific_recovery=False,
            tech_ok=False,tech_checks=tech_checks,
            legacy_conditional_scorer_comparison=dict(
                status=legacy_cmp['status'],reason=legacy_cmp['reason'],
                note='Old conditional >50%-of-terminations scorer reported side-by-side for transparency only'),
            criteria=dict(crit))

    f_lanes=int(f_sum.get('lanes',crit['phase2_n_fallen']))
    s_lanes=int(s_sum.get('lanes',crit['phase2_n_standing']))
    f_gross_n=int(f_sum['ep1_gross_terminations'])
    s_gross_n=int(s_sum['ep1_gross_terminations'])
    f_gross_pop=float(f_gross_n/max(f_lanes,1))
    s_gross_pop=float(s_gross_n/max(s_lanes,1))
    f_pop_dom=bool(f_gross_pop>crit['gross_dominance_pop_rate_gt'])
    s_pop_dom=bool(s_gross_pop>crit['gross_dominance_pop_rate_gt'])

    f_med=float(f_sum['ep1_nf_median']);f_s32=float(f_sum['ep1_survive_32_rate'])
    s_s32=float(s_sum['ep1_survive_32_rate'])
    f_med_ok=bool(f_med>=crit['phase2_fallen_min_ep1_nf_median'])
    f_s32_ok=bool(f_s32>=crit['phase2_fallen_min_ep1_survive32_rate'])
    ms_slv=f_sum['mechanical_milestones']['source_learning_valid']
    f_m_any=int(ms_slv['m_any_lanes']);f_m_d3=int(ms_slv['m_dwell3_lanes'])
    f_e_any=int(ms_slv['e_any_lanes']);f_e_d3=int(ms_slv['e_dwell3_lanes'])

    anc=(anchor_p2_ref.get('raw_verified_anchors',{}) if isinstance(anchor_p2_ref,dict) else {})
    anc_f_s32=float(anc.get('fallen_survive32_rate',crit['anchor_dhe6ftpd_fallen_survive32_rate']))
    anc_s_s32=float(anc.get('standing_survive32_rate',crit['anchor_dhe6ftpd_standing_survive32_rate']))
    anc_m_d3=int(anc.get('fallen_m_dwell3',crit['anchor_dhe6ftpd_fallen_m_dwell3']))
    anc_e_d3=int(anc.get('fallen_e_dwell3',crit['anchor_dhe6ftpd_fallen_e_dwell3']))

    # Provisional Material Review Flags (engineering indicators vs Dhe6FtpD anchors; NOT hard physics gates)
    st_t=phase2_out.get('self_contact_telemetry') or {}
    sf_t=st_t.get('fallen',{});ss_t=st_t.get('standing',{})
    max_self_depth_mm=max(float(sf_t.get('ep1_max_depth_mm',0.)),float(ss_t.get('ep1_max_depth_mm',0.)))
    max_self_derr_mm=max(float(sf_t.get('ep1_max_dist_vs_analytic_err_mm',0.)),float(ss_t.get('ep1_max_dist_vs_analytic_err_mm',0.)))
    tot_gt6_lanes=int(sf_t.get('ep1_lanes_any_gt6',0))+int(ss_t.get('ep1_lanes_any_gt6',0))
    tot_res3_lanes=int(sf_t.get('ep1_lanes_resolved_3mm',0))+int(ss_t.get('ep1_lanes_resolved_3mm',0))
    tot_sep6=int(sf_t.get('ep1_gt6_sep_substeps',0))+int(ss_t.get('ep1_gt6_sep_substeps',0))
    tot_app6=int(sf_t.get('ep1_gt6_app_substeps',0))+int(ss_t.get('ep1_gt6_app_substeps',0))
    severe_unres_self=bool(tot_gt6_lanes>0 and max_self_depth_mm>crit['material_review_severe_self_depth_mm']
                           and tot_res3_lanes==0 and tot_app6>tot_sep6)
    flags={}
    if (anc_f_s32-f_s32)>crit['material_review_survive32_drop_pp']:
        flags['fallen_survive32_drop_gt_5pp']=dict(anchor=anc_f_s32,observed=f_s32,drop_pp=anc_f_s32-f_s32)
    if (anc_s_s32-s_s32)>crit['material_review_survive32_drop_pp']:
        flags['standing_survive32_drop_gt_5pp']=dict(anchor=anc_s_s32,observed=s_s32,drop_pp=anc_s_s32-s_s32)
    if anc_m_d3>0 and f_m_d3<(1.-crit['material_review_milestone_rel_loss'])*anc_m_d3:
        flags['fallen_m_dwell3_rel_loss_gt_20pct']=dict(anchor=anc_m_d3,observed=f_m_d3,rel_loss=1.-f_m_d3/anc_m_d3)
    if anc_e_d3>0 and f_e_d3<(1.-crit['material_review_milestone_rel_loss'])*anc_e_d3:
        flags['fallen_e_dwell3_rel_loss_gt_20pct']=dict(anchor=anc_e_d3,observed=f_e_d3,rel_loss=1.-f_e_d3/anc_e_d3)
    if max_self_derr_mm>crit['material_review_dist_analytic_err_mm']:
        flags['self_dist_vs_analytic_err_gt_2mm']=dict(max_err_mm=max_self_derr_mm)
    if max_self_depth_mm>crit['material_review_severe_self_depth_mm']:
        flags['self_peak_depth_gt_25mm_review']=dict(max_depth_mm=max_self_depth_mm,gt6_lanes=tot_gt6_lanes,resolved_3mm_lanes=tot_res3_lanes)

    motion_collapsed=bool(f_m_d3==0 and f_e_d3==0)
    f_ord_cov=float(f_sum['all_controls']['ordinary_reward_calls']/max(int(f_sum['all_controls']['dispatched']),1))
    s_ord_cov=float(s_sum['all_controls']['ordinary_reward_calls']/max(int(s_sum['all_controls']['dispatched']),1))
    pop_checks=dict(
        dominance_rule='unique_ep1_gross_lanes / ALL_stratum_lanes > 0.50 (operational population rate; NOT calibrated safety)',
        fallen_pop_gross_dominated=f_pop_dom,standing_pop_gross_dominated=s_pop_dom,
        fallen_ep1_gross_terminations=f_gross_n,fallen_population_lanes=f_lanes,
        fallen_ep1_gross_rate_of_population=f_gross_pop,
        fallen_ep1_gross_share_of_non_tech_terminations=float(f_sum['ep1_gross_share_of_terminations']),
        fallen_all_controls_gross_rate=float(f_sum['all_controls']['gross_fault_rate_per_control']),
        fallen_ordinary_reward_coverage=f_ord_cov,
        standing_ep1_gross_terminations=s_gross_n,standing_population_lanes=s_lanes,
        standing_ep1_gross_rate_of_population=s_gross_pop,
        standing_ep1_gross_share_of_non_tech_terminations=float(s_sum['ep1_gross_share_of_terminations']),
        standing_all_controls_gross_rate=float(s_sum['all_controls']['gross_fault_rate_per_control']),
        standing_ordinary_reward_coverage=s_ord_cov,
        fallen_ep1_nf_median=f_med,fallen_ep1_nf_median_ok=f_med_ok,
        fallen_ep1_survive32_rate=f_s32,fallen_ep1_survive32_ok=f_s32_ok,
        standing_ep1_survive32_rate=s_s32,
        fallen_m_any=f_m_any,fallen_m_dwell3=f_m_d3,fallen_e_any=f_e_any,fallen_e_dwell3=f_e_d3,
        motion_collapsed=motion_collapsed,severe_unresolved_deepening_self=severe_unres_self,
        descriptive_anchors_dhe6ftpd=dict(
            fallen_survive32_rate=anc_f_s32,standing_survive32_rate=anc_s_s32,
            fallen_m_dwell3=anc_m_d3,fallen_e_dwell3=anc_e_d3))

    gross_txt=(f"fallen pop gross={f_gross_n}/{f_lanes} ({100.*f_gross_pop:.2f}% of ALL lanes; "
               f"cond {100.*f_sum['ep1_gross_share_of_terminations']:.2f}% of non-tech terms); "
               f"standing pop gross={s_gross_n}/{s_lanes} ({100.*s_gross_pop:.2f}% of ALL lanes; "
               f"cond {100.*s_sum['ep1_gross_share_of_terminations']:.2f}% of non-tech terms)")
    if f_pop_dom or s_pop_dom:
        status='HOLD_HARD_FAULT_DOMINATED'
        reason=f"Operational population gross dominance (>50% of ALL stratum lanes): {gross_txt}"
    elif (not f_med_ok) or (not f_s32_ok) or motion_collapsed or severe_unres_self:
        status='HOLD_MOTION_DISCOVERY'
        why=[]
        if not f_med_ok:why.append(f'fallen_ep1_nf_median={f_med:.2f}<10')
        if not f_s32_ok:why.append(f'fallen_survive32={100.*f_s32:.2f}%<10%')
        if motion_collapsed:why.append('fallen_M_and_E_dwell3_both_zero')
        if severe_unres_self:why.append(f'severe_unresolved_deepening_self_depth={max_self_depth_mm:.2f}mm')
        reason=f"Technical PASS & <=50% population gross, but HOLD_MOTION_DISCOVERY ({', '.join(why)}): {gross_txt}"
    else:
        status='GO_REVIEW_HF5_PPO'
        flag_note=(f" [MATERIAL_REVIEW_FLAGS: {', '.join(sorted(flags))}]" if flags else " [0 material review flags]")
        reason=(f"Technical PASS (incl. derived model diff & mandatory pure grad PASS) + <=50% population gross + "
                f"viability floors & valid motion exposure (M_dwell3={f_m_d3}, E_dwell3={f_e_d3}): {gross_txt}{flag_note} "
                f"(eligible for separate Reviewer/Owner PPO GO ONLY; training_authorized=False, scientific_recovery=False)")
    return dict(
        status=status,reason=reason,
        training_authorized=False,scientific_recovery=False,
        tech_ok=True,tech_checks=tech_checks,
        population_checks=pop_checks,
        material_review_flags=flags,
        material_review_flags_note='Provisional engineering indicators vs Dhe6FtpD anchors, NOT hard physics gates',
        legacy_conditional_scorer_comparison=dict(
            status=legacy_cmp['status'],reason=legacy_cmp['reason'],
            fallen_cond_dominated=legacy_cmp.get('population_checks',{}).get('fallen_gross_dominated'),
            standing_cond_dominated=legacy_cmp.get('population_checks',{}).get('standing_gross_dominated'),
            note='Old conditional >50%-of-terminations scorer reported side-by-side for transparency only; never relabels historical HOLD'),
        phase1_screen=p1_scr,criteria=dict(crit))


def humanup_m1_stage1_hf5_check(args,*,mode='plan',phase2_only=False,hf5_self_margin=False):
    """P1 — HumanUP Recovery Teacher PPO / Stage I — HF5: Environment Learning Semantics &
    Direct-Gaussian Admission (zero optimizer/normalizer updates).
    - phase2_only=False, hf5_self_margin=False: combined Phase 1 (7 HF4 F witnesses) + conditional Phase 2.
    - phase2_only=True, hf5_self_margin=False: direct Phase 2 on Candidate F reusing sBcC0Kvu.
    - hf5_self_margin=True (HF5 Completion): derives hf5_self_margin from F (margin=0.003, gap=0.002 ONLY
      on exact 8 mapped cross-side self pairs; includemargin=0.001 m), authenticates BOTH sBcC0Kvu and
      Dhe6FtpD, runs ONE integrated 8,192 x 32 direct-Gaussian check with valid mapped self shadow-only
      + passive 8-pair self & 23-joint telemetry + mandatory pure gradient check + population-denominator
      scorer (reporting old conditional scorer side-by-side).
    - mode='plan': STRICTLY ZERO NATIVE / ZERO GPU / DRY METADATA ONLY.
    training_authorized=False, scientific_recovery=False ALWAYS.
    """
    import functools, time, warnings
    need(mode in ('plan','check'),'M1_S1_HF5_MODE')
    if hf5_self_margin:phase2_only=True
    expected_len=(6 if mode=='plan' else 7) if hf5_self_margin else (5 if mode=='plan' else 6)
    need(len(args)==expected_len,
         ('M1_S1_HF5_FINAL_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE HF5_P1_ARCHIVE HF5_P2_ARCHIVE [DIGEST]'
          if hf5_self_margin else
          ('M1_S1_HF5_P2_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE HF5_P1_ARCHIVE [DIGEST]'
           if phase2_only else
           'M1_S1_HF5_USAGE: R3_ARCHIVE R2_ARCHIVE HUMANUP_CHECKOUT M1_R5_ARCHIVE HF4_ARCHIVE [DIGEST]')))

    # 1) Pure dry metadata authentication (ZERO native/JAX/MuJoCo/GPU!)
    r5_ev,bank_r5,_,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_S1_HF5_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    source_raw=rt.canonical(source)
    need(source_raw==rt.canonical(r5_source),'M1_S1_HF5_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    req_parent=(HUMANUP_M1_S1_HF5_FINAL_PARENT if hf5_self_margin else
                (HUMANUP_M1_S1_HF5_P2_PARENT if phase2_only else HUMANUP_M1_S1_HF5_PARENT))
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',req_parent,head],cwd=rt.ROOT).returncode==0,
         'M1_S1_HF5_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_S1_HF5_LAUNCHER')
    p2_ref_ev=None
    if phase2_only:
        p1_ref_ev,p1_reused=humanup_m1_s1_hf5_p1_ref(args[4],HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,rt.sha(source_raw))
        if hf5_self_margin:
            p2_ref_ev=humanup_m1_s1_hf5_p2_ref(args[5],HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,rt.sha(source_raw))
        hf4_ev=None;hf4_witnesses=None
    else:
        hf4_ev,hf4_witnesses=humanup_m1_s1_hf4_ref(args[4],HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,rt.sha(source_raw))
        need(hf4_ev['init_param_sha256']==HUMANUP_M1_S1_HF5_INIT_PARAM_SHA
             and hf4_ev['init_norm_sha256']==HUMANUP_M1_S1_HF5_INIT_NORM_SHA,'M1_S1_HF5_POLICY_INIT_PIN')
        p1_ref_ev=None;p1_reused=None

    source_pins={f:rt.receipt(rt.ROOT/f) for f in (
        'research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py',
        'research/active_recovery/terrain_runtime.py')}

    if hf5_self_margin:
        plan=dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF5_FINAL_CHECK_1',
            roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I — HF5 Completion (hf5_self_margin + Self-Shadow + Joint Telemetry)',
            mode='HF5_FINAL_SELF_MARGIN_8192X32_DIRECT_GAUSSIAN',
            phase2_direct_admission=True,
            hf5_self_margin=True,
            hf5_self_shadow_only=True,
            hypothesis='Combined candidate H-S1 (valid mapped self >6mm shadow-only, no abort/-10) + H-S2 (margin=0.003m, gap=0.002m -> includemargin=0.001m ONLY on exact 8 mapped cross-side self pairs) eliminates artificial self-contact censoring while preserving LF0 fail-closed proof, ground>8mm/joint eps_i/severe-root emergencies, and adding passive 8-pair self & 23-joint telemetry; combined design does not separate causal H-S1 vs H-S2 effects',
            source=head,launcher_sha256=launcher,source_pins=source_pins,
            prior_m1_r5=r5_ev,prior_s1_hf5_p1_ref=p1_ref_ev,prior_s1_hf5_p2_ref=p2_ref_ev,
            evidence=evidence,expected_native=r5_plan['native'],
            source_contract_sha256=rt.sha(source_raw),
            parent_profile='hf4_upper_support',
            selected_profile='hf5_self_margin',
            expected_parent_f_model_sha256=HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
            expected_model_diff_vs_f=dict(
                changed_arrays=['pair_margin','pair_gap'],
                mapped_self_pair_count=8,
                mapped_self_spec=[list(x) for x in tr.HUMANUP_M1_STAGE1_HF_MAPPED_SELF_SPEC],
                pair_margin_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M,
                pair_gap_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,
                includemargin_m=round(tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M-tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,6),
                other_89_self_and_15_floor_unchanged=True,
                geom_margin_and_gap_zero=True,
                derived_model_sha_must_differ_from_parent_f=True),
            expected_bank_file_sha256=HUMANUP_M1_S1_HF4_REF_BANK_SHA,
            hf5_semantics=dict(
                category_a_technical='nonfinite state/action/forces/reward/obs, clock/substep/accounting mismatch, unknown/LF0-invalid contact (positive dist < includemargin legal under strict_lt=True; boundary dist==includemargin separate), unmapped/unsupported >3mm negative gap on exact offending pair/floor, external force, actuator/command cap excess -> fail-closed STOP, reward 0, zero optimizer, blocks gradient check',
                category_b_gross_emergency=dict(
                    ground_gross_m=rt.HUMANUP_M1_S1_HF5_GROUND_GROSS_M,
                    self_gross_hard_gate_enabled=False,
                    self_shadow_6mm_m=rt.HUMANUP_M1_S1_HF5_SELF_GROSS_M,
                    hard_joint_formula='min(0.020 rad, 0.015 * joint_span)',
                    severe_root='root_speed > 10 m/s or root_z < -0.25 or root_z > 3.0',
                    emergency_reward_adaptation=rt.HUMANUP_M1_S1_HF5_EMERGENCY_PENALTY,
                    ordinary_reward_on_partial=False,bootstrap_on_emergency=False,
                    engineering_note='Valid mapped self >6mm is SHADOW TELEMETRY ONLY (no arbitrary replacement self depth cap); ground>8mm, joint eps_i, severe root remain Category B emergencies with -10.0 partial and done=1, timeout=0'),
                category_c_source_task='evaluated ONCE after full 20 substeps: root_speed > 2.5 m/s or root_z not in [0, 1.2]; ordinary 24-term HumanUP Stage I reward computed ONCE from substep-20 endpoint via jax.lax.cond(is_full0,...); timeout at tick==500 with current-V bootstrap',
                category_d_shadows='old >3mm ground, >3mm & >6mm mapped self, 0.00025 rad joint, legacy guard shadow, chatter>=8 logged passively without hard stop'),
            local_vs_source_differences=dict(
                num_envs='8192 local vs 4096 source',
                rollout_len='32 local vs 24 source',
                target_clamp='local hard joint-travel target clamp retained (not in upstream HumanUP)',
                timeout='tick==500 local EpisodeWrapper vs strict >500 source',
                physics_engine='MJX 3.2.7 local (8 mapped self pair margin=3mm gap=2mm -> includemargin=1mm) vs Isaac Gym PhysX source (contact_offset=10mm rest_offset=0; NOT equivalent, no 100% equivalence claimed)',
                safety_guards='simulation-only Category A tech + Category B ground>8mm/joint eps_i/severe-root retained locally'),
            policy_contract=dict(
                kind='fresh_source_direct_gaussian_rma',
                init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
                rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
                expected_init_param_sha256=HUMANUP_M1_S1_HF5_INIT_PARAM_SHA,
                expected_init_norm_sha256=HUMANUP_M1_S1_HF5_INIT_NORM_SHA,
                normalizer_check_mode='frozen_identity_with_disposable_reference_stats',
                source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
                anchor_used=False,cp4_prior_used=False,residual_used=False,
                posture_conditioning_used=False,per_actuator_std_scaling_used=False,
                it0_actor='history',it1_19_actor='privileged'),
            phase1_design=dict(reused_from_archive=HUMANUP_M1_S1_HF5_P1_REF_SHA,
                               reused_plan_sha256=HUMANUP_M1_S1_HF5_P1_REF_DIGEST,
                               re_executed=False),
            prior_population_anchor=dict(reused_from_archive=HUMANUP_M1_S1_HF5_P2_REF_SHA,
                                         reused_plan_sha256=HUMANUP_M1_S1_HF5_P2_REF_DIGEST,
                                         historical_status_preserved='HOLD_HARD_FAULT_DOMINATED',
                                         re_executed=False),
            check_design=dict(
                num_envs=8192,n_fallen=6554,n_standing=1638,rollout_len=32,
                max_dispatched_controls=262144,max_substeps=5242880,
                horizon=500,continuous_unroll=True,run_pure_grad_check=True,
                pure_grad_mandatory_for_go=True,block_grad_on_cat_a_tech=True,
                passive_8pair_self_telemetry=True,passive_23joint_telemetry=True,
                minibatches=rt.HUMANUP_M1_PPO_MINIBATCHES,microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES),
            prospective_decision_rules=dict(
                scorer='population_denominator_v1_with_legacy_conditional_comparison',
                statuses=['HOLD_TECHNICAL','HOLD_HARD_FAULT_DOMINATED','GO_REVIEW_HF5_PPO','HOLD_MOTION_DISCOVERY'],
                criteria=dict(HUMANUP_M1_S1_HF5_FINAL_CRITERIA),
                auto_promote_to_training=False),
            resource_contract=dict(
                watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
                max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
            optimizer_updates=0,normalizer_updates=0,
            training_code_status='HOLD',training_authorized=False,scientific_recovery=False)
    else:
        plan=dict(
            schema=('IARL_HUMANUP_M1_STAGE1_HF5_PHASE2_CHECK_1' if phase2_only else 'IARL_HUMANUP_M1_STAGE1_HF5_CHECK_1'),
            roadmap_stage=('P1 — HumanUP Recovery Teacher PPO / Stage I — HF5 Phase 2: Direct Gaussian PPO Admission'
                           if phase2_only else
                           'P1 — HumanUP Recovery Teacher PPO / Stage I — HF5 Environment Learning Semantics & Direct-Gaussian Admission'),
            mode=('HF5_F_ONLY_PHASE2_DIRECT_8192X32_DIRECT_GAUSSIAN'
                  if phase2_only else
                  'HF5_F_ONLY_PHASE1_7WITNESS_PHASE2_8192X32_DIRECT_GAUSSIAN'),
            phase2_direct_admission=bool(phase2_only),
            hypothesis=('Phase 1 (sBcC0Kvu) verified 5/5 foot resolution and 0 tech faults on Candidate F (lane 1117 gross ground was left foot 8.594mm, not shoulder); Phase 2 tests full 8,192 x 32 direct-Gaussian std=1.0 production collector, 24-term full20 vs -10.0 emergency delivery, GAE, mandatory pure PPO/history gradients (0 Adam/normalizer), M/E milestones, survival, and dual gross-fault rates before P1 Stage I PPO review'
                        if phase2_only else
                        'H1: old 3mm hard gate censors finite valid active contacts in Profile F that resolve or stay bounded under load; H2: HF5 A/B/C/D semantics + full20 control-boundary reward + unconditioned source-direct Gaussian collector yield finite valid transitions, reward24 decomposition, GAE, and pure gradients; H3: direct-Gaussian motion discovery evaluated separately in subsequent owner-approved PPO'),
            source=head,launcher_sha256=launcher,source_pins=source_pins,
            prior_m1_r5=r5_ev,
            **({'prior_s1_hf5_p1_ref':p1_ref_ev} if phase2_only else {'prior_s1_hf4_ref':hf4_ev}),
            evidence=evidence,expected_native=r5_plan['native'],
            source_contract_sha256=rt.sha(source_raw),
            selected_profile='hf4_upper_support',
            expected_f_model_sha256=HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
            expected_bank_file_sha256=HUMANUP_M1_S1_HF4_REF_BANK_SHA,
            hash_layer_contract=dict(
                f_model_sha256='SHA256 of canonical JSON bytes of compiled Profile F binding receipt (6b78eea0...; terrain_recovery.py UNCHANGED)',
                bank_file_sha256='SHA256 of teacher_reset_bank.npz archive member bytes (5-slot float64 qpos/qvel/ctrl; 4 aliases of one fallen state + 1 standing)',
                source_contract_sha256='SHA256 of canonical JSON bytes of upstream HumanUP 7516e0f source_contract.json'),
            hf5_semantics=dict(
                category_a_technical='nonfinite state/action/forces/reward/obs, clock/substep/accounting mismatch, unknown/LF0-invalid contact, unmapped >3mm negative gap without active valid constraint, external force, actuator/command cap excess -> fail-closed STOP, reward 0, zero optimizer, blocks gradient check',
                category_b_gross_emergency=dict(
                    ground_gross_m=rt.HUMANUP_M1_S1_HF5_GROUND_GROSS_M,
                    self_gross_m=rt.HUMANUP_M1_S1_HF5_SELF_GROSS_M,
                    hard_joint_formula='min(0.020 rad, 0.015 * joint_span)',
                    severe_root='root_speed > 10 m/s or root_z < -0.25 or root_z > 3.0',
                    emergency_reward_adaptation=rt.HUMANUP_M1_S1_HF5_EMERGENCY_PENALTY,
                    ordinary_reward_on_partial=False,bootstrap_on_emergency=False,
                    engineering_note='8mm/6mm gross bounds and emergency -10.0 delivery on truncated partial controls (ordinary 24-term reward gated on full20 via jax.lax.cond, ZERO weight changes) are HF5 simulation-only engineering adaptations requiring Reviewer/Owner sign-off before PPO'),
                category_c_source_task='evaluated ONCE after full 20 substeps: root_speed > 2.5 m/s or root_z not in [0, 1.2], no task forbidden contact for body-floor support; ordinary 24-term HumanUP Stage I reward computed ONCE from substep-20 endpoint; timeout at tick==500 with current-V bootstrap',
                category_d_shadows='old >3mm ground pen, >3mm mapped self overlap, 0.00025 rad joint, legacy guard shadow, chatter>=8 logged as measurements, NOT immediate stop for lawful active contacts'),
            local_vs_source_differences=dict(
                num_envs='8192 local vs 4096 source',
                rollout_len='32 local vs 24 source',
                target_clamp='local hard joint-travel target clamp retained',
                timeout='tick==500 local EpisodeWrapper vs strict >500 source',
                physics_engine='MJX 3.2.7 local vs Isaac Gym PhysX source (no 100% equivalence claimed)',
                safety_guards='simulation-only Category A/B gross bounds retained locally'),
            policy_contract=dict(
                kind='fresh_source_direct_gaussian_rma',
                init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
                rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
                expected_init_param_sha256=HUMANUP_M1_S1_HF5_INIT_PARAM_SHA,
                expected_init_norm_sha256=HUMANUP_M1_S1_HF5_INIT_NORM_SHA,
                normalizer_check_mode='frozen_identity_with_disposable_reference_stats',
                source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
                anchor_used=False,cp4_prior_used=False,residual_used=False,
                posture_conditioning_used=False,per_actuator_std_scaling_used=False,
                it0_actor='history',it1_19_actor='privileged'),
            phase1_design=(dict(reused_from_archive=HUMANUP_M1_S1_HF5_P1_REF_SHA,
                                reused_plan_sha256=HUMANUP_M1_S1_HF5_P1_REF_DIGEST,
                                re_executed=False)
                           if phase2_only else
                           dict(witness_lanes=list(rt.HUMANUP_M1_S1_HF5_WITNESS_LANES),
                                max_controls_per_witness=rt.HUMANUP_M1_S1_HF5_WITNESS_MAX_CTRL,
                                budget_cap_decisions=len(rt.HUMANUP_M1_S1_HF5_WITNESS_LANES)*rt.HUMANUP_M1_S1_HF5_WITNESS_MAX_CTRL,
                                budget_cap_substeps=len(rt.HUMANUP_M1_S1_HF5_WITNESS_LANES)*rt.HUMANUP_M1_S1_HF5_WITNESS_MAX_CTRL*20,
                                extra_observation_window_ms=rt.HUMANUP_M1_S1_HF5_WITNESS_EXTRA_MS,
                                replay_rule='archived F ctrl_a_raw through old terminal control (finishing control without mid-control resampling), then frozen F actor continuation')),
            phase2_design=dict(
                conditional_on=('owner_direct_phase2_admission_from_sBcC0Kvu' if phase2_only else 'phase1.screen.admit_phase2 == True'),
                num_envs=8192,n_fallen=6554,n_standing=1638,rollout_len=32,
                max_dispatched_controls=262144,max_substeps=5242880,
                horizon=500,continuous_unroll=True,run_pure_grad_check=True,
                pure_grad_mandatory_for_go=True,block_grad_on_cat_a_tech=True,
                dual_gross_reporting='both conditional (gross/non_tech_terminations) and unconditional (gross/stratum_population)',
                minibatches=rt.HUMANUP_M1_PPO_MINIBATCHES,microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES),
            prospective_decision_rules=dict(
                statuses=(['HOLD_TECHNICAL','HOLD_HARD_FAULT_DOMINATED','GO_REVIEW_HF5_PPO','HOLD_MOTION_DISCOVERY']
                          if phase2_only else
                          ['HOLD_TECHNICAL','HOLD_HF5_PHASE1_CONTINUATION','HOLD_HARD_FAULT_DOMINATED','GO_REVIEW_HF5_PPO','HOLD_MOTION_DISCOVERY']),
                criteria=dict(HUMANUP_M1_S1_HF5_CRITERIA),
                auto_promote_to_training=False),
            resource_contract=dict(
                watchdog_s=1800,max_vram_mib=11673,max_vram_pct=95,
                max_output_mib=512,max_log_mib=16,min_disk_free_gib=4,min_ram_avail_gib=1),
            optimizer_updates=0,normalizer_updates=0,
            training_code_status='HOLD',training_authorized=False,scientific_recovery=False)
    digest=rt.sha(rt.canonical(plan))
    if mode=='plan':
        need('jax' not in sys.modules and 'mujoco' not in sys.modules,'M1_S1_HF5_PLAN_ZERO_NATIVE_BREACH')
        print('IARL_HUMANUP_M1_HF5_PLAN_ZERO_NATIVE=1',flush=True)
        print('IARL_HUMANUP_M1_S1_HF5_PLAN_SHA256='+digest,flush=True)
        print('IARL_HUMANUP_M1_SCOPE='+('P1_STAGE1_HF5_FINAL_SELF_MARGIN_8192X32_DIRECT_GAUSSIAN_ZERO_OPTIMIZER'
              if hf5_self_margin else
              ('P1_STAGE1_HF5_PHASE2_DIRECT_F_ONLY_8192X32_DIRECT_GAUSSIAN_ZERO_OPTIMIZER'
               if phase2_only else
               'P1_STAGE1_HF5_F_ONLY_PHASE1_7WITNESS_PHASE2_8192X32_DIRECT_GAUSSIAN_ZERO_OPTIMIZER')),flush=True)
        return

    # 2) Check mode: verify exact digest BEFORE importing native / touching GPU!
    need(args[6 if hf5_self_margin else 5]==digest,'M1_S1_HF5_CHECK_DIGEST')
    print('IARL_HUMANUP_M1_S1_HF5_PLAN_SHA256='+digest,flush=True)
    slot_pfx=('iarl_humanup_m1_s1_hf5_final_check_' if hf5_self_margin else
              ('iarl_humanup_m1_s1_hf5_p2_check_' if phase2_only else 'iarl_humanup_m1_s1_hf5_check_'))
    slot=rt.STORAGE/(slot_pfx+digest);slot.mkdir(mode=0o700)
    rt.record(slot/'plan.json',plan);rt.write(slot/'source_contract.json',source_raw)

    status='HOLD_TECHNICAL';warn_records=[]
    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))
    try:
        t_all0=time.monotonic()
        native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
        need(rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_S1_HF5_NATIVE_DRIFT')

        # Compile Profile F (hf4_upper_support) & authenticate exact parent F raw model SHA256
        mj,m_f,raw_b_f=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,
                                  m1_stage1_hf_map=True,m1_stage1_hf_profile='hf4_upper_support')
        need(bool(raw_b_f.get('stage1_hf_map')) and bool(raw_b_f.get('guard_self_coverage_verified')),'M1_S1_HF5_F_CONTRACT')
        need(int(m_f.opt.iterations)==3 and int(m_f.opt.ls_iterations)==5 and int(m_f.opt.cone)==0
             and abs(float(m_f.opt.timestep)-tr.HUMANUP_M1_PHYSICS_DT)<1e-12,'M1_S1_HF5_F_SOLVER_ABI')
        model_f_raw=rt.canonical(raw_b_f)
        model_f_sha=rt.sha(model_f_raw)
        need(model_f_sha==HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,'M1_S1_HF5_F_MODEL_SHA_DRIFT')

        model_diff_vs_f=None;joint_range_max_delta=None
        if hf5_self_margin:
            _,m_run,raw_b_run=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,
                                         m1_stage1_hf_map=True,m1_stage1_hf_profile='hf5_self_margin')
            need(bool(raw_b_run.get('stage1_hf_map')) and bool(raw_b_run.get('guard_self_coverage_verified'))
                 and raw_b_run.get('stage1_hf_profile')=='hf5_self_margin'
                 and len(raw_b_run.get('mapped_self_pair_indices',[]))==8,'M1_S1_HF5_DERIVED_CONTRACT')
            model_run_raw=rt.canonical(raw_b_run)
            model_run_sha=rt.sha(model_run_raw)
            need(model_run_sha!=HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,'M1_S1_HF5_DERIVED_HASH_MUST_DIFFER_FROM_F')
            model_diff_vs_f=humanup_m1_compare_compiled_models_f_vs_hf5(
                m_f,m_run,raw_b_run['mapped_self_pair_indices'])
            # Verify 23/23 compiled/target/source joint ranges match
            lim_c=np.asarray(raw_b_run['limits'],dtype=np.float64)
            lim_s=np.asarray(raw_b_run['source_reward_limits'],dtype=np.float64)
            joint_range_max_delta=float(np.max(np.abs(lim_c-lim_s)))
            need(lim_c.shape==(23,2) and joint_range_max_delta<=1e-12,'M1_S1_HF5_JOINT_RANGE_DRIFT')
            print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+model_run_sha,flush=True)
            rt.write(slot/'model.json',model_run_raw)
            rt.write(slot/'parent_f_model.json',model_f_raw)
            rt.record(slot/'model_diff_vs_f.json',model_diff_vs_f)
        else:
            m_run=m_f;raw_b_run=raw_b_f;model_run_sha=model_f_sha
            print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+model_f_sha,flush=True)
            rt.write(slot/'model.json',model_f_raw)

        act_b_f,act_t_f=humanup_m1_r43_treatment(raw_b_run)
        need({k:v for k,v in act_t_f.items() if k!='effective_binding_sha256'}==
             {k:v for k,v in treatment_r5.items() if k!='effective_binding_sha256'},'M1_S1_HF5_F_TREATMENT_DRIFT')
        rt.record(slot/'control_treatment.json',act_t_f)

        # Static reset bank audit (NO-OP; exact byte-identical to R5 & HF4 & HF5 P1/P2)
        active_bank,reset_audit=tr.humanup_m1_audit_and_repair_reset_bank(
            mj,m_run,bank_r5,act_b_f,pen_gate_m=float(HUMANUP_M1_R2_GATES['contact_penetration_m']))
        need((not reset_audit['correction_applied']) and reset_audit['byte_identical_to_parent'],'M1_S1_HF5_RESET_BANK_UNMODIFIED')
        save_npz(slot,'teacher_reset_bank.npz',active_bank)
        bank_ok=(rt.sha((slot/'teacher_reset_bank.npz').read_bytes())==HUMANUP_M1_S1_HF4_REF_BANK_SHA)
        need(bank_ok,'M1_S1_HF5_BANK_FILE_SHA')

        joint_abort_vec,joint_env_manifest=rt.humanup_m1_stage1_joint_envelope(act_b_f['joints'],act_b_f['limits'])
        body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,m_run,act_b_f)
        init_params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
        norm_mean=jp.zeros((868,),jp.float32);norm_var=jp.ones((868,),jp.float32);norm_count=jp.asarray(0.,jp.float32)
        def param_digest(p):
            return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
        def norm_digest(nm,nv,nc):
            return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()+np.asarray(nc,np.float32).tobytes())
        init_param_sha=param_digest(init_params)
        init_norm_sha=norm_digest(norm_mean,norm_var,norm_count)
        need(init_param_sha==HUMANUP_M1_S1_HF5_INIT_PARAM_SHA and init_norm_sha==HUMANUP_M1_S1_HF5_INIT_NORM_SHA,
             'M1_S1_HF5_INIT_POLICY_DRIFT')

        contact_decode_strict=functools.partial(humanup_m1_world_contact,strict_lt=True)
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':act_b_f['caps']}
        keys5=humanup_m1_key_bank(jax,jp)
        gp_names=[p['name'] for p in act_b_f['primitives']]

        if phase2_only:
            # Reuse verified Phase 1 evidence from sBcC0Kvu — NEVER re-run Phase 1 or baseline!
            p1_out=p1_reused
            p1_traces_receipt=None;t_p1=0.
            run_phase2=True
        else:
            t_p1_0=time.monotonic()
            env_diag,_=rt.humanup_m1_native_environment(
                jax,jp,mjx,m_f,active_bank,act_b_f,contact_decode_strict,HUMANUP_M1_R2_GATES,
                diagnostic=True,r5=True,body_group_ids=body_group_ids,
                stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,
                stage1_hf_map=True,stage1_hf5=True,
                hf5_ground_gross_m=rt.HUMANUP_M1_S1_HF5_GROUND_GROSS_M,
                hf5_self_gross_m=rt.HUMANUP_M1_S1_HF5_SELF_GROSS_M)
            task_diag=episode(vmap(env_diag),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                tpl5_diag=jax.jit(task_diag.reset)(keys5)
            record_warnings('phase1_reset',cw)
            need(np.array_equal(np.asarray(tpl5_diag.info['m1_index']),np.arange(5)),'M1_S1_HF5_P1_TPL_IDX')
            f_tpl_diag=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5_diag)
            del tpl5_diag
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                p1_out=rt.humanup_m1_stage1_hf5_witness_check(
                    jax,jp,task_diag,f_tpl_diag,init_params,norm_mean,norm_var,act_b_f['limits'],
                    hf4_witnesses,ground_prim_names=gp_names,
                    mapped_self_pairs=raw_b_f.get('mapped_self_pairs'))
            record_warnings('phase1_witness',cw)
            t_p1=float(time.monotonic()-t_p1_0)
            p1_traces_receipt=humanup_m1_save_checkpoint(slot,'hf5_witness_traces.npz',p1_out['traces'],compressed=True)
            del task_diag,env_diag,f_tpl_diag;jax.clear_caches()
            run_phase2=bool(p1_out['screen']['admit_phase2'])

        # Phase 2 / Final: 8,192 x 32 direct-Gaussian production collector + GAE + mandatory pure grad
        p2_out=None;p2_traces_receipt=None;t_p2=0.
        if run_phase2:
            t_p2_0=time.monotonic()
            env_prod,_=rt.humanup_m1_native_environment(
                jax,jp,mjx,m_run,active_bank,act_b_f,contact_decode_strict,HUMANUP_M1_R2_GATES,
                diagnostic=False,r5=True,body_group_ids=body_group_ids,
                stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,
                stage1_hf_map=True,stage1_hf5=True,
                hf5_ground_gross_m=rt.HUMANUP_M1_S1_HF5_GROUND_GROSS_M,
                hf5_self_gross_m=rt.HUMANUP_M1_S1_HF5_SELF_GROSS_M,
                hf5_self_shadow_only=bool(hf5_self_margin))
            task_prod=episode(vmap(env_prod),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                tpl5_prod=jax.jit(task_prod.reset)(keys5)
            record_warnings('phase2_reset',cw)
            need(np.array_equal(np.asarray(tpl5_prod.info['m1_index']),np.arange(5)),'M1_S1_HF5_P2_TPL_IDX')
            f_tpl_prod=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5_prod)
            s_tpl_prod=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5_prod)
            del tpl5_prod
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                p2_out=rt.humanup_m1_stage1_hf5_pop_probe(
                    jax,jp,task_prod,f_tpl_prod,s_tpl_prod,init_params,norm_mean,norm_var,
                    gates_run,joints=act_b_f['joints'],run_pure_grad_check=True,
                    hf5_self_shadow_only=bool(hf5_self_margin),
                    limits=(act_b_f['limits'] if hf5_self_margin else None),
                    caps=(act_b_f['caps'] if hf5_self_margin else None),
                    joint_abort_vec=(joint_abort_vec if hf5_self_margin else None),
                    mapped_self_pairs=(raw_b_run.get('mapped_self_pairs') if hf5_self_margin else None))
            record_warnings('phase2_population',cw)
            t_p2=float(time.monotonic()-t_p2_0)
            p2_traces_receipt=humanup_m1_save_checkpoint(slot,'hf5_population_traces.npz',p2_out['traces'],compressed=True)
            del task_prod,env_prod,f_tpl_prod,s_tpl_prod;jax.clear_caches()

        post_param_sha=param_digest(init_params)
        post_norm_sha=norm_digest(norm_mean,norm_var,norm_count)
        frozen_ok=bool(post_param_sha==init_param_sha and post_norm_sha==init_norm_sha)
        if hf5_self_margin:
            score=humanup_m1_stage1_hf5_final_score(
                p1_out,p2_out,frozen_state_verified=frozen_ok,
                derived_model_verified=(model_run_sha!=HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA),
                model_diff_verified=bool(model_diff_vs_f and model_diff_vs_f.get('verified')),
                bank_verified=bank_ok,
                reset_audit_ok=bool((not reset_audit['correction_applied']) and reset_audit['byte_identical_to_parent']),
                anchor_p2_ref=p2_ref_ev)
        else:
            score=humanup_m1_stage1_hf5_score(
                p1_out,p2_out,frozen_state_verified=frozen_ok,
                f_model_verified=(model_f_sha==HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA),
                bank_verified=bank_ok,phase2_direct_admission=bool(phase2_only))
        status=score['status']
        total_wall=float(time.monotonic()-t_all0)
        tot_ctrls=int((0 if phase2_only else p1_out['total_decisions_executed'])+(p2_out['total_dispatched_controls'] if p2_out else 0))
        tot_subs=int((0 if phase2_only else p1_out['total_substeps_executed'])+(p2_out['total_actual_substeps'] if p2_out else 0))

        report=dict(
            schema=('IARL_HUMANUP_M1_STAGE1_HF5_FINAL_REPORT_1' if hf5_self_margin else
                    ('IARL_HUMANUP_M1_STAGE1_HF5_PHASE2_REPORT_1' if phase2_only else 'IARL_HUMANUP_M1_STAGE1_HF5_REPORT_1')),
            roadmap_stage=plan['roadmap_stage'],mode=plan['mode'],plan_sha256=digest,
            phase2_direct_admission=bool(phase2_only),
            hf5_self_margin=bool(hf5_self_margin),
            selected_profile=('hf5_self_margin' if hf5_self_margin else 'hf4_upper_support'),
            f_model_sha256=model_f_sha,
            **(dict(derived_model_sha256=model_run_sha,model_diff_vs_f=model_diff_vs_f,
                    joint_range_max_delta_rad=joint_range_max_delta,
                    prior_hf5_p2_ref=p2_ref_ev) if hf5_self_margin else {}),
            reset_geometry_audit=reset_audit,
            joint_envelope=joint_env_manifest,body_ground_partition=body_group_manifest,
            **({'prior_hf5_p1_ref':p1_ref_ev} if phase2_only else {'prior_hf4_ref':{k:v for k,v in hf4_ev.items() if k!='witness_f_metadata'}}),
            init_param_sha256=init_param_sha,post_param_sha256=post_param_sha,
            init_norm_sha256=init_norm_sha,post_norm_sha256=post_norm_sha,
            frozen_state_verified=frozen_ok,
            phase1_reused=bool(phase2_only),
            phase1_wall_s=t_p1,phase2_wall_s=t_p2,total_wall_s=total_wall,
            total_controls_executed=tot_ctrls,total_substeps_executed=tot_subs,
            phase1={k:v for k,v in p1_out.items() if k!='traces'},
            phase1_traces_receipt=p1_traces_receipt,
            phase2=({k:v for k,v in p2_out.items() if k!='traces'} if p2_out is not None else None),
            phase2_traces_receipt=p2_traces_receipt,
            decision=score,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records),warning_origins=warn_records[:64])
        rt.record(slot/'hf5_check_report.json',report)
        rep_receipt=rt.receipt(slot/'hf5_check_report.json')
        rt.record(slot/'complete.json',dict(
            status=status,reason=score['reason'],plan_sha256=digest,
            roadmap_stage=plan['roadmap_stage'],mode=plan['mode'],
            selected_profile=('hf5_self_margin' if hf5_self_margin else 'hf4_upper_support'),
            f_model_sha256=model_f_sha,
            **(dict(derived_model_sha256=model_run_sha) if hf5_self_margin else {}),
            init_param_sha256=init_param_sha,post_param_sha256=post_param_sha,
            total_controls_executed=tot_ctrls,total_substeps_executed=tot_subs,
            phase1_wall_s=t_p1,phase2_wall_s=t_p2,wall_s=total_wall,
            decision=score,
            hf5_check_report=rep_receipt,
            hf5_witness_traces=p1_traces_receipt,
            hf5_population_traces=p2_traces_receipt,
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        rt.record(slot/'complete.json',dict(
            status='HOLD_TECHNICAL',stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],plan_sha256=digest,roadmap_stage=plan['roadmap_stage'],
            optimizer_updates=0,normalizer_updates=0,
            training_authorized=False,scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


HUMANUP_M1_S1_HF5_PPO_PARENT='31e605bd4407759f130ddd2111a33ebe2164306d'
HUMANUP_M1_S1_HF5_FINAL_REF_SIZE=133574
HUMANUP_M1_S1_HF5_FINAL_REF_SHA='6c6e32d034685b749680bfa174d2e8a9a79a400ba1afd8521846a40aeab29b08'
HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST='984e3e86bbbe097f8fc9fabff6e13dca95085d71aa8abec25b61a0a93f9e5446'
HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA='52fe7736f2cf0fd84f766f15989d8e91f40794720427970a13a03e9f7ca65a75'
HUMANUP_M1_S1_HF5_FINAL_REF_PINS={
    'plan.json':'984e3e86bbbe097f8fc9fabff6e13dca95085d71aa8abec25b61a0a93f9e5446',
    'complete.json':'563626daa78eb49add80a404443620074bc5aee59120819b86526b7981a462f5',
    'model.json':'52fe7736f2cf0fd84f766f15989d8e91f40794720427970a13a03e9f7ca65a75',
    'parent_f_model.json':'6b78eea0cd4ded04255b5d2c0220eaca8eccabe2a7e082a01108f58662846864',
    'model_diff_vs_f.json':'247fcb0cb7ca13e281b6d4c835b66badd3c07551a42913e7ae64e25f17684595',
    'teacher_reset_bank.npz':'de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99',
    'source_contract.json':'7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075',
    'control_treatment.json':'502a71a07ef5c8823b4bb2ff69f682b0c245ba8f88d2a8bb0b1dc2366330285d',
    'hf5_check_report.json':'1aa7f0a4062f67cdeb6414a0e0b94959795feedab377cd623ca32323734fece0',
    'hf5_population_traces.npz':'8691ff23ac68c45145a1c81ba39e11e5af934338498ea26aa0a467784dcf3f54',
}
HUMANUP_M1_S1_HF5_FINAL_CHECK_SRC_SHAS={
    'research/active_recovery/stage_b_contact.py':'27e5faa7f8b5897e0d511339460cd1286302424274ce34a9981a85db339bdcd1',
    'research/active_recovery/terrain_runtime.py':'91508180e5dfaabe2a6ec76c5db99100abab11a1661e712cfef9c801d754b9fa',
    'research/active_recovery/terrain_recovery.py':'841d423bd5ad69478c893ccae6cb0fc6780c36001156043515ded27eafe3c89e',
    'research/active_recovery/iarl_v1_humanup_m1_admission.sh':'0700cc16b475b3a71f24c982d0029bcf8f01cd3f9c210c21ecb41e25e9dee005',
}
HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB='64092e0e2dfd7cfb594907dae0b4254fe1821f97'
HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_ARCHIVE='iarl_humanup_m1_s1_hf5_ppo_run_qrbvbQwo.tar.gz'
HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_SHA='6f4a11cb944011a8aaabdab053eb7b15250fb886c706d27ec8f8caf3257e9d10'
HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_DIGEST='d06404304b66da8f22777bb7b0a9d46b5b34b8254131b258a0b507c70deab927'
HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_HEAD='2f229b796ab711a5e796f05e857fc76f4d0e0465'
HUMANUP_M1_S1_HF5_PPO_UNROLLS=8
HUMANUP_M1_S1_HF5_PPO_CHECKPOINTS=(2,4,8)
HUMANUP_M1_S1_HF5_PPO_RESUME_CHECKPOINTS=(6,8)
HUMANUP_M1_S1_HF5_U4_RESUME_ARCHIVE='iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP.tar.gz'
HUMANUP_M1_S1_HF5_U4_RESUME_SIZE=107349232
HUMANUP_M1_S1_HF5_U4_RESUME_SHA='2031a2156e88945d8acc962b0249669568bc036831783b915490053882d6ff68'
HUMANUP_M1_S1_HF5_U4_RESUME_HEAD='25d266e3ef74a2dafbb97e20c3dedf94f01334c1'
HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST='1509485057dccb416e9b21147e2d35cb6d926ea47c695c89c9369b7bf1138082'
HUMANUP_M1_S1_HF5_U4_PARAM_SHA='50fff8bf51602d5dd92055eec0332641c85d6b5b621dff76724aa22da5bc25a5'
HUMANUP_M1_S1_HF5_U4_REJECTED_U5_COL_SHA='8d05357ef6d3e7ef6173331a1e4f776733dd86eb842dc555612f52fcf6c54990'
HUMANUP_M1_S1_HF5_U4_RESUME_PINS={
    'plan.json':'1509485057dccb416e9b21147e2d35cb6d926ea47c695c89c9369b7bf1138082',
    'complete.json':'6b43bab86955d5e5afc4747e9b09d22fe81830f653b75735da69944a526df88d',
    'training_metrics.json':'8d346ba985b6085490ffd5ce17418a8e6c62d57de1dddc7185c8418a3e7b5a45',
    'cp_u4_receipt.json':'270963caef4c951858b59a4375d81380713a6d889ac66678b6a24efa50a46065',
    'cp_u4_0128_1048576.npz':'27c25df004eec582219987bfb76b373c2d876ff8564a0841eb489309f9d67c57',
    'cp_u4_0128_1048576_collector.npz':'90af6a6bedbbbf483f576ed072919ec7dbcd98e86f0d0eea4d44e8b675460486',
    'model.json':'52fe7736f2cf0fd84f766f15989d8e91f40794720427970a13a03e9f7ca65a75',
    'parent_f_model.json':'6b78eea0cd4ded04255b5d2c0220eaca8eccabe2a7e082a01108f58662846864',
    'model_diff_vs_f.json':'247fcb0cb7ca13e281b6d4c835b66badd3c07551a42913e7ae64e25f17684595',
    'teacher_reset_bank.npz':'de2aa9ac0b8b6978384ae9eefdfbb65bb1c67c70fae9824241ad830533bf0c99',
    'source_contract.json':'7c04ca73c8ea5fd3e60df5041a9cfe25e2e359512bed4d3efb309a4a876d6075',
    'control_treatment.json':'502a71a07ef5c8823b4bb2ff69f682b0c245ba8f88d2a8bb0b1dc2366330285d',
    'collector_state_resume.npz':'8d05357ef6d3e7ef6173331a1e4f776733dd86eb842dc555612f52fcf6c54990',
}
HUMANUP_M1_S1_HF5_U4_HIST_SRC_SHAS={
    'research/active_recovery/stage_b_contact.py':'254fde5deb3bfea54a338f66187405651e42ceed9b7f6cfc50b20bf943f26298',
    'research/active_recovery/terrain_runtime.py':'ced69a4237d6f799bf3d2ed4feaf29093f8bc24edcd09161901af3073a6b0b58',
    'research/active_recovery/terrain_recovery.py':'841d423bd5ad69478c893ccae6cb0fc6780c36001156043515ded27eafe3c89e',
    'research/active_recovery/iarl_v1_humanup_m1_admission.sh':'f0f8286fa454a6757a5f85297f23eec31a796c1441d27cc757df55a467e36d78',
}
HUMANUP_M1_S1_HF5_U4_COL_EXPECTED_KEYS=frozenset({
    'bilat_dwell','control_counter','ctrl','episode_steps','episode_ticks','m1_chatter_run',
    'm1_clipped','m1_history','m1_index','m1_last_force','m1_last_height','m1_last_qd',
    'm1_last_torque','m1_raw','m1_tick','norm_count','norm_mean','norm_var','opt_key',
    'qpos','qvel','reg_scale','rng_key','term_heights','time',
    'm1_hf5_jnt__c_active_row','m1_hf5_jnt__c_exc_hi_max','m1_hf5_jnt__c_exc_lo_max',
    'm1_hf5_jnt__c_hard_hit','m1_hf5_jnt__c_inward','m1_hf5_jnt__c_outward',
    'm1_hf5_jnt__c_restoring','m1_hf5_jnt__c_soft_hit','m1_hf5_jnt__c_strict_hit',
    'm1_hf5_jnt__c_strict_subs','m1_hf5_jnt__c_wrong_sign','m1_hf5_jnt__ep_jlim_f',
    'm1_hf5_jnt__ep_other_cf','m1_hf5_jnt__ep_qacc','m1_hf5_jnt__ep_qfrc_c',
    'm1_hf5_jnt__ep_returned_env','m1_hf5_jnt__ep_seen_strict',
    'm1_hf5_ms__c_active_any','m1_hf5_ms__c_app_gt6_subs','m1_hf5_ms__c_cert_app_any',
    'm1_hf5_ms__c_cert_sep_any','m1_hf5_ms__c_dist_err_max','m1_hf5_ms__c_gt3_subs',
    'm1_hf5_ms__c_gt6_subs','m1_hf5_ms__c_loaded_any','m1_hf5_ms__c_norm_max',
    'm1_hf5_ms__c_peak_depth','m1_hf5_ms__c_pos_act_subs','m1_hf5_ms__c_pos_brk_subs',
    'm1_hf5_ms__c_rsum_ratio_max','m1_hf5_ms__c_sep_gt6_subs','m1_hf5_ms__ep_analytic',
    'm1_hf5_ms__ep_any_sev25','m1_hf5_ms__ep_dist','m1_hf5_ms__ep_gt6_consec',
    'm1_hf5_ms__ep_gt6_max_consec','m1_hf5_ms__ep_im','m1_hf5_ms__ep_normal',
    'm1_hf5_ms__ep_rel_vn','m1_hf5_ms__ep_res3_consec','m1_hf5_ms__ep_resolved_3mm',
    'm1_hf5_ms__ep_returned_6mm','m1_hf5_ms__ep_seen_gt6','m1_hf5_ms__ev_closed_c',
    'm1_hf5_ms__ev_cur_dur','m1_hf5_ms__ev_cur_peak','m1_hf5_ms__ev_near_rsum_open',
    'm1_hf5_ms__ev_open','m1_hf5_ms__ev_open_sev25','m1_hf5_ms__ev_opened_c',
    'm1_hf5_ms__ev_res3_consec','m1_hf5_ms__ev_sev25_closed_c','m1_hf5_ms__ev_sev25_opened_c'})
HUMANUP_M1_S1_HF5_PPO_MONITOR_CRITERIA=dict(
    self_near_rsum_ratio=0.85,
    self_near_rsum_min_lanes=20,
    self_near_rsum_worsen_mult=1.5,
    self_adv_sev25_minus_clean_min=0.25,
    self_e_lift_sev25_frac_min=0.50,
    self_e_lift_min_lanes=5,
    self_consec_worsening_rollouts=2,
    pop_gross_rate_max=0.50,
    pop_collapse_survive_rate_max=0.10,
    pop_consec_rollouts=2,
    direct_gaussian_logp_max_abs_err=1e-4,
    direct_gaussian_ratio_max_abs_err=1e-4,
    direct_gaussian_kl_same_max_abs_err=1e-4,
    direct_gaussian_entropy_max_abs_err=1e-4,
    pure_grad_loss_parity_max_abs_err=1e-4,
)


def humanup_m1_s1_hf5_final_ref(path,expected_parent_f_model_sha,expected_source_sha):
    """Authenticate exact HF5 final check archive (65OqyM9f) safely & verify raw NPZ counts
    and pinned historical check-HEAD source via git show. Preserves GO_REVIEW_HF5_PPO &
    training_authorized=False immutably (NEVER relabels or re-runs check).
    """
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==HUMANUP_M1_S1_HF5_FINAL_REF_SIZE,'M1_S1_HF5_FIN_FILE')
    raw=path.read_bytes();need(rt.sha(raw)==HUMANUP_M1_S1_HF5_FINAL_REF_SHA,'M1_S1_HF5_FIN_HASH')
    prefix='iarl_humanup_m1_s1_hf5_final_check_'+HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST
    logs='iarl_humanup_m1_s1_hf5_final_check_65OqyM9f'
    dirs={prefix,logs}
    files={};seen=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk()
                 and not member.ischr() and not member.isblk() and not member.isfifo(),'M1_S1_HF5_FIN_UNSAFE')
            if member.isdir():
                need(member.name in dirs and member.name not in seen,'M1_S1_HF5_FIN_DIR');seen.add(member.name);continue
            need(member.isfile() and member.name not in files and member.size<64*1024**2,'M1_S1_HF5_FIN_MEMBER')
            files[member.name]=tf.extractfile(member).read()
    need(seen==dirs and len(files)==14,'M1_S1_HF5_FIN_COUNT')
    for k,exp in HUMANUP_M1_S1_HF5_FINAL_REF_PINS.items():
        full=prefix+'/'+k
        need(full in files and rt.sha(files[full])==exp,'M1_S1_HF5_FIN_PIN:'+k)
    need(files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_S1_HF5_PPO_PARENT,'M1_S1_HF5_FIN_HEAD')
    need(files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=check','DIGEST='+HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST],'M1_S1_HF5_FIN_STATUS')
    plan=json.loads(files[prefix+'/plan.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    report=json.loads(files[prefix+'/hf5_check_report.json'])
    model_diff=json.loads(files[prefix+'/model_diff_vs_f.json'])
    need(rt.sha(rt.canonical(plan))==HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST
         and plan['schema']=='IARL_HUMANUP_M1_STAGE1_HF5_FINAL_CHECK_1'
         and plan['source']==HUMANUP_M1_S1_HF5_PPO_PARENT
         and plan['selected_profile']=='hf5_self_margin'
         and plan['hf5_self_shadow_only'] is True
         and complete['status']=='GO_REVIEW_HF5_PPO'
         and complete['plan_sha256']==HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST
         and complete['training_authorized'] is False
         and complete['scientific_recovery'] is False
         and int(complete['optimizer_updates'])==0 and int(complete['normalizer_updates'])==0
         and report['derived_model_sha256']==HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA
         and report['f_model_sha256']==expected_parent_f_model_sha
         and report['init_param_sha256']==HUMANUP_M1_S1_HF5_INIT_PARAM_SHA
         and report['init_norm_sha256']==HUMANUP_M1_S1_HF5_INIT_NORM_SHA
         and report['frozen_state_verified'] is True
         and model_diff.get('verified') is True
         and rt.sha(files[prefix+'/parent_f_model.json'])==expected_parent_f_model_sha
         and rt.sha(files[prefix+'/source_contract.json'])==expected_source_sha,'M1_S1_HF5_FIN_CONTRACT')
    # Verify historical check-HEAD source blobs directly via git show (NEVER confused with current prospective HEAD)
    hist_src_verified={}
    for rel,exp_sha in HUMANUP_M1_S1_HF5_FINAL_CHECK_SRC_SHAS.items():
        blob_bytes=subprocess.check_output(['git','show',f'{HUMANUP_M1_S1_HF5_PPO_PARENT}:{rel}'],cwd=rt.ROOT,timeout=30)
        got=rt.sha(blob_bytes)
        need(got==exp_sha,'M1_S1_HF5_FIN_HIST_SRC:'+rel)
        hist_src_verified[rel]=got
    with np.load(io.BytesIO(files[prefix+'/teacher_reset_bank.npz']),allow_pickle=False) as zb:
        for k in ('qpos','qvel','ctrl'):
            need(k in zb.files and bool(np.isfinite(zb[k]).all()),'M1_S1_HF5_FIN_BANK_FINITE:'+k)
    with np.load(io.BytesIO(files[prefix+'/hf5_population_traces.npz']),allow_pickle=False) as zt:
        for k in zt.files:
            arr=zt[k]
            if np.issubdtype(arr.dtype,np.number):
                need(bool(np.isfinite(arr).all()),'M1_S1_HF5_FIN_TRACE_FINITE:'+k)
        r_all=zt['ep1_reason_all']
        need(r_all.shape==(8192,),'M1_S1_HF5_FIN_TRACE_SHAPE')
        f_r=r_all[:6554];s_r=r_all[6554:]
        f_cnts={int(c):int(np.sum(f_r==c)) for c in range(8)}
        s_cnts={int(c):int(np.sum(s_r==c)) for c in range(8)}
        f_m_d3=int(np.sum(zt['ep1_m_dwell_all'][:6554]>=3))
        f_e_d3=int(np.sum(zt['ep1_e_dwell_all'][:6554]>=3))
    need(f_cnts=={0:6158,1:0,2:165,3:0,4:231,5:0,6:0,7:0}
         and s_cnts=={0:1149,1:191,2:1,3:0,4:297,5:0,6:0,7:0}
         and f_m_d3==1159 and f_e_d3==218,'M1_S1_HF5_FIN_RAW_COUNTS')
    return dict(
        archive=pin(raw),source=HUMANUP_M1_S1_HF5_PPO_PARENT,
        plan_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST,
        historical_status='GO_REVIEW_HF5_PPO',
        historical_training_authorized=False,
        historical_scientific_recovery=False,
        derived_model_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
        parent_f_model_sha256=expected_parent_f_model_sha,
        model_diff_vs_f_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['model_diff_vs_f.json'],
        bank_file_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['teacher_reset_bank.npz'],
        source_contract_sha256=expected_source_sha,
        control_treatment_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['control_treatment.json'],
        report_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['hf5_check_report.json'],
        traces_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['hf5_population_traces.npz'],
        complete_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['complete.json'],
        init_param_sha256=HUMANUP_M1_S1_HF5_INIT_PARAM_SHA,
        init_norm_sha256=HUMANUP_M1_S1_HF5_INIT_NORM_SHA,
        historical_source_verified_via_git_show=hist_src_verified,
        raw_verified_counts=dict(fallen_ep1_reason=f_cnts,standing_ep1_reason=s_cnts,
            fallen_m_dwell3=f_m_d3,fallen_e_dwell3=f_e_d3))


def humanup_m1_s1_hf5_u4_resume_ref(path,expected_model_sha,expected_parent_f_sha,expected_source_sha,*,load_arrays=False):
    """Safely authenticate exact parent HF5 PPO archive (hQEaoBCP) and its paired U4 checkpoint
    (cp_u4_0128_1048576.npz + cp_u4_0128_1048576_collector.npz) for U5..U8 continuation.
    NEVER loads rejected U5 collector_state_resume.npz (8d05357e...); rejects symlinks, traversal,
    duplicate paths, unknown NPZ keys, and mismatched pairs; verifies historical HEAD 25d266e3...
    sources via git show.
    """
    path=Path(path)
    need(path.is_file() and not path.is_symlink()
         and path.stat().st_size==HUMANUP_M1_S1_HF5_U4_RESUME_SIZE
         and path.stat().st_size<=256*1024**2,'M1_S1_HF5_U4_FILE')
    raw=path.read_bytes()
    need(rt.sha(raw)==HUMANUP_M1_S1_HF5_U4_RESUME_SHA,'M1_S1_HF5_U4_HASH')
    prefix='iarl_humanup_m1_s1_hf5_ppo_run_'+HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST
    logs='iarl_humanup_m1_s1_hf5_ppo_run_hQEaoBCP'
    dirs={prefix,logs}
    files={};seen_dirs=set()
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for member in tf:
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and not member.issym() and not member.islnk()
                 and not member.ischr() and not member.isblk() and not member.isfifo(),'M1_S1_HF5_U4_UNSAFE')
            if member.isdir():
                need(member.name in dirs and member.name not in seen_dirs,'M1_S1_HF5_U4_DIR')
                seen_dirs.add(member.name);continue
            need(member.isfile() and member.name not in files and member.size<=64*1024**2,'M1_S1_HF5_U4_MEMBER')
            files[member.name]=tf.extractfile(member).read()
    need(seen_dirs==dirs and len(files)==20,'M1_S1_HF5_U4_COUNT')
    for k,exp in HUMANUP_M1_S1_HF5_U4_RESUME_PINS.items():
        full=prefix+'/'+k
        need(full in files and rt.sha(files[full])==exp,'M1_S1_HF5_U4_PIN:'+k)
    need(files[logs+'/source_head.txt'].decode().strip()==HUMANUP_M1_S1_HF5_U4_RESUME_HEAD,'M1_S1_HF5_U4_HEAD')
    need(files[logs+'/status.txt'].decode().splitlines()==['EXIT_CODE=0','MODE=run','DIGEST='+HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST],'M1_S1_HF5_U4_STATUS')
    plan=json.loads(files[prefix+'/plan.json'])
    complete=json.loads(files[prefix+'/complete.json'])
    metrics=json.loads(files[prefix+'/training_metrics.json'])
    cp4_rec=json.loads(files[prefix+'/cp_u4_receipt.json'])
    need(rt.sha(rt.canonical(plan))==HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST
         and plan['schema']=='IARL_HUMANUP_M1_STAGE1_HF5_PPO_RUN_1'
         and plan['source']==HUMANUP_M1_S1_HF5_U4_RESUME_HEAD
         and complete['status']=='HOLD_PPO_TECHNICAL'
         and complete['plan_sha256']==HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST
         and int(complete['completed_unrolls'])==4 and int(complete['collected_unrolls'])==5
         and int(complete['committed_ppo_updates'])==80 and int(complete['committed_history_updates'])==20
         and int(complete['rma_counter'])==5
         and int(complete['committed_ppo_trained_rows'])==1048576
         and int(complete['physical_dispatched_controls'])==1310720
         and int(complete['physical_actual_substeps'])==26193094
         and cp4_rec['checkpoint']=='U4' and int(cp4_rec['unroll'])==4
         and int(cp4_rec['control_counter'])==128 and int(cp4_rec['transitions'])==1048576
         and int(cp4_rec['ppo_updates'])==80 and int(cp4_rec['history_updates'])==20
         and int(cp4_rec['rma_counter'])==5 and int(cp4_rec['normalizer_updates'])==129
         and float(cp4_rec['normalizer_count'])==1056769.0
         and cp4_rec['param_sha256']==HUMANUP_M1_S1_HF5_U4_PARAM_SHA
         and cp4_rec['file']=='cp_u4_0128_1048576.npz'
         and cp4_rec['collector_file']=='cp_u4_0128_1048576_collector.npz'
         and cp4_rec['receipt']['sha256']==HUMANUP_M1_S1_HF5_U4_RESUME_PINS['cp_u4_0128_1048576.npz']
         and cp4_rec['collector_receipt']['sha256']==HUMANUP_M1_S1_HF5_U4_RESUME_PINS['cp_u4_0128_1048576_collector.npz']
         and cp4_rec['collector_receipt']['sha256']!=HUMANUP_M1_S1_HF5_U4_REJECTED_U5_COL_SHA
         and rt.sha(files[prefix+'/model.json'])==expected_model_sha
         and rt.sha(files[prefix+'/parent_f_model.json'])==expected_parent_f_sha
         and rt.sha(files[prefix+'/source_contract.json'])==expected_source_sha,'M1_S1_HF5_U4_CONTRACT')
    # Verify historical parent HEAD 25d266e3... source blobs directly via git show
    hist_src={}
    for rel,exp_sha in HUMANUP_M1_S1_HF5_U4_HIST_SRC_SHAS.items():
        got=rt.sha(subprocess.check_output(['git','show',f'{HUMANUP_M1_S1_HF5_U4_RESUME_HEAD}:{rel}'],cwd=rt.ROOT,timeout=30))
        need(got==exp_sha,'M1_S1_HF5_U4_HIST_SRC:'+rel)
        hist_src[rel]=got
    # Validate U4 paired NPZs (exact key sets, finiteness, counters, and cross-file array_equal parity!)
    lrn_bytes=files[prefix+'/cp_u4_0128_1048576.npz']
    col_bytes=files[prefix+'/cp_u4_0128_1048576_collector.npz']
    with np.load(io.BytesIO(lrn_bytes),allow_pickle=False) as zl:
        need(len(zl.files)==104,'M1_S1_HF5_U4_LRN_KEY_COUNT')
        lrn_arr={k:zl[k].copy() for k in zl.files}
    with np.load(io.BytesIO(col_bytes),allow_pickle=False) as zc:
        need(set(zc.files)==HUMANUP_M1_S1_HF5_U4_COL_EXPECTED_KEYS,'M1_S1_HF5_U4_COL_KEYS')
        col_arr={k:zc[k].copy() for k in zc.files}
    for name_t,d_arr in (('LRN',lrn_arr),('COL',col_arr)):
        for k,a in d_arr.items():
            if np.issubdtype(a.dtype,np.number):
                need(bool(np.isfinite(a).all()),f'M1_S1_HF5_U4_{name_t}_FINITE:{k}')
    need(int(lrn_arr['unroll'])==4 and int(lrn_arr['control_counter'])==128
         and int(lrn_arr['ppo_updates'])==80 and int(lrn_arr['hist_updates'])==20
         and int(lrn_arr['rma_counter'])==5 and int(lrn_arr['norm_updates'])==129
         and float(lrn_arr['norm_count'])==1056769.0
         and int(lrn_arr['ppo_opt__step'])==80 and int(lrn_arr['hist_opt__step'])==20,'M1_S1_HF5_U4_COUNTERS')
    for pk in ('norm_mean','norm_var','norm_count','reg_scale','term_heights','control_counter','rng_key','opt_key'):
        need(np.array_equal(lrn_arr[pk],col_arr[pk]),'M1_S1_HF5_U4_PAIR_PARITY:'+pk)
    need(col_arr['qpos'].shape==(8192,30) and col_arr['qvel'].shape==(8192,29)
         and col_arr['ctrl'].shape==(8192,23) and col_arr['m1_history'].shape==(8192,10,74)
         and col_arr['m1_index'].shape==(8192,) and col_arr['m1_tick'].shape==(8192,)
         and np.array_equal(col_arr['episode_steps'],col_arr['m1_tick'])
         and np.array_equal(col_arr['episode_ticks'],col_arr['m1_tick']),'M1_S1_HF5_U4_COL_SHAPES')
    # Extract ONLY valid U1..U4 summaries for prospective consecutive monitor (discard rejected U5!)
    u1_u4_hist=[u for u in metrics.get('unrolls',[]) if 1<=int(u.get('unroll',0))<=4]
    need(len(u1_u4_hist)==4 and all(not bool(u.get('technical_fault',True)) for u in u1_u4_hist),'M1_S1_HF5_U4_HIST_U1_U4')
    ev=dict(
        archive=pin(raw),source=HUMANUP_M1_S1_HF5_U4_RESUME_HEAD,
        plan_sha256=HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST,
        complete_sha256=HUMANUP_M1_S1_HF5_U4_RESUME_PINS['complete.json'],
        training_metrics_sha256=HUMANUP_M1_S1_HF5_U4_RESUME_PINS['training_metrics.json'],
        cp_u4_receipt_sha256=HUMANUP_M1_S1_HF5_U4_RESUME_PINS['cp_u4_receipt.json'],
        cp_u4_learner=dict(file='cp_u4_0128_1048576.npz',bytes=len(lrn_bytes),
                           sha256=HUMANUP_M1_S1_HF5_U4_RESUME_PINS['cp_u4_0128_1048576.npz']),
        cp_u4_collector=dict(file='cp_u4_0128_1048576_collector.npz',bytes=len(col_bytes),
                             sha256=HUMANUP_M1_S1_HF5_U4_RESUME_PINS['cp_u4_0128_1048576_collector.npz']),
        rejected_u5_collector_excluded_sha256=HUMANUP_M1_S1_HF5_U4_REJECTED_U5_COL_SHA,
        u4_param_sha256=HUMANUP_M1_S1_HF5_U4_PARAM_SHA,
        u4_state=dict(
            unroll=4,control_counter=128,committed_ppo_rows=1048576,
            ppo_updates=80,history_updates=20,rma_counter=5,
            normalizer_updates=129,normalizer_count=1056769.0,
            reg_scale=float(lrn_arr['reg_scale']),
            ppo_lr=float(lrn_arr['ppo_opt__lr']),hist_lr=float(lrn_arr['hist_opt__lr']),
            standing_lanes_at_u4=int(np.sum(col_arr['m1_index']==4))),
        parent_accounting=dict(
            historical_status='HOLD_PPO_TECHNICAL',
            parent_collected_unrolls=5,parent_completed_unrolls=4,
            parent_committed_ppo_trained_rows=1048576,parent_discarded_u5_rows=262144,
            parent_physical_dispatched_controls=1310720,parent_physical_actual_substeps=26193094,
            parent_ppo_updates=80,parent_history_updates=20,parent_rma_counter=5,
            parent_normalizer_updates=129),
        historical_source_verified_via_git_show=hist_src)
    if load_arrays:
        return ev,lrn_arr,col_arr,u1_u4_hist
    return ev


# Reviewed U8 is the immutable entry point of the longer Stage I campaign.
HUMANUP_M1_S1_HF5_EXTEND_U8_SHA='1fc640d638366e6f86387812b79b7409f09630ae6e57074951e1439fcdf624af'
HUMANUP_M1_S1_HF5_EXTEND_U8_PLAN='486081a52f4b4de51145383ff2569157fe659b56e42a80fde35ab7541dde42e4'
HUMANUP_M1_S1_HF5_EXTEND_U8_HEAD='258c1e029abb987c73ff2ff8d45ae808496780eb'
HUMANUP_M1_S1_HF5_EXTEND_ENDS=(8,16,32,48,64,80,96,112,128)
HUMANUP_M1_S1_HF5_EXTEND_SCHEMA='IARL_HUMANUP_M1_STAGE1_HF5_PPO_EXTEND_1'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_ARCHIVE='iarl_humanup_m1_s1_hf5_ppo_resume_PcqciTM0.tar.gz'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_BYTES=32113612
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_SHA='0cc620366be96d231d90e1cf2652409f13fbd0a7935f7de01e2e78ac9fd9d781'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_DIGEST='871633cb35ba755124f1a8c4de4b3e70130475131213b897b96fee1b262bf190'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_HEAD='c4deb0d74bdb1f66ef6c316651e201839bf25af8'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_WITNESS_SHA='9d8502af80572ec7adc6bf9250f657c78c5cda72cca1e4dda88b9cccbe96550d'
# Owner-reviewed HOLD committed U10 prefix (YuoSD5sn; U9+U10 committed, U11 rejected pre-SGD on approaching floor residual).
HUMANUP_M1_S1_HF5_EXTEND_U10_ARCHIVE='iarl_humanup_m1_s1_hf5_ppo_resume_YuoSD5sn.tar.gz'
HUMANUP_M1_S1_HF5_EXTEND_U10_BYTES=73252697
HUMANUP_M1_S1_HF5_EXTEND_U10_SHA='b6135fafc0689d28553e5c63b0801fe7e237fe11bfade93fd069b11460e2872f'
HUMANUP_M1_S1_HF5_EXTEND_U10_PLAN='01ca48328d96e9d5c3531289a37d486c1658c8750592649d7e3c8f8afed516dc'
HUMANUP_M1_S1_HF5_EXTEND_U10_HEAD='4f62e4ca427916e0d7411c327f83645388864b7b'
HUMANUP_M1_S1_HF5_EXTEND_U10_COMPLETE_SHA='7264a8b66e39d6784d6880a4ecfddb1e5af4e22c6f926e53fa79ed4ba8e3460e'
HUMANUP_M1_S1_HF5_EXTEND_U10_METRICS_SHA='7208a8664c7790e5d1886df40dbbcf0037f2ea5277588d7b0ebbf0dcd492db5f'
HUMANUP_M1_S1_HF5_EXTEND_U10_REPORT_SHA='e005b8bd385ab208fe496ee45815c0b12da3dd7f9c676b0b618586de52158c53'
HUMANUP_M1_S1_HF5_EXTEND_U10_WITNESS_SHA='05c8ea238c84d2a60a1139ffd030555cde78c07e3405b4f0c0901765304d4cd6'
HUMANUP_M1_S1_HF5_EXTEND_U10_PAIR_RECEIPT_SHA='c30070cf6d83b728b0d00ecc8725fc4bbf2c889b1d33a3ae9503341ea7c6580c'
HUMANUP_M1_S1_HF5_EXTEND_U10_LRN_SHA='0e09e6e32c2b295f41f2e9f823a527a191bc811e4a1290f4bc3f8881f911fe53'
HUMANUP_M1_S1_HF5_EXTEND_U10_COL_SHA='d72be25a1e2c592b0579e78729f290f6ce83cb022b70675d88940339762c51b2'
HUMANUP_M1_S1_HF5_EXTEND_U10_PARAM_SHA='091a613c8630a9b01a99700a74422230f4667181543ee03b00d6d397c05a8d94'
HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA='bc9f143085cbe2797697c5c00dab981e9bfa352dabe0ddc71baad7f8fcff9113'
# Second rejected U11 attempt (MRmHJiJi; U11 rejected pre-SGD on mapped_self FP32 cancellation; immutable outside lineage).
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_ARCHIVE='iarl_humanup_m1_s1_hf5_ppo_resume_MRmHJiJi.tar.gz'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_BYTES=32112986
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_SHA='31263a7160d8f4b0b039b35ddea96986a29baaa789d242c8cd9f268cac133970'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_DIGEST='f61c6a9b94090119526b222242a5b3553d781b7261e01f67cc14011e93db4422'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_HEAD='bbba471d673a9cdfda885b2f9fcb40462ae2ab33'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_WITNESS_SHA='6c139d90a027dceb3dd5134871d5d7237a629529adc1a2c76bf07620591d4fee'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_COL_SHA='3f9c2f0fd54ce4d5fe5b70dbe94e968fb68da64c067e946c9b900668e535f4ca'
# Owner-reviewed U24 scheduled-CP HOLD resume from U26 GPU OOM (pDHAkcvk; parent U16 LuaXrFXs; U25 non-durable & U26 incomplete excluded).
HUMANUP_M1_S1_HF5_EXTEND_U16_SHA='0871f679db482770ea414b01bef142c87958d1d749f16263080916e06883b15d'
HUMANUP_M1_S1_HF5_EXTEND_U16_PLAN='83bbc2cf2c085d4c587772c9ffa8b9d3daa29f494a76b472bd7947134a81ad36'
HUMANUP_M1_S1_HF5_EXTEND_U24_ARCHIVE='iarl_humanup_m1_s1_hf5_ppo_resume_pDHAkcvk.tar.gz'
HUMANUP_M1_S1_HF5_EXTEND_U24_BYTES=40877085
HUMANUP_M1_S1_HF5_EXTEND_U24_SHA='72f963048942d3b6a2c6379b59ea53733ddf09e56ef1fe94cc71f96cb74167de'
HUMANUP_M1_S1_HF5_EXTEND_U24_PLAN='de55c6140a85051f46b4e5b82c92cffdb9d476f1fc4587a773bcdd49b16fc9a9'
HUMANUP_M1_S1_HF5_EXTEND_U24_HEAD='97d0856b77812f51c345d1216d1b3b7b6c7448d9'
HUMANUP_M1_S1_HF5_EXTEND_U24_COMPLETE_SHA='6da08fa2d491dfce742adb10b7329c91acd6389d2dbe5f96d2d8ba0090c3b859'
HUMANUP_M1_S1_HF5_EXTEND_U24_METRICS_SHA='ecec3308919a5d15e2bf43382704dc26245b9cdab6726440db2ac78a07726e9c'
HUMANUP_M1_S1_HF5_EXTEND_U24_CP_RECEIPT_SHA='68c1616dc43b17e909de446e4e9d08656410fb5ba939306ab5988ede69e90b07'
HUMANUP_M1_S1_HF5_EXTEND_U24_LRN_SHA='8ee86f2f104c7ae110525b9dff2b0b03188c4ea5e93b9983e72ff3b652191f33'
HUMANUP_M1_S1_HF5_EXTEND_U24_COL_SHA='7c3f4270d67e6ec3d68824618ba47a3932642ee6ff6bdc36ab248067cbc99fcb'
HUMANUP_M1_S1_HF5_EXTEND_U24_PARAM_SHA='be5662bd2efc0cca78f9307126e98ff1f9145b1f74b420ee05e800504b9fcaca'
HUMANUP_M1_S1_HF5_EXTEND_U24_LOST_U25_PARAM_SHA='7c496a352d9d3241f0b01d5c8fd416176d71056be5437501762a86d934e2d032'
HUMANUP_M1_S1_HF5_EXTEND_U24_RUNTIME_LOG_SHA='1032fb591cfe39ee44e4793a7649cfd7c192795f415e3a9c07a7567fe754646c'
HUMANUP_M1_S1_HF5_EXTEND_ALLOC_FRAC='0.85'
HUMANUP_M1_S1_HF5_EXTEND_ALLOC_RESERVE_MIB=256
HUMANUP_M1_S1_HF5_EXTEND_CONFLICT_ENVS=('JAX_CUDA_CLIENT_MEM_FRACTION','JAX_MEM_FRACTION','TF_FORCE_GPU_ALLOW_GROWTH','TF_GPU_ALLOCATOR')
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_ARCHIVE='iarl_humanup_m1_s1_hf5_ppo_resume_xAGnqRBg.tar.gz'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_BYTES=12848
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_SHA='6eab609f564901aa1328f2187c5aad11b3205967b1ac612d1bf573c604ec42bb'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_DIGEST='223fe51a199f1ffaf25c631e8edbd772bf16085a925406cf5c6d31666d1bf7b4'
HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_HEAD='29285c7959c715f1f29b554e91761f2bc3a0f0cc'


def humanup_m1_hf5_allocator_env_check(env=None):
    """Verify HF5 extend-only JAX 0.4.35 GPU allocator env contract BEFORE native import."""
    e=(os.environ if env is None else env)
    errs=[]
    if e.get('XLA_PYTHON_CLIENT_PREALLOCATE')!='true':errs.append('preallocate_not_true')
    if e.get('XLA_PYTHON_CLIENT_MEM_FRACTION')!=HUMANUP_M1_S1_HF5_EXTEND_ALLOC_FRAC:errs.append('mem_fraction_mismatch')
    if e.get('XLA_PYTHON_CLIENT_ALLOCATOR')!='default':errs.append('allocator_not_default')
    for k in HUMANUP_M1_S1_HF5_EXTEND_CONFLICT_ENVS:
        if e.get(k):errs.append(f'conflicting_alias:{k}')
    xf=e.get('XLA_FLAGS','')
    for bad_tok in ('xla_gpu_memory_limit','xla_gpu_allocator','preallocate','mem_fraction'):
        if bad_tok in xf.lower():errs.append(f'conflicting_xla_flag:{bad_tok}')
    return (len(errs)==0),errs


def humanup_m1_hf5_historical_bootstrap_verify(root,expected_boot_sha,*,env=None,timeout_s=60):
    """Verify historical ssrpc_bootstrap_identity() in a pure-host child subprocess using
    historical env projection (PREALLOCATE=false; extend allocator vars stripped) WITHOUT
    mutating the active parent process environment or importing JAX/MuJoCo.
    Returns a separate, honest receipt recording both historical bootstrap SHA and active
    process allocator env."""
    e=dict(os.environ if env is None else env)
    alloc_ok,alloc_errs=humanup_m1_hf5_allocator_env_check(e)
    need(alloc_ok,'M1_HF5_EXTEND_ALLOCATOR_ENV:'+','.join(alloc_errs))
    proj_env=dict(e)
    proj_env['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    stripped=[]
    for k in ('XLA_PYTHON_CLIENT_MEM_FRACTION','XLA_PYTHON_CLIENT_ALLOCATOR',*HUMANUP_M1_S1_HF5_EXTEND_CONFLICT_ENVS):
        if k in proj_env:
            proj_env.pop(k,None)
            stripped.append(k)
    root_p=Path(root).resolve()
    code=(
        'import sys\n'
        'from pathlib import Path\n'
        'root=Path(sys.argv[1]).resolve()\n'
        'if str(root) not in sys.path:sys.path.insert(0,str(root))\n'
        'from m463_push_ppo_train import ssrpc_bootstrap_identity\n'
        'boot=ssrpc_bootstrap_identity(root)\n'
        'if any(m in sys.modules for m in ("jax","jaxlib","mujoco")):\n'
        '    raise RuntimeError("M1_HF5_BOOT_VERIFIER_NATIVE_LEAK")\n'
        'print("IARL_HF5_HIST_BOOT_SHA="+str(boot),flush=True)\n'
    )
    res=subprocess.run([sys.executable,'-c',code,str(root_p)],env=proj_env,cwd=str(root_p),
                       capture_output=True,text=True,timeout=int(timeout_s))
    if res.returncode!=0:
        detail=(res.stderr.strip() or res.stdout.strip())[-300:]
        need(False,'M1_HF5_HISTORICAL_BOOTSTRAP_SUBPROCESS:'+detail)
    found=[ln.split('=',1)[1].strip() for ln in res.stdout.splitlines() if ln.startswith('IARL_HF5_HIST_BOOT_SHA=')]
    need(len(found)==1 and len(found[0])==64,'M1_HF5_HISTORICAL_BOOTSTRAP_OUTPUT')
    boot=found[0]
    need(boot==str(expected_boot_sha),'M1_HF5_HISTORICAL_BOOTSTRAP_DRIFT')
    return dict(
        historical_bootstrap_sha256=boot,
        expected_historical_bootstrap_sha256=str(expected_boot_sha),
        verified_via='HOST_SUBPROCESS_HISTORICAL_ENV_PROJECTION',
        historical_projection_env_override=dict(
            XLA_PYTHON_CLIENT_PREALLOCATE='false',
            stripped_extend_vars=sorted(stripped)),
        active_process_allocator_env=dict(
            XLA_PYTHON_CLIENT_PREALLOCATE=e.get('XLA_PYTHON_CLIENT_PREALLOCATE'),
            XLA_PYTHON_CLIENT_MEM_FRACTION=e.get('XLA_PYTHON_CLIENT_MEM_FRACTION'),
            XLA_PYTHON_CLIENT_ALLOCATOR=e.get('XLA_PYTHON_CLIENT_ALLOCATOR')),
        parent_env_mutated=False,
        native_imported_in_verifier=False)


def humanup_m1_hf5_prealloc_headroom_ok(used_mib,total_mib,*,frac=0.85,reserve_mib=HUMANUP_M1_S1_HF5_EXTEND_ALLOC_RESERVE_MIB,cap_mib=11673,max_pct=95):
    """Startup GPU headroom check: used + ceil(total*frac) + reserve <= cap AND < max_pct%."""
    import math
    u=int(used_mib);t=int(total_mib)
    if u<0 or t<=0:return False,0,0
    pool=int(math.ceil(t*float(frac)))
    proj=u+pool+int(reserve_mib)
    ok=(proj<=int(cap_mib)) and (proj*100<t*int(max_pct))
    return ok,proj,pool


def humanup_m1_hf5_device_memory_stats(jax_mod):
    """Compact scalar GPU allocator telemetry via device.memory_stats() (zero array transfers)."""
    try:
        devs=jax_mod.devices()
        if not devs or not hasattr(devs[0],'memory_stats'):
            return dict(available=False,reason='no_device_or_memory_stats_attr')
        st=devs[0].memory_stats()
        if not isinstance(st,dict):
            return dict(available=False,reason='memory_stats_returned_none')
        out=dict(available=True)
        for k in ('bytes_in_use','peak_bytes_in_use','bytes_limit','largest_alloc_size',
                  'largest_free_block_bytes','num_allocs','pool_bytes'):
            if k in st and st[k] is not None:
                out[k]=int(st[k])
        return out
    except Exception as exc:
        return dict(available=False,reason=f'{type(exc).__name__}:{str(exc)[:120]}')


def humanup_m1_hf5_publish_rolling_pair(slot,*,u1,ctrl,trans,save_learner_fn,save_collector_fn,
        meta_dict,prev_rolling=None,is_scheduled_cp=False,sched_rec=None):
    """Atomically publish one rolling learner+collector pair after a fully committed unroll,
    or atomically advance rolling_latest_receipt.json to a verified scheduled CP before
    cleaning up the obsolete rolling pair.
    Guarantees rolling_latest_receipt.json ALWAYS points to a valid on-disk checkpoint pair,
    even if an exception occurs before or after publishing the pointer."""
    slot=Path(slot)
    tmp_p=slot/'rolling_latest_receipt.json.tmp'
    def _cleanup_old(old_r):
        if not isinstance(old_r,dict):return
        for fk in ('file','collector_file','receipt_file'):
            fn=old_r.get(fk)
            if fn and isinstance(fn,str) and fn.startswith('cp_rolling_') and Path(fn).name==fn:
                p_old=slot/fn
                if p_old.is_file() and not p_old.is_symlink():
                    p_old.unlink()
    def _write_ptr_atomic(ptr_obj):
        ptr_raw=rt.canonical(ptr_obj)
        fd=os.open(tmp_p,os.O_WRONLY|os.O_CREAT|os.O_TRUNC|getattr(os,'O_BINARY',0),0o600)
        try:
            os.write(fd,ptr_raw);os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_p,slot/'rolling_latest_receipt.json')
        return rt.sha(ptr_raw)
    if is_scheduled_cp:
        need(isinstance(sched_rec,dict),'M1_HF5_ROLLING_SCHED_REC_MISSING')
        s_lrn=sched_rec.get('file');s_col=sched_rec.get('collector_file')
        s_rcp=sched_rec.get('receipt_file') or f'cp_u{int(u1)}_receipt.json'
        s_psha=sched_rec.get('param_sha256');s_cp=sched_rec.get('checkpoint',f'U{int(u1)}')
        need(isinstance(s_lrn,str) and isinstance(s_col,str) and isinstance(s_psha,str)
             and (slot/s_lrn).is_file() and (slot/s_col).is_file() and (slot/s_rcp).is_file(),
             'M1_HF5_ROLLING_SCHED_FILES_MISSING')
        s_rcp_sha=rt.sha((slot/s_rcp).read_bytes())
        ptr_obj=dict(schema='IARL_HUMANUP_M1_HF5_ROLLING_LATEST_1',
            checkpoint_kind='scheduled',checkpoint=str(s_cp),
            receipt_file=str(s_rcp),receipt_sha256=s_rcp_sha,unroll=int(u1),
            file=str(s_lrn),collector_file=str(s_col),param_sha256=str(s_psha))
        try:
            exp_ptr_sha=_write_ptr_atomic(ptr_obj)
        except Exception:
            if tmp_p.is_file() and not tmp_p.is_symlink():
                try:tmp_p.unlink()
                except OSError:pass
            raise
        need(rt.sha((slot/'rolling_latest_receipt.json').read_bytes())==exp_ptr_sha,'M1_HF5_ROLLING_PTR_READBACK')
        _cleanup_old(prev_rolling)
        return None,sched_rec
    lrn_name=f'cp_rolling_u{u1}_{ctrl:04d}_{trans}.npz'
    col_name=f'cp_rolling_u{u1}_{ctrl:04d}_{trans}_collector.npz'
    rcp_name=f'cp_rolling_u{u1}_receipt.json'
    ptr_published=False
    try:
        lrn_rec=save_learner_fn(lrn_name)
        col_rec=save_collector_fn(col_name)
        roll_rec=dict(
            checkpoint=f'ROLLING_U{u1}',rolling_generation=True,
            file=lrn_name,collector_file=col_name,receipt_file=rcp_name,
            unroll=int(u1),controls_per_lane=int(ctrl),transitions=int(trans),
            receipt=lrn_rec,collector_receipt=col_rec,
            resume_fidelity='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART',
            **meta_dict)
        raw_rcp=rt.canonical(roll_rec);rcp_sha=rt.sha(raw_rcp)
        rt.write(slot/rcp_name,raw_rcp)
        need(rt.sha((slot/rcp_name).read_bytes())==rcp_sha,'M1_HF5_ROLLING_RECEIPT_READBACK')
        ptr_obj=dict(schema='IARL_HUMANUP_M1_HF5_ROLLING_LATEST_1',
            checkpoint_kind='rolling',checkpoint=f'ROLLING_U{u1}',
            receipt_file=rcp_name,receipt_sha256=rcp_sha,unroll=int(u1),
            file=lrn_name,collector_file=col_name,param_sha256=meta_dict['param_sha256'])
        exp_ptr_sha=_write_ptr_atomic(ptr_obj)
        ptr_published=True
        need(rt.sha((slot/'rolling_latest_receipt.json').read_bytes())==exp_ptr_sha,'M1_HF5_ROLLING_PTR_READBACK')
    except Exception:
        if tmp_p.is_file() and not tmp_p.is_symlink():
            try:tmp_p.unlink()
            except OSError:pass
        if not ptr_published:
            for fn in (lrn_name,col_name,rcp_name):
                p_cur=slot/fn
                if p_cur.is_file() and not p_cur.is_symlink():
                    try:p_cur.unlink()
                    except OSError:pass
        raise
    _cleanup_old(prev_rolling)
    return roll_rec,roll_rec


def humanup_m1_hf5_extension_schedule(parent_u,*,allow_reviewed_hold=False):
    """One reviewed block, never a training loop across separate runtime authorizations.
    Owner-reviewed U10 HOLD prefix continues strictly to U16 with original checkpoints (12, 16).
    Owner-reviewed U24 OOM scheduled-CP prefix continues strictly to U32 with checkpoints (28, 32).
    """
    if allow_reviewed_hold and parent_u==10:
        return 16,(12,16)
    if allow_reviewed_hold and parent_u==24:
        return 32,(28,32)
    ends=HUMANUP_M1_S1_HF5_EXTEND_ENDS
    need(parent_u in ends[:-1],'M1_HF5_EXTEND_PARENT_BOUNDARY_OR_CAP')
    end=ends[ends.index(parent_u)+1]
    return end,((parent_u+end)//2,end)


def humanup_m1_hf5_history_calls(start,end):
    """Global zero-based PPORMA iterations: history actor/DAgger at 0,20,40,..."""
    return sum(int(u%rt.HUMANUP_M1_PPO_DAGGER_FREQ==0) for u in range(start,end))


def humanup_m1_hf5_norm_count(n_envs,controls):
    """Expected actual FP32 accumulator after one initial observation batch + controls.
    At 2**24 the original +1 is rounded away for the power-of-two 8192 batch.
    Counts remain exact in integer accounting; no change to moments/learner.
    """
    return float(np.float32(1+int(n_envs)*(1+int(controls))))


def humanup_m1_hf5_extend_resume_ref(path,archive_sha,expected_model_sha,expected_parent_f_sha,expected_source_sha,*,load_arrays=False):
    """Verify full, owner-pinned complete parent archive, clean boundary pair and source lineage.
    U8 must be the exact reviewed archive; subsequent archives must carry an authorized extension
    plan, exact complete receipts and a supplied full archive SHA. Review-only archives cannot resume.
    Returns the same runtime state ABI as the historical U4 reader but with generic state keys.
    """
    path=Path(path)
    need(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=256*1024**2,'M1_HF5_EXTEND_FILE')
    need(len(archive_sha)==64 and all(c in '0123456789abcdef' for c in archive_sha),'M1_HF5_EXTEND_ARCHIVE_SHA_FORMAT')
    raw=path.read_bytes()
    need(rt.sha(raw)==archive_sha,'M1_HF5_EXTEND_ARCHIVE_HASH')
    files={};dirs=set();total=0
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for m in tf:
            parts=m.name.split('/')
            need(not m.name.startswith('/') and all(p not in ('','.','..') for p in parts)
                 and m.name not in files and m.name not in dirs,'M1_HF5_EXTEND_UNSAFE_OR_DUPLICATE_MEMBER')
            if m.isdir():
                need(len(parts)==1,'M1_HF5_EXTEND_DIRECTORY')
                dirs.add(m.name);continue
            need(m.isfile() and len(parts)==2 and 0<=m.size<=64*1024**2,'M1_HF5_EXTEND_MEMBER')
            total+=m.size
            need(total<=256*1024**2 and len(files)<64,'M1_HF5_EXTEND_UNCOMPRESSED_CAP')
            files[m.name]=tf.extractfile(m).read()
    plans=[p for p in files if p.endswith('/plan.json')]
    need(len(plans)==1 and len(dirs)==2,'M1_HF5_EXTEND_ROOTS')
    slot=plans[0].split('/')[0];logs=next(iter(dirs-{slot}))
    need(slot in dirs and all(p.split('/')[0] in dirs for p in files),'M1_HF5_EXTEND_ROOT_MEMBERSHIP')
    get=lambda n:files[slot+'/'+n]
    lg=lambda n:files[logs+'/'+n]
    plan=json.loads(get('plan.json'));digest=rt.sha(get('plan.json'))
    need(rt.sha(rt.canonical(plan))==digest and slot=='iarl_humanup_m1_s1_hf5_ppo_resume_'+digest,'M1_HF5_EXTEND_PLAN_DIGEST')
    head=plan['source'];u=int(plan['budget']['max_unrolls']);start=int(plan['budget']['start_unroll'])
    is_pinned_u10_hold=(archive_sha==HUMANUP_M1_S1_HF5_EXTEND_U10_SHA)
    is_pinned_u24_hold=(archive_sha==HUMANUP_M1_S1_HF5_EXTEND_U24_SHA)
    if is_pinned_u10_hold:
        need(len(raw)==HUMANUP_M1_S1_HF5_EXTEND_U10_BYTES
             and digest==HUMANUP_M1_S1_HF5_EXTEND_U10_PLAN
             and head==HUMANUP_M1_S1_HF5_EXTEND_U10_HEAD
             and start==8 and u==16
             and plan['schema']==HUMANUP_M1_S1_HF5_EXTEND_SCHEMA
             and plan['extension_cap_unroll']==128
             and plan['parent_resume_ref']['archive']['sha256']==HUMANUP_M1_S1_HF5_EXTEND_U8_SHA
             and plan['parent_resume_ref']['plan_sha256']==HUMANUP_M1_S1_HF5_EXTEND_U8_PLAN
             and plan['parent_resume_ref']['source']==HUMANUP_M1_S1_HF5_EXTEND_U8_HEAD
             and plan['parent_resume_ref']['state']['unroll']==8,
             'M1_HF5_EXTEND_U10_HOLD_PIN')
        exit_mode='extend-run';exp_exit_code='0'
        u=10
    elif is_pinned_u24_hold:
        need(len(raw)==HUMANUP_M1_S1_HF5_EXTEND_U24_BYTES
             and digest==HUMANUP_M1_S1_HF5_EXTEND_U24_PLAN
             and head==HUMANUP_M1_S1_HF5_EXTEND_U24_HEAD
             and start==16 and u==32
             and plan['schema']==HUMANUP_M1_S1_HF5_EXTEND_SCHEMA
             and plan['extension_cap_unroll']==128
             and plan['parent_resume_ref']['archive']['sha256']==HUMANUP_M1_S1_HF5_EXTEND_U16_SHA
             and plan['parent_resume_ref']['plan_sha256']==HUMANUP_M1_S1_HF5_EXTEND_U16_PLAN
             and plan['parent_resume_ref']['state']['unroll']==16,
             'M1_HF5_EXTEND_U24_HOLD_PIN')
        exit_mode='extend-run';exp_exit_code='1'
        u=24
    else:
        end,_=humanup_m1_hf5_extension_schedule(u)  # refuses U128 as a parent
        if u==8:
            need(archive_sha==HUMANUP_M1_S1_HF5_EXTEND_U8_SHA and digest==HUMANUP_M1_S1_HF5_EXTEND_U8_PLAN
                 and head==HUMANUP_M1_S1_HF5_EXTEND_U8_HEAD and start==4
                 and plan['schema']=='IARL_HUMANUP_M1_STAGE1_HF5_PPO_RESUME_1','M1_HF5_EXTEND_U8_PIN')
            exit_mode='resume-run';exp_exit_code='0'
        else:
            p_ref=plan.get('parent_resume_ref',{})
            u10_orig=(start==10 and p_ref.get('resume_kind')=='REVIEWED_HOLD_COMMITTED_PREFIX'
                      and p_ref.get('archive',{}).get('sha256')==HUMANUP_M1_S1_HF5_EXTEND_U10_SHA)
            u24_orig=(start==24 and p_ref.get('resume_kind')=='REVIEWED_HOLD_SCHEDULED_CP_PREFIX'
                      and p_ref.get('archive',{}).get('sha256')==HUMANUP_M1_S1_HF5_EXTEND_U24_SHA)
            prev_end,_=humanup_m1_hf5_extension_schedule(start,allow_reviewed_hold=(u10_orig or u24_orig))
            need(prev_end==u and plan['schema']==HUMANUP_M1_S1_HF5_EXTEND_SCHEMA
                 and plan['extension_cap_unroll']==128
                 and p_ref.get('state',{}).get('unroll')==start,'M1_HF5_EXTEND_PARENT_PLAN_CONTRACT')
            exit_mode='extend-run';exp_exit_code='0'
    need(lg('source_head.txt').decode().strip()==head and lg('status.txt').decode().splitlines()==
         ['EXIT_CODE='+exp_exit_code,'MODE='+exit_mode,'DIGEST='+digest],'M1_HF5_EXTEND_STATUS_OR_HEAD')
    manifest=json.loads(lg('review_manifest.json'))
    entries=manifest['members']
    need(manifest['schema']=='IARL_HUMANUP_M1_STAGE1_HF5_REVIEW_MANIFEST_1'
         and len(entries)==len(files)-1
         and {e['path'] for e in entries}==set(files)-{logs+'/review_manifest.json'}
         and all(e['bytes']==len(files[e['path']]) and e['sha256']==rt.sha(files[e['path']]) for e in entries),
         'M1_HF5_EXTEND_FULL_MANIFEST')
    need(rt.sha(get('model.json'))==expected_model_sha and rt.sha(get('parent_f_model.json'))==expected_parent_f_sha
         and rt.sha(get('source_contract.json'))==expected_source_sha
         and rt.sha(get('teacher_reset_bank.npz'))==HUMANUP_M1_S1_HF4_REF_BANK_SHA
         and rt.sha(get('control_treatment.json'))==HUMANUP_M1_S1_HF5_FINAL_REF_PINS['control_treatment.json']
         and rt.sha(get('model_diff_vs_f.json'))==HUMANUP_M1_S1_HF5_FINAL_REF_PINS['model_diff_vs_f.json'],
         'M1_HF5_EXTEND_MODEL_BANK_SOURCE')
    need(plan['selected_profile']=='hf5_self_margin' and plan['budget']['num_envs']==8192 and plan['budget']['rollout_len']==32
         and plan['source_contract_sha256']==expected_source_sha and plan['terrain_recovery_git_blob']==HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB,
         'M1_HF5_EXTEND_PLAN_ENV')
    need(subprocess.run(['git','merge-base','--is-ancestor',head,rt.git('rev-parse','HEAD')],cwd=rt.ROOT).returncode==0,
         'M1_HF5_EXTEND_HEAD_ANCESTRY')
    hist_src={}
    expected_paths={'research/active_recovery/stage_b_contact.py','research/active_recovery/terrain_runtime.py','research/active_recovery/terrain_recovery.py'}
    need(set(plan['source_pins'])==expected_paths,'M1_HF5_EXTEND_SOURCE_PATHS')
    for rel in sorted(expected_paths|{'research/active_recovery/iarl_v1_humanup_m1_admission.sh'}):
        expected=plan['launcher_sha256'] if rel.endswith('.sh') else plan['source_pins'][rel]['sha256']
        got=rt.sha(subprocess.check_output(['git','show',f'{head}:{rel}'],cwd=rt.ROOT,timeout=30))
        need(got==expected,'M1_HF5_EXTEND_HIST_SRC:'+rel)
        if u!=8 and not is_pinned_u10_hold and not is_pinned_u24_hold:
            need(got==rt.sha((rt.ROOT/rel).read_bytes()),'M1_HF5_EXTEND_SOURCE_CHANGED:'+rel)
        hist_src[rel]=got
    complete=json.loads(get('complete.json'));metrics=json.loads(get('training_metrics.json'))
    rows=8192*32;ctrl=u*32;trans=u*rows
    updates=int(rt.HUMANUP_M1_PPO_EPOCHS*rt.HUMANUP_M1_PPO_MINIBATCHES)
    h_calls=humanup_m1_hf5_history_calls(0,u)
    count=humanup_m1_hf5_norm_count(8192,ctrl)
    if is_pinned_u10_hold:
        need(rt.sha(get('complete.json'))==HUMANUP_M1_S1_HF5_EXTEND_U10_COMPLETE_SHA
             and rt.sha(get('training_metrics.json'))==HUMANUP_M1_S1_HF5_EXTEND_U10_METRICS_SHA
             and rt.sha(get('technical_fault_report.json'))==HUMANUP_M1_S1_HF5_EXTEND_U10_REPORT_SHA
             and rt.sha(get('fault_witness.npz'))==HUMANUP_M1_S1_HF5_EXTEND_U10_WITNESS_SHA
             and rt.sha(get('hold_committed_pair_receipt.json'))==HUMANUP_M1_S1_HF5_EXTEND_U10_PAIR_RECEIPT_SHA
             and rt.sha(get('hold_committed_learner.npz'))==HUMANUP_M1_S1_HF5_EXTEND_U10_LRN_SHA
             and rt.sha(get('hold_committed_collector.npz'))==HUMANUP_M1_S1_HF5_EXTEND_U10_COL_SHA
             and rt.sha(get('collector_state_resume.npz'))==HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA,
             'M1_HF5_EXTEND_U10_MEMBER_PINS')
        need(complete['status']==metrics['status']=='HOLD_PPO_TECHNICAL'
             and complete['plan_sha256']==metrics['plan_sha256']==digest
             and complete['phase']=='TRAIN_LOOP'
             and not complete['collector_return_incomplete']
             and not complete['u1_partial_commit']
             and complete.get('partial_history_commit_unroll') is None
             and complete['parent_discarded_u5_rows']==rows
             and complete['collector_resume']['collector_from_halted_unroll']
             and complete['collector_resume']['do_not_pair_with_committed_learner_for_resume'],
             'M1_HF5_EXTEND_U10_HOLD_STATE')
        raw_expected=dict(completed_unrolls=10,collected_unrolls=12,run_completed_unrolls=2,run_collected_unrolls=3,
            committed_ppo_trained_rows=trans,committed_ppo_updates=u*updates,committed_history_updates=h_calls*updates,
            rma_counter=u+h_calls,normalizer_updates=1+(u+1)*32,committed_history_trained_rows=h_calls*rows,
            physical_dispatched_controls=trans+2*rows,physical_actual_substeps=62874097)
        for k,v in raw_expected.items():
            need(complete.get(k)==v and metrics['accounting'].get(k)==v,'M1_HF5_EXTEND_U10_RAW_ACCOUNT:'+k)
        lrn_name='hold_committed_learner.npz';col_name='hold_committed_collector.npz'
        cp_name='hold_committed_pair_receipt.json';cp=json.loads(get(cp_name))
        need(cp==complete['hold_committed_pair']==metrics['hold_committed_pair']
             and cp['checkpoint']=='HOLD_COMMITTED_U10' and cp['file']==lrn_name and cp['collector_file']==col_name
             and cp['unroll']==10 and cp['ppo_updates']==u*updates and cp['history_updates']==h_calls*updates
             and cp['rma_counter']==u+h_calls and cp['normalizer_updates']==1+ctrl
             and cp['control_counter']==ctrl and cp['normalizer_count']==count
             and cp['param_sha256']==HUMANUP_M1_S1_HF5_EXTEND_U10_PARAM_SHA==complete['final_param_sha256']==metrics['final_param_sha256']
             and cp['collector_receipt']['obs_oldest_old_history_saved']
             and cp['collector_receipt']['sha256']!=HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA,
             'M1_HF5_EXTEND_U10_PAIR_RECEIPT')
        need(all(cp['receipt'][k]==v for k,v in pin(get(lrn_name)).items())
             and cp['receipt'].get('partial_history_commit_unroll') is None
             and all(cp['collector_receipt'][k]==v for k,v in pin(get(col_name)).items()),
             'M1_HF5_EXTEND_U10_PAIR_HASH')
        all_hist=metrics['unrolls']
        need([int(x['unroll']) for x in all_hist]==[9,10,11],'M1_HF5_EXTEND_U10_UNROLL_LIST')
        hist=all_hist[:2];rej_u11=all_hist[2]
        need(rej_u11['technical_fault'] and rej_u11['monitor']['status']=='HOLD_PPO_TECHNICAL'
             and int(rej_u11['dispatched_controls'])==rows and int(rej_u11['actual_substeps'])==5240561
             and 'ppo_updates_cum' not in rej_u11,'M1_HF5_EXTEND_U10_REJECTED_U11_VERIFY')
        parent_phys_disp=int(complete['physical_dispatched_controls'])-int(rej_u11['dispatched_controls'])
        parent_phys_subs=int(complete['physical_actual_substeps'])-int(rej_u11['actual_substeps'])
        need(parent_phys_disp==2883584 and parent_phys_subs==57633536,'M1_HF5_EXTEND_U10_PREFIX_PHYS')
        eval_report_sha=None
        resume_kind='REVIEWED_HOLD_COMMITTED_PREFIX'
        extra_ev=dict(
            resume_kind=resume_kind,
            technical_fault_report_sha256=rt.sha(get('technical_fault_report.json')),
            fault_witness_sha256=rt.sha(get('fault_witness.npz')),
            rejected_u11_collector_excluded_sha256=HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA,
            rejected_u11_provenance=dict(
                unroll=11,rejected_rows=int(rej_u11['dispatched_controls']),
                rejected_physics_substeps=int(rej_u11['actual_substeps']),optimizer_updates=0,
                technical_fault_report_sha256=rt.sha(get('technical_fault_report.json')),
                fault_witness_sha256=rt.sha(get('fault_witness.npz')),
                rejected_collector_sha256=HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA,
                note='Excluded from resumed U10 lineage and parent accounting; immutable historical record'))
    elif is_pinned_u24_hold:
        lrn_name='cp_u24_0768_6291456.npz';col_name='cp_u24_0768_6291456_collector.npz';cp_name='cp_u24_receipt.json'
        need(rt.sha(get('complete.json'))==HUMANUP_M1_S1_HF5_EXTEND_U24_COMPLETE_SHA
             and rt.sha(get('training_metrics.json'))==HUMANUP_M1_S1_HF5_EXTEND_U24_METRICS_SHA
             and rt.sha(get(cp_name))==HUMANUP_M1_S1_HF5_EXTEND_U24_CP_RECEIPT_SHA
             and rt.sha(get(lrn_name))==HUMANUP_M1_S1_HF5_EXTEND_U24_LRN_SHA
             and rt.sha(get(col_name))==HUMANUP_M1_S1_HF5_EXTEND_U24_COL_SHA
             and rt.sha(lg('runtime.log'))==HUMANUP_M1_S1_HF5_EXTEND_U24_RUNTIME_LOG_SHA,
             'M1_HF5_EXTEND_U24_MEMBER_PINS')
        need((slot+'/collector_state_resume.npz' not in files)
             and (slot+'/hold_committed_learner.npz' not in files)
             and (slot+'/hold_committed_collector.npz' not in files),
             'M1_HF5_EXTEND_U24_UNEXPECTED_HOLD_FILES')
        need(complete['status']==metrics['status']=='HOLD_PPO_TECHNICAL'
             and complete['plan_sha256']==metrics['plan_sha256']==digest
             and complete['phase']==metrics['phase']=='TRAIN_LOOP'
             and complete.get('error')=='ValueError'
             and 'RESOURCE_EXHAUSTED' in str(complete.get('detail',''))
             and bool(complete.get('collector_return_incomplete'))
             and not complete['u1_partial_commit']
             and complete.get('partial_history_commit_unroll') is None
             and complete['parent_discarded_u5_rows']==rows
             and complete['last_committed_checkpoint']=='U24',
             'M1_HF5_EXTEND_U24_OOM_STATE')
        raw_expected=dict(completed_unrolls=25,collected_unrolls=26,run_completed_unrolls=9,run_collected_unrolls=9,
            committed_ppo_trained_rows=25*rows,committed_ppo_updates=25*updates,committed_history_updates=40,
            rma_counter=27,normalizer_updates=1+25*32,committed_history_trained_rows=2*rows,
            physical_dispatched_controls=6815744,physical_actual_substeps=136249368,
            parent_completed_unrolls=16,parent_collected_unrolls=17,
            parent_physical_dispatched_controls=4456448,parent_physical_actual_substeps=89080294)
        for k,v in raw_expected.items():
            need(complete.get(k)==v and metrics['accounting'].get(k)==v,'M1_HF5_EXTEND_U24_RAW_ACCOUNT:'+k)
        cp=json.loads(get(cp_name))
        need(cp==complete['checkpoints']['U24']==metrics['checkpoints']['U24']
             and cp['checkpoint']=='U24' and cp['file']==lrn_name and cp['collector_file']==col_name
             and cp['unroll']==24 and cp['controls_per_lane']==ctrl and cp['transitions']==trans
             and cp['ppo_updates']==u*updates and cp['history_updates']==h_calls*updates
             and cp['rma_counter']==u+h_calls and cp['normalizer_updates']==1+ctrl
             and cp['control_counter']==ctrl and cp['normalizer_count']==count
             and cp['param_sha256']==HUMANUP_M1_S1_HF5_EXTEND_U24_PARAM_SHA
             and cp['param_sha256']!=HUMANUP_M1_S1_HF5_EXTEND_U24_LOST_U25_PARAM_SHA
             and cp['collector_receipt']['obs_oldest_old_history_saved']
             and cp['receipt']==pin(get(lrn_name))
             and all(cp['collector_receipt'][k]==v for k,v in pin(get(col_name)).items()),
             'M1_HF5_EXTEND_U24_CP_RECEIPT')
        all_hist=metrics['unrolls']
        need([int(x['unroll']) for x in all_hist]==list(range(17,26)),'M1_HF5_EXTEND_U24_UNROLL_LIST')
        hist=all_hist[:8];lost_u25=all_hist[8]
        need(hist[-1]['param_sha256']==HUMANUP_M1_S1_HF5_EXTEND_U24_PARAM_SHA
             and lost_u25['param_sha256']==HUMANUP_M1_S1_HF5_EXTEND_U24_LOST_U25_PARAM_SHA
             and int(lost_u25['dispatched_controls'])==rows and int(lost_u25['actual_substeps'])==5241578
             and int(lost_u25['ppo_updates_cum'])==500,'M1_HF5_EXTEND_U24_LOST_U25_VERIFY')
        # Derive exact U24 prefix from parent U16 + U17..U24 sums (never copy raw U25 totals!)
        parent_phys_disp=int(complete['parent_physical_dispatched_controls'])+sum(int(x['dispatched_controls']) for x in hist)
        parent_phys_subs=int(complete['parent_physical_actual_substeps'])+sum(int(x['actual_substeps']) for x in hist)
        need(parent_phys_disp==6553600 and parent_phys_subs==131007790
             and parent_phys_disp+int(lost_u25['dispatched_controls'])==int(complete['physical_dispatched_controls'])
             and parent_phys_subs+int(lost_u25['actual_substeps'])==int(complete['physical_actual_substeps']),
             'M1_HF5_EXTEND_U24_PREFIX_PHYS')
        eval_report_sha=None
        resume_kind='REVIEWED_HOLD_SCHEDULED_CP_PREFIX'
        extra_ev=dict(
            resume_kind=resume_kind,
            runtime_log_sha256=rt.sha(lg('runtime.log')),
            lost_u25_and_u26_provenance=dict(
                lost_non_durable_u25_unroll=25,lost_u25_rows=int(lost_u25['dispatched_controls']),
                lost_u25_actual_substeps=int(lost_u25['actual_substeps']),lost_u25_ppo_updates=20,
                lost_u25_param_sha256=HUMANUP_M1_S1_HF5_EXTEND_U24_LOST_U25_PARAM_SHA,
                incomplete_u26_unroll=26,u26_collector_return_incomplete=True,
                u26_partial_physics='UNKNOWN_INTERRUPTED_ON_GPU_OOM',u26_optimizer_updates=0,
                note='Non-durable U25 & interrupted U26 excluded from resumed U24 lineage; immutable historical record'))
    else:
        need(slot+'/eval_report.json' in files and slot+'/eval_trajectories.npz' in files,'M1_HF5_EXTEND_COMPLETE')
        eval_report=json.loads(get('eval_report.json'))
        need(all(not eval_report[a]['decision_gates']['any_technical_fault'] for a in ('privileged','history'))
             and rt.sha(get('eval_trajectories.npz'))==eval_report['eval_trajectories_receipt']['sha256'],
             'M1_HF5_EXTEND_EVAL_TECHNICAL_OR_TRACE')
        expected=dict(completed_unrolls=u,collected_unrolls=u+1,committed_ppo_trained_rows=trans,
            committed_ppo_updates=u*updates,committed_history_updates=h_calls*updates,rma_counter=u+h_calls,
            normalizer_updates=1+ctrl,committed_history_trained_rows=h_calls*rows,
            physical_dispatched_controls=trans+rows,last_committed_checkpoint=f'U{u}',last_committed_unroll_after_cp=u)
        for k,v in expected.items():
            need(complete.get(k)==v and metrics['accounting'].get(k)==v,'M1_HF5_EXTEND_ACCOUNT:'+k)
        need(complete['status']==metrics['status']=='RUN_COMPLETE_REVIEW_SCIENCE'
             and complete['plan_sha256']==metrics['plan_sha256']==digest
             and complete['phase']=='FINAL_EVAL' and not complete['collector_return_incomplete']
             and not complete['u1_partial_commit']
             and complete.get('partial_history_commit_unroll') is None
             and complete['parent_discarded_u5_rows']==rows,
             'M1_HF5_EXTEND_COMPLETE')
        lrn_name=f'cp_u{u}_{ctrl:04d}_{trans}.npz';col_name='collector_state_resume.npz'
        cp_name=f'cp_u{u}_receipt.json';cp=json.loads(get(cp_name))
        need(cp==complete['checkpoints'][f'U{u}']==metrics['checkpoints'][f'U{u}']
             and cp['file']==lrn_name and cp['collector_file']==col_name and cp['checkpoint']==f'U{u}'
             and cp['unroll']==u and cp['transitions']==trans and cp['control_counter']==ctrl
             and cp['ppo_updates']==u*updates and cp['history_updates']==h_calls*updates
             and cp['rma_counter']==u+h_calls and cp['normalizer_updates']==1+ctrl
             and cp['normalizer_count']==count and cp['collector_receipt']['obs_oldest_old_history_saved']
             and cp['collector_receipt']==complete['collector_resume']==metrics['collector_resume']
             and cp['param_sha256']==complete['final_param_sha256']==metrics['final_param_sha256'],
             'M1_HF5_EXTEND_CP_RECEIPT')
        need(cp['receipt']==pin(get(lrn_name)) and all(cp['collector_receipt'][k]==v for k,v in pin(get(col_name)).items()),
             'M1_HF5_EXTEND_CP_HASH')
        hist=metrics['unrolls']
        parent_phys_disp=int(complete['physical_dispatched_controls'])
        parent_phys_subs=int(complete['physical_actual_substeps'])
        eval_report_sha=rt.sha(get('eval_report.json'))
        resume_kind='COMPLETE_BLOCK_ENDPOINT'
        extra_ev=dict(resume_kind=resume_kind)
    with np.load(io.BytesIO(get(lrn_name)),allow_pickle=False) as a:
        need(len(a.files)==104 and len(set(a.files))==104,'M1_HF5_EXTEND_LRN_KEYS')
        lrn={k:a[k].copy() for k in a.files}
    with np.load(io.BytesIO(get(col_name)),allow_pickle=False) as a:
        need(len(a.files)==79 and set(a.files)==HUMANUP_M1_S1_HF5_U4_COL_EXPECTED_KEYS|{'obs_oldest_old_history'},
             'M1_HF5_EXTEND_COL_KEYS')
        col={k:a[k].copy() for k in a.files}
    for arrays in (lrn,col):
        for k,a in arrays.items():
            need(a.dtype.kind in 'biuf' and bool(np.isfinite(a).all()),'M1_HF5_EXTEND_NONFINITE:'+k)
    for k in ('norm_mean','norm_var','norm_count','reg_scale','term_heights','control_counter','rng_key','opt_key'):
        need(np.array_equal(lrn[k],col[k]) and lrn[k].dtype==col[k].dtype,'M1_HF5_EXTEND_PAIR:'+k)
    need(col['qpos'].shape==(8192,30) and col['qvel'].shape==(8192,29) and col['ctrl'].shape==(8192,23)
         and col['m1_history'].shape==(8192,10,74) and col['obs_oldest_old_history'].shape==(8192,74)
         and col['m1_index'].shape==col['m1_tick'].shape==(8192,) and np.all((col['m1_index']>=0)&(col['m1_index']<5))
         and np.array_equal(col['episode_ticks'],col['m1_tick']) and np.array_equal(col['episode_steps'],col['m1_tick']),
         'M1_HF5_EXTEND_COL_SHAPES')
    for k,v in dict(unroll=u,control_counter=ctrl,ppo_updates=u*updates,hist_updates=h_calls*updates,
                    rma_counter=u+h_calls,norm_updates=1+ctrl,norm_count=count).items():
        need(lrn[k].ndim==0 and lrn[k].item()==v,'M1_HF5_EXTEND_LRN_COUNTER:'+k)
    need(int(lrn['ppo_opt__step'])==u*updates and int(lrn['hist_opt__step'])==h_calls*updates
         and np.all(lrn['params__std']>0) and np.all(lrn['norm_var']>=0)
         and all(np.all(a>=0) for k,a in lrn.items() if k.startswith(('ppo_opt__v__','hist_opt__v__')))
         and rt.sha(b''.join(lrn[k].tobytes() for k in sorted(lrn) if k.startswith('params__')))==cp['param_sha256'],
         'M1_HF5_EXTEND_PARAM_OPT_PARITY')
    need([int(x['unroll']) for x in hist]==list(range(start+1,u+1)) and all(
         x['finite'] and x['batch_integrity_ok'] and not x['technical_fault']
         and x['monitor']['status']=='CONTINUE' and x['monitor']['nr_baseline_u1']==1
         and x['history_actor']==bool((int(x['unroll'])-1)%rt.HUMANUP_M1_PPO_DAGGER_FREQ==0)
         and x['ppo_updates_cum']==int(x['unroll'])*updates
         and x['hist_updates_cum']==humanup_m1_hf5_history_calls(0,int(x['unroll']))*updates
         and x['rma_counter']==int(x['unroll'])+humanup_m1_hf5_history_calls(0,int(x['unroll']))
         and not any(x['row_conservation_violations'].values()) for x in hist),'M1_HF5_EXTEND_MONITOR_HISTORY')
    # The monitor only consumes U1's baseline and the last 2 previous summaries. Preserve the exact original
    # baseline (1) from the pinned U1..U8 evidence; don't mistake the first unroll of a new block for U1.
    parent_hist=[dict(unroll=1,self_event_monitor=dict(lanes_near_rsum_unresolved_term_or_end=1))]+hist[-2:]
    ev=dict(archive=pin(raw),source=head,plan_sha256=digest,complete_sha256=rt.sha(get('complete.json')),
        training_metrics_sha256=rt.sha(get('training_metrics.json')),checkpoint_receipt_sha256=rt.sha(get(cp_name)),
        eval_report_sha256=eval_report_sha,learner=dict(file=lrn_name,**pin(get(lrn_name))),
        collector=dict(file=col_name,**pin(get(col_name))),param_sha256=cp['param_sha256'],
        state=dict(unroll=u,control_counter=ctrl,committed_ppo_rows=trans,ppo_updates=u*updates,
            history_updates=h_calls*updates,rma_counter=u+h_calls,normalizer_updates=1+ctrl,
            normalizer_count=count,standing_lanes=int(np.sum(col['m1_index']==4))),
        parent_accounting=dict(historical_status=complete['status'],parent_collected_unrolls=u+1,parent_completed_unrolls=u,
            parent_committed_ppo_trained_rows=trans,parent_discarded_u5_rows=rows,
            parent_physical_dispatched_controls=parent_phys_disp,
            parent_physical_actual_substeps=parent_phys_subs,
            parent_ppo_updates=u*updates,parent_history_updates=h_calls*updates,
            parent_rma_counter=u+h_calls,parent_normalizer_updates=1+ctrl),
        historical_source_verified_via_git_show=hist_src,u1_near_rsum_baseline=1,**extra_ev)
    return (ev,lrn,col,parent_hist) if load_arrays else ev


def humanup_m1_validate_learner_update(jax,params_before,opt_before,rma_before,params_after,opt_after,rma_after,
        metrics,*,mode='ppo',expected_updates=20,lr_bounds=(1e-5,1e-2),fixed_lr=None):
    """Pure host post-update validator for production PPORMA Adam updates (ZERO parameter mutation).
    Checks finite params/metrics/Adam m/v/lr/step, std > 0, v >= 0, exact step delta & RMA+1,
    LR bounds (adaptive PPO) or fixed LR (history DAgger), and strict parameter group ownership.
    """
    reasons=[]
    if mode not in ('ppo','history'):return False,[f'invalid_mode:{mode}']
    if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(params_after)):
        reasons.append('nonfinite_params')
    std_a=np.asarray(params_after['std'])
    if (not np.isfinite(std_a).all()) or float(np.min(std_a))<=0.:
        reasons.append(f'nonpositive_or_nonfinite_std(min={float(np.min(std_a)) if std_a.size else -1.})')
    if not all(np.isfinite(np.asarray(v)).all() for v in metrics.values()):
        reasons.append('nonfinite_metrics')
    if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(opt_after['m'])):
        reasons.append('nonfinite_adam_m')
    for vl in jax.tree_util.tree_leaves(opt_after['v']):
        va=np.asarray(vl)
        if not np.isfinite(va).all():reasons.append('nonfinite_adam_v');break
        if va.size and float(np.min(va))<0.:reasons.append('negative_adam_v');break
    step_d=int(np.asarray(opt_after['step']))-int(np.asarray(opt_before['step']))
    if step_d!=int(expected_updates):reasons.append(f'adam_step_delta({step_d}!={expected_updates})')
    if int(np.asarray(metrics.get('updates',-1)))!=int(expected_updates):
        reasons.append(f'metrics_updates_mismatch({metrics.get("updates")}!={expected_updates})')
    rma_d=int(np.asarray(rma_after))-int(np.asarray(rma_before))
    if rma_d!=1:reasons.append(f'rma_counter_delta({rma_d}!=1)')
    lr_a=float(np.asarray(opt_after['lr']))
    if not np.isfinite(lr_a):
        reasons.append('nonfinite_lr')
    elif mode=='ppo':
        if lr_a<float(lr_bounds[0])-1e-12 or lr_a>float(lr_bounds[1])+1e-12:
            reasons.append(f'ppo_lr_out_of_bounds({lr_a})')
    elif fixed_lr is not None and abs(lr_a-float(fixed_lr))>1e-9:
        reasons.append(f'history_lr_drifted({lr_a}!={fixed_lr})')
    frozen_groups=('history',) if mode=='ppo' else rt.HUMANUP_M1_PPO_GROUPS
    for g in frozen_groups:
        l0=jax.tree_util.tree_leaves(params_before[g]);l1=jax.tree_util.tree_leaves(params_after[g])
        if len(l0)!=len(l1) or not all(np.array_equal(np.asarray(a),np.asarray(b_)) for a,b_ in zip(l0,l1)):
            reasons.append(f'frozen_group_mutated:{g}')
    return (len(reasons)==0),reasons


def humanup_m1_hf5_pack_eval_traces(eval_report,raw_traces,*,bank,digest,model_sha,param_sha):
    """Reuse humanup_m1_p3_pack_eval_traces and append HF5 opt-in active-prefix trace keys +
    exact canonical initial bank poses for full-state get-up replay (ZERO extra native calls).
    """
    arrays,index=humanup_m1_p3_pack_eval_traces(
        eval_report,raw_traces,arm='hf5_direct_gaussian',digest=digest,param_sha=param_sha)
    extra_keys=('a_clipped','done','reward','substeps','shadow_self_3mm','shadow_self_6mm',
        'self_depth_max','self_rsum_ratio_max','ground_gap','joint_excess',
        'gross_ground','gross_joint','gross_root','source_fault')
    for rec in index:
        actor=rec['actor'];lane=int(rec['lane']);pfx=rec['key_prefix']
        surv=max(1,int(rec['survival_controls']))
        tr_d=raw_traces[actor]
        for k in extra_keys:
            if k in tr_d:arrays[f'{pfx}__{k}']=np.asarray(tr_d[k][:surv,lane])
        rec['model_sha256']=model_sha
        rec['bank_pose_index']=(0 if rec['stratum']=='fallen' else 4)
        ep=eval_report[actor]['episodes'][lane]
        rec['overlap_clean_getup']=bool(ep.get('overlap_clean_getup',False))
        rec['final_upright_bilateral_dwell']=int(ep.get('final_upright_bilateral_dwell',0))
        rec['standing_retained_with_bilat']=bool(ep.get('standing_retained_with_bilat',False))
    arrays['bank_fallen_qpos']=np.asarray(bank['qpos'][0],np.float32)
    arrays['bank_fallen_qvel']=np.asarray(bank['qvel'][0],np.float32)
    arrays['bank_standing_qpos']=np.asarray(bank['qpos'][4],np.float32)
    arrays['bank_standing_qvel']=np.asarray(bank['qvel'][4],np.float32)
    return arrays,index


def humanup_m1_stage1_hf5_ppo_monitor(unroll_summaries,*,criteria=None,require_floor_res_tol=False):
    """Prospective per-unroll safety & physical-integrity monitor for P1 Stage I PPO on admitted HF5.
    Does NOT touch legacy HF5 check scorers; NEVER masks severe unresolved events via resolving lanes;
    NEVER claims scalar gap proves geometry side-crossing (always emits geometry_crossing_status).
    Precedence:
      1) HOLD_PPO_TECHNICAL (stop_before_sgd=True): collector technical fault, ANY per-row
         conservation/reward violation, stray gross_self>0, or stratum dispatch/reward partition breach
         (explicitly allowing legitimate Category B gross emergency occurring at substep 20:
          dispatch = full20 + partial = ordinary + emergency, emergency == gross, ordinary <= full20,
          partial <= emergency, full20 - ordinary == emergency - partial == full20_emergency >= 0).
      2) HOLD_REVIEW_SELF_CONTACT (stop_before_sgd=True): 2 successive materially worsening rollouts
         (nr[k] > nr[k-1] > nr[k-2] AND both nr[k], nr[k-1] > max(20, 1.5*base_nr)) with
         high-advantage (adv_raw_sev25_minus_clean > 0.25) OR E-lift co-occurrence
         (e_dwell3 >= 5 and e_dwell3_with_sev25_frac > 0.50). Never stops on a single >25mm event!
      3) HOLD_REVIEW_POPULATION_GROSS (stop_before_sgd=True): 2 consecutive rollouts with
         unique at-risk population gross > 50% (fallen OR standing, incl. carry-in) AND
         acute learning collapse (fallen unroll_survive_all_steps_rate < 0.10 OR M_dwell3==E_dwell3==0).
      4) CONTINUE: emit non-blocking review_flags + witnesses transparently.
    """
    import math
    crit=dict(HUMANUP_M1_S1_HF5_PPO_MONITOR_CRITERIA if criteria is None else criteria)
    if not unroll_summaries:
        return dict(status='CONTINUE',stop_before_sgd=False,reason='empty_history',review_flags=[],
            geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY',criteria=crit)
    cur=unroll_summaries[-1]
    f_s=cur['fallen'];s_s=cur['standing'];sem=cur['self_event_monitor'];adv=cur['advantage_diagnostics']
    f_ms=f_s['milestones']

    tech_reasons=[]
    if bool(cur.get('technical_fault',False)):tech_reasons.append('collector_technical_fault')
    rv=cur.get('row_conservation_violations') or {}
    for rk,rc in sorted(rv.items()):
        if int(rc)>0:tech_reasons.append(f'row_violation:{rk}={int(rc)}')
    for sname,st in (('fallen',f_s),('standing',s_s)):
        if int(st.get('gross_self',0))>0:
            tech_reasons.append(f'stray_gross_self({sname}={int(st.get("gross_self",0))})')
        t_inv=int(st.get('tech_invalid',0))
        if t_inv>0:tech_reasons.append(f'tech_invalid_rows({sname}={t_inv})')
        f20=int(st.get('full20',-1));par=int(st.get('partial',-1))
        ord_c=int(st.get('ordinary_reward_calls',-1));emg_c=int(st.get('emergency_penalty_calls',-1))
        grs_c=int(st.get('gross_fault',emg_c))
        disp=int(st.get('dispatched',f20+par))
        if disp!=f20+par:tech_reasons.append(f'dispatch_vs_substeps_mismatch({sname}:{disp}!={f20}+{par})')
        if disp!=ord_c+emg_c+t_inv:
            tech_reasons.append(f'dispatch_vs_reward_category_mismatch({sname}:{disp}!={ord_c}+{emg_c}+{t_inv})')
        if emg_c!=grs_c:tech_reasons.append(f'emergency_vs_gross_mismatch({sname}:{emg_c}!={grs_c})')
        if ord_c>f20:tech_reasons.append(f'ordinary_exceeds_full20({sname}:{ord_c}>{f20})')
        if par>(emg_c+t_inv):tech_reasons.append(f'partial_exceeds_emergency_plus_tech({sname}:{par}>{emg_c}+{t_inv})')
        # Exhaustive 6-cell identity: full20 = O + B20 + A20, partial = Bpar + Apar, E = B20 + Bpar, T = A20 + Apar
        # => (full20 - O) == (E - partial) + T (reduces to full20 - O == E - partial when T == 0!)
        if (f20-ord_c)!=(emg_c-par+t_inv):
            tech_reasons.append(f'full20_gross_tech_intersection_mismatch({sname}:{f20}-{ord_c}!={emg_c}-{par}+{t_inv})')
        if 'full20_ordinary' in st and 'full20_emergency' in st and 'partial_emergency' in st:
            f20_o=int(st['full20_ordinary']);p_o=int(st.get('partial_ordinary',0))
            f20_e=int(st['full20_emergency']);p_e=int(st['partial_emergency'])
            f20_t=int(st['full20_tech']) if 'full20_tech' in st else (f20-f20_o-f20_e)
            p_t=int(st['partial_tech']) if 'partial_tech' in st else (par-p_o-p_e)
            if p_o!=0:
                tech_reasons.append(f'partial_ordinary_nonzero({sname}={p_o})')
            if not (p_o==0 and f20_t>=0 and p_t>=0 and f20_o==ord_c
                    and (f20_e+p_e)==emg_c and (f20_t+p_t)==t_inv
                    and (f20_o+f20_e+f20_t)==f20 and (p_o+p_e+p_t)==par
                    and (f20_o+p_o+f20_e+p_e+f20_t+p_t)==disp):
                tech_reasons.append(
                    f'explicit_6cell_partition_mismatch({sname}:O={f20_o}/{p_o},B={f20_e}/{p_e},A={f20_t}/{p_t},T={t_inv})')
        if 'rew_emergency_total' in st and st['rew_emergency_total'] is not None:
            exp_e=float(rt.HUMANUP_M1_S1_HF5_EMERGENCY_PENALTY)*float(emg_c)
            got_e=float(st['rew_emergency_total'])
            if abs(got_e-exp_e)>(1e-3+1e-5*abs(exp_e)):
                tech_reasons.append(f'emergency_reward_total_mismatch({sname}:{got_e:.4f}!={exp_e:.4f})')
        frt_keys=('floor_res_tol_contacts','floor_res_tol_sep_contacts','floor_res_tol_app_contacts',
                  'floor_res_tol_controls','floor_res_tol_sep_controls','floor_res_tol_app_controls',
                  'floor_res_tol_neg_max','floor_res_tol_tau_max','floor_res_tol_ratio_max')
        frt_present=[k in st for k in frt_keys]
        if require_floor_res_tol or any(frt_present):
            if not all(frt_present):
                tech_reasons.append(f'floor_res_tol_missing_fields({sname})')
            else:
                vals=[st[k] for k in frt_keys]
                if any(v is None or isinstance(v,bool) for v in vals):
                    tech_reasons.append(f'floor_res_tol_invalid_type({sname})')
                else:
                    frt_c,frt_sc,frt_ac,frt_ctrl,frt_sctrl,frt_actrl=[int(x) for x in vals[:6]]
                    frt_mx,frt_tmx,frt_rmx=[float(x) for x in vals[6:]]
                    frt_flr=float(np.float32(rt.HUMANUP_M1_HF5_FLOOR_RESIDUAL_FLOOR))
                    frt_cap=float(np.float32(rt.HUMANUP_M1_HF5_FLOOR_RESIDUAL_CAP))
                    if not (frt_sc>=0 and frt_ac>=0 and frt_c==frt_sc+frt_ac
                            and 0<=frt_sctrl<=disp and frt_sctrl<=frt_sc
                            and 0<=frt_actrl<=disp and frt_actrl<=frt_ac
                            and max(frt_sctrl,frt_actrl)<=frt_ctrl<=min(disp,frt_sctrl+frt_actrl,frt_c)):
                        tech_reasons.append(
                            f'floor_res_tol_count_bounds({sname}:c={frt_c}/{frt_sc}+{frt_ac},ctrl={frt_ctrl}/{frt_sctrl}+{frt_actrl},disp={disp})')
                    if not (math.isfinite(frt_mx) and math.isfinite(frt_tmx) and math.isfinite(frt_rmx)
                            and 0.<=frt_mx<=frt_cap and 0.<=frt_tmx<=frt_cap and 0.<=frt_rmx<=1.+1e-5):
                        tech_reasons.append(f'floor_res_tol_max_bounds({sname}:neg={frt_mx},tau={frt_tmx},ratio={frt_rmx},cap={frt_cap})')
                    elif frt_c>0 and not (frt_tmx>=frt_flr-1e-9 and frt_mx<=frt_tmx+1e-7 and frt_rmx>0.):
                        tech_reasons.append(f'floor_res_tol_scale_inconsistent({sname}:neg={frt_mx},tau={frt_tmx},ratio={frt_rmx})')
                    if not ((frt_c==0)==(frt_ctrl==0)==(frt_mx==0.)==(frt_tmx==0.)==(frt_rmx==0.)):
                        tech_reasons.append(f'floor_res_tol_zero_consistency({sname}:c={frt_c},ctrl={frt_ctrl},neg={frt_mx},tau={frt_tmx},ratio={frt_rmx})')
                    if not ((frt_sc==0)==(frt_sctrl==0) and (frt_ac==0)==(frt_actrl==0)):
                        tech_reasons.append(f'floor_res_tol_dir_zero_consistency({sname}:sc={frt_sc}/{frt_sctrl},ac={frt_ac}/{frt_actrl})')
    reval_d=cur.get('exact_revalidation')
    if isinstance(reval_d,dict):
        rv_ok=bool(reval_d.get('ok',False))
        rv_tot=int(reval_d.get('total_events',-1))
        rv_ex=int(reval_d.get('exact_revalidated_count',-1))
        rv_fp=int(reval_d.get('floor_prior_engineering_count',-1))
        rv_un=int(reval_d.get('unresolved_count',-1))
        rv_ov=bool(reval_d.get('overflow_any',True))
        if not (rv_ok and rv_un==0 and (not rv_ov) and rv_tot>=0 and rv_ex>=0 and rv_fp>=0 and rv_tot==rv_ex+rv_fp):
            tech_reasons.append(f'exact_revalidation_failed(ok={rv_ok},tot={rv_tot},ex={rv_ex},fl_prior={rv_fp},unres={rv_un},ovf={rv_ov})')
    full20_emg_summary={
        sname:int(st.get('full20_emergency',max(0,int(st.get('full20',0))-int(st.get('ordinary_reward_calls',0))-int(st.get('full20_tech',0)))))
        for sname,st in (('fallen',f_s),('standing',s_s))}
    tech_cells_summary={
        sname:dict(
            full20=int(st.get('full20_tech',0)),
            partial=int(st.get('partial_tech',max(0,int(st.get('tech_invalid',0))-int(st.get('full20_tech',0))))))
        for sname,st in (('fallen',f_s),('standing',s_s))}
    if tech_reasons:
        return dict(status='HOLD_PPO_TECHNICAL',stop_before_sgd=True,
            reason='Technical integrity breach before SGD: '+', '.join(tech_reasons),
            review_flags=tech_reasons,full20_emergency=full20_emg_summary,
            tech_cells=tech_cells_summary,
            row_conservation_violations={k:int(v) for k,v in rv.items()},
            geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY',
            witnesses=sem.get('time_aligned_witnesses',[]),criteria=crit)

    flags=[]
    tot_frt_c=sum(int(st.get('floor_res_tol_contacts',0) or 0) for st in (f_s,s_s))
    tot_frt_app=sum(int(st.get('floor_res_tol_app_contacts',0) or 0) for st in (f_s,s_s))
    tot_frt_ctrl=sum(int(st.get('floor_res_tol_controls',0) or 0) for st in (f_s,s_s))
    tot_disp_all=max(1,sum(int(st.get('dispatched',0) or 0) for st in (f_s,s_s)))
    if tot_frt_c>0:flags.append('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_USED')
    if tot_frt_app>0:flags.append('BOUNDED_FLOOR_RESIDUAL_APPROACHING_USED')
    if tot_frt_ctrl>=10 or (tot_frt_ctrl/float(tot_disp_all))>1e-3:flags.append('BOUNDED_FLOOR_RESIDUAL_ALLOWANCE_HIGH_FREQ')
    if isinstance(reval_d,dict):
        if int(reval_d.get('exact_revalidated_count',0))>0:flags.append('EXACT_REVALIDATED_EVENTS_PRESENT')
        if int(reval_d.get('floor_prior_engineering_count',0))>0:flags.append('PRIOR_FLOOR_ENGINEERING_EXACT_NEGATIVE_USED')
    if int(sem['lanes_sev25_any'])>0:flags.append('SEV25_OVERLAP_PRESENT')
    if int(sem['lanes_sev25_unresolved_term_or_end'])>0:flags.append('SEV25_UNRESOLVED_PRESENT')
    if int(sem['lanes_near_rsum_unresolved_term_or_end'])>0:flags.append('NEAR_RSUM_UNRESOLVED_PRESENT')
    adv_diff=adv.get('adv_raw_sev25_minus_clean')
    high_adv=(adv_diff is not None and float(adv_diff)>float(crit['self_adv_sev25_minus_clean_min']))
    if high_adv:flags.append('SEV25_ADV_GT_CLEAN')
    e_cooccur=(int(f_ms['e_dwell3_lanes'])>=int(crit['self_e_lift_min_lanes'])
               and float(f_ms['e_dwell3_with_sev25_frac'])>float(crit['self_e_lift_sev25_frac_min']))
    if e_cooccur:flags.append('E_LIFT_MAJORITY_SEV25')
    pop_gt50_f=(float(f_s['gross_rate_of_at_risk_lanes'])>float(crit['pop_gross_rate_max']))
    pop_gt50_s=(float(s_s['gross_rate_of_at_risk_lanes'])>float(crit['pop_gross_rate_max']))
    if pop_gt50_f:flags.append('POP_GROSS_GT50_FALLEN')
    if pop_gt50_s:flags.append('POP_GROSS_GT50_STANDING')
    acute_collapse=(float(f_s['unroll_survive_all_steps_rate'])<float(crit['pop_collapse_survive_rate_max'])
                    or (int(f_ms['m_dwell3_lanes'])==0 and int(f_ms['e_dwell3_lanes'])==0))
    if acute_collapse:flags.append('ACUTE_LEARNING_COLLAPSE')

    # Self-contact scientific review HOLD: 2 successive materially worsening rollouts
    base_nr=int(unroll_summaries[0]['self_event_monitor']['lanes_near_rsum_unresolved_term_or_end'])
    nr_floor=max(int(crit['self_near_rsum_min_lanes']),int(math.ceil(float(crit['self_near_rsum_worsen_mult'])*base_nr)))
    consec_w=int(crit['self_consec_worsening_rollouts'])
    if len(unroll_summaries)>=consec_w+1:
        worsen_ok=True
        for k in range(len(unroll_summaries)-consec_w,len(unroll_summaries)):
            uk=unroll_summaries[k];up=unroll_summaries[k-1]
            nr_k=int(uk['self_event_monitor']['lanes_near_rsum_unresolved_term_or_end'])
            nr_p=int(up['self_event_monitor']['lanes_near_rsum_unresolved_term_or_end'])
            ad_k=uk['advantage_diagnostics'].get('adv_raw_sev25_minus_clean')
            ha_k=(ad_k is not None and float(ad_k)>float(crit['self_adv_sev25_minus_clean_min']))
            ms_k=uk['fallen']['milestones']
            ec_k=(int(ms_k['e_dwell3_lanes'])>=int(crit['self_e_lift_min_lanes'])
                  and float(ms_k['e_dwell3_with_sev25_frac'])>float(crit['self_e_lift_sev25_frac_min']))
            if not (nr_k>nr_p and nr_k>nr_floor and (ha_k or ec_k)):
                worsen_ok=False;break
        if worsen_ok:
            return dict(status='HOLD_REVIEW_SELF_CONTACT',stop_before_sgd=True,
                reason=(f"2 successive worsening rollouts of unresolved near-rsum (>={crit['self_near_rsum_ratio']:.2f}*rsum) "
                        f"self-contact lanes (cur={sem['lanes_near_rsum_unresolved_term_or_end']} > floor={nr_floor}) "
                        f"co-occurring with high advantage/E-lift; scalar gap does NOT prove side-crossing"),
                review_flags=flags,nr_baseline_u1=base_nr,nr_floor=nr_floor,
                geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY',
                witnesses=sem.get('time_aligned_witnesses',[]),criteria=crit)

    # Population gross + acute learning collapse HOLD: 2 consecutive rollouts
    consec_p=int(crit['pop_consec_rollouts'])
    if len(unroll_summaries)>=consec_p:
        pop_col_ok=True
        for uk in unroll_summaries[-consec_p:]:
            fk=uk['fallen'];sk=uk['standing'];mk=fk['milestones']
            p50=(float(fk['gross_rate_of_at_risk_lanes'])>float(crit['pop_gross_rate_max'])
                 or float(sk['gross_rate_of_at_risk_lanes'])>float(crit['pop_gross_rate_max']))
            col=(float(fk['unroll_survive_all_steps_rate'])<float(crit['pop_collapse_survive_rate_max'])
                 or (int(mk['m_dwell3_lanes'])==0 and int(mk['e_dwell3_lanes'])==0))
            if not (p50 and col):
                pop_col_ok=False;break
        if pop_col_ok:
            return dict(status='HOLD_REVIEW_POPULATION_GROSS',stop_before_sgd=True,
                reason=(f"2 consecutive rollouts with unique at-risk population gross >50% "
                        f"(f={100.*f_s['gross_rate_of_at_risk_lanes']:.1f}%, s={100.*s_s['gross_rate_of_at_risk_lanes']:.1f}%) "
                        f"AND acute learning collapse (f_surv={100.*f_s['unroll_survive_all_steps_rate']:.1f}%, "
                        f"M_d3={f_ms['m_dwell3_lanes']}, E_d3={f_ms['e_dwell3_lanes']})"),
                review_flags=flags,nr_baseline_u1=base_nr,nr_floor=nr_floor,
                geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY',
                witnesses=sem.get('time_aligned_witnesses',[]),criteria=crit)

    return dict(status='CONTINUE',stop_before_sgd=False,
        reason=('OK' if not flags else 'CONTINUE_WITH_REVIEW_FLAGS: '+', '.join(flags)),
        review_flags=flags,full20_emergency=full20_emg_summary,
        nr_baseline_u1=base_nr,nr_floor=nr_floor,
        geometry_crossing_status='UNKNOWN_SCALAR_GAP_ONLY',
        witnesses=sem.get('time_aligned_witnesses',[]),criteria=crit)


def humanup_m1_stage1_hf5_ppo(args,*,mode='run-plan'):
    """P1 — HumanUP Recovery Teacher PPO / Stage I Motion Discovery ("P1 Stage I PPO — admitted HF5").
    Historical bounded continuous U8-max (8,192 envs x 32 ctrls x 8 unrolls = 2,097,152 transitions; 160 PPO + 20 hist
    = 180 Adam updates, rma_counter 0->9, durable paired checkpoints + independent 68-episode eval).
    - mode='run-plan': STRICTLY ZERO NATIVE / ZERO GPU / ZERO OPTIMIZER dry plan & digest (fresh U1..U8).
    - mode='run': fresh U1..U8 execution from verified digest (standing initialized on FIRST 1638 lanes via
      humanup_m1_reset_indices matching reset rule).
    - mode='resume-plan': STRICTLY ZERO NATIVE dry plan & digest for U5..U8 continuation from authenticated
      paired U4 checkpoint in hQEaoBCP (NEVER loads rejected U5 collector_state_resume.npz).
    - mode='resume-run': verifies fresh resume digest BEFORE native import, restores exact U4 learner +
      U4 collector state (preserving exact stored m1_index/lane IDs without reset/shuffle), reconstructs
      observation FIFO explicitly auditing tick 0..10 exact vs tick>=11 oldest 74D frame, executes global
      u=4..7 (U5..U8 privileged actor only; NO duplicate it0), saves paired U6/U8 checkpoints (with lossless
      obs_oldest_old_history), and runs 68-episode final eval on U8.
    - extend-plan / extend-run: exact reviewed completed prefix pair, no more than 16 unrolls per
      fresh one-use block, cap U128; global history/DAgger schedule and unchanged 68-episode evaluation.
    """
    import functools, math, time, warnings
    need(mode in ('run-plan','run','resume-plan','resume-run','extend-plan','extend-run'),'M1_S1_HF5_PPO_MODE')
    is_extend=mode in ('extend-plan','extend-run')
    is_resume=mode in ('resume-plan','resume-run') or is_extend
    is_plan=mode in ('run-plan','resume-plan','extend-plan')
    expected_len=(9+int(not is_plan) if is_extend else (8 if mode=='resume-plan' else (9 if mode=='resume-run' else (7 if mode=='run-plan' else 8))))
    need(len(args)==expected_len,
         'M1_S1_HF5_PPO_USAGE: R3 R2 UPSTREAM R5 HF5_P1 HF5_P2 HF5_FINAL [RESUME_ARCHIVE] [DIGEST]')

    # 1) Pure dry metadata authentication (ZERO native/JAX/MuJoCo/GPU!)
    r5_ev,bank_r5,_,treatment_r5,r5_model,r5_source,r5_plan=humanup_m1_ppo_p1_prior(args[3])
    evidence,_,old_model=humanup_m1_m0_evidence(*args[:2])
    old,*_=humanup_r3_archive(args[1])
    checkout=Path(args[2]).resolve()
    def git(*a):return subprocess.check_output(['git','-C',str(checkout),*a],timeout=30)
    need(git('rev-parse',HUMANUP_COMMIT+'^{commit}').decode().strip()==HUMANUP_COMMIT,'M1_S1_HF5_PPO_UPSTREAM')
    read=lambda path:git('show',HUMANUP_COMMIT+':'+path)
    source=humanup_m1_binding_source(read,old_model)
    source['fallen_reset']=humanup_m1_r2_source_reset(read)
    source['status']='R2_SOURCE_RESET_NATIVE_CANDIDATE_RUNTIME_UNVERIFIED'
    source_raw=rt.canonical(source)
    need(source_raw==rt.canonical(r5_source),'M1_S1_HF5_PPO_SOURCE_DRIFT')
    head=rt.git('rev-parse','HEAD')
    need(rt.git('symbolic-ref','--short','HEAD')==rt.BRANCH and
         not rt.git('status','--porcelain','--untracked-files=no') and
         subprocess.run(['git','merge-base','--is-ancestor',HUMANUP_M1_S1_HF5_PPO_PARENT,head],cwd=rt.ROOT).returncode==0,
         'M1_S1_HF5_PPO_TREE')
    launcher=os.environ.get('IARL_HUMANUP_M1_LAUNCHER_SHA256','')
    need(len(launcher)==64 and all(c in '0123456789abcdef' for c in launcher),'M1_S1_HF5_PPO_LAUNCHER')
    p1_ref_ev,_=humanup_m1_s1_hf5_p1_ref(args[4],HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,rt.sha(source_raw))
    p2_ref_ev=humanup_m1_s1_hf5_p2_ref(args[5],HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,rt.sha(source_raw))
    final_ref_ev=humanup_m1_s1_hf5_final_ref(args[6],HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,rt.sha(source_raw))
    u4_ref_ev=None;u4_lrn_arr=None;u4_col_arr=None;parent_u1_u4_hist=[]
    if is_extend:
        args_ref=(args[7],args[8],HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,rt.sha(source_raw))
        if is_plan:
            u4_ref_ev=humanup_m1_hf5_extend_resume_ref(*args_ref)
        else:
            u4_ref_ev,u4_lrn_arr,u4_col_arr,parent_u1_u4_hist=humanup_m1_hf5_extend_resume_ref(*args_ref,load_arrays=True)
    elif is_resume:
        if is_plan:
            u4_ref_ev=humanup_m1_s1_hf5_u4_resume_ref(
                args[7],HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                rt.sha(source_raw),load_arrays=False)
        else:
            u4_ref_ev,u4_lrn_arr,u4_col_arr,parent_u1_u4_hist=humanup_m1_s1_hf5_u4_resume_ref(
                args[7],HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
                rt.sha(source_raw),load_arrays=True)

    # Enforce terrain_recovery.py remains byte-identical to admitted HF5 physics blob
    tr_blob=rt.git('hash-object','research/active_recovery/terrain_recovery.py')
    need(tr_blob==HUMANUP_M1_S1_HF5_TERRAIN_RECOVERY_BLOB,'M1_S1_HF5_PPO_TERRAIN_RECOVERY_DRIFT')
    source_pins={f:rt.receipt(rt.ROOT/f) for f in (
        'research/active_recovery/stage_b_contact.py',
        'research/active_recovery/terrain_recovery.py',
        'research/active_recovery/terrain_runtime.py')}
    need(source_pins['research/active_recovery/terrain_recovery.py']['sha256']
         ==HUMANUP_M1_S1_HF5_FINAL_CHECK_SRC_SHAS['research/active_recovery/terrain_recovery.py'],
         'M1_S1_HF5_PPO_TERRAIN_RECOVERY_SHA_DRIFT')

    n_envs=rt.HUMANUP_M1_PPO_ENVS;n_fallen=rt.HUMANUP_M1_STAGE1_ENV_MAP_FALLEN;n_standing=rt.HUMANUP_M1_STAGE1_ENV_MAP_STANDING
    r_len=rt.HUMANUP_M1_PPO_ROLLOUT;max_u=HUMANUP_M1_S1_HF5_PPO_UNROLLS
    start_u=(int(u4_ref_ev['state' if is_extend else 'u4_state']['unroll']) if is_resume else 0)
    sched_cps=(HUMANUP_M1_S1_HF5_PPO_RESUME_CHECKPOINTS if is_resume else HUMANUP_M1_S1_HF5_PPO_CHECKPOINTS)
    if is_extend:
        max_u,sched_cps=humanup_m1_hf5_extension_schedule(
            start_u,allow_reviewed_hold=(u4_ref_ev.get('resume_kind') in ('REVIEWED_HOLD_COMMITTED_PREFIX','REVIEWED_HOLD_SCHEDULED_CP_PREFIX')))
    run_unrolls=max_u-start_u
    parent_param=(u4_ref_ev['param_sha256' if is_extend else 'u4_param_sha256'] if is_resume else HUMANUP_M1_S1_HF5_INIT_PARAM_SHA)
    run_history_calls=humanup_m1_hf5_history_calls(start_u,max_u)
    total_history_calls=humanup_m1_hf5_history_calls(0,max_u)
    exp_upd_per_u=int(rt.HUMANUP_M1_PPO_EPOCHS*rt.HUMANUP_M1_PPO_MINIBATCHES)
    plan_boot_rec=None
    if is_extend:
        alloc_ok_p,alloc_errs_p=humanup_m1_hf5_allocator_env_check()
        need(alloc_ok_p,'M1_HF5_EXTEND_ALLOCATOR_ENV:'+','.join(alloc_errs_p))
        plan_boot_rec=humanup_m1_hf5_historical_bootstrap_verify(rt.ROOT,old['bootstrap'])
    plan=dict(
        schema=(HUMANUP_M1_S1_HF5_EXTEND_SCHEMA if is_extend else ('IARL_HUMANUP_M1_STAGE1_HF5_PPO_RESUME_1' if is_resume else 'IARL_HUMANUP_M1_STAGE1_HF5_PPO_RUN_1')),
        run_name='P1 Stage I PPO — admitted HF5',
        roadmap_stage='P1 — HumanUP Recovery Teacher PPO / Stage I Motion Discovery',
        roadmap_boundaries=dict(p0='DONE',p1_stage1_motion_discovery='ACTIVE',
            p1_stage2_refinement='NOT_STARTED',official_p2_teacher_qualification_dagger='NOT_STARTED'),
        mode=(f'P1_STAGE1_HF5_DIRECT_GAUSSIAN_PPO_EXTEND_U{start_u+1}_U{max_u}' if is_extend else ('P1_STAGE1_HF5_DIRECT_GAUSSIAN_PPO_RESUME_U5_U8' if is_resume else 'P1_STAGE1_HF5_DIRECT_GAUSSIAN_PPO_U8')),
        continuation_from_u4=bool(is_resume and not is_extend),
        **(dict(extension_cap_unroll=128,continuation_from_unroll=start_u,explicit_review_each_block=True) if is_extend else {}),
        source=head,launcher_sha256=launcher,source_pins=source_pins,
        terrain_recovery_git_blob=tr_blob,
        prior_m1_r5=r5_ev,prior_s1_hf5_p1_ref=p1_ref_ev,
        prior_s1_hf5_p2_ref=p2_ref_ev,prior_s1_hf5_final_ref=final_ref_ev,
        **(dict(parent_resume_ref=u4_ref_ev) if is_extend else (dict(parent_u4_resume_ref=u4_ref_ev) if is_resume else {})),
        prior_consumed_ppo_hold=dict(
            archive=HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_ARCHIVE,
            sha256=HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_SHA,
            plan_sha256=HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_DIGEST,
            source_head=HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_HEAD,
            historical_status='HOLD_PPO_TECHNICAL',optimizer_updates=0,
            cause='false_positive_monitor_equated_ordinary_with_full20_and_emergency_with_partial_on_52_legitimate_substep20_gross_rows',
            note='Immutable consumed provenance ONLY; never reused or resumed'),
        **(dict(
            floor_residual_allowance=dict(
                enabled=True,
                scope='HF5_EXTEND_ONLY_SHALLOW_FLOOR_ZERO_LOAD_SEP_AND_APP_SCALED_FP32',
                residual_floor=float(rt.HUMANUP_M1_HF5_FLOOR_RESIDUAL_FLOOR),
                residual_cap=float(rt.HUMANUP_M1_HF5_FLOOR_RESIDUAL_CAP),
                scale_coef=float(rt.HUMANUP_M1_HF5_FLOOR_RESIDUAL_SCALE_COEF),
                formula='tau_i = min(5e-4, max(1e-4, 4e-6 * (sum_j |J_ij*qacc_j| + |aref_i|)))',
                max_depth_m=float(rt.HUMANUP_M1_HF5_FLOOR_RESIDUAL_MAX_DEPTH_M),
                directions=['separating_ge0','approaching_lt0'],
                exact_lf0_proof_unchanged=True,
                telemetry_required=True,
                witness_slots_per_direction=4,
                note='Bounded engineering tolerance separate from exact LF0 certification; NOT IEEE roundoff or HumanUP source fidelity proof'),
            prior_consumed_u9_hold=dict(
                archive=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_ARCHIVE,
                bytes=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_BYTES,
                sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_SHA,
                plan_sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_DIGEST,
                source_head=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_HEAD,
                fault_witness_sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_WITNESS_SHA,
                historical_status='HOLD_PPO_TECHNICAL',
                unroll=9,technical_rows=2,rejected_rows=262144,rejected_physics_substeps=5240402,
                optimizer_updates=0,
                note='Immutable rejected attempt outside resume lineage; rejected collector never paired or resumed'),
            exact_revalidation=dict(
                enabled=True,
                mode='PROVISIONAL_DEVICE_HOST_EXACT_DYADIC_FP32',
                verifier_fn='humanup_m1_hf5_revalidate_provisional_ledger',
                exact_row_fn='hf5_verify_exact_unloaded_rows',
                known_pair_sets_expected=dict(floor=15,mapped_self=8,other_self=89),
                expected_ms_includemargin_m=round(tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M-tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,6),
                local_slot_cap=int(rt.HUMANUP_M1_HF5_PROV_LOCAL_CAP),
                step_slot_cap=int(rt.HUMANUP_M1_HF5_PROV_STEP_CAP),
                global_slot_cap=int(rt.HUMANUP_M1_HF5_PROV_GLOBAL_CAP),
                overflow_policy='FAIL_CLOSED_HOLD_BEFORE_SGD_OR_EVAL_ACCEPT',
                prior_floor_engineering_preserved_only_for_floor=True,
                mapped_self_and_other_self_require_exact_nonnegative=True,
                exact_lf0_proof_unchanged=True,
                note='Certifies exact dyadic arithmetic on stored FP32 operands before any SGD or eval accept; NOT solver truth or hardware safety'),
            prior_consumed_u11_hold=dict(
                archive=HUMANUP_M1_S1_HF5_EXTEND_U10_ARCHIVE,
                bytes=HUMANUP_M1_S1_HF5_EXTEND_U10_BYTES,
                sha256=HUMANUP_M1_S1_HF5_EXTEND_U10_SHA,
                plan_sha256=HUMANUP_M1_S1_HF5_EXTEND_U10_PLAN,
                source_head=HUMANUP_M1_S1_HF5_EXTEND_U10_HEAD,
                fault_witness_sha256=HUMANUP_M1_S1_HF5_EXTEND_U10_WITNESS_SHA,
                historical_status='HOLD_PPO_TECHNICAL',
                committed_prefix_unroll=10,rejected_unroll=11,technical_rows=1,
                rejected_rows=262144,rejected_physics_substeps=5240561,
                rejected_u11_optimizer_updates=0,
                rejected_collector_sha256=HUMANUP_M1_S1_HF5_EXTEND_U10_REJECTED_U11_COL_SHA,
                note='U9-U10 committed pair authenticated separately; rejected U11 rows/substeps/collector excluded from resumed lineage'),
            prior_consumed_u11_b_hold=dict(
                archive=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_ARCHIVE,
                bytes=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_BYTES,
                sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_SHA,
                plan_sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_DIGEST,
                source_head=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_HEAD,
                fault_witness_sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_WITNESS_SHA,
                historical_status='HOLD_PPO_TECHNICAL',
                unroll=11,technical_rows=1,rejected_rows=262144,rejected_physics_substeps=5240592,
                optimizer_updates=0,
                rejected_collector_sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_COL_SHA,
                note='Immutable rejected U11 attempt (mapped_self FP32 cancellation) outside resumed lineage; never paired or resumed'),
            prior_consumed_u26_oom_hold=dict(
                archive=HUMANUP_M1_S1_HF5_EXTEND_U24_ARCHIVE,
                bytes=HUMANUP_M1_S1_HF5_EXTEND_U24_BYTES,
                sha256=HUMANUP_M1_S1_HF5_EXTEND_U24_SHA,
                plan_sha256=HUMANUP_M1_S1_HF5_EXTEND_U24_PLAN,
                source_head=HUMANUP_M1_S1_HF5_EXTEND_U24_HEAD,
                historical_status='HOLD_PPO_TECHNICAL',
                error='ValueError:RESOURCE_EXHAUSTED',
                last_durable_checkpoint='U24',lost_non_durable_unroll=25,incomplete_unroll=26,
                note='U24 scheduled CP authenticated separately; non-durable U25 & interrupted U26 excluded from resumed lineage'),
            prior_consumed_u24_boot_env_hold=dict(
                archive=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_ARCHIVE,
                bytes=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_BYTES,
                sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_SHA,
                plan_sha256=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_DIGEST,
                source_head=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_HEAD,
                historical_status='HOLD_PPO_TECHNICAL',
                phase='INIT',error='RuntimeError',detail='M470_H4M12_SSRPC_BOOT_ENV',
                new_physics_controls=0,new_optimizer_updates=0,
                note='Consumed INIT boot-env conflict archive; NEVER used as parent'),
            bootstrap_projection_contract=plan_boot_rec,
            allocator_contract=dict(
                jax_version_pin='0.4.35',
                preallocate=True,
                mem_fraction=float(HUMANUP_M1_S1_HF5_EXTEND_ALLOC_FRAC),
                allocator='default',
                startup_reserve_mib=int(HUMANUP_M1_S1_HF5_EXTEND_ALLOC_RESERVE_MIB),
                cap_mib=11673,max_pct=95,
                conflicting_aliases_forbidden=list(HUMANUP_M1_S1_HF5_EXTEND_CONFLICT_ENVS),
                mitigation_note='Preallocated BFC pool + per-unroll transient device cleanup; mitigation, not guarantee against OOM'),
            rolling_checkpoint_contract=dict(
                enabled=True,
                pattern='cp_rolling_u{u}_{ctrl}_{trans}.npz + _collector.npz + cp_rolling_u{u}_receipt.json',
                atomic_pointer='rolling_latest_receipt.json',
                max_non_scheduled_retained=1,
                excluded_from_review_archive_via_cp_glob=True,
                scheduled_checkpoints_replace_rolling=True))
           if is_extend else {}),
        evidence=evidence,expected_native=r5_plan['native'],
        source_contract_sha256=rt.sha(source_raw),
        selected_profile='hf5_self_margin',
        parent_profile='hf4_upper_support',
        expected_model_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,
        expected_parent_f_model_sha256=HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,
        expected_model_diff_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['model_diff_vs_f.json'],
        expected_bank_file_sha256=HUMANUP_M1_S1_HF4_REF_BANK_SHA,
        expected_control_treatment_sha256=HUMANUP_M1_S1_HF5_FINAL_REF_PINS['control_treatment.json'],
        env_contract=dict(
            r5=True,stage1_env_mapping=True,stage1_hf_map=True,stage1_hf5=True,hf5_self_shadow_only=True,
            ground_gross_m=rt.HUMANUP_M1_S1_HF5_GROUND_GROSS_M,
            self_shadow_6mm_m=rt.HUMANUP_M1_S1_HF5_SELF_GROSS_M,
            self_gross_hard_gate_enabled=False,
            hard_joint_formula='min(0.020 rad, 0.015 * joint_span)',
            horizon=rt.HUMANUP_M1_TIMEOUT,
            mapped_self_margin_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M,
            mapped_self_gap_m=tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,
            mapped_self_includemargin_m=round(tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_MARGIN_M-tr.HUMANUP_M1_STAGE1_HF5_MAPPED_SELF_GAP_M,6),
            reset_bank_unmodified=True,unique_physical_reset_states=2,
            init_standing_assignment=(f'preserved_exact_u{start_u}_lane_indices_no_shuffle_or_reset' if is_resume
                else 'humanup_m1_reset_indices_standing_first_1638_lanes'),
            no_generalization_claim=True),
        policy_contract=dict(
            kind=(f'resumed_u{start_u}_source_direct_gaussian_rma' if is_resume else 'fresh_source_direct_gaussian_rma'),
            init_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED),
            rollout_seed=int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED),
            opt_seed=int(rt.HUMANUP_M1_SEED+500),
            expected_lineage_init_param_sha256=HUMANUP_M1_S1_HF5_INIT_PARAM_SHA,
            expected_lineage_init_norm_sha256=HUMANUP_M1_S1_HF5_INIT_NORM_SHA,
            expected_start_param_sha256=parent_param,
            freeze_normalizer=False,
            source_std=1.0,raw_clip=10.0,q_target_clamp_retained=True,
            anchor_used=False,cp4_prior_used=False,residual_used=False,
            posture_conditioning_used=False,per_actuator_std_scaling_used=False,
            warm_start_from_legacy_checkpoint=False,
            it0_actor='history',it1_19_actor='privileged',
            active_run_global_iterations=list(range(start_u,max_u)),
            **(dict(history_actor_global_iterations=[u for u in range(start_u,max_u) if u%rt.HUMANUP_M1_PPO_DAGGER_FREQ==0]) if is_extend else {})),
        learner_contract=dict(
            architecture='868D_ELU_512_256_128_latent20_priv64_20_histConv1D',
            normalizer='float32_eps1e-5_clip5_running_moments_enabled',
            gamma=0.99,gae_lambda=0.95,clip_eps=0.2,entropy_coef=0.01,value_loss_coef=1.0,
            lr_init=float(rt.HUMANUP_M1_PPO_LR),desired_kl=float(rt.HUMANUP_M1_PPO_KL_TARGET),
            lr_min=1e-5,lr_max=1e-2,max_grad_norm=float(rt.HUMANUP_M1_PPO_MAX_GRAD_NORM),
            epochs=int(rt.HUMANUP_M1_PPO_EPOCHS),minibatches=int(rt.HUMANUP_M1_PPO_MINIBATCHES),
            microbatches=int(rt.HUMANUP_M1_PPO_MICROBATCHES),
            rows_per_minibatch=int((n_envs*r_len)//rt.HUMANUP_M1_PPO_MINIBATCHES),
            rows_per_microbatch=int((n_envs*r_len)//(rt.HUMANUP_M1_PPO_MINIBATCHES*rt.HUMANUP_M1_PPO_MICROBATCHES)),
            history_dagger_every=int(rt.HUMANUP_M1_PPO_DAGGER_FREQ),
            separate_ppo_and_history_adam=True,
            rma_counter_increments_per_update_call=1),
        budget=dict(
            num_envs=n_envs,n_fallen=n_fallen,n_standing=n_standing,rollout_len=r_len,
            start_unroll=start_u,max_unrolls=max_u,run_max_unrolls=run_unrolls,
            run_max_new_transitions=int(n_envs*r_len*run_unrolls),
            run_max_new_ppo_updates=int(run_unrolls*exp_upd_per_u),
            run_max_new_history_updates=int(run_history_calls*exp_upd_per_u),
            max_transitions=int(n_envs*r_len*max_u),
            max_controls_per_lane=int(r_len*max_u),
            max_training_substeps=int(n_envs*r_len*max_u*20),
            max_ppo_updates=int(max_u*exp_upd_per_u),
            max_history_updates=int(total_history_calls*exp_upd_per_u),
            max_optimizer_updates=int((max_u+total_history_calls)*exp_upd_per_u),
            max_rma_counter=int(max_u+total_history_calls),
            expected_normalizer_update_steps=int(1+max_u*r_len),
            durable_checkpoints_unrolls=list(sched_cps),
            u1_pre_sgd_validation_on_same_rollout=(not is_resume),
            **(dict(auto_extend_past_block=False,expected_normalizer_float32_count=humanup_m1_hf5_norm_count(n_envs,max_u*r_len)) if is_extend else dict(auto_extend_past_u8=False))),
        prospective_monitor=dict(
            monitor_fn='humanup_m1_stage1_hf5_ppo_monitor',
            statuses=['CONTINUE','HOLD_PPO_TECHNICAL','HOLD_PPO_NONFINITE','HOLD_EVAL_TECHNICAL',
                      'HOLD_REVIEW_SELF_CONTACT','HOLD_REVIEW_POPULATION_GROSS'],
            criteria=dict(HUMANUP_M1_S1_HF5_PPO_MONITOR_CRITERIA),
            per_row_conservation_guard='humanup_m1_hf5_row_conservation_check',
            exhaustive_6cell_cat_a_accounting=True,
            pre_reset_cat_a_witness_capture=True,
            parent_u1_u4_valid_history_carried=bool(is_resume),
            full20_gross_emergency_permitted=True,
            per_event_lifecycle_no_aggregate_masking=True,
            geometry_crossing_disclosure='Scalar gap alone cannot prove geometry side-crossing; always marked UNKNOWN_SCALAR_GAP_ONLY'),
        eval_contract=dict(
            episodes=68,max_controls_per_episode=rt.HUMANUP_M1_TIMEOUT,
            max_eval_controls=int(68*rt.HUMANUP_M1_TIMEOUT),
            direct_gaussian=True,stage1_hf5=True,hf5_self_shadow_only=True,
            zero_autoreset=True,frozen_weights_and_normalizer=True,
            passive_contact_joint_event_observer_same_trace=True,
            capture_selected_active_traces=True,
            eval_trace_file='eval_trajectories.npz',
            eval_technical_fault_status='HOLD_EVAL_TECHNICAL',
            auto_scientific_recovery_claim=False),
        resume_contract=dict(
            scheduled_checkpoint_pairs=[f'U{k}' for k in sched_cps],
            collector_state_file='collector_state_resume.npz',
            resume_fidelity='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART',
            old_history_frame_reconstructed_at_u4_boundary=bool(is_resume and not is_extend),
            **(dict(saved_oldest_fifo_required=True,global_history_schedule=True) if is_extend else {}),
            future_checkpoints_save_lossless_oldest_old_history=True,
            note=('Continuation from authenticated paired checkpoint with exact saved FIFO; MJX solver warmstart is not serialized.' if is_extend else ('Continuation from authenticated paired U4 (cp_u4_0128_1048576.npz + cp_u4_0128_1048576_collector.npz; '
                  'rejected U5 collector_state_resume.npz strictly excluded). Non-bit-exact due to unserialized MJX solver '
                  'warmstart and approximated oldest 74D FIFO frame on tick>=11 first control only; future U6/U8 checkpoints '
                  'save obs_oldest_old_history (8192x74) for lossless obs boundary reconstruction.' if is_resume else
                  'Paired learner+collector snapshots written at U2/U4/U8 (saving obs_oldest_old_history for lossless obs boundary); '
                  'MJX internal solver warmstart buffers are NOT serialized so future continuation is non-bit-exact'))),
        resource_contract=dict(
            watchdog_s=7200,max_vram_mib=11673,max_vram_pct=95,
            max_output_mib=512,max_log_mib=16,min_free_disk_gib=4,min_avail_ram_gib=1))

    plan_raw=rt.canonical(plan);digest=rt.sha(plan_raw)
    if is_plan:
        print(('IARL_HUMANUP_M1_HF5_RESUME_PLAN_ZERO_NATIVE=1' if is_resume else 'IARL_HUMANUP_M1_HF5_RUN_PLAN_ZERO_NATIVE=1'),flush=True)
        print('IARL_HUMANUP_M1_RUN_SHA256='+digest,flush=True)
        print(plan_raw.decode(),flush=True)
        return

    # Strictly verify exact fresh PPO/resume plan digest BEFORE any native import!
    req_dig=args[-1]
    need(req_dig==digest,'M1_S1_HF5_PPO_DIGEST_MISMATCH')
    need(digest!=HUMANUP_M1_S1_HF5_FINAL_REF_DIGEST,'M1_S1_HF5_PPO_STALE_CHECK_DIGEST')
    need(digest!=HUMANUP_M1_S1_HF5_U4_RESUME_DIGEST,'M1_S1_HF5_PPO_STALE_PARENT_DIGEST')
    need(digest!=HUMANUP_M1_S1_HF5_PPO_PRIOR_HOLD_DIGEST,'M1_S1_HF5_PPO_STALE_HOLD_DIGEST')
    need(digest!=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U9_HOLD_DIGEST,'M1_S1_HF5_PPO_STALE_U9_HOLD_DIGEST')
    need(digest!=HUMANUP_M1_S1_HF5_EXTEND_U10_PLAN,'M1_S1_HF5_PPO_STALE_U11_HOLD_DIGEST')
    need(digest!=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_U11_B_DIGEST,'M1_S1_HF5_PPO_STALE_U11_B_HOLD_DIGEST')
    need(digest!=HUMANUP_M1_S1_HF5_EXTEND_U24_PLAN,'M1_S1_HF5_PPO_STALE_U26_OOM_DIGEST')
    need(digest!=HUMANUP_M1_S1_HF5_EXTEND_PRIOR_BOOT_ENV_DIGEST,'M1_S1_HF5_PPO_STALE_BOOT_ENV_HOLD_DIGEST')
    if is_extend:
        alloc_ok,alloc_errs=humanup_m1_hf5_allocator_env_check()
        need(alloc_ok,'M1_HF5_EXTEND_ALLOCATOR_ENV:'+','.join(alloc_errs))
    slot_pfx=('iarl_humanup_m1_s1_hf5_ppo_resume_' if is_resume else 'iarl_humanup_m1_s1_hf5_ppo_run_')
    slot=rt.STORAGE/(slot_pfx+digest)
    need(not slot.exists() and not slot.is_symlink(),'M1_S1_HF5_PPO_DIGEST_CONSUMED')
    slot.mkdir(mode=0o700,exist_ok=False)
    rt.write(slot/'plan.json',plan_raw)
    need(rt.sha((slot/'plan.json').read_bytes())==digest,'M1_S1_HF5_PPO_PLAN_READBACK')
    print('IARL_HUMANUP_M1_RUN_SHA256='+digest,flush=True)

    # Mutable accounting state declared before try so HOLD / exception NEVER misreports committed updates!
    p_acc=(u4_ref_ev['parent_accounting'] if is_resume else None)
    p_ppo_u=(int(p_acc['parent_ppo_updates']) if is_resume else 0)
    p_hist_u=(int(p_acc['parent_history_updates']) if is_resume else 0)
    p_rma=(int(p_acc['parent_rma_counter']) if is_resume else 0)
    p_norm_u=(int(p_acc['parent_normalizer_updates']) if is_resume else 0)
    p_comm_rows=(int(p_acc['parent_committed_ppo_trained_rows']) if is_resume else 0)
    p_phys_disp=(int(p_acc['parent_physical_dispatched_controls']) if is_resume else 0)
    p_phys_subs=(int(p_acc['parent_physical_actual_substeps']) if is_resume else 0)
    p_col_u=(int(p_acc['parent_collected_unrolls']) if is_resume else 0)
    p_comp_u=(int(p_acc['parent_completed_unrolls']) if is_resume else 0)
    p_disc_u5=(int(p_acc['parent_discarded_u5_rows']) if is_resume else 0)

    warn_records=[];unroll_logs=[];checkpoints={}
    attempted_ppo=0;accepted_ppo=0;committed_ppo=0
    attempted_hist=0;accepted_hist=0;committed_hist=0
    rma_counter_int=p_rma;norm_updates_int=p_norm_u
    collected_unrolls=0;completed_unrolls=0;u1_partial_commit=False;partial_history_commit_unroll=None
    collector_return_incomplete=False
    physical_dispatched=0;physical_substeps=0
    technical_valid_rows=0;attempted_learner_rows=0
    committed_ppo_rows=0;committed_hist_rows=0
    last_cp=(f'U{start_u}' if is_resume else None);last_committed_unroll_after_cp=start_u
    last_durable_unroll=int(start_u);last_durable_pair=None;active_rolling_pair=None
    last_committed_col_host=None;last_committed_norm_updates=p_norm_u
    u1_val_report=None;resume_obs_audit=None;resume_restore_audit=None
    resume_receipt=None;hold_learner_receipt=None;hold_pair_receipt=None
    tech_fault_report=None;fault_witness_receipt=None
    eval_report=None;eval_traces_receipt=None;model_run_sha=None
    start_param_sha=None
    status='INIT';stop_reason='initialized';phase='INIT'
    t_all0=time.monotonic()

    def record_warnings(stage,caught):
        for w in caught:
            warn_records.append(dict(stage=stage,category=w.category.__name__,
                message=str(w.message),filename=str(w.filename),lineno=int(w.lineno)))

    def accounting_dict():
        cum_ppo=p_ppo_u+committed_ppo;cum_hist=p_hist_u+committed_hist
        cum_ppo_rows=p_comm_rows+committed_ppo_rows
        return dict(
            continuation_from_u4=bool(is_resume and not is_extend),
            **(dict(continuation_from_unroll=start_u,extension_cap_unroll=128) if is_extend else {}),
            # Per-invocation (this run only) counts
            run_collected_unrolls=int(collected_unrolls),
            run_completed_unrolls=int(completed_unrolls),
            run_physical_dispatched_controls=int(physical_dispatched),
            run_physical_actual_substeps=int(physical_substeps),
            run_technical_valid_rows=int(technical_valid_rows),
            run_attempted_learner_rows=int(attempted_learner_rows),
            run_committed_ppo_trained_rows=int(committed_ppo_rows),
            run_committed_history_trained_rows=int(committed_hist_rows),
            run_attempted_ppo_updates=int(attempted_ppo),run_accepted_ppo_updates=int(accepted_ppo),
            run_committed_ppo_updates=int(committed_ppo),
            run_attempted_history_updates=int(attempted_hist),run_accepted_history_updates=int(accepted_hist),
            run_committed_history_updates=int(committed_hist),
            # Parent counts (0 for fresh runs; exact hQEaoBCP U1..U4 + discarded U5 for U4 resume)
            parent_collected_unrolls=int(p_col_u),parent_completed_unrolls=int(p_comp_u),
            parent_committed_ppo_trained_rows=int(p_comm_rows),parent_discarded_u5_rows=int(p_disc_u5),
            parent_physical_dispatched_controls=int(p_phys_disp),parent_physical_actual_substeps=int(p_phys_subs),
            parent_ppo_updates=int(p_ppo_u),parent_history_updates=int(p_hist_u),
            parent_rma_counter=int(p_rma),parent_normalizer_updates=int(p_norm_u),
            # Cumulative totals (identical to run counts on fresh runs; parent + run on resume)
            collected_unrolls=int(p_col_u+collected_unrolls),
            completed_unrolls=int(p_comp_u+completed_unrolls),
            u1_partial_commit=bool(u1_partial_commit),
            partial_history_commit_unroll=partial_history_commit_unroll,
            collector_return_incomplete=bool(collector_return_incomplete),
            physical_dispatched_controls=int(p_phys_disp+physical_dispatched),
            physical_actual_substeps=int(p_phys_subs+physical_substeps),
            total_dispatched_controls=int(p_phys_disp+physical_dispatched),
            total_actual_substeps=int(p_phys_subs+physical_substeps),
            technical_valid_rows=int(p_comm_rows+technical_valid_rows),
            attempted_learner_rows=int(p_comm_rows+attempted_learner_rows),
            committed_ppo_trained_rows=int(cum_ppo_rows),
            committed_history_trained_rows=int(p_hist_u//exp_upd_per_u*n_envs*r_len+committed_hist_rows),
            attempted_ppo_updates=int(p_ppo_u+attempted_ppo),accepted_ppo_updates=int(p_ppo_u+accepted_ppo),
            committed_ppo_updates=int(cum_ppo),
            attempted_history_updates=int(p_hist_u+attempted_hist),accepted_history_updates=int(p_hist_u+accepted_hist),
            committed_history_updates=int(cum_hist),
            ppo_updates=int(cum_ppo),history_updates=int(cum_hist),
            optimizer_updates=int(cum_ppo+cum_hist),
            rma_counter=int(rma_counter_int),
            normalizer_updates=int(norm_updates_int),
            last_committed_checkpoint=last_cp,
            last_committed_unroll_after_cp=int(last_committed_unroll_after_cp),
            last_durable_unroll=int(last_durable_unroll))

    def _safe_record_json(primary_name,fallback_name,obj):
        target=slot/primary_name
        if target.exists() or target.is_symlink():
            target=slot/fallback_name
        if not (target.exists() or target.is_symlink()):
            rt.record(target,rt.humanup_m1_hf5_json_report_safe(obj))
        return target.name

    def _snapshot_collector_host(cstate_cur,opt_key_cur):
        es=cstate_cur['env_state']
        obs_np=np.asarray(es.obs,dtype=np.float32)
        r_arr=dict(
            qpos=np.asarray(es.data.qpos).copy(),qvel=np.asarray(es.data.qvel).copy(),
            ctrl=np.asarray(es.data.ctrl).copy(),time=np.asarray(es.data.time).copy(),
            m1_tick=np.asarray(es.info['m1_tick']).copy(),m1_index=np.asarray(es.info['m1_index']).copy(),
            m1_history=np.asarray(es.info['m1_history']).copy(),
            obs_oldest_old_history=obs_np[:,128:202].copy(),
            m1_raw=np.asarray(es.info['m1_raw']).copy(),m1_clipped=np.asarray(es.info['m1_clipped']).copy(),
            m1_last_qd=np.asarray(es.info['m1_last_qd']).copy(),m1_last_force=np.asarray(es.info['m1_last_force']).copy(),
            m1_last_height=np.asarray(es.info['m1_last_height']).copy(),m1_last_torque=np.asarray(es.info['m1_last_torque']).copy(),
            m1_chatter_run=np.asarray(es.info['m1_chatter_run']).copy(),episode_steps=np.asarray(es.info['steps']).copy(),
            episode_ticks=np.asarray(cstate_cur['episode_ticks']).copy(),term_heights=np.asarray(cstate_cur['term_heights']).copy(),
            control_counter=np.asarray(cstate_cur['control_counter']).copy(),reg_scale=np.asarray(cstate_cur['reg_scale']).copy(),
            bilat_dwell=np.asarray(cstate_cur['bilat_dwell']).copy(),rng_key=np.asarray(cstate_cur['rng_key']).copy(),
            opt_key=np.asarray(opt_key_cur).copy(),norm_mean=np.asarray(cstate_cur['norm_mean']).copy(),
            norm_var=np.asarray(cstate_cur['norm_var']).copy(),norm_count=np.asarray(cstate_cur['norm_count']).copy())
        humanup_m1_flatten_pytree('m1_hf5_ms',es.info['m1_hf5_ms'],r_arr)
        humanup_m1_flatten_pytree('m1_hf5_jnt',es.info['m1_hf5_jnt'],r_arr)
        if bool(np.isfinite(obs_np).all()):
            z74=np.zeros((74,),dtype=np.float32)
            obs_re,_=rt.humanup_m1_reconstruct_obs_from_saved_history(
                r_arr['m1_history'],r_arr['m1_tick'],r_arr['m1_index'],z74,z74,
                saved_oldest_old_history=r_arr['obs_oldest_old_history'])
            need(float(np.max(np.abs(obs_re-obs_np)))<=1e-5,'M1_S1_HF5_OBS_BOUNDARY_RECOMPOSE_ERR')
        return r_arr

    def _save_learner_state(p_cur,po_cur,ho_cur,cstate_cur,opt_key_cur,u_num,fname,*,norm_updates_override=None):
        arrays={}
        humanup_m1_flatten_pytree('params',p_cur,arrays)
        humanup_m1_flatten_pytree('ppo_opt',po_cur,arrays)
        humanup_m1_flatten_pytree('hist_opt',ho_cur,arrays)
        arrays.update(
            norm_mean=np.asarray(cstate_cur['norm_mean']),norm_var=np.asarray(cstate_cur['norm_var']),
            norm_count=np.asarray(cstate_cur['norm_count']),reg_scale=np.asarray(cstate_cur['reg_scale']),
            term_heights=np.asarray(cstate_cur['term_heights']),
            control_counter=np.asarray(cstate_cur['control_counter']),
            rma_counter=np.asarray(rma_counter_int,np.int32),
            rng_key=np.asarray(cstate_cur['rng_key']),opt_key=np.asarray(opt_key_cur),
            unroll=np.asarray(u_num,np.int32),
            ppo_updates=np.asarray(p_ppo_u+committed_ppo,np.int32),
            hist_updates=np.asarray(p_hist_u+committed_hist,np.int32),
            norm_updates=np.asarray(norm_updates_int if norm_updates_override is None else int(norm_updates_override),np.int32))
        rec=humanup_m1_save_checkpoint(slot,fname,arrays)
        need(rt.sha((slot/fname).read_bytes())==rec['sha256'],f'M1_S1_HF5_PPO_CP_READBACK:{fname}')
        return rec

    def _save_resume_state(cstate_cur,opt_key_cur,fname='collector_state_resume.npz',*,host_arrays=None):
        r_arr=(_snapshot_collector_host(cstate_cur,opt_key_cur) if host_arrays is None else host_arrays)
        rec=humanup_m1_save_checkpoint(slot,fname,r_arr,compressed=True)
        need(rt.sha((slot/fname).read_bytes())==rec['sha256'],f'M1_S1_HF5_PPO_RESUME_READBACK:{fname}')
        rec['resume_fidelity']='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART'
        rec['obs_oldest_old_history_saved']=('obs_oldest_old_history' in r_arr)
        return rec

    runtime_boot_rec={}
    try:
        # 2) Authorized native import & exact admitted HF5 model/bank verification
        if is_extend:
            native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(
                old,extend_allocator_adapter=True,bootstrap_receipt_out=runtime_boot_rec)
            if runtime_boot_rec:
                need(runtime_boot_rec['historical_bootstrap_sha256']==plan_boot_rec['historical_bootstrap_sha256']
                     and runtime_boot_rec['active_process_allocator_env']==plan_boot_rec['active_process_allocator_env'],
                     'M1_S1_HF5_PPO_BOOT_PLAN_RUN_PARITY')
        else:
            native,jax,jp,mjx,episode,vmap=humanup_m1_native_import(old)
        need(rt.canonical(native)==rt.canonical(r5_plan['native']),'M1_S1_HF5_PPO_NATIVE_DRIFT')
        rt.write(slot/'source_contract.json',source_raw)

        mj,m_f,raw_b_f=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,
                                  m1_stage1_hf_map=True,m1_stage1_hf_profile='hf4_upper_support')
        need(bool(raw_b_f.get('stage1_hf_map')) and bool(raw_b_f.get('guard_self_coverage_verified')),'M1_S1_HF5_PPO_F_CONTRACT')
        need(int(m_f.opt.iterations)==3 and int(m_f.opt.ls_iterations)==5 and int(m_f.opt.cone)==0
             and abs(float(m_f.opt.timestep)-tr.HUMANUP_M1_PHYSICS_DT)<1e-12,'M1_S1_HF5_PPO_F_SOLVER_ABI')
        model_f_raw=rt.canonical(raw_b_f)
        model_f_sha=rt.sha(model_f_raw)
        need(model_f_sha==HUMANUP_M1_S1_HF4_REF_F_MODEL_SHA,'M1_S1_HF5_PPO_F_MODEL_DRIFT')
        rt.write(slot/'parent_f_model.json',model_f_raw)

        _,m_run,raw_b_run=load_model(old,old['cp3_pd'],apply_nvcc=False,m1_spec=source,
                                     m1_stage1_hf_map=True,m1_stage1_hf_profile='hf5_self_margin')
        need(bool(raw_b_run.get('stage1_hf_map')) and bool(raw_b_run.get('guard_self_coverage_verified'))
             and raw_b_run.get('stage1_hf_profile')=='hf5_self_margin'
             and len(raw_b_run.get('mapped_self_pair_indices',[]))==8,'M1_S1_HF5_PPO_DERIVED_CONTRACT')
        model_run_raw=rt.canonical(raw_b_run)
        model_run_sha=rt.sha(model_run_raw)
        need(model_run_sha==HUMANUP_M1_S1_HF5_FINAL_REF_MODEL_SHA,'M1_S1_HF5_PPO_MODEL_DRIFT')
        model_diff_vs_f=humanup_m1_compare_compiled_models_f_vs_hf5(
            m_f,m_run,raw_b_run['mapped_self_pair_indices'])
        need(model_diff_vs_f['verified'],'M1_S1_HF5_PPO_MODEL_DIFF_FAIL')
        lim_c=np.asarray(raw_b_run['limits'],dtype=np.float64)
        lim_s=np.asarray(raw_b_run['source_reward_limits'],dtype=np.float64)
        need(lim_c.shape==(23,2) and float(np.max(np.abs(lim_c-lim_s)))<=1e-12,'M1_S1_HF5_PPO_JOINT_RANGE_DRIFT')
        rt.record(slot/'model_diff_vs_f.json',model_diff_vs_f)
        need(rt.sha((slot/'model_diff_vs_f.json').read_bytes())==HUMANUP_M1_S1_HF5_FINAL_REF_PINS['model_diff_vs_f.json'],
             'M1_S1_HF5_PPO_MODEL_DIFF_SHA')
        print('IARL_HUMANUP_M1_MODEL_RECEIPT_OK '+model_run_sha,flush=True)
        rt.write(slot/'model.json',model_run_raw)

        act_b_run,act_t_run=humanup_m1_r43_treatment(raw_b_run)
        need({k:v for k,v in act_t_run.items() if k!='effective_binding_sha256'}==
             {k:v for k,v in treatment_r5.items() if k!='effective_binding_sha256'},'M1_S1_HF5_PPO_TREATMENT_DRIFT')
        rt.record(slot/'control_treatment.json',act_t_run)
        need(rt.sha((slot/'control_treatment.json').read_bytes())==HUMANUP_M1_S1_HF5_FINAL_REF_PINS['control_treatment.json'],
             'M1_S1_HF5_PPO_TREATMENT_SHA')

        active_bank,reset_audit=tr.humanup_m1_audit_and_repair_reset_bank(
            mj,m_run,bank_r5,act_b_run,pen_gate_m=float(HUMANUP_M1_R2_GATES['contact_penetration_m']))
        need((not reset_audit['correction_applied']) and reset_audit['byte_identical_to_parent'],'M1_S1_HF5_PPO_BANK_UNMODIFIED')
        save_npz(slot,'teacher_reset_bank.npz',active_bank)
        need(rt.sha((slot/'teacher_reset_bank.npz').read_bytes())==HUMANUP_M1_S1_HF4_REF_BANK_SHA,'M1_S1_HF5_PPO_BANK_SHA')

        joint_abort_vec,joint_env_manifest=rt.humanup_m1_stage1_joint_envelope(act_b_run['joints'],act_b_run['limits'])
        body_group_ids,body_group_manifest=rt.humanup_m1_body_ground_groups(mj,m_run,act_b_run)
        params=rt.humanup_m1_rma_init(jax,jp,jax.random.PRNGKey(rt.HUMANUP_M1_STAGE1_ENV_MAP_INIT_SEED))
        nm0=jp.zeros((868,),jp.float32);nv0=jp.ones((868,),jp.float32);nc0=jp.asarray(0.,jp.float32)
        def param_digest(p):
            return rt.sha(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(p)))
        def norm_digest(nm,nv,nc):
            return rt.sha(np.asarray(nm,np.float32).tobytes()+np.asarray(nv,np.float32).tobytes()+np.asarray(nc,np.float32).tobytes())
        init_param_sha=param_digest(params);init_norm_sha=norm_digest(nm0,nv0,nc0)
        need(init_param_sha==HUMANUP_M1_S1_HF5_INIT_PARAM_SHA and init_norm_sha==HUMANUP_M1_S1_HF5_INIT_NORM_SHA,
             'M1_S1_HF5_PPO_INIT_POLICY_DRIFT')

        contact_decode_strict=functools.partial(humanup_m1_world_contact,strict_lt=True)
        gates_run={**HUMANUP_M1_R2_GATES,'cap_vec':act_b_run['caps']}
        keys5=humanup_m1_key_bank(jax,jp)
        env_prod,_=rt.humanup_m1_native_environment(
            jax,jp,mjx,m_run,active_bank,act_b_run,contact_decode_strict,HUMANUP_M1_R2_GATES,
            diagnostic=False,r5=True,body_group_ids=body_group_ids,
            stage1_env_mapping=True,joint_abort_vec=joint_abort_vec,
            stage1_hf_map=True,stage1_hf5=True,
            hf5_ground_gross_m=rt.HUMANUP_M1_S1_HF5_GROUND_GROSS_M,
            hf5_self_gross_m=rt.HUMANUP_M1_S1_HF5_SELF_GROSS_M,
            hf5_self_shadow_only=True,
            hf5_floor_residual_allowance=is_extend)
        task_prod=episode(vmap(env_prod),episode_length=rt.HUMANUP_M1_TIMEOUT,action_repeat=1)
        with warnings.catch_warnings(record=True) as cw:
            warnings.simplefilter('always')
            tpl5_prod=jax.jit(task_prod.reset)(keys5)
        record_warnings('template_reset',cw)
        need(np.array_equal(np.asarray(tpl5_prod.info['m1_index']),np.arange(5)),'M1_S1_HF5_PPO_TPL_IDX')
        f_tpl_prod=jax.tree_util.tree_map(lambda x:x[0] if x.ndim and x.shape[0]==5 else x,tpl5_prod)
        s_tpl_prod=jax.tree_util.tree_map(lambda x:x[4] if x.ndim and x.shape[0]==5 else x,tpl5_prod)
        # Exact canonical fallen witness heights (matching HF5 checker terrain_runtime.py L9706-13; NEVER m1_last_height!)
        reset_fallen_rz=float(np.asarray(f_tpl_prod.info['m1_witness']['root_height']))
        reset_fallen_hz=float(np.asarray(f_tpl_prod.info['m1_witness']['head'][1]))
        need(reset_fallen_rz>0.01 and reset_fallen_hz>0.05,'M1_S1_HF5_PPO_CANONICAL_REF_HEIGHTS')
        del tpl5_prod;jax.clear_caches()

        # Initialize or restore 8,192 continuous lanes & PPORMA learner state
        geom_names_list=([mj.mj_id2name(m_run,mj.mjtObj.mjOBJ_GEOM,i) for i in range(int(m_run.ngeom))]
                         if (mj is not None and hasattr(m_run,'ngeom')) else None)
        known_pairs_run=(rt.humanup_m1_hf5_known_pair_sets(act_b_run,m_run)
                         if (is_extend and 'floor_id' in act_b_run) else None)
        if known_pairs_run is not None and 'self_pairs' in act_b_run:
            need(len(known_pairs_run['floor_pairs'])==15
                 and len(known_pairs_run['mapped_self_pairs'])==8
                 and len(known_pairs_run['other_self_pairs'])==89,'M1_S1_HF5_KNOWN_PAIR_COUNTS')
        ppo_opt_tpl=rt.humanup_m1_adam_init(jax,jp,params,rt.HUMANUP_M1_PPO_GROUPS,rt.HUMANUP_M1_PPO_LR)
        hist_opt_tpl=rt.humanup_m1_adam_init(jax,jp,params,rt.HUMANUP_M1_HIST_GROUPS,rt.HUMANUP_M1_PPO_LR)
        if is_resume:
            params=humanup_m1_unflatten_pytree('params',params,u4_lrn_arr,xp=jp)
            ppo_opt=humanup_m1_unflatten_pytree('ppo_opt',ppo_opt_tpl,u4_lrn_arr,xp=jp)
            hist_opt=humanup_m1_unflatten_pytree('hist_opt',hist_opt_tpl,u4_lrn_arr,xp=jp)
            start_param_sha=param_digest(params)
            need(start_param_sha==parent_param,'M1_S1_HF5_RESUME_PARAM_SHA_DRIFT')
            need(int(ppo_opt['step'])==p_ppo_u and int(hist_opt['step'])==p_hist_u,'M1_S1_HF5_RESUME_OPT_STEP')
            rma_counter=jp.asarray(int(u4_lrn_arr['rma_counter']),jp.int32)
            need(int(rma_counter)==p_rma,'M1_S1_HF5_RESUME_RMA_COUNTER')
            opt_key=jp.asarray(u4_lrn_arr['opt_key'],jp.uint32)
            nm=jp.asarray(u4_lrn_arr['norm_mean'],jp.float32)
            nv=jp.asarray(u4_lrn_arr['norm_var'],jp.float32)
            nc=jp.asarray(u4_lrn_arr['norm_count'],jp.float32)
            need(abs(float(np.asarray(nc))-humanup_m1_hf5_norm_count(n_envs,r_len*start_u))<0.5,'M1_S1_HF5_RESUME_NORM_COUNT')
            # Reconstruct MJX Data from exact saved U4 qpos/qvel/ctrl/time (ZERO mjx.step!)
            qpos_r=jp.asarray(u4_col_arr['qpos'],jp.float32)
            qvel_r=jp.asarray(u4_col_arr['qvel'],jp.float32)
            ctrl_r=jp.asarray(u4_col_arr['ctrl'],jp.float32)
            time_r=jp.asarray(u4_col_arr['time'],jp.float32)
            d_restored=jax.jit(jax.vmap(env_prod.m1_reconstruct_data))(qpos_r,qvel_r,ctrl_r,time_r)
            w_restored=jax.jit(jax.vmap(env_prod.m1_pub_witness))(d_restored)
            need(float(np.max(np.abs(np.asarray(d_restored.qpos)-np.asarray(u4_col_arr['qpos']))))<=1e-6
                 and float(np.max(np.abs(np.asarray(d_restored.qvel)-np.asarray(u4_col_arr['qvel']))))<=1e-6
                 and float(np.max(np.abs(np.asarray(d_restored.ctrl)-np.asarray(u4_col_arr['ctrl']))))<=1e-6
                 and float(np.max(np.abs(np.asarray(d_restored.time)-np.asarray(u4_col_arr['time']))))<=1e-6,
                 'M1_S1_HF5_RESUME_MJX_STATE_PARITY')
            # Verify proprio computed from restored physical state matches saved post-update FIFO last frame!
            raw_r=jp.asarray(u4_col_arr['m1_raw'],jp.float32)
            prop_calc=np.asarray(jax.jit(jax.vmap(env_prod.m1_proprio))(d_restored,raw_r),dtype=np.float32)
            prop_saved=np.asarray(u4_col_arr['m1_history'][:,9,:],dtype=np.float32)
            prop_err=float(np.max(np.abs(prop_calc-prop_saved)))
            need(np.isfinite(prop_err) and prop_err<=1e-3,'M1_S1_HF5_RESUME_PROPRIO_PARITY')
            # Reconstruct obs from saved m1_history (exact tick 0..10; approx oldest 74D only if tick>=11 & no saved oldest)
            fp_rst=np.asarray(f_tpl_prod.info['m1_history'][9],dtype=np.float32)
            sp_rst=np.asarray(s_tpl_prod.info['m1_history'][9],dtype=np.float32)
            obs_rec_np,resume_obs_audit=rt.humanup_m1_reconstruct_obs_from_saved_history(
                u4_col_arr['m1_history'],u4_col_arr['m1_tick'],u4_col_arr['m1_index'],fp_rst,sp_rst,
                saved_oldest_old_history=u4_col_arr.get('obs_oldest_old_history'))
            if is_extend:
                need(resume_obs_audit['used_saved_oldest_old_history'] and resume_obs_audit['n_approx_oldest_74d_lanes']==0,'M1_HF5_EXTEND_FIFO_EXACT')
            obs_rec=jp.asarray(obs_rec_np,jp.float32)
            init_obs_n=tr.humanup_m1_normalize(jp,obs_rec,nm,nv) # FROZEN U4 moments; ZERO moments update!
            # Rebuild env_state preserving exact f_tpl_prod PyTree structure (zero XLA retrace!) & ALL persistent U4 fields
            base_info=jax.tree_util.tree_map(lambda f:jp.broadcast_to(f[None],(n_envs,)+f.shape),f_tpl_prod.info)
            base_metrics=jax.tree_util.tree_map(lambda f:jp.broadcast_to(f[None],(n_envs,)+f.shape),f_tpl_prod.metrics)
            ms_tpl=jax.tree_util.tree_map(lambda f:jp.broadcast_to(f[None],(n_envs,)+f.shape),f_tpl_prod.info['m1_hf5_ms'])
            jnt_tpl=jax.tree_util.tree_map(lambda f:jp.broadcast_to(f[None],(n_envs,)+f.shape),f_tpl_prod.info['m1_hf5_jnt'])
            ms_restored=humanup_m1_unflatten_pytree('m1_hf5_ms',ms_tpl,u4_col_arr,xp=jp)
            jnt_restored=humanup_m1_unflatten_pytree('m1_hf5_jnt',jnt_tpl,u4_col_arr,xp=jp)
            reg_s=jp.asarray(u4_col_arr['reg_scale'],jp.float32)
            res_info={**base_info,
                'm1_tick':jp.asarray(u4_col_arr['m1_tick'],jp.int32),
                # EpisodeWrapper steps is float32 in the real U4 snapshot/template.
                # Match the template dtype to avoid a lax.scan carry dtype change after AutoReset.
                'steps':jp.asarray(u4_col_arr['episode_steps'],dtype=f_tpl_prod.info['steps'].dtype),
                'm1_index':jp.asarray(u4_col_arr['m1_index'],jp.int32),
                'm1_history':jp.asarray(u4_col_arr['m1_history'],jp.float32),
                'm1_raw':raw_r,
                'm1_clipped':jp.asarray(u4_col_arr['m1_clipped'],jp.float32),
                'm1_last_qd':jp.asarray(u4_col_arr['m1_last_qd'],jp.float32),
                'm1_last_force':jp.asarray(u4_col_arr['m1_last_force'],jp.float32),
                'm1_last_height':jp.asarray(u4_col_arr['m1_last_height'],jp.float32),
                'm1_last_torque':jp.asarray(u4_col_arr['m1_last_torque'],jp.float32),
                'm1_chatter_run':jp.asarray(u4_col_arr['m1_chatter_run'],jp.int32),
                'm1_regularization':jp.full((n_envs,),reg_s,jp.float32),
                'm1_witness':w_restored,
                'm1_hf5_ms':ms_restored,
                'm1_hf5_jnt':jnt_restored,
                'truncation':jp.zeros((n_envs,),jp.float32),
                'm1_physical_fault':jp.zeros((n_envs,),bool),
                'm1_source_fault':jp.zeros((n_envs,),bool),
                'm1_timeout':jp.zeros((n_envs,),bool),
                'm1_tech_fault':jp.zeros((n_envs,),bool),
                'm1_tech_cause_bits':jp.zeros((n_envs,),jp.int32),
                'm1_first_tech_substep':jp.zeros((n_envs,),jp.int32)}
            # tree_map also checks matching PyTree structure; the scan must preserve every leaf ABI.
            info_abi=jax.tree_util.tree_map(lambda a,b:a.shape==b.shape and a.dtype==b.dtype,res_info,base_info)
            need(all(jax.tree_util.tree_leaves(info_abi)),'M1_S1_HF5_RESUME_INFO_CARRY_ABI')
            init_env=f_tpl_prod.replace(
                data=d_restored,obs=obs_rec,
                reward=jp.zeros((n_envs,),jp.float32),
                done=jp.zeros((n_envs,),jp.float32),
                metrics=base_metrics,
                info=res_info)
            cstate=dict(
                env_state=init_env,obs_norm=init_obs_n,norm_mean=nm,norm_var=nv,norm_count=nc,
                reg_scale=reg_s,term_heights=jp.asarray(u4_col_arr['term_heights'],jp.float32),
                control_counter=jp.asarray(u4_col_arr['control_counter'],jp.int32),
                episode_ticks=jp.asarray(u4_col_arr['episode_ticks'],jp.int32),
                bilat_dwell=jp.asarray(u4_col_arr['bilat_dwell'],jp.int32),
                rng_key=jp.asarray(u4_col_arr['rng_key'],jp.uint32))
            resume_restore_audit=dict(
                start_param_sha256=start_param_sha,
                proprio_max_abs_err=prop_err,
                normalizer_unchanged=True,
                standing_lanes_preserved=int(np.sum(np.asarray(u4_col_arr['m1_index'])==4)),
                obs_audit=resume_obs_audit)
            del u4_lrn_arr,u4_col_arr;jax.clear_caches()
        else:
            # Fresh init uses exact same lane assignment helper as reset (standing on FIRST 1638 lanes)!
            start_param_sha=init_param_sha
            stand_frac0=jp.asarray(0.2 if (n_envs==8192 and n_standing==1638) else (float(n_standing)+1e-3)/float(n_envs),jp.float32)
            init_idx=rt.humanup_m1_reset_indices(jp,jp.arange(n_envs,dtype=jp.int32),stand_frac0,n_envs,jp.zeros((n_envs,),jp.int32))
            is_stand=(init_idx==4)
            need(int(np.sum(np.asarray(is_stand)))==int(n_standing) and int(np.sum(~np.asarray(is_stand)))==int(n_fallen),'M1_S1_HF5_INIT_STRATA_COUNTS')
            init_env=jax.tree_util.tree_map(
                lambda f,s:jp.where(is_stand.reshape((n_envs,)+(1,)*f.ndim),
                    jp.broadcast_to(s[None],(n_envs,)+s.shape),
                    jp.broadcast_to(f[None],(n_envs,)+f.shape)),f_tpl_prod,s_tpl_prod)
            init_env=init_env.replace(info={**init_env.info,'m1_index':init_idx.astype(jp.int32),
                'm1_regularization':jp.ones((n_envs,),jp.float32)})
            nm,nv,nc=tr.humanup_m1_moments(jp,nm0,nv0,jp.asarray(1.,jp.float32),init_env.obs)
            norm_updates_int=1
            init_obs_n=tr.humanup_m1_normalize(jp,init_env.obs,nm,nv)
            cstate=dict(
                env_state=init_env,obs_norm=init_obs_n,norm_mean=nm,norm_var=nv,norm_count=nc,
                reg_scale=jp.asarray(1.,jp.float32),term_heights=jp.zeros((n_envs,),jp.float32),
                control_counter=jp.asarray(0,jp.int32),episode_ticks=jp.zeros((n_envs,),jp.int32),
                bilat_dwell=jp.zeros((n_envs,),jp.int32),
                rng_key=jax.random.PRNGKey(int(rt.HUMANUP_M1_STAGE1_ENV_MAP_ROLLOUT_SEED)))
            ppo_opt=ppo_opt_tpl;hist_opt=hist_opt_tpl
            rma_counter=jp.asarray(0,jp.int32)
            opt_key=jax.random.PRNGKey(int(rt.HUMANUP_M1_SEED+500))

        collector=rt.humanup_m1_production_collector(
            jax,jp,task_prod,f_tpl_prod,s_tpl_prod,None,gates_run,
            num_envs=n_envs,rollout_len=r_len,direct_gaussian=True,stage1_hf5=True,
            freeze_normalizer=False,return_hf5_lane_trace=True,
            hf5_self_shadow_only=True,continuous_hf5_monitor=True)
        ppo_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_ppo_update(jax,jp,p,o,fb,k,c))
        dag_step_jit=jax.jit(lambda p,o,fb,k,c:rt.humanup_m1_dagger_update(jax,jp,p,o,fb,k,c))

        # 3) Continuous PPORMA training loop (global u = start_u .. max_u - 1)
        status='RUNNING';phase='TRAIN_LOOP'
        crit=HUMANUP_M1_S1_HF5_PPO_MONITOR_CRITERIA
        for u in range(start_u,max_u):
            use_hist=(u%rt.HUMANUP_M1_PPO_DAGGER_FREQ==0)
            g_ctrl_start=int(np.asarray(cstate['control_counter']))
            stand_start_n=int(np.sum(np.asarray(cstate['env_state'].info['m1_index'])==4))
            _,curr_stand_tgt=tr.humanup_m1_curriculum(np,np.asarray(cstate['reg_scale']),np.asarray(cstate['term_heights']),np.asarray(g_ctrl_start))
            open_start_8=np.asarray(cstate['env_state'].info['m1_hf5_ms']['ev_open'],dtype=bool).copy()
            open_sev25_start_8=np.asarray(cstate['env_state'].info['m1_hf5_ms']['ev_open_sev25'],dtype=bool).copy()
            tu0=time.monotonic()
            mem_before_col=(humanup_m1_hf5_device_memory_stats(jax) if is_extend else None)
            collector_return_incomplete=True
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                cstate,rollout,telem=collector(cstate,params,jp.asarray(use_hist))
                jax.block_until_ready(rollout['reward'])
            collector_return_incomplete=False
            mem_after_col=(humanup_m1_hf5_device_memory_stats(jax) if is_extend else None)
            t_col=float(time.monotonic()-tu0)
            record_warnings(f'u{u+1}_collect',cw)
            # Pop per-unroll trackers to keep cstate PyTree identical across unrolls (zero XLA retrace!)
            u_track=cstate.pop('u_track')
            tech_buf=telem.get('hf5_tech_buf')
            prov_buf=telem.get('hf5_prov_buf')
            cstate.pop('ep1_track',None)
            # Immediately account for actual physical collection & normalizer updates BEFORE monitor/GAE/SGD!
            collected_unrolls+=1
            norm_updates_int+=r_len
            physical_dispatched+=int(round(float(np.sum(np.asarray(telem['fallen']['count'])))
                                           +float(np.sum(np.asarray(telem['standing']['count'])))))
            physical_substeps+=int(np.sum(np.asarray(telem['fallen']['substeps']))
                                   +np.sum(np.asarray(telem['standing']['substeps'])))

            # Persist raw pre-reset fault witness before derived GAE/summary work can fail.
            if (bool(np.any(np.asarray(telem['technical'])))
                    or any(bool(np.any(np.asarray(v))) for v in telem.get('hf5_row_violations',{}).values())):
                tech_fault_report,wit_arrs=rt.humanup_m1_build_tech_fault_report(
                    telem,tech_buf,unroll_idx=u+1,global_ctrl_start=g_ctrl_start,
                    geom_names=geom_names_list,joints=act_b_run['joints'],
                    ground_prim_names=raw_b_run.get('ground_prims'),
                    mapped_self_pairs=raw_b_run.get('mapped_self_pairs'))
                if wit_arrs:
                    fault_witness_receipt=humanup_m1_save_checkpoint(slot,'fault_witness.npz',wit_arrs,compressed=True)
                    tech_fault_report['fault_witness_receipt']=fault_witness_receipt
                rt.record(slot/'technical_fault_report.json',tech_fault_report)

            valid_all=jp.ones((r_len,n_envs),jp.bool_)
            returns,adv_norm,adv_raw=rt.humanup_m1_gae(
                jp,rollout['reward'],rollout['value'],rollout['next_value'],
                rollout['done'],rollout['timeout'],valid_all)
            flat_batch=dict(
                obs=rollout['obs'].reshape(-1,868),
                raw=rollout['raw'].reshape(-1,23),
                mean=rollout['mean'].reshape(-1,23),
                std=rollout['std'].reshape(-1,23),
                logp=rollout['logp'].reshape(-1),
                value=rollout['value'].reshape(-1),
                returns=returns.reshape(-1),
                adv=adv_norm.reshape(-1),
                valid=valid_all.reshape(-1),
                fallen_mask=rollout['fallen_mask'].reshape(-1))
            rew_roll=rollout['reward']
            u_sum=rt.humanup_m1_stage1_hf5_summarize_unroll(
                telem,u_track,cstate['env_state'],adv_raw,adv_norm,rew_roll,u+1,t_col,
                reset_fallen_rz=reset_fallen_rz,reset_fallen_hz=reset_fallen_hz,
                joints=act_b_run['joints'],mapped_self_pairs=raw_b_run.get('mapped_self_pairs'),
                open_start_8=open_start_8,open_sev25_start_8=open_sev25_start_8,
                standing_lanes_start=stand_start_n,curriculum_target_standing_frac=float(curr_stand_tgt),
                geom_names=geom_names_list)
            del rollout,telem,u_track,tech_buf

            # Host exact dyadic revalidation of ALL provisional events BEFORE monitor, technical_valid_rows, and ANY SGD!
            if is_extend and prov_buf is not None:
                reval_rep=rt.humanup_m1_hf5_revalidate_provisional_ledger(
                    prov_buf,known_pairs=known_pairs_run,
                    expected_ms_im=(known_pairs_run['expected_ms_im'] if known_pairs_run is not None else 0.001),
                    cone=int(getattr(m_run.opt,'cone',0)),allow_prior_floor_engineering=True,
                    geom_names=geom_names_list)
                u_sum['exact_revalidation']=reval_rep
                if not reval_rep['ok']:
                    u_sum['batch_integrity_ok']=False
                    unroll_logs.append(u_sum)
                    status='HOLD_PPO_TECHNICAL'
                    stop_reason=f"u{u+1}_exact_revalidation:{', '.join(reval_rep['reasons'])}"
                    del prov_buf;break
            del prov_buf

            # Pre-grad / pre-SGD batch & normalizer integrity checks (NO silent clipping or repair!)
            nm_np=np.asarray(cstate['norm_mean']);nv_np=np.asarray(cstate['norm_var'])
            nc_val=float(np.asarray(cstate['norm_count']))
            exp_nc=humanup_m1_hf5_norm_count(n_envs,r_len*(start_u+collected_unrolls))
            std_b_np=np.asarray(flat_batch['std']);p_std_np=np.asarray(params['std'])
            batch_check_reasons=[]
            for bk in ('obs','raw','mean','std','logp','value','returns','adv'):
                if not bool(np.isfinite(np.asarray(flat_batch[bk])).all()):
                    batch_check_reasons.append(f'nonfinite_batch:{bk}')
            if not bool(np.isfinite(np.asarray(rew_roll)).all()) or not bool(np.isfinite(np.asarray(adv_raw)).all()):
                batch_check_reasons.append('nonfinite_reward_or_raw_adv')
            if float(np.min(std_b_np))<=0. or float(np.min(p_std_np))<=0.:
                batch_check_reasons.append('nonpositive_std')
            if (not bool(np.isfinite(nm_np).all())) or (not bool(np.isfinite(nv_np).all())) or (not np.isfinite(nc_val)):
                batch_check_reasons.append('nonfinite_normalizer')
            elif float(np.min(nv_np))<0.:
                batch_check_reasons.append('negative_normalizer_var')
            elif abs(nc_val-exp_nc)>0.5:
                batch_check_reasons.append(f'normalizer_count_mismatch({nc_val}!={exp_nc})')
            if batch_check_reasons:
                u_sum['batch_integrity_ok']=False;u_sum['batch_integrity_reasons']=batch_check_reasons
                unroll_logs.append(u_sum);status='HOLD_PPO_TECHNICAL';stop_reason=f'u{u+1}_batch_integrity:'+', '.join(batch_check_reasons);break
            u_sum['batch_integrity_ok']=True

            # Prospective monitor BEFORE expensive U1 pure-grad or SGD! (Carry valid parent U1..U4 history on resume)
            mon=humanup_m1_stage1_hf5_ppo_monitor(parent_u1_u4_hist+unroll_logs+[u_sum],require_floor_res_tol=is_extend)
            u_sum['monitor']=mon
            if mon['status']!='CONTINUE':
                unroll_logs.append(u_sum);status=mon['status'];stop_reason=mon['reason'];break
            technical_valid_rows+=int(n_envs*r_len)

            # U1 pre-SGD validation on THE EXACT SAME collected rollout (fresh runs ONLY; NOT repeated on U4 resume!)
            if (not is_resume) and u==0:
                mb_size=(n_envs*r_len)//rt.HUMANUP_M1_PPO_MINIBATCHES
                mb_idx=jp.arange(mb_size,dtype=jp.int32)
                sub0={k:v[mb_idx] for k,v in flat_batch.items()}
                mu_chk,_,_,_=rt.humanup_m1_rma_apply(jax,jp,params,sub0['obs'],history=True)
                std_chk=jp.broadcast_to(params['std'],mu_chk.shape)
                logp_chk,ent_chk=rt.humanup_m1_gaussian(jp,mu_chk,std_chk,sub0['raw'])
                logp_err=float(np.max(np.abs(np.asarray(logp_chk-sub0['logp']))))
                ratio_err=float(np.max(np.abs(np.asarray(jp.exp(logp_chk-sub0['logp']))-1.)))
                ent_err=float(abs(float(np.mean(np.asarray(ent_chk)))-23.*.5*math.log(2.*math.pi*math.e)))
                # Exact source same-actor KL formula using recomputed behavior mean & std vs stored mu & std
                kl_same_vec=jp.sum(jp.log(std_chk/sub0['std']+1e-5)+(sub0['std']**2+
                    (sub0['mean']-mu_chk)**2)/(2.*std_chk**2)-.5,axis=-1)
                kl_same_err=float(abs(float(np.mean(np.asarray(kl_same_vec)))-23.*math.log(1.+1e-5)))
                eval_loss,eval_hloss,_=rt.humanup_m1_rma_losses(jax,jp,params,sub0,jp.asarray(0,jp.int32))
                with warnings.catch_warnings(record=True) as cw:
                    warnings.simplefilter('always')
                    p_l,_,p_g=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                        jax,jp,p,fb,ix,jp.asarray(0,jp.int32),mode='ppo',microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES))(params,flat_batch,mb_idx)
                    h_l,_,h_g=jax.jit(lambda p,fb,ix:rt.humanup_m1_rma_minibatch_grad(
                        jax,jp,p,fb,ix,jp.asarray(0,jp.int32),mode='history',microbatches=rt.HUMANUP_M1_PPO_MICROBATCHES))(params,flat_batch,mb_idx)
                    jax.block_until_ready(h_l)
                record_warnings('u1_pre_sgd_pure_grad',cw)
                def _gn(t):return float(np.sqrt(sum(np.sum(np.asarray(x,dtype=np.float64)**2) for x in jax.tree_util.tree_leaves(t))))
                p_g_fin=all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(p_g))
                h_g_fin=all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(h_g))
                p_par=float(abs(float(p_l)-float(eval_loss)));h_par=float(abs(float(h_l)-float(eval_hloss)))
                u1_ok=bool((not u_sum['technical_fault']) and p_g_fin and h_g_fin
                           and logp_err<=crit['direct_gaussian_logp_max_abs_err']
                           and ratio_err<=crit['direct_gaussian_ratio_max_abs_err']
                           and kl_same_err<=crit['direct_gaussian_kl_same_max_abs_err']
                           and ent_err<=crit['direct_gaussian_entropy_max_abs_err']
                           and p_par<=crit['pure_grad_loss_parity_max_abs_err']
                           and h_par<=crit['pure_grad_loss_parity_max_abs_err']
                           and _gn(p_g['actor'])>0. and _gn(p_g['critic'])>0. and _gn(p_g['std'])>0.
                           and _gn(p_g['history'])==0. and _gn(h_g['history'])>0.
                           and param_digest(params)==init_param_sha)
                u1_val_report=dict(
                    ok=u1_ok,validated_same_rollout=True,
                    sgd_attempted_on_validated_rollout=False,
                    sgd_committed_on_validated_rollout=False,
                    logp_max_abs_err=logp_err,ratio_max_abs_err=ratio_err,
                    same_actor_kl_err=kl_same_err,entropy_err=ent_err,
                    ppo_loss_parity=p_par,history_loss_parity=h_par,
                    ppo_grad_norm=_gn(p_g),history_grad_norm=_gn(h_g),
                    ppo_grad_finite=p_g_fin,history_grad_finite=h_g_fin)
                del sub0,p_g,h_g
                if not u1_ok:
                    u_sum['u1_pre_sgd_validation']=u1_val_report
                    unroll_logs.append(u_sum);status='HOLD_PPO_TECHNICAL';stop_reason='u1_pre_sgd_validation_failed';break

            # Production PPORMA learner step (20 PPO Adam/unroll + 20 hist Adam on it0) with full post-update validation
            opt_key,k_ppo,k_dag=jax.random.split(opt_key,3)
            tu1=time.monotonic()
            exp_upd=int(rt.HUMANUP_M1_PPO_EPOCHS*rt.HUMANUP_M1_PPO_MINIBATCHES)
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                attempted_ppo+=exp_upd
                attempted_learner_rows+=int(n_envs*r_len)
                if u==0 and u1_val_report is not None:u1_val_report['sgd_attempted_on_validated_rollout']=True
                params_p,ppo_opt_p,rma_c_p,pm=ppo_step_jit(params,ppo_opt,flat_batch,k_ppo,rma_counter)
                jax.block_until_ready(pm['loss'])
                p_ok,p_reasons=humanup_m1_validate_learner_update(
                    jax,params,ppo_opt,rma_counter,params_p,ppo_opt_p,rma_c_p,pm,
                    mode='ppo',expected_updates=exp_upd,lr_bounds=(1e-5,1e-2))
                if not p_ok:
                    t_upd=float(time.monotonic()-tu1);record_warnings(f'u{u+1}_update',cw)
                    u_sum.update(history_actor=bool(use_hist),update_wall_s=t_upd,finite=False,
                        ppo_update_validation_failed=p_reasons)
                    unroll_logs.append(u_sum);status='HOLD_PPO_NONFINITE';stop_reason=f'u{u+1}_ppo_invalid:'+','.join(p_reasons);break
                params,ppo_opt,rma_counter=params_p,ppo_opt_p,rma_c_p
                accepted_ppo+=int(pm['updates']);committed_ppo+=int(pm['updates'])
                committed_ppo_rows+=int(n_envs*r_len);rma_counter_int=int(rma_counter)
                if u==0 and u1_val_report is not None:u1_val_report['sgd_committed_on_validated_rollout']=True
                hm=None
                if use_hist:
                    attempted_hist+=exp_upd
                    params_h,hist_opt_h,rma_c_h,hm=dag_step_jit(params,hist_opt,flat_batch,k_dag,rma_counter)
                    jax.block_until_ready(hm['hist_loss'])
                    h_ok,h_reasons=humanup_m1_validate_learner_update(
                        jax,params,hist_opt,rma_counter,params_h,hist_opt_h,rma_c_h,hm,
                        mode='history',expected_updates=exp_upd,fixed_lr=float(rt.HUMANUP_M1_PPO_LR))
                    if not h_ok:
                        # PPO already committed cleanly! Retain actual PPO commit & mark partial history unroll honestly.
                        partial_history_commit_unroll=u+1
                        u1_partial_commit=(u==0)
                        last_committed_unroll_after_cp=u+1
                        t_upd=float(time.monotonic()-tu1);record_warnings(f'u{u+1}_update',cw)
                        u_sum.update(history_actor=bool(use_hist),update_wall_s=t_upd,finite=False,
                            u1_partial_commit=bool(u==0),partial_history_commit_unroll=u+1,history_update_validation_failed=h_reasons,
                            ppo_updates_cum=p_ppo_u+committed_ppo,hist_updates_cum=p_hist_u+committed_hist,rma_counter=rma_counter_int)
                        unroll_logs.append(u_sum);status='HOLD_PPO_NONFINITE';stop_reason=f'u{u+1}_history_invalid:'+','.join(h_reasons);break
                    params,hist_opt,rma_counter=params_h,hist_opt_h,rma_c_h
                    accepted_hist+=int(hm['updates']);committed_hist+=int(hm['updates'])
                    committed_hist_rows+=int(n_envs*r_len);rma_counter_int=int(rma_counter)
            t_upd=float(time.monotonic()-tu1)
            record_warnings(f'u{u+1}_update',cw)
            del flat_batch
            std_np=np.asarray(params['std'])
            u1=u+1;completed_unrolls+=1;last_committed_unroll_after_cp=u1
            last_committed_col_host=_snapshot_collector_host(cstate,opt_key)
            last_committed_norm_updates=int(norm_updates_int)
            u_sum.update(
                history_actor=bool(use_hist),update_wall_s=t_upd,
                ppo_updates_cum=p_ppo_u+committed_ppo,hist_updates_cum=p_hist_u+committed_hist,
                rma_counter=rma_counter_int,normalizer_updates_cum=norm_updates_int,
                normalizer_count=float(cstate['norm_count']),regularization_scale=float(cstate['reg_scale']),
                ppo_metrics={k:float(v) for k,v in pm.items()},
                hist_metrics=({k:float(v) for k,v in hm.items()} if hm is not None else None),
                per_stratum_kl_clip_note='microbatch_stratum_means_approximate_if_unequal_stratum_counts',
                action_std=dict(min=float(std_np.min()),mean=float(std_np.mean()),max=float(std_np.max())),
                param_sha256=param_digest(params),finite=True)
            unroll_logs.append(u_sum)
            camp_sfx=(f' campaign={u1}/128 rem_rows={(128-u1)*n_envs*r_len}' if is_extend else '')
            print(f'IARL_M1_HF5_PPO_UNROLL {u1}/{max_u} ppo={p_ppo_u+committed_ppo} hist={p_hist_u+committed_hist} rma={rma_counter_int} '
                  f'sps={u_sum["sps"]:.0f} f_rz={u_sum["fallen"]["max_root_z"]:.3f} '
                  f'f_M={u_sum["fallen"]["milestones"]["m_dwell3_lanes"]} f_E={u_sum["fallen"]["milestones"]["e_dwell3_lanes"]} '
                  f'nr_unres={u_sum["self_event_monitor"]["lanes_near_rsum_unresolved_term_or_end"]} '
                  f'lr={float(pm["lr_after"]):.2e} kl={float(pm["kl_mean"]):.4f}{camp_sfx}',flush=True)

            if u1 in sched_cps:
                cp_ctrl=u1*r_len;cp_trans=cp_ctrl*n_envs
                cp_name=f'cp_u{u1}_{cp_ctrl:04d}_{cp_trans}.npz'
                col_name=('collector_state_resume.npz' if u1==max_u else f'cp_u{u1}_{cp_ctrl:04d}_{cp_trans}_collector.npz')
                lrn_rec=_save_learner_state(params,ppo_opt,hist_opt,cstate,opt_key,u1,cp_name)
                col_rec=_save_resume_state(cstate,opt_key,col_name,host_arrays=last_committed_col_host)
                if u1==max_u:resume_receipt=col_rec
                cp_rec=dict(
                    checkpoint=f'U{u1}',file=cp_name,collector_file=col_name,
                    unroll=u1,controls_per_lane=cp_ctrl,transitions=cp_trans,
                    ppo_updates=p_ppo_u+committed_ppo,history_updates=p_hist_u+committed_hist,rma_counter=rma_counter_int,
                    normalizer_updates=norm_updates_int,normalizer_count=float(cstate['norm_count']),
                    control_counter=int(cstate['control_counter']),
                    param_sha256=u_sum['param_sha256'],
                    receipt=lrn_rec,collector_receipt=col_rec,
                    resume_fidelity='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART')
                rt.record(slot/f'cp_u{u1}_receipt.json',cp_rec)
                checkpoints[f'U{u1}']=cp_rec;last_cp=f'U{u1}'
                if is_extend:
                    active_rolling_pair,last_durable_pair=humanup_m1_hf5_publish_rolling_pair(
                        slot,u1=u1,ctrl=cp_ctrl,trans=cp_trans,save_learner_fn=None,save_collector_fn=None,
                        meta_dict={},prev_rolling=active_rolling_pair,is_scheduled_cp=True,sched_rec=cp_rec)
                else:
                    last_durable_pair=cp_rec
                last_durable_unroll=int(u1)
                last_committed_col_host=None
            elif is_extend and partial_history_commit_unroll is None:
                cp_ctrl=u1*r_len;cp_trans=cp_ctrl*n_envs
                roll_meta=dict(
                    ppo_updates=p_ppo_u+committed_ppo,history_updates=p_hist_u+committed_hist,
                    rma_counter=rma_counter_int,normalizer_updates=norm_updates_int,
                    normalizer_count=float(cstate['norm_count']),control_counter=int(cstate['control_counter']),
                    param_sha256=u_sum['param_sha256'],u1_near_rsum_baseline=1,
                    last_two_valid_unrolls=[int(x['unroll']) for x in (parent_u1_u4_hist+unroll_logs)[-2:]],
                    prefix_accounting=accounting_dict())
                active_rolling_pair,last_durable_pair=humanup_m1_hf5_publish_rolling_pair(
                    slot,u1=u1,ctrl=cp_ctrl,trans=cp_trans,
                    save_learner_fn=lambda fn:_save_learner_state(params,ppo_opt,hist_opt,cstate,opt_key,u1,fn),
                    save_collector_fn=lambda fn:_save_resume_state(cstate,opt_key,fn,host_arrays=last_committed_col_host),
                    meta_dict=roll_meta,prev_rolling=active_rolling_pair,is_scheduled_cp=False)
                last_durable_unroll=int(u1)
            # Release transient per-unroll device refs explicitly (keep cstate, params, opts, RNG/FIFO).
            del returns,adv_norm,adv_raw,valid_all,rew_roll,pm,hm
            if is_extend:
                u_sum['device_memory']=dict(
                    before_collect=mem_before_col,after_collect=mem_after_col,
                    after_cleanup=humanup_m1_hf5_device_memory_stats(jax))
        else:
            # 4) Block completed cleanly (paired final CP + collector_state_resume.npz already durable!): run independent 68-episode eval
            phase='FINAL_EVAL'
            last_committed_col_host=None
            del collector,ppo_step_jit,dag_step_jit;jax.clear_caches()
            t_ev0=time.monotonic()
            with warnings.catch_warnings(record=True) as cw:
                warnings.simplefilter('always')
                eval_report,raw_eval_traces=rt.humanup_m1_evaluate_policy(
                    jax,jp,task_prod,f_tpl_prod,s_tpl_prod,None,params,
                    cstate['norm_mean'],cstate['norm_var'],gates_run,
                    capture_traces=True,direct_gaussian=True,stage1_hf5=True,hf5_self_shadow_only=True,
                    known_pairs=known_pairs_run,
                    expected_ms_im=(known_pairs_run['expected_ms_im'] if known_pairs_run is not None else 0.001),
                    cone=int(getattr(m_run.opt,'cone',0)),geom_names=geom_names_list,
                    allow_prior_floor_engineering=True)
            t_ev=float(time.monotonic()-t_ev0)
            record_warnings('final_eval',cw)
            eval_arrays,eval_trace_index=humanup_m1_hf5_pack_eval_traces(
                eval_report,raw_eval_traces,bank=active_bank,digest=digest,
                model_sha=model_run_sha,param_sha=param_digest(params))
            del raw_eval_traces
            eval_traces_receipt=humanup_m1_save_checkpoint(slot,'eval_trajectories.npz',eval_arrays,compressed=True)
            del eval_arrays
            eval_report['eval_wall_s']=t_ev
            eval_report['eval_trace_index']=eval_trace_index
            eval_report['eval_trajectories_receipt']=eval_traces_receipt
            rt.record(slot/'eval_report.json',eval_report)
            eval_any_tech=bool(eval_report['privileged']['decision_gates']['any_technical_fault']
                               or eval_report['history']['decision_gates']['any_technical_fault'])
            if eval_any_tech:
                status='HOLD_EVAL_TECHNICAL'
                stop_reason=f'final_eval_technical_fault_training_u{max_u}_retained'
            else:
                status='RUN_COMPLETE_REVIEW_SCIENCE'
                stop_reason=f'u{max_u}_budget_completed_cleanly'
            total_wall=float(time.monotonic()-t_all0)
            rt.record(slot/'training_metrics.json',dict(
                schema='IARL_HUMANUP_M1_STAGE1_HF5_PPO_METRICS_1',
                run_name=plan['run_name'],plan_sha256=digest,status=status,phase=phase,reason=stop_reason,
                continuation_from_u4=bool(is_resume and not is_extend),
                init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
                start_param_sha256=start_param_sha,final_param_sha256=param_digest(params),
                resume_restore_audit=resume_restore_audit,
                u1_pre_sgd_validation=u1_val_report,
                accounting=accounting_dict(),
                unrolls=unroll_logs,checkpoints=checkpoints,
                collector_resume=resume_receipt,eval_trajectories=eval_traces_receipt,
                eval_wall_s=t_ev,total_wall_s=total_wall,
                warning_count=len(warn_records),warning_origins=warn_records[:64]))
            rt.record(slot/'complete.json',dict(
                status=status,phase=phase,reason=stop_reason,run_name=plan['run_name'],
                roadmap_stage=plan['roadmap_stage'],plan_sha256=digest,
                derived_model_sha256=model_run_sha,init_param_sha256=init_param_sha,
                start_param_sha256=start_param_sha,final_param_sha256=param_digest(params),
                resume_restore_audit=resume_restore_audit,
                **accounting_dict(),
                transitions=int(p_comm_rows+committed_ppo_rows),
                transitions_definition='cumulative_unique_ppo_committed_training_rows_not_multiplied_by_epochs',
                checkpoints=checkpoints,collector_resume=resume_receipt,
                eval_trajectories=eval_traces_receipt,
                resume_fidelity='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART',
                u1_pre_sgd_validation=u1_val_report,
                eval_summary={k:({kk:vv for kk,vv in v.items() if kk!='episodes'} if isinstance(v,dict) else v)
                              for k,v in eval_report.items()},
                eval_wall_s=t_ev,wall_s=total_wall,
                training_authorized=True,scientific_recovery=False,
                unique_reset_states=2,warning_count=len(warn_records)))
            print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
            return

        # Early HOLD inside training loop: save halted collector for forensics AND preserve latest committed pair separately!
        resume_receipt=_save_resume_state(cstate,opt_key,'collector_state_resume.npz')
        resume_receipt['collector_from_halted_unroll']=True
        resume_receipt['do_not_pair_with_committed_learner_for_resume']=True
        if (committed_ppo+committed_hist)>0 and (f'U{start_u+completed_unrolls}' not in checkpoints or partial_history_commit_unroll is not None):
            use_prev_col=(last_committed_col_host is not None and partial_history_commit_unroll is None)
            u_comm=(int(partial_history_commit_unroll) if partial_history_commit_unroll is not None else start_u+completed_unrolls)
            hold_learner_receipt=_save_learner_state(
                params,ppo_opt,hist_opt,
                (dict(norm_mean=last_committed_col_host['norm_mean'],norm_var=last_committed_col_host['norm_var'],
                      norm_count=last_committed_col_host['norm_count'],reg_scale=last_committed_col_host['reg_scale'],
                      term_heights=last_committed_col_host['term_heights'],control_counter=last_committed_col_host['control_counter'],
                      rng_key=last_committed_col_host['rng_key']) if use_prev_col else cstate),
                (last_committed_col_host['opt_key'] if use_prev_col else opt_key),
                u_comm,'hold_committed_learner.npz',
                norm_updates_override=(last_committed_norm_updates if use_prev_col else None))
            hold_learner_receipt['partial_commit_after_last_scheduled_cp']=True
            hold_learner_receipt['partial_history_commit_unroll']=partial_history_commit_unroll
            if use_prev_col:
                hold_col_rec=_save_resume_state(cstate,opt_key,'hold_committed_collector.npz',host_arrays=last_committed_col_host)
                hold_pair_receipt=dict(
                    checkpoint=f'HOLD_COMMITTED_U{u_comm}',file='hold_committed_learner.npz',
                    collector_file='hold_committed_collector.npz',unroll=u_comm,
                    ppo_updates=p_ppo_u+committed_ppo,history_updates=p_hist_u+committed_hist,
                    rma_counter=rma_counter_int,
                    normalizer_updates=int(last_committed_norm_updates),
                    control_counter=int(last_committed_col_host['control_counter']),
                    normalizer_count=float(last_committed_col_host['norm_count']),
                    param_sha256=param_digest(params),
                    receipt=hold_learner_receipt,collector_receipt=hold_col_rec,
                    resume_fidelity='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART')
                rt.record(slot/'hold_committed_pair_receipt.json',hold_pair_receipt)
        total_wall=float(time.monotonic()-t_all0)
        _safe_record_json('training_metrics.json','training_metrics_error.json',dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF5_PPO_METRICS_1',
            run_name=plan['run_name'],plan_sha256=digest,status=status,phase=phase,reason=stop_reason,
            continuation_from_u4=bool(is_resume and not is_extend),
            init_param_sha256=init_param_sha,init_norm_sha256=init_norm_sha,
            start_param_sha256=start_param_sha,final_param_sha256=param_digest(params),
            resume_restore_audit=resume_restore_audit,
            historical_bootstrap_verification=(runtime_boot_rec or plan_boot_rec),
            u1_pre_sgd_validation=u1_val_report,
            technical_fault_report=tech_fault_report,
            fault_witness_receipt=fault_witness_receipt,
            accounting=accounting_dict(),
            unrolls=unroll_logs,checkpoints=checkpoints,
            last_durable_pair=last_durable_pair,
            hold_committed_learner=hold_learner_receipt,
            hold_committed_pair=hold_pair_receipt,
            collector_resume=resume_receipt,total_wall_s=total_wall,
            warning_count=len(warn_records),warning_origins=warn_records[:64]))
        _safe_record_json('complete.json','complete_error.json',dict(
            status=status,phase=phase,reason=stop_reason,run_name=plan['run_name'],
            roadmap_stage=plan['roadmap_stage'],plan_sha256=digest,
            derived_model_sha256=model_run_sha,init_param_sha256=init_param_sha,
            start_param_sha256=start_param_sha,final_param_sha256=param_digest(params),
            resume_restore_audit=resume_restore_audit,
            historical_bootstrap_verification=(runtime_boot_rec or plan_boot_rec),
            **accounting_dict(),
            transitions=int(p_comm_rows+committed_ppo_rows),
            transitions_definition='cumulative_unique_ppo_committed_training_rows_not_multiplied_by_epochs',
            checkpoints=checkpoints,last_durable_pair=last_durable_pair,
            hold_committed_learner=hold_learner_receipt,
            hold_committed_pair=hold_pair_receipt,
            technical_fault_report_written=(tech_fault_report is not None),
            fault_witness_receipt=fault_witness_receipt,
            collector_resume=resume_receipt,
            resume_fidelity='PARTIAL_COLLECTOR_STATE_NO_MJX_SOLVER_WARMSTART',
            u1_pre_sgd_validation=u1_val_report,
            wall_s=total_wall,
            training_authorized=True,scientific_recovery=False,
            unique_reset_states=2,warning_count=len(warn_records)))
        print('IARL_HUMANUP_M1_STATUS='+status,flush=True)
    except Exception as exc:
        # Honest accounting on unexpected exception: NEVER overwrite existing final receipt or falsely report 0 Adam!
        total_wall=float(time.monotonic()-t_all0)
        _safe_record_json('training_metrics.json','training_metrics_error.json',dict(
            schema='IARL_HUMANUP_M1_STAGE1_HF5_PPO_METRICS_1',
            run_name=plan['run_name'],plan_sha256=digest,status='HOLD_PPO_TECHNICAL',phase=phase,
            error=type(exc).__name__,detail=str(exc)[:512],
            continuation_from_u4=bool(is_resume and not is_extend),
            resume_restore_audit=resume_restore_audit,
            historical_bootstrap_verification=(runtime_boot_rec or plan_boot_rec),
            u1_pre_sgd_validation=u1_val_report,accounting=accounting_dict(),
            unrolls=unroll_logs,checkpoints=checkpoints,
            last_durable_pair=last_durable_pair,
            hold_committed_learner=hold_learner_receipt,
            hold_committed_pair=hold_pair_receipt,
            fault_witness_receipt=fault_witness_receipt,
            collector_resume=resume_receipt,eval_trajectories=eval_traces_receipt,
            total_wall_s=total_wall,
            warning_count=len(warn_records),warning_origins=warn_records[:64]))
        _safe_record_json('complete.json','complete_error.json',dict(
            status='HOLD_PPO_TECHNICAL',phase=phase,stage=status,error=type(exc).__name__,
            detail=str(exc)[:512],run_name=plan['run_name'],
            roadmap_stage=plan['roadmap_stage'],plan_sha256=digest,
            derived_model_sha256=model_run_sha,
            historical_bootstrap_verification=(runtime_boot_rec or plan_boot_rec),
            **accounting_dict(),
            transitions=int(p_comm_rows+committed_ppo_rows),
            transitions_definition='cumulative_unique_ppo_committed_training_rows_not_multiplied_by_epochs',
            checkpoints=checkpoints,last_durable_pair=last_durable_pair,
            hold_committed_learner=hold_learner_receipt,
            hold_committed_pair=hold_pair_receipt,
            fault_witness_receipt=fault_witness_receipt,
            collector_resume=resume_receipt,eval_trajectories=eval_traces_receipt,
            wall_s=total_wall,
            training_authorized=True,scientific_recovery=False,
            warning_count=len(warn_records)))
        raise


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--humanup-m1-review':humanup_m1_review(sys.argv[2:])
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf5-run-plan','--humanup-m1-s1-hf5-run','--humanup-m1-s1-hf5-resume-plan','--humanup-m1-s1-hf5-resume-run','--humanup-m1-s1-hf5-extend-plan','--humanup-m1-s1-hf5-extend-run'):
        humanup_m1_stage1_hf5_ppo(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf5-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf5-final-plan','--humanup-m1-s1-hf5-final-check'):
        humanup_m1_stage1_hf5_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf5-final-',''),phase2_only=True,hf5_self_margin=True)
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf5-p2-plan','--humanup-m1-s1-hf5-p2-check'):
        humanup_m1_stage1_hf5_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf5-p2-',''),phase2_only=True)
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf5-plan','--humanup-m1-s1-hf5-check'):
        humanup_m1_stage1_hf5_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf5-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf4-plan','--humanup-m1-s1-hf4-check'):
        humanup_m1_stage1_hf3_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf4-',''),revision='hf4')
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf3-plan','--humanup-m1-s1-hf3-check'):
        humanup_m1_stage1_hf3_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf3-',''),revision='hf3')
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf3-pop-plan','--humanup-m1-s1-hf3-pop-check'):
        humanup_m1_stage1_hf3_pop_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf3-pop-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf2-plan','--humanup-m1-s1-hf2-check'):
        humanup_m1_stage1_hf_v2_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf2-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-hf-plan','--humanup-m1-s1-hf-check'):
        humanup_m1_stage1_hf_map_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-hf-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-s1-env-plan','--humanup-m1-s1-env-check'):
        humanup_m1_stage1_env_map_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-s1-env-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-ppo-p3-act-plan','--humanup-m1-ppo-p3-act-check'):
        humanup_m1_ppo_p3_actuator_check(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-ppo-p3-act-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-ppo-p3-plan','--humanup-m1-ppo-p3-check','--humanup-m1-ppo-p3-run-plan','--humanup-m1-ppo-p3-run'):
        humanup_m1_ppo_p3(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-ppo-p3-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-ppo-p2-plan','--humanup-m1-ppo-p2-check','--humanup-m1-ppo-p2-run-plan','--humanup-m1-ppo-p2-run'):
        humanup_m1_ppo_p2(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-ppo-p2-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-ppo-p1-plan','--humanup-m1-ppo-p1-check','--humanup-m1-ppo-p1-run-plan','--humanup-m1-ppo-p1-run'):
        humanup_m1_ppo_p1(sys.argv[2:],mode=sys.argv[1].replace('--humanup-m1-ppo-p1-',''))
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-r5-plan','--humanup-m1-r5-check'):humanup_m1_native(sys.argv[2:],check=sys.argv[1]=='--humanup-m1-r5-check',r5=True)
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-r4-r3-plan','--humanup-m1-r4-r3-check'):humanup_m1_native(sys.argv[2:],check=sys.argv[1]=='--humanup-m1-r4-r3-check',r43=True)
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-r4-r2-plan','--humanup-m1-r4-r2-check'):humanup_m1_native(sys.argv[2:],check=sys.argv[1]=='--humanup-m1-r4-r2-check',r42=True)
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-r4-plan','--humanup-m1-r4-check'):humanup_m1_native(sys.argv[2:],check=sys.argv[1]=='--humanup-m1-r4-check',r4=True)
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-r3-plan','--humanup-m1-r3-check'):humanup_m1_native(sys.argv[2:],check=sys.argv[1]=='--humanup-m1-r3-check',r3=True)
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-m1-plan','--humanup-m1-check'):humanup_m1_native(sys.argv[2:],check=sys.argv[1]=='--humanup-m1-check')
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-r3-plan','--humanup-r3-check'):humanup_r3(sys.argv[2:],check=sys.argv[1]=='--humanup-r3-check')
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-r2-plan','--humanup-r2-check'):humanup_r2(sys.argv[2:],check=sys.argv[1]=='--humanup-r2-check')
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-p1-plan','--humanup-p1-check'):humanup_p1(sys.argv[2:],check=sys.argv[1]=='--humanup-p1-check')
    elif len(sys.argv)>1 and sys.argv[1] in ('--humanup-ppo-plan','--humanup-ppo-run','--humanup-ppo-resume-plan','--humanup-ppo-resume-run'):humanup_ppo(sys.argv[2:],run=sys.argv[1].endswith('-run'),resume='-resume-' in sys.argv[1])
    elif len(sys.argv)>1 and sys.argv[1]=='--humanup-reference':humanup_reference_export(sys.argv[2:])
    elif len(sys.argv)>1 and sys.argv[1]=='--humanup-p0':humanup_p0(sys.argv[2:])
    elif len(sys.argv)>1 and sys.argv[1] in ('--plan-r4','--check-r4','--plan-r4-r2','--check-r4-r2','--plan-r5','--check-r5','--plan-r4-r3','--check-r4-r3'):r4_main(sys.argv[1:])
    elif len(sys.argv)>1 and sys.argv[1] in ('--plan-r2','--check-r2','--plan-r3','--check-r3'):r2_main(sys.argv[1:])
    else:main(sys.argv[1:])
