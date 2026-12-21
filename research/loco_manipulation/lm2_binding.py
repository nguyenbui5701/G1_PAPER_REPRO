"""Private, pinned LM2 environment projection. No upstream module mutation."""
from __future__ import annotations

import ast
from pathlib import Path
import numpy as np

from . import lm2, interface as abi
from research.active_recovery import terrain_recovery as tr
from research.active_recovery.hard30_e2_binding import extract_method


def replace(text, old, new, count=1):
    lm2.need(text.count(old)==count, "PROJECT_ANCHOR_"+old[:65])
    return text.replace(old,new)


def native_projection(name, raw):
    if name=="reset":
        raw=replace(raw, """  qpos = qpos.at[7:].set(
      qpos[7:] * jax.random.uniform(key, (29,), minval=0.5, maxval=1.5)
  )""", "  qpos = qpos.at[7:36].set(self._lm2_pose)")
        raw=replace(raw, """  qvel = qvel.at[0:6].set(
      jax.random.uniform(key, (6,), minval=-0.5, maxval=0.5)
  )""", "  # Keep the original RNG split; zero velocities by approved reset.")
        raw=replace(raw, "  data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])",
                    "  qpos = self._lm2_place(qpos)\n  data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:36])")
        raw=replace(raw,"gait_freq = jax.random.uniform(key, (1,), minval=1.25, maxval=1.5)",
                    "gait_freq = jp.full((1,), 1.375, dtype=jp.float32)")
    elif name=="_get_obs":
        raw=replace(raw,"data.qpos[7:]","data.qpos[7:36]")
        raw=replace(raw,"data.qvel[6:]","data.qvel[6:35]")
    elif name=="_get_reward":
        raw=replace(raw,"data.qpos[7:]","data.qpos[7:36]",5)
        raw=replace(raw,"data.qvel[6:]","data.qvel[6:35]")
        raw=replace(raw,"data.qacc[6:]","data.qacc[6:35]")
    elif name=="_post_init":
        raw=replace(raw,'keyframe("knees_bent").qpos[7:]','keyframe("knees_bent").qpos[7:36]')
        raw=replace(raw,"self.mj_model.jnt_range[1:]","self.mj_model.jnt_range[1:30]")
    compile(raw,"<LM2 projected joystick "+name+">","exec")
    return raw


def project_r11(raw):
    # R11 is explicitly robot CoM, not combined robot+free payload. Preserve
    # original robot mass/kinematics while using the full solve/contact arrays.
    for old,new in (
        ("xp.asarray(m.body_mass)","xp.asarray(m.body_mass)[:31]"),
        ("d.xipos.shape","d.xipos[:31].shape"),("d.cvel.shape","d.cvel[:31].shape"),
        ("d.subtree_com.shape","d.subtree_com[:31].shape"),("d.qpos.shape","d.qpos[:36].shape"),
        ("d.cvel[1:,3:]","d.cvel[1:31,3:]"),("d.cvel[1:,:3]","d.cvel[1:31,:3]"),
        ("d.xipos[1:]","d.xipos[1:31]"),
        ("xp.asarray(m.body_rootid)[1:]","xp.asarray(m.body_rootid)[1:31]"),
        ("xp.asarray(m.jnt_qposadr)[1:]","xp.asarray(m.jnt_qposadr)[1:30]"),
        ("d.qpos[7:]","d.qpos[7:36]"),("xp.asarray(m.jnt_range)[1:]","xp.asarray(m.jnt_range)[1:30]"),
        ("xp.asarray(m.jnt_limited)[1:]","xp.asarray(m.jnt_limited)[1:30]")):
        raw=replace(raw,old,new,2 if old=="d.xipos[1:]" else 1)
    compile(raw,"<LM2 R11>","exec")
    return raw


def project_range(raw):
    for old,new in (("d.qpos[7:]","d.qpos[7:36]"),
        ("xp.asarray(m.jnt_range)[1:]","xp.asarray(m.jnt_range)[1:30]"),
        ("xp.asarray(m.jnt_limited)[1:]","xp.asarray(m.jnt_limited)[1:30]")):
        raw=replace(raw,old,new)
    return raw


def top_function(raw, name):
    n=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name]
    lm2.need(len(n)==1,"FUNCTION_"+name)
    return "\n".join(raw.splitlines()[n[0].lineno-1:n[0].end_lineno])+"\n"


def project_builder(raw):
    # Retain the confirmed V1/R11/R12 call chain; change only bounded private
    # projections, reset contract and constructor hook. None of these edits
    # touch the original source files or global Joystick class.
    edits=(
      ("projected=patch(text,edits)","projected=lm2_project(name,patch(text,edits))"),
      ("    ln=dict(vars(legacy),terrain_normal=plane_normal,terrain_native_reset=reset)",
       """    sample=lm2_r11(sample)
    ln=dict(vars(legacy),terrain_normal=plane_normal,terrain_native_reset=reset)
    exec(compile(lm2_range(lm2_top(text,'r12_range_flags')),'<LM2 range>','exec'),ln)
    native_reward=project('_get_reward',())
    coverage_reward=patch(h.method(text,'CoverageJoystick','_get_reward'),(
        ('super()._get_reward(', 'lm2_original_reward(self,'),))
    ln['lm2_original_reward']=native_reward
    exec(compile(coverage_reward,'<LM2 coverage reward>','exec'),ln)"""),
      ("    exec(compile(cov,'<V1 terrain coverage>','exec'),ln)",
       "    cov=lm2_replace(cov,'after.data.qpos[7:]','after.data.qpos[7:36]')\n    exec(compile(cov,'<V1 terrain coverage>','exec'),ln)"),
      ("        _terrain_native_step=native_step",
       """        def _post_init(self):
            lm2_setup(self,joystick,raw)

        def _lm2_place(self,q):
            return lm2_place(self,q)

        _get_reward=ln['_get_reward']
        _terrain_native_step=native_step"""),
      ("return yaw if evaluation is None else jp.full_like(yaw,evaluation[0])","return yaw"),
    )
    for a,b in edits:raw=replace(raw,a,b)
    compile(raw,"<LM2 builder>","exec")
    return raw


def projected_metrics(raw):
    for a,b,c in (("m.jnt_limited[1:]","m.jnt_limited[1:30]",1),
                  ("m.jnt_range[1:,","m.jnt_range[1:30,",2),
                  ("d.qpos[7:]","d.qpos[7:36]",2)):
        raw=replace(raw,a,b,c)
    return raw


def setup_model(env, joystick, raw, geometry, files, loaded, unsupported):
    import jax.numpy as jp
    import mujoco
    from mujoco import mjx
    from mujoco_playground._src.locomotion.g1 import base
    ref=env.mj_model
    env._lm2_ref=ref
    env._lm2_pose=jp.asarray(geometry["pose_target"],jp.float32)
    env._lm2_loaded=loaded
    env._lm2_unsupported=unsupported
    if loaded:
        lm2.need(not env._config.restricted_joint_range,"RESTRICTED_RANGE")
        assets=base.get_assets()
        assets.update(files)
        model=mujoco.MjModel.from_xml_string(files["lm2_scene.xml"].decode(),assets=assets)
        model.opt.timestep=env.sim_dt
        verify_extended(ref,model)
        env._mj_model=model
        env._mjx_model=mjx.put_model(model)
    # Even unloaded resets use the independent 29-joint pose seed.
    scope=dict(vars(joystick))
    exec(compile(native_projection("_post_init",extract_method(raw,"Joystick","_post_init")),
                 "<LM2 post init>","exec"),scope)
    scope["_post_init"](env)
    env._lm2_wrist=np.array([env.mj_model.body(s+"_wrist_yaw_link").id for s in ("left","right")])
    env._lm2_pelvis=env.mj_model.body("pelvis").id
    if loaded:
        env._lm2_tray=env.mj_model.body(lm2.TRAY).id
        env._lm2_tray_geom=env.mj_model.geom(lm2.TRAY+"_geom").id
        env._lm2_pad=np.array([env.mj_model.geom(n).id for n in lm2.PAD_NAMES])
        env._lm2_forbidden=np.array([env.mj_model.geom(n).id for n in lm2.FORBIDDEN])


def verify_extended(ref,m):
    lm2.need((m.nq,m.nv,m.nu,m.njnt,m.nbody)==(43,41,29,31,32)
             and (ref.nq,ref.nv,ref.nu,ref.njnt,ref.nbody)==(36,35,29,30,31)
             and m.neq==m.nmocap==0 and int(m.opt.cone)==int(ref.opt.cone)==0,"COMPILED_DIM")
    lm2.need(m.joint(lm2.TRAY+"_joint").id==30 and m.jnt_qposadr[30]==36 and
             m.jnt_dofadr[30]==35 and m.body(lm2.TRAY).id==31,"FREE_TRAY_ADDRESS")
    for field in ("jnt_axis","jnt_range","jnt_qposadr","jnt_dofadr","jnt_limited",
                  "jnt_actfrclimited","jnt_actfrcrange","jnt_type","jnt_stiffness",
                  "body_mass","body_inertia","body_ipos","body_iquat","body_pos","body_quat",
                  "body_parentid","body_rootid","dof_damping","dof_armature","dof_frictionloss",
                  "actuator_gear","actuator_ctrlrange","actuator_ctrllimited","actuator_forcerange",
                  "actuator_forcelimited","actuator_gainprm","actuator_biasprm",
                  "actuator_trnid","actuator_trntype","actuator_gaintype","actuator_biastype"):
        a,b=np.asarray(getattr(ref,field)),np.asarray(getattr(m,field))
        lm2.need(a.shape==b[:len(a)].shape and np.array_equal(a,b[:len(a)]),"COMPILED_"+field)
    for field in ("timestep","gravity","integrator","solver","iterations","ls_iterations","cone"):
        lm2.need(np.array_equal(getattr(m.opt,field),getattr(ref.opt,field)),"OPTION_"+field)
    for i in range(ref.nkey):
        key=ref.keyframe(i).name
        lm2.need(np.allclose(ref.keyframe(key).qpos,m.keyframe(key).qpos[:36],rtol=0,atol=1e-9)
                 and np.array_equal(ref.keyframe(key).ctrl,m.keyframe(key).ctrl),"KEY_PREFIX")
    import mujoco
    pair_type=mujoco.mjtObj.mjOBJ_PAIR
    lm2.need(m.npair==ref.npair+len(lm2.PAD_NAMES)+1+len(lm2.FORBIDDEN),"PAIR_COUNT")
    for i in range(ref.npair):
        name=mujoco.mj_id2name(ref,pair_type,i)
        k=mujoco.mj_name2id(m,pair_type,name)
        lm2.need(k>=0,"ORIGINAL_PAIR_NAME")
        for field in ("dim","margin","gap","friction","solref","solimp"):
            lm2.need(np.array_equal(getattr(ref,"pair_"+field)[i],getattr(m,"pair_"+field)[k]),"PAIR_"+field)
        original={ref.geom(int(getattr(ref,"pair_"+f)[i])).name for f in ("geom1","geom2")}
        current={m.geom(int(getattr(m,"pair_"+f)[k])).name for f in ("geom1","geom2")}
        lm2.need(original==current,"PAIR_GEOM")
    for i,g in enumerate((*lm2.PAD_NAMES,"floor",*lm2.FORBIDDEN)):
        k=mujoco.mj_name2id(m,pair_type,"lm2_tray_contact_%02d"%i)
        lm2.need(k>=0,"ADDED_PAIR_NAME")
        names={m.geom(int(getattr(m,"pair_"+f)[k])).name for f in ("geom1","geom2")}
        lm2.need(names=={lm2.TRAY+"_geom",g} and int(m.pair_dim[k])==3 and
                 float(m.pair_margin[k])==0. and float(m.pair_gap[k])==0.
                 and np.allclose(m.pair_friction[k,:2],lm2.TRAY_MU,rtol=0,atol=1e-9),"ADDED_PAIR")
    lm2.need(m.nsensor==ref.nsensor and m.nsensordata==ref.nsensordata,"SENSOR_COUNT")
    for i in range(ref.nsensor):
        a=ref.sensor(i);b=m.sensor(a.name)
        for field in ("adr","dim","type","objtype","reftype"):
            lm2.need(np.array_equal(getattr(a,field),getattr(b,field)),"SENSOR_"+field)
        for typ,id_ in (("objtype","objid"),("reftype","refid")):
            ai,bi=int(np.asarray(getattr(a,id_)).item()),int(np.asarray(getattr(b,id_)).item())
            ot=int(np.asarray(getattr(a,typ)).item())
            if ai>=0 and bi>=0 and ot:
                lm2.need(mujoco.mj_id2name(ref,mujoco.mjtObj(ot),ai)==mujoco.mj_id2name(m,mujoco.mjtObj(ot),bi),"SENSOR_OBJECT")
            else:lm2.need(ai==bi,"SENSOR_REFERENCE")
    lm2.need(np.isclose(m.body_mass[31],lm2.TRAY_MASS,rtol=0,atol=1e-9)
             and np.allclose(np.sort(m.body_inertia[31]),np.sort(lm2.TRAY_MASS/12*
              (np.sum(lm2.TRAY_SIZE**2)-lm2.TRAY_SIZE**2)),rtol=0,atol=1e-9),"TRAY_MASS_INERTIA")


def place(env,q):
    import jax.numpy as jp
    if not env._lm2_loaded:return q
    # yaw-only reset; free tray is placed exactly once and thereafter integrated.
    w,_,_,z=q[3:7]
    c,s=1-2*z*z,2*w*z
    offset=jp.asarray([1.2,0.,.245] if env._lm2_unsupported else lm2.TRAY_CENTER,dtype=q.dtype)
    delta=jp.stack([c*offset[0]-s*offset[1],s*offset[0]+c*offset[1],offset[2]])
    return q.at[36:43].set(jp.concatenate([q[:3]+delta,q[3:7]]))


def build(root, cfg, geometry, files, *, loaded, unsupported=False):
    from research.active_recovery.hard30_admission import source
    # Source is read from the exact tracked repo, not mutable global monkeypatches.
    raw=source(Path(root),"research/active_recovery/terrain_recovery.py",
               "5fa0caf56ea0f3c7003592bda3f9c37c3f3a2ffa")
    ns=dict(vars(tr),lm2_project=native_projection,lm2_r11=project_r11,
            lm2_range=project_range,lm2_top=top_function,lm2_replace=replace,
            lm2_setup=lambda env,joystick,raw:setup_model(env,joystick,raw,geometry,files,loaded,unsupported),
            lm2_place=place)
    exec(compile(projected_metrics(top_function(raw,"terrain_metrics")),"<LM2 metrics>","exec"),ns)
    exec(compile(project_builder(top_function(raw,"build_native_environment")),"<LM2 constructor>","exec"),ns)
    seen=[]
    def claim(env,config):
        lm2.need(config is cfg and not seen,"CONSTRUCTOR_CLAIM")
        seen.append(env)
    env=ns["build_native_environment"](root,cfg,claim,evaluation=(0.,.2))
    lm2.need(seen==[env] and env.action_size==29 and env.n_substeps==10,"ENV_ABI")
    return env


def contact_witness(xp,geom,address,dim,frame,dist,margin,efc_force,tray,pads,floor,forbidden):
    """Vectorized pyramidal condim=3 normal-force decoder (same as R11).

    geom normal points geom1->geom2; sign on the tray is reversed if geom1
    is tray. Invalid active pairs are faults, never silently counted as support.
    """
    idx=xp.clip(address,0,efc_force.shape[0]-4)
    edges=efc_force[idx[:,None]+xp.arange(4)]
    normal=xp.sum(edges,axis=1)
    first=geom[:,0]==tray;second=geom[:,1]==tray
    pair=(first|second)&xp.all(geom>=0,axis=-1)
    other=xp.where(first,geom[:,1],geom[:,0])
    near=pair&(dist<=margin)
    active=near&(address>=0)
    vertical=xp.where(second,frame[:,0,2],-frame[:,0,2])
    valid=(dim==3)&(address<=efc_force.shape[0]-4)&xp.all(xp.isfinite(edges)&(edges>=0),axis=1)
    valid &= xp.all(xp.isfinite(frame),axis=(1,2)) & xp.all(xp.abs(
        frame@xp.swapaxes(frame,1,2)-xp.eye(3,dtype=frame.dtype))<1e-4,axis=(1,2))
    contact_ok=xp.all(~active|valid)&xp.all(~pair|(xp.isfinite(dist)&xp.isfinite(margin)))
    known=(other==floor)|xp.any(other[:,None]==pads,axis=1)|xp.any(other[:,None]==forbidden,axis=1)
    contact_ok &= xp.all(~near|known)
    loads=xp.stack([xp.sum(xp.where(active&valid&(other==p),xp.maximum(vertical,0)*normal,0.)) for p in pads])
    # Negative/off-side normals cannot become supporting force.
    floor_hit=xp.any(near&(other==floor))
    forbidden_hit=xp.any(near&xp.any(other[:,None]==forbidden,axis=1))
    return loads,floor_hit,forbidden_hit,contact_ok
