"""Held native adapter; never construct or dispatch in R3."""
from . import config as c
from .state import fields_init,sample_pack
from .reward import transition
from .instrumentation import source_row,root_endpoint

def shadow(xp,model,data,feet):
    # Same retained native epoch and geom IDs as the original r11_sample.
    root=root_endpoint(xp,data)
    if data.geom_xpos.ndim!=2 or data.geom_xpos.shape[1]!=3 or data.geom_xpos.dtype!=xp.float32:
        raise RuntimeError('IARL3_SHADOW_SCHEMA')
    if len(feet)!=2 or feet[0]==feet[1] or any(not 0<=k<data.geom_xpos.shape[0] for k in feet):
        raise RuntimeError('IARL3_FOOT_IDS')
    return xp.stack([data.geom_xpos[j,2] for j in feet]),root[0],root[1]

def root_layout(model,feet,floor):
    """Read-only admission against actual host MjModel metadata.
    MuJoCo mjJNT_FREE=0, mjJNT_HINGE=3. No native calls here.
    Future binding must invoke this on the actual pinned model before use.
    """
    import numpy as np
    names=('jnt_type','jnt_qposadr','jnt_dofadr','jnt_bodyid')
    arr={k:np.asarray(getattr(model,k)) for k in names}
    if not (int(model.nq)==36 and int(model.nv)==35 and int(model.njnt)==30 and int(model.nbody)==31
            and all(x.shape==(30,) and x.dtype.kind in 'iu' for x in arr.values())
            and np.array_equal(arr['jnt_type'],np.r_[0,np.full(29,3)])
            and np.array_equal(arr['jnt_qposadr'],np.r_[0,np.arange(7,36)])
            and np.array_equal(arr['jnt_dofadr'],np.r_[0,np.arange(6,35)])
            and arr['jnt_bodyid'][0]==1 and np.all((arr['jnt_bodyid'][1:]>=1)&(arr['jnt_bodyid'][1:]<31))
            and np.array_equal(np.asarray(model.body_rootid),np.r_[0,np.ones(30,dtype=int)])):
        raise RuntimeError('IARL3_ROOT_LAYOUT')
    ids=tuple(int(x) for x in (*feet,floor))
    gb=np.asarray(model.geom_bodyid)
    if not (len(ids)==3 and len(set(ids))==3 and gb.shape==(int(model.ngeom),)
            and all(0<=x<int(model.ngeom) for x in ids) and gb[ids[0]]>0 and gb[ids[1]]>0 and gb[ids[2]]==0):
        raise RuntimeError('IARL3_GEOM_LAYOUT')
    if (model.joint(0).name!='floating_base_joint' or model.body(1).name!='pelvis' or
            tuple(model.geom(j).name for j in ids)!=('left_foot','right_foot','floor')):
        raise RuntimeError('IARL3_NATIVE_NAMES')
    return ids

def bind_native_layout(environment,model):
    """Held admission hook. Must receive the actual pinned native model.
    No constructor dispatch; production binding remains a separate task.
    """
    ids=root_layout(model,(environment._left_foot_geom_id,environment._right_foot_geom_id),environment._floor_geom_id)
    environment._iarl3_native_layout=ids
    return ids

def make_environment(base,xp,r11_sample):
    """Class factory avoids importing JAX or legacy env on host."""
    class IARLV3HeldCoverageJoystick(base):
        def __init__(self,*,config):
            raise RuntimeError('IARL_V3_CONSTRUCTOR_HOLD')
        def reset(self,rng):
            state=super().reset(rng)
            return state.replace(info={**state.info,**fields_init(xp)})
        def step(self,state,action):
            old={k:state.info[c.PREFIX+k] for k in c.CARRY}
            feet=(self._left_foot_geom_id,self._right_foot_geom_id)
            if getattr(self,'_iarl3_native_layout',None)!=(*feet,self._floor_geom_id):
                raise RuntimeError('IARL3_NATIVE_LAYOUT_NOT_ADMITTED')
            pre,_,pg=sample_pack(xp,r11_sample(xp,self.mjx_model,state.data,feet,self._floor_geom_id))
            z0,h0,a0=shadow(xp,self.mjx_model,state.data,feet)
            quat=state.data.qpos[3:7]
            after=super().step(state,action)
            info=dict(after.info)
            post,safe,ng=sample_pack(xp,r11_sample(xp,self.mjx_model,after.data,feet,self._floor_geom_id))
            z1,h1,a1=shadow(xp,self.mjx_model,after.data,feet)
            w=dict(pre_sample=pre,post_sample=post,quat=quat,pre_valid=pg.astype(xp.int32),
                post_valid=ng.astype(xp.int32),safe=(safe&~(info['r12_foot_foot']>0)).astype(xp.int32),
                track_l=after.metrics['reward/tracking_lin_vel'],track_a=after.metrics['reward/tracking_ang_vel'],
                pre_foot_z=z0,post_foot_z=z1,pre_root_z=h0,post_root_z=h1,pre_root_ang_norm=a0,post_root_ang_norm=a1)
            carry,out=transition(xp,old,w,source_row(xp,info))
            info.update({c.PREFIX+k:v for k,v in {**w,**carry,**{k:out[k] for k in c.OUTPUT}}.items()})
            return after.replace(info=info,reward=out['delivered'])
    return IARLV3HeldCoverageJoystick
