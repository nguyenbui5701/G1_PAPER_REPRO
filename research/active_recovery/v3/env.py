"""Held native adapter; never construct or dispatch in R3."""
from . import config as c
from .state import fields_init,sample_pack
from .reward import transition
from .instrumentation import source_row

def shadow(xp,model,data,feet):
    # Existing r11_sample uses same retained geom_xpos and qpos layout.
    # Explicit root freejoint schema check (actual pinned external model unverified).
    if data.qpos.shape!=(36,) or data.qvel.shape!=(35,) or data.geom_xpos.ndim!=2 or data.geom_xpos.shape[1]!=3:
        raise RuntimeError('IARL3_SHADOW_SCHEMA')
    return (xp.stack([data.geom_xpos[j,2] for j in feet]).astype(xp.float32),
            data.qpos[2].astype(xp.float32),xp.sqrt(xp.sum(data.qvel[3:6]**2)).astype(xp.float32))

def root_layout(model):
    # Intended host admission; no native execution or model access in R3.
    import numpy as np
    if not (int(model.jnt_type[0])==0 and int(model.jnt_qposadr[0])==0 and int(model.jnt_dofadr[0])==0
            and np.array_equal(np.asarray(model.jnt_dofadr)[1:],np.arange(6,35))):
        raise RuntimeError('IARL3_ROOT_LAYOUT')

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
