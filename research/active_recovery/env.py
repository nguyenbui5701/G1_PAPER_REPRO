"""Distinct, deliberately held native adapter. Import only in qualified GPU process."""
from m463_coverage_env import PTRClearHeldCoverageJoystick,PTRRedHeldCoverageJoystick,r11_sample
import jax.numpy as jp
from . import config as c
from .state import fields_init,sample_pack
from .reward import transition
from .runtime import constructor_admission
from .instrumentation import source_row

class IARLHeldCoverageJoystick(PTRClearHeldCoverageJoystick):
    def __init__(self,*,config):
        constructor_admission(self,config)  # unconditional HOLD in R2
        PTRRedHeldCoverageJoystick.__init__(self,arm='ctrl',config=config)
    def reset(self,rng):
        state=super().reset(rng)
        return state.replace(info={**state.info,**fields_init(jp)})
    def step(self,state,action):
        old={k:state.info[c.PREFIX+k] for k in c.CARRY}
        pre,_,pg=sample_pack(jp,r11_sample(jp,self.mjx_model,state.data,(self._left_foot_geom_id,self._right_foot_geom_id),self._floor_geom_id))
        quat=state.data.qpos[3:7]
        after=super().step(state,action)
        info=dict(after.info)
        post,safe,ng=sample_pack(jp,r11_sample(jp,self.mjx_model,after.data,(self._left_foot_geom_id,self._right_foot_geom_id),self._floor_geom_id))
        safe=safe&~(info['r12_foot_foot']>0)
        w=dict(pre_sample=pre,post_sample=post,quat=quat,
               pre_valid=pg.astype(jp.int32),post_valid=ng.astype(jp.int32),safe=safe.astype(jp.int32),
               track_l=after.metrics['reward/tracking_lin_vel'],track_a=after.metrics['reward/tracking_ang_vel'])
        carry,out=transition(jp,old,w,source_row(jp,info))
        info.update({c.PREFIX+k:v for k,v in {**w,**carry,**out}.items()})
        return after.replace(info=info,reward=out['delivered'])
