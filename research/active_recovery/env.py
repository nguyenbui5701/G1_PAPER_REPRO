"""Distinct, deliberately held native adapter. Import only in qualified GPU process."""
from m463_coverage_env import PTRClearHeldCoverageJoystick,r11_sample
import jax.numpy as jp
from . import config as c
from .state import fields_init,sample_pack
from .reward import transition
from .runtime import initialize_iarl
from .instrumentation import source_row

class IARLHeldCoverageJoystick(PTRClearHeldCoverageJoystick):
    def __init__(self,*,config):
        initialize_iarl(self,config)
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


# Held opt-in functions only. The historical class/runtime never calls these.
def extension_reset(xp, state):
    from .reward_extension import binding_fields
    return state.replace(info={**state.info,**binding_fields(xp)})


def extension_native_step(xp, environment, state, action, v1_step, *, enabled,
                          rap_spec, rec_spec, episode_cap):
    """One original V1 step, then reward-only binding before AutoReset.

    The future separately admitted adapter supplies the unmodified V1 step.
    No RNG, observation, command, action, PD or native physics changes.
    """
    from .reward_extension import (binding_carry,binding_row,binding_fields,requested_reserve,
                                   EXT_PREFIX,PHYSICAL_KEYS)
    from .instrumentation import source_row
    from .state import exact
    f=xp.float32
    old=binding_carry(xp,state.info)
    def read(data):
        # Exact pinned Joystick._get_obs pelvis gravity and gyro convention.
        down=data.site_xmat[environment._pelvis_imu_site_id].T @ xp.asarray([0,0,-1],f)
        gyro=environment.get_gyro(data,'pelvis')
        if down.shape!=(3,) or gyro.shape!=(3,) or down.dtype!=f or gyro.dtype!=f:
            raise RuntimeError('EXT_NATIVE_IMU_SCHEMA')
        return down,gyro
    if not enabled:
        # Static disabled path must not depend on any new native sensor/limit.
        after=v1_step(state,action)
        info=after.info
        blank=binding_fields(xp)
        fields,reward=binding_row(xp,{k:info[c.PREFIX+k] for k in c.OUTPUT},old,
            {},{}, {k:blank[EXT_PREFIX+k] for k in PHYSICAL_KEYS},enabled=False,
            rap_spec=rap_spec,rec_spec=rec_spec,episode_cap=episode_cap)
        return after.replace(info={**info,**fields},reward=reward)
    # Read before V1 mutates its info dictionary or injects the push.
    pre_down,pre_gyro=read(state.data)
    after=v1_step(state,action)
    post_down,post_gyro=read(after.data)
    info=after.info
    v1={k:info[c.PREFIX+k] for k in c.OUTPUT}
    w={k:info[c.PREFIX+k] for k in c.WITNESS}
    source=source_row(xp,info)
    model=environment.mjx_model
    limits=xp.asarray(model.actuator_ctrlrange)
    targets=info['motor_targets']
    ctrl=after.data.ctrl
    if limits.shape!=(29,2) or targets.shape!=(29,) or ctrl.shape!=(29,):
        raise RuntimeError('EXT_NATIVE_CTRL_SCHEMA')
    _,requested_ok,valid=requested_reserve(xp,targets,limits[:,0],limits[:,1],
                                         xp.asarray(model.actuator_ctrllimited))
    # Pinned mjx_env.step writes motor_targets into ctrl at every substep.
    # Do not confuse raw requested-target feasibility with actuator force reserve.
    valid=valid & xp.all(exact(xp,targets,ctrl)) & (requested_ok==(info['r12_ctrl_excess']==0))
    valid=valid & exact(xp,after.reward,v1['delivered'])
    physical=dict(pre_down=pre_down,post_down=post_down,pre_gyro=pre_gyro,
                  post_gyro=post_gyro,requested_ok=requested_ok,valid=valid)
    fields,reward=binding_row(xp,v1,old,w,source,physical,enabled=enabled,
                              rap_spec=rap_spec,rec_spec=rec_spec,episode_cap=episode_cap)
    return after.replace(info={**info,**fields},reward=reward)


class IARLExtensionHeldCoverageJoystick(IARLHeldCoverageJoystick):
    """Distinct successor type; construction remains blocked until new admission."""
    def __init__(self,*,config):
        from .nq1 import initialize_environment
        initialize_environment(self,config)
    def reset(self,rng):
        from .nq1_core import physical_schema
        state=extension_reset(jp,super().reset(rng))
        return state.replace(info={**state.info,**physical_schema(jp)})
    def step(self,state,action):
        from .runtime import extension_specs
        from .nq1_core import physical_witness
        after=extension_native_step(jp,self,state,action,super().step,**extension_specs())
        # Sample the retained native solve epoch BEFORE the external AutoReset.
        d=after.data
        velocity=jp.concatenate((self.get_local_linvel(d,'pelvis')[:2],self.get_gyro(d,'pelvis')[2:3]))
        witness=physical_witness(jp,self.mjx_model,d,(self._left_foot_geom_id,self._right_foot_geom_id),
                                 self._floor_geom_id,self._nq1_groups,velocity)
        return after.replace(info={**after.info,**witness})


class IARLUHHeldCoverageJoystick(IARLExtensionHeldCoverageJoystick):
    """V1-only native collection; separate authorization and diagnostic fields."""
    def reset(self,rng):
        from .nq1_core import uh_control_schema
        state=super().reset(rng)
        return state.replace(info={**state.info,**uh_control_schema(jp)})

    def step(self,state,action):
        from .runtime import extension_specs
        from .nq1_core import physical_witness,uh_control_witness
        # Reuse the disabled extension transport only for the exact old schema.
        # RAP/REC never participate in actual reward or the shadow comparisons.
        spec=dict(extension_specs(),enabled=False)
        after=extension_native_step(jp,self,state,action,
            lambda s,a:IARLHeldCoverageJoystick.step(self,s,a),**spec)
        d=after.data;info=after.info
        velocity=jp.concatenate((self.get_local_linvel(d,'pelvis')[:2],self.get_gyro(d,'pelvis')[2:3]))
        physical=physical_witness(jp,self.mjx_model,d,(self._left_foot_geom_id,self._right_foot_geom_id),
                                  self._floor_geom_id,self._nq1_groups,velocity)
        control=uh_control_witness(jp,self.mjx_model,d,info['motor_targets'],
                                   info['r12_joint_excess'],info['r12_ctrl_excess'])
        return after.replace(info={**info,**physical,**{'uh_'+k:v for k,v in control.items()}})


class IARLHBudgetHeldCoverageJoystick(IARLHeldCoverageJoystick):
    """Actual candidate reward route; distinct matched authorization required."""
    def __init__(self,*,config):
        from .runtime import uhp_initialize_environment
        uhp_initialize_environment(self,config,arm='cand')
    def reset(self,rng):
        from .reward import uhp_fields
        state=super().reset(rng)
        return state.replace(info={**state.info,**uhp_fields(jp)})
    def step(self,state,action):
        from .reward import uhp_row
        # Snapshot prior carry before the single unchanged native V1 step.
        m=state.info['uhp_watermark']
        prev=state.info['iarl_stable']
        paid=state.info['iarl_completed']==1
        after=super().step(state,action)
        fields=uhp_row(jp,after.info,m,prev,paid,advance=.01)
        return after.replace(info={**after.info,**fields},reward=fields['uhp_delivered'])


class IARLUHPControlHeldCoverageJoystick(IARLHeldCoverageJoystick):
    """Exact original V1 reward; distinct matched authorization required."""
    def __init__(self,*,config):
        from .runtime import uhp_initialize_environment
        uhp_initialize_environment(self,config,arm='ctrl')
