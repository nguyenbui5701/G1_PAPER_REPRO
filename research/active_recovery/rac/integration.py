"""Held LC1 extension; never changes old source, actor or actuator commands."""
from functools import lru_cache
from . import core
from ..lc import held as h, integration as lc

LC_BLOB = '4993aed1a2c0eeb91aa41fcb3837b023ef5ccff8'
ACTUATORS = tuple(side+'_'+joint+'_joint' for side in ('left','right')
                  for joint in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll'))
ACTUATORS += ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')
ACTUATORS += tuple(side+'_'+joint+'_joint' for side in ('left','right')
                   for joint in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow',
                                 'wrist_roll','wrist_pitch','wrist_yaw'))
assert len(ACTUATORS) == core.N


def verify_lc():
    from pathlib import Path
    if h.git_blob(Path(lc.__file__).read_bytes()) != LC_BLOB:
        raise RuntimeError('RAC_LC_SOURCE_PIN')


def layout_from_model(environment, model, clampctrl_bit):
    """Read-only host layout check. Actual dependency/DR binding remains held."""
    import numpy as np
    f = np.float32
    if (int(model.nu) != core.N or int(model.njnt) != 30 or int(model.nq) != 36
            or int(model.nv) != 35 or int(model.na) != 0
            or tuple(model.actuator(k).name for k in range(core.N)) != ACTUATORS
            or tuple(model.joint(k+1).name for k in range(core.N)) != ACTUATORS):
        raise RuntimeError('RAC_NATIVE_NAMES')
    trn = np.asarray(model.actuator_trnid)
    if (trn.shape != (core.N,2) or not np.array_equal(trn[:,0], np.arange(1,30))
            or not np.all(np.asarray(model.actuator_trntype) == 0)
            or not np.array_equal(np.asarray(model.jnt_qposadr)[1:], np.arange(7,36))
            or not np.array_equal(np.asarray(model.jnt_dofadr)[1:], np.arange(6,35))
            or not np.all(np.asarray(model.jnt_type)[1:] == 3)
            or type(clampctrl_bit) is not int or clampctrl_bit != 128
            or int(model.opt.disableflags) & clampctrl_bit):
        raise RuntimeError('RAC_NATIVE_TRANSMISSION')
    # Pinned MuJoCo 3.2.7: joint transmission, fixed gain and affine bias.
    gear,gain,bias=(np.asarray(getattr(model,k)) for k in
                    ('actuator_gear','actuator_gainprm','actuator_biasprm'))
    if (gear.shape!=(29,6) or not np.array_equal(gear[:,0],np.ones(29))
            or np.any(gear[:,1:]!=0) or gain.shape!=(29,10) or bias.shape!=(29,10)
            or not np.isfinite(gain).all() or not np.isfinite(bias).all()
            or not np.all(gain[:,0]>0) or np.any(bias[:,0]!=0)
            or not np.array_equal(bias[:,1],-gain[:,0]) or np.any(bias[:,2:]!=0)
            or not np.all(np.asarray(model.actuator_dyntype)==0)
            or not np.all(np.asarray(model.actuator_gaintype)==0)
            or not np.all(np.asarray(model.actuator_biastype)==1)):
        raise RuntimeError('RAC_POSITION_SERVO')
    bounds = np.asarray(model.actuator_ctrlrange, dtype=f)
    limited = np.asarray(model.actuator_ctrllimited)
    pose = np.asarray(environment._default_pose)
    scale = np.asarray(environment._config.action_scale, dtype=f)
    if (pose.shape != (core.N,) or pose.dtype != f or not np.isfinite(pose).all()
            or scale.shape != () or not np.isfinite(scale) or scale != f(.5)):
        raise RuntimeError('RAC_NATIVE_CALIBRATION')
    for prefix, count in (('actuator_ctrl',29),('actuator_force',29),('jnt_',30)):
        # jnt_range/jnt_limited versus actuator_*range/limited.
        names = (prefix+'range', prefix+'limited')
        a,b = (np.asarray(getattr(model,n)) for n in names)
        if (a.shape != (count,2) or b.shape != (count,) or not np.isfinite(a).all()
                or not np.all((b==0)|(b==1)) or not np.all(a[b!=0,1] > a[b!=0,0])):
            raise RuntimeError('RAC_NATIVE_RANGE '+prefix)
    m,z,ok = core.envelope(np, pose, bounds, limited)
    if not bool(ok):
        raise RuntimeError('RAC_NATIVE_ENVELOPE')
    # Immutable calibration; the actual randomizer axes also need separate admission.
    result = tuple(np.array(a, copy=True) for a in (pose,scale,bounds,limited.astype(np.int32)))
    for a in result:
        a.setflags(write=False)
    return result


def bind_layout(environment, model, clampctrl_bit):
    """Bind once to the actual compiled host model, never construct an environment."""
    if getattr(environment,'_rac_layout',None) is not None:
        raise RuntimeError('RAC_LAYOUT_REUSE')
    from ..v3.env import bind_native_layout
    bind_native_layout(environment,model)
    layout=layout_from_model(environment,model,clampctrl_bit)
    environment._rac_layout=layout
    return layout


def check_dr_layout(environment, model, axes):
    """All range/mapping fields must be unbatched and unchanged by randomization."""
    import numpy as np
    if getattr(environment,'_rac_layout',None) is None:
        raise RuntimeError('RAC_DR_NO_LAYOUT')
    fields=('actuator_ctrlrange','actuator_ctrllimited','actuator_forcerange',
            'actuator_forcelimited','actuator_trnid','actuator_trntype',
            'actuator_dyntype','actuator_gaintype','actuator_biastype',
            'actuator_gainprm','actuator_biasprm','actuator_gear',
            'jnt_range','jnt_limited','jnt_type','jnt_qposadr','jnt_dofadr')
    # MJX 3.2.7 dataclasses: only jax.Array fields are pytree leaves.
    # Static ndarray metadata is copied into the axes tree, not replaced by None.
    dynamic={'actuator_ctrlrange','actuator_forcerange','actuator_gainprm',
             'actuator_biasprm','actuator_gear','jnt_range'}
    for k in fields:
        a=np.asarray(getattr(environment.mjx_model,k))
        b=np.asarray(getattr(model,k))
        axis=getattr(axes,k)
        if k in dynamic:
            axis_ok=axis is None
        else:
            q=np.asarray(axis)
            axis_ok=q.shape==a.shape and q.dtype==a.dtype and q.tobytes()==a.tobytes()
        if not axis_ok or a.shape!=b.shape or a.dtype!=b.dtype or a.tobytes()!=b.tobytes():
            raise RuntimeError('RAC_DR_FIELD '+k)
    flag=int(environment.mjx_model.opt.disableflags)
    if int(axes.opt.disableflags)!=flag or int(model.opt.disableflags)!=flag or flag&128:
        raise RuntimeError('RAC_DR_DISABLEFLAGS')
    _,_,bounds,limited=environment._rac_layout
    if not np.array_equal(np.asarray(model.actuator_ctrlrange),bounds) or not np.array_equal(np.asarray(model.actuator_ctrllimited),limited):
        raise RuntimeError('RAC_DR_CALIBRATION')
    return fields


def make_environment(base, xp, r11_sample):
    """Source-local capture before AutoReset. Constructor stays hard-held."""
    verify_lc()
    parent = lc.make_environment(base, xp, r11_sample)
    class HeldRAC(parent):
        def __init__(self, *, config):
            raise RuntimeError('RAC_CONSTRUCTOR_HOLD')
        def reset(self, rng):
            state = super().reset(rng)
            return state.replace(info={**state.info, core.FIELDS[0]:xp.int32(0),
                                       core.FIELDS[1]:xp.float32(0)})
        def step(self, state, action):
            if getattr(self,'_rac_layout',None) is None:
                raise RuntimeError('RAC_LAYOUT_NOT_ADMITTED')
            pose,scale,bounds,limited = (xp.asarray(a) for a in self._rac_layout)
            after = super().step(state, action)
            x = dict(after.info)
            # Actual retained native control, never post-AutoReset data.
            r = xp.asarray(self.mjx_model.actuator_ctrlrange)
            l = xp.asarray(self.mjx_model.actuator_ctrllimited)
            mask,z,ok = core.envelope(xp, after.data.ctrl, r, l)
            ok = ok & xp.all(core.exact(xp,r,bounds)) & xp.all(l==limited)
            ok = ok & xp.all(core.exact(xp,self._default_pose,pose))
            ok = ok & core.exact(xp,xp.asarray(self._config.action_scale,dtype=xp.float32),scale)
            ok = ok & ((mask!=0)==(x['r12_ctrl_excess']>0))
            x[core.FIELDS[0]] = xp.where(ok,mask,xp.int32(-1))
            x[core.FIELDS[1]] = xp.where(ok,z,xp.float32(float('nan')))
            reward,_ = core.apply(xp,after.reward,x['iarl3_eligible'],ok&(x['iarl3_bad']==0),z)
            return after.replace(info=x,reward=reward)
    return HeldRAC


def replay_and_bind(xp, data, before, after, before_done, after_done, layout):
    """Keep LC accounting on LC reward; actual PPO consumes actual RAC reward."""
    x = data.extras['state_extras']
    pose,scale,bounds,limited = (xp.asarray(a) for a in layout)
    projected = data._replace(reward=x['iarl3_delivered'])
    bad,derived = lc.replay(xp,projected,before,after,before_done,after_done)
    tagged,credit_bad,tag,reason = lc.bind_credit(xp,projected,derived)
    o,values,old = derived
    reconstructed = core.from_action(xp,data.action,pose,scale,bounds,limited)
    guard,desired,delta = core.audit(xp,data.reward,projected.reward,x['ptr_clear_delivered'],
                                    o['eligible'],bad|credit_bad,x['r12_ctrl_excess'],
                                    x[core.FIELDS[0]],x[core.FIELDS[1]],reconstructed)
    # Keep all legacy bad masks, not just reward mismatch.
    bad = bad | credit_bad | guard
    return tagged._replace(reward=data.reward),bad,derived,tag,reason,(desired,delta)


def census(xp, data, derived, tag, reason, feedback):
    """Read-only diagnostics. Called only for committed rollout reductions."""
    x = data.extras['state_extras']; o,values,old = derived
    m,z = (x[k] for k in core.FIELDS)
    desired,delta = feedback
    e = (o['eligible']==1)
    pending = e & (o['cycle_before'] | o['cycle_start'])
    first = pending & (old['cycle_unsafe']==0) & (reason!=0)
    nom = x['m463_no_push']==1
    groups = dict(all=xp.ones_like(e),eligible=e,nominal=nom,noneligible=~e,
                  pending=pending,first=first,not_pending=e&~pending,
                  **{'phase_'+str(k):e&(o['step_phase']==k) for k in range(6)},
                  **{'motion_'+str(k):e&(x['h4_motion']==k) for k in range(6)},
                  **{'assoc_'+str(k):e&(values['event_kind']==k) for k in range(3)})
    count = lambda q: xp.sum(q,dtype=xp.int32)
    total = lambda q,v: xp.sum(xp.where(q,v,xp.float32(0)),dtype=xp.float32)
    out = {'rac_negative_rows':count(delta<0),'rac_desired_negative_rows':count(desired<0),
           'rac_desired_sum':total(e,desired),'rac_delivered_sum':total(e,delta),
           'rac_forbidden_rows':count((~e)&(delta!=0) | (delta>0) | ((delta<0)&(reason==0)))}
    net = data.reward - x['ptr_clear_delivered']
    out.update(rac_net_pos_rows=count(e&(net>0)),rac_net_neg_rows=count(e&(net<0)),
               rac_net_zero_rows=count(e&(net==0)))
    for name,q in groups.items():
        stem = 'rac_'+name+'_'
        out.update({stem+'rows':count(q),stem+'violations':count(q&(m!=0)),
                    stem+'saturated':count(q&(z==1)),stem+'z_sum':total(q,z)})
        for k in range(core.N):
            out[stem+'actuator_'+str(k)] = count(q&((m&xp.int32(1<<k))!=0))
    return out


def lc_only_shadow(xp, stop_gradient, tag, raw, normalized, lc_raw, lc_normalized):
    """Same samples and critic, separately normalized; never enters PPO loss."""
    return {k.replace('lc_loss_','rac_loss_',1).replace('base_raw','lc_raw').replace('base_normalized','lc_normalized'):v
            for k,v in lc.shadow_metrics(xp,stop_gradient,tag,raw,normalized,lc_raw,lc_normalized).items()}


def actual_feedback_metrics(xp, stop_gradient, reward, lc_reward, raw, normalized, rho, epsilon):
    """Actual RAC-negative subgroup; auxiliary statistics only."""
    reward,lc_reward,raw,normalized,rho = map(stop_gradient,(reward,lc_reward,raw,normalized,rho))
    if not (reward.shape==lc_reward.shape==raw.shape==normalized.shape==rho.shape):
        raise RuntimeError('RAC_LOSS_SCHEMA')
    q=reward<lc_reward
    clip=((normalized>0)&(rho>1+epsilon))|((normalized<0)&(rho<1-epsilon))
    count=lambda b:xp.sum(b,dtype=xp.int32)
    total=lambda v:xp.sum(xp.where(q,v,xp.float32(0)),dtype=xp.float32)
    return dict(rac_loss_negative_visits=count(q),rac_loss_negative_positive=count(q&(normalized>0)),
                rac_loss_negative_clipped=count(q&clip),rac_loss_negative_raw_sum=total(raw),
                rac_loss_negative_normalized_sum=total(normalized))


@lru_cache(maxsize=1)
def build_shadow_loss():
    from brax.training.agents.ppo import losses
    verify_lc()
    old,first = lc.SHADOW_EDITS[0]
    first = first.replace('  base_normalized = base_raw\n',
        '  _, lc_raw = compute_gae(\n'
        '      truncation=truncation, termination=termination,\n'
        "      rewards=data.extras['state_extras']['iarl3_delivered'] * reward_scaling,\n"
        '      values=baseline, bootstrap_value=bootstrap_value,\n'
        '      lambda_=gae_lambda, discount=discounting)\n'
        '  lc_normalized = lc_raw\n'
        '  base_normalized = base_raw\n',1)
    first = first.replace('  if normalize_advantage:\n',
        '  if normalize_advantage:\n'
        '    lc_normalized = (lc_raw - lc_raw.mean()) / (lc_raw.std() + 1e-8)\n',1)
    old2,second = lc.SHADOW_EDITS[1]
    second = second.replace('  return total_loss, {\n',
        '  credit_aux.update(_rac_shadow(jnp, jax.lax.stop_gradient,\n'
        "      data.extras['state_extras']['iarl_lc_credit_tag'], raw_advantages,\n"
        '      advantages, lc_raw, lc_normalized))\n'
        '  credit_aux.update(_rac_actual(jnp, jax.lax.stop_gradient, data.reward,\n'
        "      data.extras['state_extras']['iarl3_delivered'], raw_advantages,\n"
        '      advantages, rho_s, clipping_epsilon))\n'
        '  return total_loss, {\n',1)
    return h._build(losses,'compute_ppo_loss',h.BRAX_LOSSES_BLOB,
                    ((old,first),(old2,second)),{'_lc_metrics':h.credit_metrics,
                    '_lc_shadow':lc.shadow_metrics,'_rac_shadow':lc_only_shadow,'_rac_actual':actual_feedback_metrics})


def runtime(*args, **kwargs):
    raise RuntimeError('RAC_RUNTIME_HELD')
