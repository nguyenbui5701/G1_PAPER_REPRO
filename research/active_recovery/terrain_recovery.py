"""V1 slope and physical fall/get-up/resume building blocks.

New task semantics must not change the pinned original V1 modules. These
functions are shared by prospective training and evaluation adapters.
There is no standalone PPO, simulator loop, runtime grant or legacy marker.
The native binding must supply actual same-episode pre-AutoReset operands.
"""
import math
from dataclasses import dataclass

FLAT, FALLEN, STABILIZE, RESUMED = range(4)


@dataclass(frozen=True)
class RecoverySpec:
    # Initial engineering proposal, not experimentally calibrated thresholds.
    fall_height: float = .35
    fall_up: float = .50
    upright_height: float = .65
    upright_up: float = .90
    max_stable_angular_speed: float = 1.0
    stable_ticks: int = 25
    resume_ticks: int = 50
    min_support_switches: int = 2
    tracking_error: float = .20
    min_motion_command: float = .10
    min_resume_speed: float = .08
    recovery_timeout_ticks: int = 500

    def __post_init__(self):
        if not (0 < self.fall_height < self.upright_height and
                -1 <= self.fall_up < self.upright_up <= 1 and
                self.max_stable_angular_speed > 0 and self.tracking_error > 0 and
                self.min_motion_command > 0 and self.min_resume_speed > 0 and
                all(type(x) is int and x > 0 for x in
                    (self.stable_ticks, self.resume_ticks, self.min_support_switches, self.recovery_timeout_ticks)) and
                self.stable_ticks + self.resume_ticks < self.recovery_timeout_ticks):
            raise ValueError("invalid recovery proposal")


def slope_quaternion(degrees):
    """MuJoCo wxyz plane rotation; +angle rises along world +X."""
    if not math.isfinite(degrees) or abs(degrees) > 20:
        raise ValueError("slope outside proposed development range")
    theta=math.radians(degrees)*.5
    return (math.cos(theta),0.,-math.sin(theta),0.)


def plane_height(x, x0, z0, degrees):
    slope_quaternion(degrees)
    return z0+(x-x0)*math.tan(math.radians(degrees))


def configure_slope_plane(mujoco, model, floor_id, degrees):
    """Configure a freshly constructed, caller-owned CPU model before MJX transfer.

    The underlying model must have the original horizontal world-body plane.
    Do not mutate the shared baseline, change gravity, or rotate sensor frames.
    Caller must rebuild MJX model and use actual contact-safe reset on this plane.
    No reset pose or model validity is inferred from this function alone.
    """
    import numpy as np
    if type(floor_id) is not int or not 0 <= floor_id < model.ngeom:
        raise ValueError("floor geometry id")
    if (int(model.geom_type[floor_id])!=int(mujoco.mjtGeom.mjGEOM_PLANE) or
        int(model.geom_bodyid[floor_id])!=0 or
        not np.array_equal(model.geom_quat[floor_id],np.array([1.,0.,0.,0.]))):
        raise ValueError("expected original horizontal world plane")
    model.geom_quat[floor_id]=slope_quaternion(degrees)
    # MuJoCo updates derived constants on the new model, not a legacy model.
    data=mujoco.MjData(model)
    mujoco.mj_setConst(model,data)
    return model


def recovery_initial(xp):
    """Scalar lane carry, compatible with vmap/scan."""
    i=xp.int32
    return dict(phase=xp.asarray(FLAT,i),stable=xp.asarray(0,i),
                tracking=xp.asarray(0,i),age=xp.asarray(0,i),
                seen_fall=xp.asarray(False),seeded_fall=xp.asarray(False),
                paid=xp.asarray(False),stabilized_once=xp.asarray(False),
                last_support=xp.asarray(0,i),switches=xp.asarray(0,i))


def recovery_transition(xp, old, *, height, up, angular_speed, tracking_error,
                        command_norm, forward_progress, nonfoot_ground_contact, both_feet,
                        valid, reset, seeded_fallen_reset, support_side, spec=RecoverySpec()):
    """Post-physics event accounting, before any AutoReset.

    height is measured relative to the actual local ground plane; up is
    pelvis vertical alignment with world gravity, not a commanded pose.
    tracking_error is measured actual command tracking; command_norm must be
    nonzero for resumed walking. A reset never yields get-up credit.
    Fatal simulator/physical invalidity closes the attempt. A natural fall
    starts recovery rather than automatically counting as an episode success.
    The caller must bind actual reset/terminal and preserve native state.
    """
    i=xp.int32
    finite=(xp.isfinite(height)&xp.isfinite(up)&xp.isfinite(angular_speed)&
            xp.isfinite(tracking_error)&xp.isfinite(command_norm)&xp.isfinite(forward_progress))
    good=(valid&finite&(up>=-1)&(up<=1)&(angular_speed>=0)&
          (tracking_error>=0)&(command_norm>=0)&(support_side>=-1)&(support_side<=2))
    active=good&~reset
    fallen=(height<=spec.fall_height)&(up<=spec.fall_up)&nonfoot_ground_contact
    upright=(height>=spec.upright_height)&(up>=spec.upright_up)&both_feet&~nonfoot_ground_contact
    stable_now=upright&(angular_speed<=spec.max_stable_angular_speed)
    moving=(command_norm>=spec.min_motion_command)&(tracking_error<=spec.tracking_error)&(forward_progress>=spec.min_resume_speed)
    begin=active&fallen&(old['phase']==FLAT)&~old['paid']
    seen=old['seen_fall']|begin
    recovering=seen&~old['paid']
    age=xp.where(recovering,old['age']+1,0).astype(i)
    timeout=recovering&(age>=spec.recovery_timeout_ticks)
    eligible=active&recovering&~timeout
    stable=xp.where(eligible&stable_now,old['stable']+1,0).astype(i)
    # After stabilization, walking need not maintain double support.
    established=(old['phase']==STABILIZE)|(stable>=spec.stable_ticks)
    walk_upright=(height>=spec.upright_height)&(up>=spec.upright_up)&~nonfoot_ground_contact
    walking=eligible&(old['phase']==STABILIZE)&walk_upright&moving&(support_side>=0)
    tracking=xp.where(walking,old['tracking']+1,0).astype(i)
    # 0=double support, 1=left only, 2=right only, -1=no support.
    # Require real alternating support, not stationary standing or sliding.
    single=walking&(support_side>0)
    switches=xp.where(walking,old['switches']+
                      (single&(old['last_support']>0)&(support_side!=old['last_support'])).astype(i),0).astype(i)
    last_support=xp.where(walking,xp.where(single,support_side,old['last_support']),0).astype(i)
    success=eligible&established&walk_upright&(tracking>=spec.resume_ticks)&(switches>=spec.min_support_switches)
    phase=xp.where(old['paid']|success,RESUMED,
          xp.where(recovering,xp.where(established&walk_upright,STABILIZE,FALLEN),FLAT)).astype(i)
    # A relapsed lane must earn stabilization again.
    stable=xp.where(walk_upright,stable,0).astype(i)
    new=dict(phase=phase,stable=stable,tracking=tracking,age=age,
             seen_fall=seen,seeded_fall=old['seeded_fall'],paid=old['paid']|success,
             stabilized_once=old['stabilized_once'],last_support=last_support,switches=switches)
    fresh=recovery_initial(xp)
    seeded=reset&good&seeded_fallen_reset&fallen
    fresh['phase']=xp.where(seeded,FALLEN,FLAT).astype(i)
    fresh['seen_fall']=seeded
    fresh['seeded_fall']=seeded
    new={k:xp.where(reset,v,new[k]) for k,v in fresh.items()}
    out=dict(fall_event=begin,success=success,physical_fall_success=success&~old['seeded_fall'],
             seeded_getup_success=success&old['seeded_fall'],
             fatal=~good,timeout=active&timeout,
             keep_recovery_episode=eligible&~success,
             stable_ticks=stable,tracking_ticks=tracking,support_switches=switches)
    return new,out


def development_contract():
    """Proposed bounded budgets, not a live training plan or mastery gate."""
    from . import hard30
    return dict(schema="IARL_V1_SLOPE_GETUP_RESUME_DEV_1",
                parent=hard30.PARENT,policy_sha256=hard30.PINS[hard30.POLICY],
                fullstate_sha256=hard30.PINS[hard30.FULL],historical_steps=hard30.INITIAL["steps"],
                envs=8192,unroll=32,minibatch_lanes=1024,minibatches=8,epochs=5,
                steps_per_rollout=262144,updates_per_rollout=40,
                proposed_rollouts_per_stage=38,proposed_steps_per_stage=9961472,
                slope_train_deg=(0,5,-5,10,-10),slope_eval_deg=(0,5,-5,10,-10,15,-15),
                recovery_spec=vars(RecoverySpec()),optimizer_policy="fresh on changed MDP after review",
                runtime_authorized=False,scientific_acceptance=False)


def plane_normal(xp, quat):
    """World normal of a MuJoCo plane, wxyz quaternion."""
    w,x,y,z=quat
    return xp.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)))


def local_height(xp, model, floor, points):
    """Vertical height above the actual plane at each world XY point."""
    normal=plane_normal(xp,model.geom_quat[floor])
    height=xp.sum((points-model.geom_pos[floor])*normal,axis=-1)/normal[2]
    return xp.where(xp.any(model.geom_quat[floor,1:]!=0),height,points[...,2])


def rotate_reset(xp, model, floor, qpos, qvel):
    """Rigidly rotate the original randomized flat pose about the plane origin.

    Preserves the original relative robot/plane geometry. Linear root velocity
    is world-frame; free-joint angular velocity is body-frame. Gravity is not
    rotated. At zero angle preserve original arrays exactly. Actual reset
    contact and finite checks remain required before training.
    """
    w,x,y,z=model.geom_quat[floor]
    q=model.geom_quat[floor]
    v=q[1:];origin=model.geom_pos[floor]
    def rotate(p):
        t=2*xp.cross(v,p)
        return p+w*t+xp.cross(v,t)
    a=qpos[3];u=qpos[4:7]
    mul=xp.concatenate((xp.asarray([w*a-xp.dot(v,u)],qpos.dtype),
                        w*u+a*v+xp.cross(v,u)))
    pos=xp.concatenate((origin+rotate(qpos[:3]-origin),mul,qpos[7:]))
    vel=xp.concatenate((rotate(qvel[:3]),qvel[3:]))
    tilted=xp.any(q[1:]!=0)
    return xp.where(tilted,pos,qpos),xp.where(tilted,vel,qvel)


def slope_assignment(xp, n):
    """Deterministic flat-retention mixture, stable for arbitrary batch width.

    40% flat, 15% each +/-5 and +/-10 degrees (integer rounding at edges).
    """
    bucket=xp.arange(n)%20
    return xp.where(bucket<8,0.,xp.where(bucket<11,5.,
           xp.where(bucket<14,-5.,xp.where(bucket<17,10.,-10.)))).astype(xp.float32)


def slope_randomizer(jax, xp, original, floor, *, angles=None,recovery=False):
    """Compose with the original domain randomizer, not replace it."""
    def randomize(model, rng):
        m,axes=original(model,rng)
        n=rng.shape[0]
        if angles is None and recovery:
            bucket=xp.arange(n)%8
            degrees=xp.where(bucket<6,0.,xp.where(bucket==6,5.,-5.)).astype(xp.float32)
        else:
            degrees=slope_assignment(xp,n) if angles is None else xp.asarray(angles,xp.float32)
        if degrees.shape!=(n,):
            raise ValueError("slope lane inventory")
        theta=degrees*xp.asarray(math.pi/360,xp.float32)
        z=xp.zeros_like(theta)
        quats=xp.stack((xp.cos(theta),z,-xp.sin(theta),z),axis=-1)
        g=m.geom_quat
        if axes.geom_quat is None:
            g=xp.broadcast_to(g,(n,)+g.shape)
        elif axes.geom_quat!=0 or g.shape[0]!=n:
            raise ValueError("original geom quaternion batch axis")
        g=g.at[:,floor,:].set(quats)
        return m.tree_replace({'geom_quat':g}),axes.tree_replace({'geom_quat':0})
    return randomize


def build_native_environment(root,config,claim,*,recovery=False,evaluation=None,fallen_bank=None,recovery_mode='mixed'):
    """Original V1 call chain with isolated, reversible slope task projection.

    Construct only in the new authorized runtime; preserve all historical
    source blobs. This method never grants execution by itself.
    """
    import inspect
    from pathlib import Path
    import jax
    import jax.numpy as jp
    import mujoco
    import m463_coverage_env as legacy
    from mujoco_playground._src.locomotion.g1 import joystick
    from . import env,runtime,hard30 as h
    from .hard30_e2_binding import blob,JOYSTICK_BLOB,extract_method,patch
    from .hard30_admission import source
    root=Path(root)
    h.require(callable(claim) and type(recovery) is bool,'TERRAIN_CONSTRUCTOR')
    old={p:source(root,p,b) for p,b in h.SOURCE_BLOBS.items()}
    raw=Path(inspect.getfile(joystick)).read_text()
    h.require(blob(raw)==JOYSTICK_BLOB,'TERRAIN_JOYSTICK_PIN')
    h.require(recovery_mode in ('mixed','seeded','prone','supine','left','right','upright','fall_exposure'),
              'RECOVERY_MODE')
    h.require((not recovery and fallen_bank is None) or (recovery and fallen_bank is not None),
              'TERRAIN_RECOVERY_SEED_BANK')
    if recovery:
        import numpy as np
        qbank,vbank=map(np.asarray,(fallen_bank['qpos'],fallen_bank['qvel']))
        h.require(qbank.ndim==2 and qbank.shape[1]==36 and vbank.shape==(len(qbank),35)
                  and len(qbank)>=4 and qbank.dtype==vbank.dtype==np.float32
                  and np.isfinite(qbank).all() and np.isfinite(vbank).all()
                  and set(fallen_bank['posture'])=={'prone','supine','left','right'}
                  and len(fallen_bank['posture'])==len(qbank),'RECOVERY_BANK_SCHEMA')
        if recovery_mode in ('prone','supine','left','right'):
            idx=[i for i,p in enumerate(fallen_bank['posture']) if p==recovery_mode]
            qbank,vbank=qbank[idx],vbank[idx]
    h.require(evaluation is None or (type(evaluation) is tuple and len(evaluation)==2 and
              evaluation[0] in (0.,math.pi) and evaluation[1] in (.2,.6)),'TERRAIN_EVAL_SCOPE')
    scope=dict(vars(joystick),terrain_height=local_height,terrain_reset=rotate_reset)
    def project(name,edits):
        text=extract_method(raw,'Joystick',name)
        projected=patch(text,edits)
        exec(compile(projected,'<V1 terrain '+name+'>','exec'),scope)
        return scope[name]
    reset=project('reset',(('  quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)',
        '  yaw = self._terrain_heading(yaw)\n'
        '  quat = math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)'),
        ('  data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])',
        '  qpos,qvel,seeded,seed_index = self._terrain_seed_pose(qpos,qvel,rng)\n'
        '  qpos,qvel = terrain_reset(jp,self.mjx_model,self._floor_geom_id,qpos,qvel)\n'
        '  data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])'),
        ('  cmd = self.sample_command(cmd_rng)',
         '  cmd = self._terrain_seed_command(self.sample_command(cmd_rng),seeded)'),
        ('  metrics = {}','  info["terrain_seeded_start"] = seeded\n'
         '  info["terrain_seed_index"] = seed_index\n  metrics = {}')))
    native_edits=[('  p_fz = p_f[..., -1]',
        '  p_fz = terrain_height(jp,self.mjx_model,self._floor_geom_id,p_f)')]
    if recovery:
        # Keep the pre-fall command across an actual get-up attempt; the
        # source still consumes exactly the original refresh RNG draw.
        native_edits.extend((
            ('  state.info["command"] = jp.where(\n      state.info["step"] > 500,',
             '  state.info["command"] = jp.where(\n      (state.info["step"] > 500) & self._terrain_allow_refresh(state.info),'),
            ('done | (state.info["step"] > 500),',
             'done | ((state.info["step"] > 500) & self._terrain_allow_refresh(state.info)),')))
    native_step=project('step',tuple(native_edits))
    termination=joystick.Joystick._get_termination
    if recovery:
        termination=project('_get_termination',(('  fall_termination = self.get_gravity(data, "torso")[-1] < 0.0',
                                                  '  fall_termination = jp.asarray(False)'),))
    obs=project('_get_obs',(('  root_height = data.qpos[2]',
        '  root_height = terrain_height(jp,self.mjx_model,self._floor_geom_id,data.qpos[:3])'),))
    feet_phase=project('_reward_feet_phase',(('  foot_z = foot_pos[..., -1]',
        '  foot_z = terrain_height(jp,self.mjx_model,self._floor_geom_id,foot_pos)'),))
    clearance=project('_cost_feet_clearance',(('  foot_z = foot_pos[..., -1]',
        '  foot_z = terrain_height(jp,self.mjx_model,self._floor_geom_id,foot_pos)'),))
    # Preserve the original XY support proxy and vertical body-weight scale,
    # but compare contact normal with the real plane normal, not world Z.
    # This remains a heuristic on slope, not a slope capture theorem.
    text=old['m463_coverage_env.py']
    import ast
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='r11_sample')
    sample='\n'.join(text.splitlines()[node.lineno-1:node.end_lineno])+'\n'
    sample=patch(sample,(('        up=xp.where(fwd,frame[:,0,2],-frame[:,0,2])',
        '        alignment=frame[:,0,:]@terrain_normal(xp,m.geom_quat[floor])\n'
        '        alignment=xp.where(xp.any(m.geom_quat[floor,1:]!=0),alignment,frame[:,0,2])\n'
        '        up=xp.where(fwd,alignment,-alignment)'),))
    ln=dict(vars(legacy),terrain_normal=plane_normal,terrain_native_reset=reset)
    exec(compile(sample,'<V1 terrain R11>','exec'),ln)
    cov=h.method(text,'CoverageJoystick','step')
    cov=patch(cov,(('    # 0 = any, 1 = one foot contact, 2 = both foot contacts.',
        '    disabled = disabled | self._terrain_eval_off | self._terrain_suppress_push(info)\n'
        '    # 0 = any, 1 = one foot contact, 2 = both foot contacts.'),
        ('    after = super().step(state, action)',
                    '    after = self._terrain_native_step(state,action)'),
                   ('def step(', 'def terrain_coverage_step(')))
    exec(compile(cov,'<V1 terrain coverage>','exec'),ln)
    for label,cls,child,call in (
        ('ptr','PTRHeldCoverageJoystick','coverage','super().step(state,action)'),
        ('clear','PTRClearHeldCoverageJoystick','ptr','super().step(state, action)')):
        text_step=patch(h.method(text,cls,'step'),((call,'terrain_'+child+'_step(self,state,action)'),
                       ('def step(', 'def terrain_'+label+'_step(')))
        if label=='ptr':
            # The extracted method runs outside its original class body.
            text_step=patch(text_step,(('arm=self.__ptr_arm,',
                'arm=self._PTRHeldCoverageJoystick__ptr_arm,'),))
        exec(compile(text_step,'<V1 terrain '+label+'>','exec'),ln)
    # Project the reset call chain too: one native init, not two solves.
    for label,cls,child,call in (
        ('coverage','CoverageJoystick','native','super().reset(rng)'),
        ('ptr','PTRHeldCoverageJoystick','coverage','super().reset(rng)'),
        ('clear','PTRClearHeldCoverageJoystick','ptr','super().reset(rng)')):
        text_reset=patch(h.method(text,cls,'reset'),((call,'terrain_'+child+'_reset(self,rng)'),
            ('def reset(', 'def terrain_'+label+'_reset(')))
        exec(compile(text_reset,'<V1 terrain '+label+' reset>','exec'),ln)
    vn=dict(vars(env),r11_sample=ln['r11_sample'],terrain_clear_step=ln['terrain_clear_step'],
            terrain_clear_reset=ln['terrain_clear_reset'])
    v1_reset=patch(h.method(old['research/active_recovery/env.py'],'IARLHeldCoverageJoystick','reset'),
        (('super().reset(rng)','terrain_clear_reset(self,rng)'),
         ('def reset(', 'def terrain_v1_reset(')))
    exec(compile(v1_reset,'<V1 terrain reset>','exec'),vn)
    v1=patch(h.method(old['research/active_recovery/env.py'],'IARLHeldCoverageJoystick','step'),
        (('super().step(state,action)','terrain_clear_step(self,state,action)'),
         ('def step(', 'def terrain_v1_step(')))
    exec(compile(v1,'<V1 terrain reward>','exec'),vn)
    defs=runtime.constructor_definitions(runtime.constructor_source(root))
    init=runtime.project_constructors(defs,vars(legacy),legacy.CoverageJoystick,claim)

    class TerrainJoystick(env.IARLHeldCoverageJoystick):
        def __init__(self):
            self._terrain_eval_off=evaluation is not None
            init(self,arm='ctrl',config=config)
            floor=self._floor_geom_id
            h.require(int(self.mj_model.geom_type[floor])==int(mujoco.mjtGeom.mjGEOM_PLANE)
                and int(self.mj_model.geom_bodyid[floor])==0
                and tuple(self.mj_model.geom_quat[floor])==(1.,0.,0.,0.)
                and tuple(self.mj_model.geom_pos[floor])==(0.,0.,0.)
                and self.action_size==29 and float(self.dt)==.02,
                'TERRAIN_ORIGINAL_MODEL')
        _terrain_native_step=native_step
        _get_obs=obs
        _reward_feet_phase=feet_phase
        _cost_feet_clearance=clearance
        _get_termination=termination

        def _terrain_heading(self,yaw):
            return yaw if evaluation is None else jp.full_like(yaw,evaluation[0])

        def sample_command(self,rng):
            return (super().sample_command(rng) if evaluation is None else
                    jp.asarray([evaluation[1],0.,0.],jp.float32))

        def _terrain_suppress_push(self,info):
            return (info['terrain_recovery']['seen_fall'] & ~info['terrain_recovery']['paid']
                    if recovery else jp.asarray(False))

        def _terrain_seed_pose(self,qpos,qvel,rng):
            if not recovery:
                return qpos,qvel,jp.asarray(False),jp.asarray(-1,jp.int32)
            k1,k2=jax.random.split(jax.random.fold_in(rng,2601603))
            flat=jp.all(self.mjx_model.geom_quat[self._floor_geom_id,1:]==0)
            seeded=(jax.random.bernoulli(k1,.5)&flat if recovery_mode=='mixed'
                    else jp.asarray(recovery_mode in ('seeded','prone','supine','left','right'))&flat)
            ix=jax.random.randint(k2,(),0,len(qbank))
            fallen=jp.asarray(qbank)[ix].at[:2].add(qpos[:2])
            return (jp.where(seeded,fallen,qpos),jp.where(seeded,jp.asarray(vbank)[ix],qvel),seeded,
                    jp.where(seeded,ix,jp.asarray(-1,jp.int32)))

        def _terrain_seed_command(self,command,seeded):
            return jp.where(seeded,jp.asarray([.2,0.,0.],jp.float32),command)

        def _terrain_allow_refresh(self,info):
            carry=info['terrain_recovery']
            return ~carry['seen_fall']|carry['paid']

        def reset(self,rng):
            s=vn['terrain_v1_reset'](self,rng)
            metrics=terrain_metrics(jp,self,s,s.info['command'])
            if recovery:
                w=recovery_witness(jp,self,s,s.info['command'])
                carry,events=recovery_transition(jp,recovery_initial(jp),**w,
                    reset=jp.asarray(True),seeded_fallen_reset=s.info['terrain_seeded_start'])
                seeded_ok=~s.info['terrain_seeded_start']|carry['seeded_fall']
                seeded_ok=seeded_ok&(~s.info['terrain_seeded_start']|~self._get_termination(s.data))
                metrics['terrain_valid']*=seeded_ok.astype(jp.float32)
                s=s.replace(info={**s.info,'terrain_recovery_tick':jp.asarray(0,jp.int32)})
                ev=recovery_metrics(jp,events)
                s=s.replace(info={**s.info,'terrain_recovery':carry,
                                  **{k:v for k,v in ev.items()}},
                            metrics={**s.metrics,**ev})
            return s.replace(metrics={**s.metrics,**metrics},
                             info={**s.info,'terrain_valid':metrics['terrain_valid']})

        def step(self,state,action):
            command=state.info['command']
            if recovery:
                # The recovery AutoReset adapter restores all reset history.
                # No lifecycle reinitialization on an ordinary control.
                prior=state.info['terrain_recovery']
                tick=state.info['terrain_recovery_tick']
                # Fixed matched evaluation perturbation only, not a pose
                # injection. A fall is counted only from measured contact.
                pushed=(tick==50)&(recovery_mode=='fall_exposure')
                v=state.data.qvel.at[1].add(jp.where(pushed,1.0,0.))
                state=state.replace(data=state.data.replace(qvel=v))
                pre=recovery_witness(jp,self,state,command)
            s=vn['terrain_v1_step'](self,state,action)
            metrics=terrain_metrics(jp,self,s,command)
            if recovery:
                post=recovery_witness(jp,self,s,command)
                carry,events=recovery_transition(jp,prior,**post,reset=jp.asarray(False),
                                                 seeded_fallen_reset=jp.asarray(False))
                # Finite physical data remains mandatory. Original forbidden
                # inter-limb collision is a terminal failure, not a reset-as-success.
                fatal=events['fatal']|(s.done!=0)|(metrics['terrain_valid']!=1)
                relapsed=prior['paid']&(post['height']<=RecoverySpec().fall_height)&post['nonfoot_ground_contact']
                terminal=fatal|events['timeout']|relapsed
                eligible=(prior['seen_fall']&~prior['paid'])|events['fall_event']
                success=events['success']&~terminal
                # Signed progress discourages repeated posture oscillation.
                potential=lambda w:jp.clip(w['height']/.65,0.,1.)+jp.clip(w['up'],0.,1.)
                progress=.20*(potential(post)-potential(pre))
                # Bounded, signed progress through commanded walking.
                resume_potential=lambda ticks:jp.clip(ticks/RecoverySpec().resume_ticks,0.,1.)
                progress+=.10*(resume_potential(carry['tracking'])-resume_potential(prior['tracking']))
                stabilized=(prior['phase']==FALLEN)&(carry['phase']==STABILIZE)&~terminal
                # Pay stabilization at most once, even after relapse.
                first_stabilized=stabilized&~prior['stabilized_once']
                carry['stabilized_once']=prior['stabilized_once']|first_stabilized
                shaping=progress-.002+.10*first_stabilized.astype(jp.float32)+.40*success.astype(jp.float32)-1.0*events['fall_event'].astype(jp.float32)
                shaping=jp.where(terminal,shaping-.20,shaping)
                reward=jp.where(eligible,shaping,s.reward).astype(s.reward.dtype)
                carry['paid']=jp.where(terminal,prior['paid'],carry['paid'])
                events.update(success=success,physical_fall_success=events['physical_fall_success']&success,
                              seeded_getup_success=events['seeded_getup_success']&success,
                              fatal=fatal,stabilized=stabilized,perturbation=pushed,
                              upright=(post['height']>=RecoverySpec().upright_height)&
                                  (post['up']>=RecoverySpec().upright_up)&~post['nonfoot_ground_contact'])
                held=eligible&~terminal
                # A refresh coincident with the initial fall is not allowed
                # to change the command of the new recovery attempt.
                next_cmd=jp.where(held,command,s.info['command'])
                next_obs={k:v.at[9:12].set(jp.where(held,command,v[9:12])) for k,v in s.obs.items()}
                ev=recovery_metrics(jp,events)
                s=s.replace(reward=reward,done=terminal.astype(s.done.dtype),obs=next_obs,
                    info={**s.info,'command':next_cmd,'terrain_recovery':carry,
                          'step':jp.where(terminal,0,s.info['step']),
                          'terrain_recovery_tick':tick+1,**ev},
                    metrics={**s.metrics,**ev})
            return s.replace(metrics={**s.metrics,**metrics},
                             info={**s.info,'terrain_valid':metrics['terrain_valid']})

    return TerrainJoystick()


def terrain_metrics(xp,env,state,command):
    """Actual physical operands, measured before external autoreset."""
    d=state.data;m=env.mjx_model;floor=env._floor_geom_id
    velocity=env.get_local_linvel(d,'pelvis')
    world=env.get_global_linvel(d,'pelvis')
    yaw=env.get_gyro(d,'pelvis')[2]
    tracking=xp.concatenate((velocity[:2],xp.reshape(yaw,(1,))))-command
    co=d.contact;geom=co.geom
    pair=((geom[:,0]==floor)|(geom[:,1]==floor))&xp.all(geom>=0,axis=-1)
    distance=xp.min(xp.where(pair,co.dist,0.))
    contact=xp.stack(tuple(xp.any(pair&((geom[:,0]==foot)|(geom[:,1]==foot))&(co.dist<=co.includemargin))
                            for foot in env._feet_geom_id))
    foot_velocity=d.sensordata[env._foot_linvel_sensor_adr]
    normal=plane_normal(xp,m.geom_quat[floor])
    tangential=foot_velocity-xp.sum(foot_velocity*normal,axis=-1,keepdims=True)*normal
    slip=xp.sum(xp.where(contact,xp.linalg.norm(tangential,axis=-1),0.))
    ctrl_excess=xp.max(xp.where(m.actuator_ctrllimited,
        xp.maximum(xp.maximum(m.actuator_ctrlrange[:,0]-d.ctrl,
                              d.ctrl-m.actuator_ctrlrange[:,1]),0.),0.))
    joint_excess=xp.max(xp.where(m.jnt_limited[1:],
        xp.maximum(xp.maximum(m.jnt_range[1:,0]-d.qpos[7:],
                              d.qpos[7:]-m.jnt_range[1:,1]),0.),0.))
    finite=xp.all(xp.isfinite(d.qpos))&xp.all(xp.isfinite(d.qvel))&xp.all(xp.isfinite(d.ctrl))
    finite=finite&xp.all(xp.isfinite(d.actuator_force))&xp.all(xp.isfinite(tracking))&xp.isfinite(distance)&xp.isfinite(state.reward)
    finite=finite&xp.all(xp.isfinite(state.obs['state']))&xp.all(xp.isfinite(state.obs['privileged_state']))
    return dict(terrain_tracking_x2=tracking[0]**2,terrain_tracking_y2=tracking[1]**2,
                terrain_tracking_yaw2=tracking[2]**2,terrain_world_vx=world[0],
                terrain_height=local_height(xp,m,floor,d.qpos[:3]),
                terrain_slip=slip,terrain_ctrl_excess=ctrl_excess,
                terrain_joint_excess=joint_excess,terrain_min_plane_dist=distance,
                terrain_valid=finite.astype(xp.float32))


def recovery_witness(xp,env,state,command):
    d=state.data;floor=env._floor_geom_id;m=env.mjx_model
    geom=d.contact.geom
    active=((geom[:,0]==floor)|(geom[:,1]==floor))&xp.all(geom>=0,axis=-1)&(d.contact.dist<=d.contact.includemargin)
    foot=xp.stack(tuple(active&((geom[:,0]==g)|(geom[:,1]==g)) for g in env._feet_geom_id))
    nonfoot=xp.any(active&~xp.any(foot,axis=0))
    feet=xp.any(foot,axis=1)
    support_side=xp.where(feet[0],xp.where(feet[1],0,1),xp.where(feet[1],2,-1)).astype(xp.int32)
    velocity=env.get_local_linvel(d,'pelvis')[:2];yaw=env.get_gyro(d,'pelvis')[2]
    tracking=xp.linalg.norm(xp.concatenate((velocity,xp.reshape(yaw,(1,))))-command)
    magnitude=xp.linalg.norm(command[:2])
    direction=xp.sum(velocity*command[:2])/xp.maximum(magnitude,xp.asarray(1e-6,xp.float32))
    return dict(height=local_height(xp,m,floor,d.qpos[:3]),
                up=d.site_xmat[env._pelvis_imu_site_id][2,2],
                angular_speed=xp.linalg.norm(env.get_gyro(d,'pelvis')),
                tracking_error=tracking,command_norm=magnitude,forward_progress=direction,
                nonfoot_ground_contact=nonfoot,both_feet=xp.all(feet),support_side=support_side,
                valid=xp.all(xp.isfinite(d.qpos))&xp.all(xp.isfinite(d.qvel)))


def recovery_metrics(xp,events):
    defaults=dict(stabilized=False,perturbation=False,upright=False)
    return {'getup_'+k:xp.asarray(v,xp.float32) for k,v in {**defaults,**events}.items()}


def build_fallen_bank(mujoco,model,*,seed=2601630,per_posture=2):
    """Generate real settled fallen poses in CPU MuJoCo, not teleport success.

    Seeded starts are a separate training stratum. They cannot count as
    successful physical falls. Fail if any target posture lacks valid
    naturally settled states. Does not mutate the model or train a policy.
    """
    import numpy as np
    if type(per_posture) is not int or not 1<=per_posture<=8:
        raise ValueError('fallen bank size')
    rng=np.random.default_rng(seed)
    floor=model.geom('floor').id
    site=model.site('imu_in_pelvis').id
    feet=(model.geom('left_foot').id,model.geom('right_foot').id)
    if tuple(model.geom_quat[floor])!=(1.,0.,0.,0.):
        raise ValueError('fallen bank initially flat only')
    pose=model.keyframe('knees_bent').qpos.copy()
    results=[]
    starts=(('prone',np.array([0.,1.,0.])),('supine',np.array([0.,-1.,0.])),
            ('left',np.array([-1.,0.,0.])),('right',np.array([1.,0.,0.])))
    for name,axis in starts:
        count=0
        for attempt in range(per_posture*12):
            d=mujoco.MjData(model)
            q=pose.copy()
            angle=math.pi/2+rng.uniform(-.10,.10)
            q[3:7]=np.r_[math.cos(angle/2),axis*math.sin(angle/2)]
            q[:2]=0.;q[2]=.80
            q[7:]=np.clip(q[7:]+rng.uniform(-.04,.04,29),model.jnt_range[1:,0],model.jnt_range[1:,1])
            d.qpos[:]=q;d.qvel[:]=0.
            d.ctrl[:]=np.clip(q[7:],model.actuator_ctrlrange[:,0],model.actuator_ctrlrange[:,1])
            mujoco.mj_forward(model,d)
            for _ in range(round(1.5/model.opt.timestep)):
                mujoco.mj_step(model,d)
            mujoco.mj_forward(model,d)
            rotation=d.site_xmat[site].reshape(3,3)
            down=rotation[2,:]
            actual=('prone' if down[0]<0 else 'supine') if abs(down[0])>=abs(down[1]) else ('left' if down[1]<0 else 'right')
            contact=any(floor in (c.geom1,c.geom2) and
                        (c.geom2 if c.geom1==floor else c.geom1) not in feet and c.dist<=.005
                        for c in d.contact)
            forbidden={frozenset(p) for p in (feet,(feet[0],model.geom('right_shin').id),
                                                (feet[1],model.geom('left_shin').id))}
            bad_contact=any(frozenset((c.geom1,c.geom2)) in forbidden and c.dist<=.005 for c in d.contact)
            min_dist=min((float(c.dist) for c in d.contact if floor in (c.geom1,c.geom2)),default=0.)
            if (actual!=name or not contact or bad_contact or min_dist<-.08 or d.qpos[2]>.35 or down[2]>.50 or
                not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or
                np.linalg.norm(d.qvel[:6])>1. or np.max(np.abs(d.qvel[6:]))>3.):
                continue
            q=d.qpos.copy();q[:2]=0.
            results.append((name,q.astype(np.float32),d.qvel.astype(np.float32)));count+=1
            if count==per_posture:break
        if count!=per_posture:raise RuntimeError('MISSING_PHYSICAL_FALLEN_POSTURE_'+name)
    return dict(posture=[a for a,_,_ in results],qpos=np.stack([q for _,q,_ in results]),
                qvel=np.stack([v for _,_,v in results]),seed=seed,physical_settle=True)
