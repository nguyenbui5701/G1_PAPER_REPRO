"""Private B5 native projection, no top-level simulator or training import.
A fixed diagnostic descriptor changes only assignment/dose/gap/direction.
The original E2 causal scheduler and V1 reward path remain authoritative.
"""
import inspect
import textwrap
from pathlib import Path


def project_sources(root,joystick_source):
    from . import hard30_e2_binding as e2
    code=e2.project_sources(root,joystick_source)
    code['coverage']=e2.patch(code['coverage'],(
        ("    ext_hard = ext_s['profile'] >= 2\n",
         "    hard30_group = jp.asarray(2,jp.int32)\n    disabled = jp.asarray(False)\n    ext_hard = ext_s['profile'] >= 2\n"),
        ('    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n',
         "    magnitude = sc3.native_dose(jp,ext_hard,event,info['b5_level'],count+jp.int32(1),magnitude)\n    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n"),
        ('    updated_qvel = state.data.qvel.at[:2].add(world_delta)\n',
         '    b5_before_qvel = state.data.qvel\n    updated_qvel = state.data.qvel.at[:2].add(world_delta)\n'),
        ('    out = dict(after.info)\n',
         "    out = dict(after.info)\n    out.update(b5_before_qvel=b5_before_qvel,b5_injected_qvel=updated_qvel,b5_phase_rng=k_phase)\n"),
        ("    ext_draw_dir = jax.random.randint(jax.random.fold_in(k_dir,30008),(),0,6,dtype=jp.int32)\n",
         "    gap = jp.asarray(30,jp.int32)\n    ext_draw_dir = jp.where(ext_s['profile']==4,5-direction,direction).astype(jp.int32)\n"),
    ))
    return code


def construct(root,config,claim):
    """Only the separately authorized producer supplies its one-use claim."""
    from . import scphc_r4b5_runtime as rt
    rt.constructor_gate(root,config,claim)
    from . import hard30 as h, hard30_extended as ext, hard30_e2_binding as e2, hard30_e2_ledger as el
    from . import runtime, state, reward, env, scphc_r3_held as sc3
    import jax.numpy as jp
    import m463_coverage_env as legacy
    from mujoco_playground._src.locomotion.g1 import joystick
    from .scphc_r4b5_journal import req
    req(callable(claim),'CONSTRUCTOR_CLAIM')
    code=project_sources(root,Path(inspect.getfile(joystick)).read_text())
    n=dict(vars(joystick),ext=ext);exec(compile(code['native'],'<B5 native>','exec'),n)
    sn=dict(vars(state));exec(compile(code['state'],'<B5 state>','exec'),sn)
    rn=dict(vars(reward),carry_valid=sn['carry_valid']);exec(compile(code['reward'],'<B5 reward>','exec'),rn)
    ln=dict(vars(legacy),hard30=h,ext=ext,ext_ledger=el,sc3=sc3,
            COMMANDS=jp.asarray(ext.COMMANDS,jp.float32),ext_native_step=n['ext_native_step'])
    for k in ('ptr_transition','coverage','ptr','clear'):exec(compile(code[k],'<B5 '+k+'>','exec'),ln)
    vn=dict(vars(env),ext=ext,transition=rn['transition'],hard30_clear_step=ln['hard30_clear_step'])
    exec(compile(code['v1'],'<B5 V1>','exec'),vn)
    defs=runtime.constructor_definitions(runtime.constructor_source(root))
    for name,definition in defs.items():
        req(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),'CONSTRUCTOR_SOURCE')
    init=runtime.project_constructors(defs,vars(legacy),legacy.CoverageJoystick,claim)
    class B5Joystick(env.IARLHeldCoverageJoystick):
        def __init__(self,*,config):init(self,arm='ctrl',config=config)
        def reset(self,rng):
            s=super().reset(rng)
            return s.replace(info=e2.init_info(jp,{**s.info,h.FIELD:jp.asarray(0,jp.int32),
                'b5_level':jp.asarray(0,jp.int32),'b5_before_qvel':jp.zeros(35,jp.float32),
                'b5_injected_qvel':jp.zeros(35,jp.float32),'b5_phase_rng':jp.zeros(2,jp.uint32)}))
        def step(self,state,action):
            return vn['hard30_v1_step'](self,state,action)
    return B5Joystick(config=config),code


def prepare_reset(xp,s,key):
    """One assignment immediately after reset, before actor; never per tick."""
    from . import hard30_extended as ext, scphc_r4b5 as b5
    d=b5.descriptor(key);_,_,p,m,level,side=key
    cmd=ext.command(xp,m);prepared=ext.begin(xp,p,m,d['due'],side)
    return s.replace(info={**s.info,'command':cmd,'ext_prepared':prepared,'b5_level':xp.asarray(level,xp.int32)},
        obs={**s.obs,'state':s.obs['state'].at[9:12].set(cmd),
             'privileged_state':s.obs['privileged_state'].at[9:12].set(cmd)})


def normalize_age(xp,raw_age):
    """Brax EpisodeWrapper owns its clock (often float32); only serialize int32."""
    age=raw_age.astype(xp.int32)
    valid=xp.isfinite(raw_age)&(raw_age==age)&(age>=0)&(age<500)
    return age,valid


def tick(xp,jax,env,wrapper,policy,state):
    """Exactly one wrapper step, no AutoReset, no intervention after assignment."""
    from . import hard30_extended as ext, scphc_r4b5 as b5
    pre=xp.stack((state.info['command'],state.obs['state'][9:12],state.obs['privileged_state'][9:12]))
    pre_step=state.info['step'];live=state.done==0
    # Snapshot values before native code can mutate the info dict.
    pre_qvel=state.data.qvel;pre_quat=state.data.qpos[3:7]
    age,clock_ok=normalize_age(xp,state.info['steps']);pre_rng=state.info['rng']
    action,_=policy(state.obs,jax.random.PRNGKey(0))
    after=wrapper.step(state.replace(info=dict(state.info),obs=dict(state.obs)),action)
    i=after.info;d=after.data
    post=xp.stack((i['command'],after.obs['state'][9:12],after.obs['privileged_state'][9:12]))
    p,m=i['ext_pre_profile'],i['ext_pre_motion'];cmd=ext.command(xp,m)
    coherent=xp.all(pre==cmd)&(pre_step<500)
    sync=coherent&xp.all(post==cmd)
    ordinal=i['ext_row_ordinal'];event=ordinal>0
    terminal=i['h4_source_terminal']>0;timeout=i['r12_timeout']>0
    flags=xp.stack(tuple(xp.asarray(z,xp.uint8) for z in (
        i['iarl_post_valid']>0,sync,terminal,timeout,i['h4_refresh']>0,i['h4_changed']>0,
        i['ext_row_outcome']==ext.CENSORED,i['r12_ctrl_excess']>0,i['r12_joint_excess']>0,
        i['r12_force_excess']>0,i['r12_foot_foot']>0,i['iarl_safe']>0,
        i['iarl_pre_valid']>0,live,coherent,i['ext_risk_valid_row']>0)))
    physical=b5.capture_effort(xp,env.mjx_model,d)['effort']
    velocity=xp.concatenate((env.get_local_linvel(d,'pelvis')[:2],env.get_gyro(d,'pelvis')[2:3]))
    row=dict(request=i['motor_targets'],ctrl=d.ctrl,force=physical['force'],moment=physical['moment'],
        gravcomp=physical['gravcomp'],applied=physical['applied'],joint=d.qpos[7:],
        pre_sample=i['iarl_pre_sample'],pre_quat=pre_quat,post_sample=i['iarl_post_sample'],velocity=velocity,
        pre_commands=pre,post_commands=post,tilt=i['ptr_tilt'],track_l=i['iarl_track_l'],track_a=i['iarl_track_a'],
        risk=i['ext_risk_row'],magnitude=i['m463_magnitude'],age=age,due=i['ext_pre_due'],
        pre_step=pre_step,post_step=i['step'],ordinal=ordinal,direction=xp.where(event,i['m463_direction'],-1),
        phase_target=i['m463_phase_target'],pre_contact=i['m463_support_side'],flags=flags)
    bad=(~clock_ok)|(i['ext_row_bad']!=0)|(i['h4_bad']!=0)|(i['ext_pre_age']!=age)|(i['ext_row_executed']!=ordinal)|\
        (event!=(i['m463_event']>0))|(i['steps']!=age+1)|((after.done>0)!=(terminal|timeout))|\
        ((timeout&~terminal)!=(i['truncation']>0))|(~xp.all((pre_qvel==i['b5_before_qvel'])&(xp.signbit(pre_qvel)==xp.signbit(i['b5_before_qvel']))))|\
        (~xp.all(pre_quat==i['iarl_quat']))|(~xp.isfinite(action).all())|(p<2)|(p>5)
    before=i['b5_before_qvel'];injected=i['b5_injected_qvel']
    unchanged=(before==injected)&(xp.signbit(before)==xp.signbit(injected))
    bad=bad|(~xp.all(unchanged[2:]))|((~event)&(~xp.all(before[:2]==injected[:2])))
    return after,row,dict(bad=bad,outcome=i['ext_post_outcome'],before=i['b5_before_qvel'],
        injected=i['b5_injected_qvel'],phase_rng=i['b5_phase_rng'],pre_rng=pre_rng)
