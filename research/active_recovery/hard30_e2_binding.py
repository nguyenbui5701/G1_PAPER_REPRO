"""Held native source integration for Hard30M Extended; no constructor authority.

All edits are reversible projections of pinned source. The legacy actual-batch
and worker routes are intentionally not enabled by this module.
"""
import ast
import hashlib
import textwrap
from pathlib import Path

try:
    from . import hard30_extended as e, hard30_e2_ledger as el
except ImportError:
    import hard30_extended as e
    import hard30_e2_ledger as el

JOYSTICK_BLOB='561a18948e3467ab924468eaf362150dadb9d4a6'
WRAPPER_BLOB='62e2823b80b692befe29e4640d0b7a816e52271c'


def blob(text):
    raw=text.encode('utf8')
    return hashlib.sha1(('blob %d\0'%len(raw)).encode()+raw).hexdigest()


def patch(text,edits):
    out=text
    for a,b in edits:
        e.require(out.count(a)==1,'NATIVE_ANCHOR '+a[:60]);out=out.replace(a,b,1)
    back=out
    for a,b in reversed(edits):
        e.require(back.count(b)==1,'NATIVE_REVERSE_ANCHOR');back=back.replace(b,a,1)
    e.require(back==text,'NATIVE_REVERSE')
    compile(out,'<E2 held projection>','exec')
    return out


def extract_method(text,cls,name):
    cl=[n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name==cls]
    e.require(len(cl)==1,'NATIVE_CLASS')
    methods=[n for n in cl[0].body if isinstance(n,ast.FunctionDef) and n.name==name]
    e.require(len(methods)==1 and not methods[0].decorator_list,'NATIVE_METHOD')
    n=methods[0]
    return textwrap.dedent('\n'.join(text.splitlines()[n.lineno-1:n.end_lineno]))+'\n'


def initial_cdf():
    counts={(p,m):0 for p,ms in e.MOTIONS.items() for m in ms}
    c=e.epoch_cdf(counts,counts);e.validate_cdf(c);return c


def init_info(xp,info):
    z=e.begin(xp,0,0,-1)
    return dict(info,ext_prepared=z,ext_carry=z,ext_baseline_command=info['command'],
                ext_cdf=xp.asarray(initial_cdf(),xp.float32),ext_prepare_bad=xp.asarray(False),
                ext_risk=xp.asarray(0.,xp.float32),ext_risk_valid=xp.asarray(False),
                **el.init_fields(xp))


def prepare_batch(jax,xp,state,boundary,cdf=None):
    """Run AFTER AutoReset restores first_obs, BEFORE next policy call.

    Only the minimal lane-shaped info is vmapped. Never rewrite committed row
    witnesses, first_obs, RNG, physics state, or reward.
    """
    names=('ext_prepared','ext_baseline_command','command','rng')
    info={k:state.info[k] for k in names}
    active_cdf=state.info['ext_cdf'] if cdf is None else xp.broadcast_to(xp.asarray(cdf,xp.float32),state.info['ext_cdf'].shape)
    e.require(boundary.shape==state.done.shape and boundary.ndim==1,'WRAPPER_BATCH')
    out,obs=jax.vmap(lambda i,o,c,b:e.pre_policy(jax,xp,i,o,c,b))(info,state.obs,active_cdf,boundary)
    return state.replace(info={**state.info,**out,'ext_cdf':active_cdf},obs=obs)


def wrapper_type(jax,xp,legacy_wrapper,source):
    e.require(blob(source)==WRAPPER_BLOB,'AUTORESET_SOURCE_PIN')
    class HeldExtendedAutoReset(legacy_wrapper):
        def reset(self,rng):
            s=super().reset(rng)
            return prepare_batch(jax,xp,s,xp.ones_like(s.done,dtype=xp.bool_))

        def reset_with_cdf(self,rng,cdf):
            # Explicit dynamic input, not a mutable global or JIT-captured value.
            s=super().reset(rng)
            return prepare_batch(jax,xp,s,xp.ones_like(s.done,dtype=xp.bool_),cdf)

        def step(self,state,action):
            s=super().step(state,action)
            return prepare_batch(jax,xp,s,s.done!=0)
    return HeldExtendedAutoReset


REFRESH_OLD='''  state.info["command"] = jp.where(
      state.info["step"] > 500,
      self.sample_command(cmd_rng),
      state.info["command"],
  )
'''
REFRESH_NEW='''  ext_refresh = state.info["step"] > 500
  ext_base_draw = self.sample_command(cmd_rng)
  state.info['ext_baseline_command'] = jp.where(ext_refresh,ext_base_draw,state.info['ext_baseline_command'])
  ext_p = state.info['ext_prepared']['profile']
  ext_legacy_id = jp.argmin(jp.sum(jp.abs(jp.asarray(ext.COMMANDS[:6],jp.float32)-ext_base_draw),axis=-1))
  ext_draw = jax.random.uniform(jax.random.fold_in(cmd_rng,30009),(),dtype=jp.float32)
  ext_m = ext.motion(jp,ext_p,ext_legacy_id,ext_draw,state.info['ext_cdf'])
  ext_cmd = jp.where(ext_p>=2,ext.command(jp,ext_m),ext_base_draw)
  state.info["command"] = jp.where(ext_refresh,ext_cmd,state.info["command"])
  # Pinned source constructs obs before command refresh. Fix only treated lanes.
  for ext_key in ('state','privileged_state'):
    ext_v = obs[ext_key]
    obs[ext_key] = ext_v.at[9:12].set(jp.where(ext_refresh&(ext_p>=2),ext_cmd,ext_v[9:12]))
'''


def project_joystick(source):
    e.require(blob(source)==JOYSTICK_BLOB,'JOYSTICK_SOURCE_PIN')
    return patch(extract_method(source,'Joystick','step'),(
        ('def step(', 'def ext_native_step('),(REFRESH_OLD,REFRESH_NEW)))


COVERAGE_EDITS=(
    ('    # 0 = any, 1 = one foot contact, 2 = both foot contacts.\n',
     '''    ext_s = {k:jp.where(boundary,info['ext_prepared'][k],info['ext_carry'][k]) for k in ext.CARRY}
    ext_hard = ext_s['profile'] >= 2
    ext_bad = (ext.base_group(jp,ext_s['profile'])!=hard30_group)|info['ext_prepare_bad']
    ext_bad = ext_bad|(ext_hard&(ext_s['age']!=age))
    next_step = jp.where(ext_hard,jp.where(ext_s['due']>=0,ext_s['due'],2**30),next_step)
    direction = jp.where(ext_hard,ext_s['direction'],direction)
    count = jp.where(ext_hard,ext_s['count'],count)
    # 0 = any, 1 = one foot contact, 2 = both foot contacts.
'''),
    ('    # Magnitude is sampled only logically at event time.',
     '''    ext_coherent = jp.all(pre_command==state.obs['state'][9:12])&jp.all(pre_command==state.obs['privileged_state'][9:12])&(pre_source_step<500)
    ext_plan = ext.plan_row(jp,ext_s,matched=effective_match,live=state.done==0,coherent=ext_coherent,risk=info['ext_risk'],risk_valid=info['ext_risk_valid'])
    event = jp.where(ext_hard,ext_plan['event'],event)
    ext_bad = ext_bad|(ext_hard&boundary&(pre_motion!=ext_s['motion']))
    # Magnitude is sampled only logically at event time.'''),
    ('    after = super(CoverageJoystick, self).step(state, action)\n',
     '    after = ext_native_step(self,state,action)\n'),
    ('    # H4M36_SPRE_REPEAT_HOOK_BEGIN\n',
     '''    ext_post_coherent = ext_coherent&jp.all(pre_command==out['command'])&jp.all(pre_command==after.obs['state'][9:12])&jp.all(pre_command==after.obs['privileged_state'][9:12])
    ext_draw_dir = jax.random.randint(jax.random.fold_in(k_dir,30008),(),0,6,dtype=jp.int32)
    ext_nxt,ext_row = ext.finish_row(jp,ext_s,ext_plan,actual=event,gap=gap,terminal=after.done>0,timeout=r12_timeout,coherent=ext_post_coherent,refresh=pre_source_step>=500,actual_direction=direction,draw_direction=ext_draw_dir)
    repeat_allowed = jp.where(ext_hard,ext_row['assigned']>0,repeat_allowed)
    # H4M36_SPRE_REPEAT_HOOK_BEGIN
'''),
    ('    new_count = jp.where(event & (~repeat_allowed), max_count, new_count)\n',
     '''    new_count = jp.where(event & (~repeat_allowed), max_count, new_count)
    new_count = jp.where(ext_hard,ext_nxt['count'],new_count)
    new_next = jp.where(ext_hard,jp.where(ext_nxt['due']>=0,ext_nxt['due'],2**30),new_next)
'''),
    ('        next_rp = ((rp & (~repeat)) | (first & repeat_allowed)) & (~terminal)\n',
     '''        next_rp = ((rp & (~repeat)) | (first & repeat_allowed)) & (~terminal)
        next_fp = jp.where(ext_hard,(ext_nxt['due']>=0)&(ext_nxt['count']==0),next_fp)
        next_rp = jp.where(ext_hard,(ext_nxt['due']>=0)&(ext_nxt['count']>0),next_rp)
'''),
    ('        vals = dict(\n            h4_class=',
     '''        bad = bad|ext_bad|(ext_hard&ext_row['bad'])
        vals = dict(
            h4_class='''),
    ('            h4_first_closed=fp & terminal & (~first),\n            h4_repeat_closed=terminal & ((rp & (~repeat)) | (first & repeat_allowed)),\n',
     '''            h4_first_closed=jp.where(ext_hard,ext_row['closed']==1,fp & terminal & (~first)),
            h4_repeat_closed=jp.where(ext_hard,ext_row['closed']>=2,terminal & ((rp & (~repeat)) | (first & repeat_allowed))),
'''),
    ('            h4_repeat_assigned=first & repeat_allowed, h4_event_terminal=event & terminal,\n',
     '''            h4_repeat_assigned=jp.where(ext_hard,ext_row['assigned']>0,first & repeat_allowed), h4_event_terminal=event & terminal,
'''),
    ('    out[hard30.FIELD] = hard30_group\n',
     '''    out[hard30.FIELD] = hard30_group
    out['ext_carry'] = {k:jp.where(ext_hard,ext_nxt[k],ext_s[k]) for k in ext.CARRY}
    ext_committed = {k:jp.where(ext_hard,v,-1 if k=='actual_direction' else 0) for k,v in ext_row.items()}
    out.update(ext_ledger.flatten(jp,ext_s,out['ext_carry'],ext_committed,gap,ext_draw_dir,info['ext_risk'],info['ext_risk_valid']))
'''),
)


def project_native_ptr(source,step):
    """Fix only the native motion domain and class-cell extraction boundary."""
    e.require(blob(source)=='fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b','E2_PTR_NATIVE_PIN')
    fn=patch(extract_function(source,'ptr_transition'),(
        ("(x('motion')<6)","(x('motion')<12)"),
        ("(motion<6)","(motion<12)"),
    ))
    step=patch(step,(('arm=self.__ptr_arm,','arm=self._PTRHeldCoverageJoystick__ptr_arm,'),))
    e.require(not any(isinstance(n,ast.Attribute) and n.attr=='__ptr_arm'
                      for n in ast.walk(ast.parse(step))),'E2_PTR_UNMANGLED')
    return fn,step


def project_sources(root,joystick_source):
    from . import hard30 as h
    old=h.projected_sources(root)
    out=dict(old)
    out['native']=project_joystick(joystick_source)
    out['coverage']=patch(old['coverage'],COVERAGE_EDITS)
    legacy=(Path(root)/'m463_coverage_env.py').read_bytes().decode('utf8')
    out['ptr_transition'],out['ptr']=project_native_ptr(legacy,old['ptr'])
    out['v1']=patch(old['v1'],(('    after=hard30_clear_step(self,state,action)\n',
       '''    ext_r,ext_ok=ext.risk_pre(jp,pre,quat,state.info['command'],pg.astype(jp.int32))
    state=state.replace(info={**state.info,'ext_risk':ext_r,'ext_risk_valid':ext_ok})
    after=hard30_clear_step(self,state,action)
'''),))
    st=(Path(root)/'research/active_recovery/state.py').read_text()
    rw=(Path(root)/'research/active_recovery/reward.py').read_text()
    out['state'],out['reward']=e.project_v1_motion(st,rw)
    return out


def held_native_type(root):
    """Exact source projection and namespace binding, constructor unconditionally HOLD."""
    import inspect
    import jax.numpy as jp
    import m463_coverage_env as legacy
    from mujoco_playground._src.locomotion.g1 import joystick
    from . import env,hard30,state,reward
    js=Path(inspect.getfile(joystick)).read_text()
    code=project_sources(root,js)
    n=dict(vars(joystick),ext=e);exec(compile(code['native'],'<E2 native>','exec'),n)
    sn=dict(vars(state));exec(compile(code['state'],'<E2 state>','exec'),sn)
    rn=dict(vars(reward),carry_valid=sn['carry_valid']);exec(compile(code['reward'],'<E2 reward>','exec'),rn)
    ln=dict(vars(legacy),hard30=hard30,ext=e,ext_ledger=el,COMMANDS=jp.asarray(e.COMMANDS,jp.float32),ext_native_step=n['ext_native_step'])
    for key in ('ptr_transition','coverage','ptr','clear'):exec(compile(code[key],'<E2 '+key+'>','exec'),ln)
    vn=dict(vars(env),ext=e,transition=rn['transition'],hard30_clear_step=ln['hard30_clear_step'])
    exec(compile(code['v1'],'<E2 V1>','exec'),vn)
    class HeldExtendedJoystick(env.IARLHeldCoverageJoystick):
        def __init__(self,*,config):
            raise RuntimeError('HARD30_EXT_NATIVE_CONSTRUCTOR_HELD')
        def reset(self,rng):
            s=super().reset(rng)
            return s.replace(info=init_info(jp,{**s.info,hard30.FIELD:jp.asarray(0,jp.int32)}))
        def step(self,state,action):
            return vn['hard30_v1_step'](self,state,action)
    return HeldExtendedJoystick


def production_native_type(root,claim):
    """Constructor projection with a caller-owned, reservation-bound claim.
    The held class is never constructed directly. No legacy global mutation.
    """
    el.production_constructor_precheck(root,claim)
    import inspect
    from . import runtime
    import m463_coverage_env as legacy
    e.require(callable(claim),'E2_CONSTRUCTOR_CLAIM')
    source=runtime.constructor_source(root)
    defs=runtime.constructor_definitions(source)
    for name,definition in defs.items():
        e.require(textwrap.dedent(inspect.getsource(getattr(legacy,name).__init__)).rstrip()==definition.rstrip(),
                  'E2_NATIVE_CONSTRUCTOR_SOURCE '+name)
    base=held_native_type(root)
    init=runtime.project_constructors(defs,vars(legacy),legacy.CoverageJoystick,claim)
    class ProductionExtendedJoystick(base):
        def __init__(self,*,config):
            init(self,arm='ctrl',config=config)
    return ProductionExtendedJoystick

# Independent legacy reward replay for the extended motion domain. Exact
# source is projected, not modified in place. Do not activate a partial guard.
GUARD_PINS={
    'm463_instrument_brax.py':'4ccd27e5c0c26708566a610d214c560b8f0febd3',
    'research/active_recovery/instrumentation.py':'c81127b6f2116f9089145ddeb4a2a7975d091eb7',
    'research/active_recovery/ledger.py':'c7ac90d8256097a13ba23a8ed0f90a5363181a86',
}


def extract_function(source,name):
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name]
    e.require(len(nodes)==1 and not nodes[0].decorator_list,'GUARD_FUNCTION '+name)
    n=nodes[0]
    return '\n'.join(source.splitlines()[n.lineno-1:n.end_lineno])+'\n'


def project_guard_sources(root):
    src={}
    for name,pin in GUARD_PINS.items():
        text=(Path(root)/name).read_bytes().decode('utf8')
        e.require(blob(text)==pin,'GUARD_SOURCE_PIN '+name);src[name]=text
    legacy=src['m463_instrument_brax.py'];iarl=src['research/active_recovery/instrumentation.py'];ledger=src['research/active_recovery/ledger.py']
    out={}
    def put(prefix,source,name,edits=()):
        out[prefix+name]=patch(extract_function(source,name),edits)
    put('legacy_',legacy,'ptr_batch_contract',(('(motion>=6)','(motion>=12)'),("(x('before_motion')>=6)","(x('before_motion')>=12)")))
    put('legacy_',legacy,'ptr_r12_actual_batch_contract',(
        ("command=xp.asarray([[0.,0.,0.],[.2,0.,0.],[.6,0.,0.],[.4,0.,.8],\n                        [.4,0.,-.8],[0.,.35,0.]],f)","command=xp.asarray(ext.COMMANDS,f)"),
        ('xp.clip(motion,0,5)','xp.clip(motion,0,11)')))
    put('legacy_',legacy,'ptr_clear_actual_batch_contract')
    put('legacy_',legacy,'ptr_reduce',(('for motion in range(6):','for motion in range(12):'),))
    put('legacy_',legacy,'ptr_clear_reduce')
    put('iarl_',iarl,'actual_batch',(('    from m463_instrument_brax import ptr_clear_actual_batch_contract\n','    # Private exact extended-domain checker.\n'),))
    put('iarl_',iarl,'reduce',(('    from m463_instrument_brax import ptr_clear_reduce\n','    # Private exact extended-domain reducer.\n'),('for m in range(6):','for m in range(12):')))
    for name in ('names','extra_reduce'):
        put('ledger_',ledger,name,(('for m in range(6):','for m in range(12):'),))
    put('ledger_',ledger,'reduce')
    # Keep the existing original check_chunk/reader untouched. The twelve-ID
    # producer must be reconciled with expanded independent readers before GO.
    return out


def held_reward_replay(root):
    """Return isolated V1 actual-reward guard/reducer, never a complete PPO gate."""
    import m463_instrument_brax as legacy
    from . import state,reward,instrumentation,ledger
    sources=project_guard_sources(root)
    st,rw=e.project_v1_motion((Path(root)/'research/active_recovery/state.py').read_text(),(Path(root)/'research/active_recovery/reward.py').read_text())
    sn=dict(vars(state));exec(compile(st,'<E2 carry>','exec'),sn)
    rn=dict(vars(reward),carry_valid=sn['carry_valid']);exec(compile(rw,'<E2 reward>','exec'),rn)
    def run(ns,prefix,names):
        for name in names:exec(compile(sources[prefix+name],'<E2 '+prefix+name+'>','exec'),ns)
    ln=dict(vars(legacy),ext=e)
    run(ln,'legacy_',('ptr_batch_contract','ptr_r12_actual_batch_contract','ptr_clear_actual_batch_contract','ptr_reduce','ptr_clear_reduce'))
    vn=dict(vars(instrumentation),transition=rn['transition'],ptr_clear_actual_batch_contract=ln['ptr_clear_actual_batch_contract'],ptr_clear_reduce=ln['ptr_clear_reduce'])
    run(vn,'iarl_',('actual_batch','reduce'))
    dn=dict(vars(ledger),core_reduce=vn['reduce'])
    run(dn,'ledger_',('names','extra_reduce','reduce'))
    return vn['actual_batch'],dn['reduce']
