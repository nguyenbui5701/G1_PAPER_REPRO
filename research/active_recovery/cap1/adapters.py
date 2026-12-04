"""CAP1 held scheduler projection and trajectory-index adapter.

No native import or runtime entrypoint. Build only from the pinned source.
The caller must bind the original LC1 environment and explicitly distinguish
training reset from evaluation reset; qualification is still required.
"""
import ast
import hashlib
import textwrap
from .core import lane_plan

COVERAGE_BLOB = 'fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b'
FIELDS = ('cap1_lane', 'cap1_learning', 'cap1_epoch', 'cap1_tiers',
          'cap1_tier', 'cap1_episode', 'cap1_bad', 'cap1_checked')


def attach_training_lanes(xp, state, epoch, tiers):
    """Call only on the outer, unreplicated 8192-lane training reset result."""
    if type(epoch) is not int or epoch not in (1, 2) or len(tiers) != 6 or any(type(t) is not int or t not in (1, 2) for t in tiers):
        raise ValueError('CAP1_EPOCH_TIERS')
    if epoch == 1 and tuple(tiers) != (1,)*6:
        raise ValueError('CAP1_FIRST_EPOCH')
    if state.done.shape != (8192,) or any(k.startswith('cap1_') for k in state.info):
        raise ValueError('CAP1_RESET_SCHEMA')
    ids = xp.arange(8192, dtype=xp.int32)
    learning = set(lane_plan()['learning'])
    info = dict(state.info)
    info.update(cap1_lane=ids, cap1_learning=xp.asarray([i in learning for i in range(8192)], dtype=xp.bool_),
                cap1_epoch=xp.full((8192,),epoch,dtype=xp.int32),
                cap1_tiers=xp.broadcast_to(xp.asarray(tiers,dtype=xp.int32),(8192,6)),
                cap1_tier=xp.zeros((8192,),dtype=xp.int32),
                cap1_episode=xp.full((8192,),-1,dtype=xp.int32),
                cap1_bad=xp.zeros((8192,),dtype=xp.bool_),
                cap1_checked=xp.zeros((8192,),dtype=xp.int32))
    return state.replace(info=info)


def lane_integrity(xp, state, epoch, tiers):
    """Dynamic guard on outer training state; native caller must STOP on false."""
    if any(k not in state.info for k in FIELDS) or state.done.shape != (8192,):
        raise ValueError('CAP1_LANE_SCHEMA')
    x = state.info
    if any(x[k].shape != (8192,) for k in FIELDS if k != 'cap1_tiers') or x['cap1_tiers'].shape != (8192,6):
        raise ValueError('CAP1_LANE_SHAPE')
    expected = set(lane_plan()['learning'])
    return (xp.all(x['cap1_lane']==xp.arange(8192)) &
            xp.all(x['cap1_learning']==xp.asarray([i in expected for i in range(8192)])) &
            xp.all(x['cap1_epoch']==epoch) & xp.all(x['cap1_tiers']==xp.asarray(tiers)) &
            xp.all(~x['cap1_bad']) & xp.all(x['cap1_checked']==0))


# The seven edits are local to CoverageJoystick.step; original random draws,
# no-push, contact matching, command, injection, and native step are retained.
EDITS = (
    ("    info = dict(state.info)\n", "    info = dict(state.info)\n"
     "    if 'cap1_lane' not in info:\n        return CoverageJoystick.step(self,state,action)\n"
     "    if self._h4_arm != 'control' or not self._r12 or self._ffe or self._m463_stage != 'easy_repeat_support' or not self._r12_red_timing:\n"
     "        raise RuntimeError('CAP1_NATIVE_MODE')\n"),
    ("    contact = jp.asarray([\n", "    cap_learning=info['cap1_learning']\n"
     "    cap_tier=jp.where(boundary,info['cap1_tiers'][pre_motion],info['cap1_tier']).astype(jp.int32)\n"
     "    cap_episode=info['cap1_episode']+boundary.astype(jp.int32)\n"
     "    cap_early=jax.random.randint(jax.random.fold_in(k_time,42011),(),12,97,dtype=jp.int32)\n"
     "    next_step=jp.where(cap_learning & boundary,cap_early,next_step)\n"
     "    contact = jp.asarray([\n"),
    ("    side_target = jp.where(\n", "    cap_ref = _cap1_protected_reference(jp,jax.random,state.info,phase_actual,support_side,self._m463_min_mag,self._m463_max_mag,self._m463_repeat_probability)\n"
     "    side_target = jp.where(\n"),
    ("    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n", "    cap_mag=jax.random.uniform(jax.random.fold_in(k_mag,42012),(),dtype=jp.float32,\n"
     "        minval=jp.where(cap_tier==1,jp.float32(.20),jp.float32(.30)),\n"
     "        maxval=jp.where(cap_tier==1,jp.float32(.30),jp.float32(.40)))\n"
     "    magnitude=jp.where(cap_learning,cap_mag,magnitude)\n"
     "    cap_pre_bad = ~_cap1_same(jp,cap_ref[:7],(rng,next_step,disabled,direction,phase_target,event,magnitude))\n"
     "    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n"),
    ("    after = super().step(state, action)\n", "    after = super(CoverageJoystick,self).step(state, action)\n"),
    ("    new_next = jp.where(event & repeat_allowed, age + gap,\n", "    repeat_allowed=jp.where(cap_learning,False,repeat_allowed)\n"
     "    new_next = jp.where(event & repeat_allowed, age + gap,\n"),
    ("    return after.replace(info=out)\n", "    out.update({k:info[k] for k in ('cap1_lane','cap1_learning','cap1_epoch','cap1_tiers')})\n"
     "    cap_post_bad = ~_cap1_same(jp,cap_ref[7:],(gap,repeat_allowed,new_next,new_count,repeat))\n"
     "    out.update(cap1_episode=cap_episode,cap1_tier=cap_tier,\n"
     "        cap1_checked=info['cap1_checked']+(~cap_learning).astype(jp.int32),\n"
     "        cap1_bad=info['cap1_bad'] | ((~cap_learning) & (cap_pre_bad|cap_post_bad)) | (cap_learning & ((cap_tier<1)|(cap_tier>2)|repeat|\n"
     "            (cap_mag<jp.where(cap_tier==1,jp.float32(.20),jp.float32(.30)))|\n"
     "            (cap_mag>=jp.where(cap_tier==1,jp.float32(.30),jp.float32(.40))))))\n"
     "    return after.replace(info=out)\n"),
)


def project_step(raw):
    blob = hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    if blob != COVERAGE_BLOB:
        raise ValueError('CAP1_COVERAGE_PIN')
    source = raw.decode('utf-8')
    cls, = [n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='CoverageJoystick']
    fn, = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='step']
    method = ''.join(source.splitlines(keepends=True)[fn.lineno-1:fn.end_lineno])
    # Pinned source mixes tabs/spaces on implicit continuation lines.
    # Normalize Python's 8-column tabs before dedent, then prove the
    # extracted function AST is identical to the original class method.
    old = textwrap.dedent(method.expandtabs(8))
    extracted = ast.parse(old).body
    if len(extracted) != 1 or ast.dump(extracted[0], include_attributes=False) != ast.dump(fn, include_attributes=False):
        raise ValueError('CAP1_STEP_EXTRACT_IDENTITY')
    return _project(old)


def _project(old):
    new = old
    for a,b in EDITS:
        if new.count(a)!=1:
            raise ValueError('CAP1_STEP_ANCHOR '+a.strip())
        new=new.replace(a,b,1)
    compile(new,'<CAP1 held scheduler>','exec')
    restored=new
    for a,b in reversed(EDITS):
        if restored.count(b)!=1:
            raise ValueError('CAP1_STEP_REVERSE')
        restored=restored.replace(b,a,1)
    if restored!=old:
        raise ValueError('CAP1_STEP_IDENTITY')
    return new


def projected_environment(raw, legacy, lc_class):
    """MRO insertion under LC/PTR reward layers, above original CoverageJoystick.

    Returns an unconstructed class; no constructor bypass or authorization.
    Actual LC constructor type admission and wrapper binding must be adapted.
    """
    ns=dict(vars(legacy),_cap1_protected_reference=protected_reference,_cap1_same=same_values); base=legacy.CoverageJoystick
    exec(compile(project_step(raw),'<CAP1 held scheduler>','exec'),ns)
    hook=type('CAP1CoverageHook',(base,),{'step':ns['step']})
    cls=type('CAP1HeldEnvironment',(lc_class,hook),{})
    mro=cls.__mro__
    if mro.index(lc_class)>=mro.index(hook) or mro[mro.index(hook)+1] is not base:
        raise ValueError('CAP1_MRO')
    return cls


def minibatch_lanes(xp, permutation):
    """The actual original trajectory permutation must be passed unchanged.

    One lane index per trajectory, not per physical row in raw extras.
    Shape assumes the approved single-device 8192x32 rollout.
    """
    if permutation.shape!=(8192,) or permutation.dtype.kind not in 'iu':
        raise ValueError('CAP1_PERM_SHAPE')
    ok=xp.all(xp.sort(permutation)==xp.arange(8192))
    return permutation.reshape(8,1024),ok


def online_mask(xp, lanes):
    if lanes.shape!=(1024,):
        raise ValueError('CAP1_MINIBATCH_SHAPE')
    p=lane_plan(); selected=set(p['online'])
    table=xp.asarray([i in selected for i in range(8192)],dtype=xp.bool_)
    ok=xp.all((lanes>=0)&(lanes<8192))
    safe=xp.clip(lanes,0,8191)
    return table[safe]&ok,ok


def held_environment_class(raw, legacy, xp):
    """Compose the exact LC1 held reward factory with the CAP1 scheduler.

    The LC1 constructor remains hard-held; no old authorization is reused.
    Actual CAP1 constructor admission is a separate production edge.
    """
    from ..lc.integration import make_environment
    lc_class=make_environment(legacy.PTRClearHeldCoverageJoystick,xp,legacy.r11_sample)
    return projected_environment(raw,legacy,lc_class)


def protected_reference(xp, random, info, phase, support, min_mag, max_mag, repeat_p):
    """Independent arithmetic of pinned RED CTRL schedule on the same pre-state.

    No extra environment step and no write to the original random state.
    Phase/support witnesses are native pre-step contact measurements.
    """
    rng,ks,kd,kp,kt,km,kg,kr=random.split(info['rng'],8)
    boundary=info['steps']==0
    age=xp.where(boundary,0,info['m463_age'])
    count=xp.where(boundary,0,info['m463_push_count'])
    target=xp.where(boundary,random.randint(kt,(),12,344),info['m463_next'])
    disabled=xp.where(boundary,random.bernoulli(ks,p=.20),info['m463_no_push']>0)
    direction=xp.where(boundary,random.randint(kd,(),0,6),info['m463_direction'])
    phase_target=xp.where(boundary,random.randint(kp,(),0,3),info['m463_phase_target'])
    side=xp.where(direction==2,1,xp.where(direction==3,2,0))
    phase_match=(phase_target==0)|(phase_target==phase)
    match=xp.where((count>0)&(side>0),support==side,phase_match)
    event=(~disabled)&(age>=target)&(match|(age>=target+8))&(count<2)
    mag=random.uniform(km,(),minval=min_mag,maxval=max_mag)
    gap=random.randint(kg,(),15,31)
    allowed=random.bernoulli(kr,p=repeat_p)
    following=xp.where(event&allowed,age+gap,xp.where(event,xp.asarray(2**30,xp.int32),target))
    new_count=xp.where(event&~allowed,2,count+event.astype(xp.int32))
    return (rng,target,disabled,direction,phase_target,event,mag,gap,allowed,following,new_count,event&(count>0))


def same_values(xp, reference, observed):
    if len(reference)!=len(observed):
        raise ValueError('CAP1_REFERENCE_ARITY')
    ok=xp.asarray(True)
    for a,b in zip(reference,observed):
        if a.shape!=b.shape or a.dtype!=b.dtype:
            raise ValueError('CAP1_REFERENCE_SCHEMA')
        ok=ok&xp.all(a==b)
        if a.dtype.kind=='f':
            ok=ok&xp.all(xp.signbit(a)==xp.signbit(b))&xp.all(xp.isfinite(a))
    return ok
