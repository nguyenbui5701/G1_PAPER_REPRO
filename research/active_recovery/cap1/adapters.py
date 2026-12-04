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
          'cap1_tier', 'cap1_episode', 'cap1_bad')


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
                cap1_bad=xp.zeros((8192,),dtype=xp.bool_))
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
            xp.all(~x['cap1_bad']))


# The six edits are local to CoverageJoystick.step; original random draws,
# no-push, contact matching, command, injection, and native step are retained.
EDITS = (
    ("    info = dict(state.info)\n", "    info = dict(state.info)\n"
     "    if 'cap1_lane' not in info:\n        return CoverageJoystick.step(self,state,action)\n"
     "    if self._h4_arm != 'control' or not self._r12 or self._ffe or self._m463_stage != 'easy_repeat_support':\n"
     "        raise RuntimeError('CAP1_NATIVE_MODE')\n"),
    ("    contact = jp.asarray([\n", "    cap_learning=info['cap1_learning']\n"
     "    cap_tier=jp.where(boundary,info['cap1_tiers'][pre_motion],info['cap1_tier']).astype(jp.int32)\n"
     "    cap_episode=info['cap1_episode']+boundary.astype(jp.int32)\n"
     "    cap_early=jax.random.randint(jax.random.fold_in(k_time,42011),(),12,97,dtype=jp.int32)\n"
     "    next_step=jp.where(cap_learning & boundary,cap_early,next_step)\n"
     "    contact = jp.asarray([\n"),
    ("    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n", "    cap_mag=jax.random.uniform(jax.random.fold_in(k_mag,42012),(),dtype=jp.float32,\n"
     "        minval=jp.where(cap_tier==1,jp.float32(.20),jp.float32(.30)),\n"
     "        maxval=jp.where(cap_tier==1,jp.float32(.30),jp.float32(.40)))\n"
     "    magnitude=jp.where(cap_learning,cap_mag,magnitude)\n"
     "    body_delta = PUSH_UNIT_BODY[direction] * magnitude\n"),
    ("    after = super().step(state, action)\n", "    after = super(CoverageJoystick,self).step(state, action)\n"),
    ("    new_next = jp.where(event & repeat_allowed, age + gap,\n", "    repeat_allowed=jp.where(cap_learning,False,repeat_allowed)\n"
     "    new_next = jp.where(event & repeat_allowed, age + gap,\n"),
    ("    return after.replace(info=out)\n", "    out.update({k:info[k] for k in ('cap1_lane','cap1_learning','cap1_epoch','cap1_tiers')})\n"
     "    out.update(cap1_episode=cap_episode,cap1_tier=cap_tier,\n"
     "        cap1_bad=info['cap1_bad'] | (cap_learning & ((cap_tier<1)|(cap_tier>2)|repeat|\n"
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
    old = textwrap.dedent(''.join(source.splitlines(keepends=True)[fn.lineno-1:fn.end_lineno]))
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
    ns=dict(vars(legacy)); base=legacy.CoverageJoystick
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
