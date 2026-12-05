"""R6B.5 held CAP1 qualification adapters, not a runner or release.

Reuse R6B.4 evidence and the original learning/LC implementations. No root
marker, environment construction, rollout dispatch, fit or optimizer entrypoint.
The proposed complementary reset pool and learning witnesses require separate
exact admission, numeric/migration approval and native/SGD authorization.
"""
from functools import partial
from hashlib import sha256
from pathlib import Path
import inspect
import numpy as np

BASE = '91156e3d72de3f240b2662e4aa40d63c8a28afe8'
PARENT = '1e064ae00a56fdde50048a7c31e6519f3dddd904203c354fba4639bf7c78945a'
R2_RELEASE = 'b91ff1ff90da6e13dd36433e8ca8673bd9f70add'
R2_RAW = '57d843ec0dbb0afc7f1d8008cf2ba5444768e65981e6b216911311da5dafc108'
R2_TRACE = '10dbd62559b577c1c0e7ad7ea2485a5185d80027af73516304205fc62fba38e8'
R2_MANIFEST = '41c0c10910c164c8f8cfa941cf247b0c53f12a83ed1aca686568479a824c699e'
R2_ATTEMPT = 'eca9caadb96e6b9ff4aafb79b1c1675c538c9cdd8af861b614ec64ffea4d09c0'
TRANSPORT_BLOB = '237f46bbe15498814964376ce8eb6ec91fd4e7c9'
CALLBACK_BLOB = 'd098f9c5b2e0538052e71f0a3dda2e3bef8bc322'
COVERAGE_BLOB = 'fdff40b997da0c470aa3e2b4e5dc3f5a27d3d55b'
GRADIENTS_BLOB = '185419fb4ea35d232be50ebf3561e850f74ea692'
MOTION = 5
WINDOW = 500
POOL_PER_ROLE = 128
SELECT_PER_ROLE = 4
SCHEMA = 'CAP1-R6B5-HELD-v1'


def require(ok, key):
    if not bool(ok):
        raise ValueError('CAP1_R6B5_'+key)


def pin(module, expected):
    from ..lc.held import git_blob
    require(git_blob(Path(inspect.getfile(module)).read_bytes()) == expected,
            'SOURCE_PIN_'+module.__name__)


def exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.isfinite(a).all() and np.isfinite(b).all()
            and np.array_equal(a, b)
            and (a.dtype.kind != 'f' or np.array_equal(np.signbit(a), np.signbit(b))))


def complement_pool():
    """Prospective train-only disjoint pool, ranked independently of outcomes."""
    from .core import lane_plan
    plan = lane_plan()
    old, learning = set(plan['online']), set(plan['learning'])
    def role_ids(role):
        ids = [i for i in range(8192) if i not in old
               and plan['split'][i] == 'train' and (i in learning) == role]
        ids.sort(key=lambda i: (sha256(f'{SCHEMA}:nominal:{i}'.encode()).digest(), i))
        require(len(ids) >= POOL_PER_ROLE, 'POOL_SUPPORT')
        return tuple(ids[:POOL_PER_ROLE])
    return role_ids(False)+role_ids(True)


def choose_nominal(ids, motion, actor_motion, nominal):
    """Select from pre-action reset information only, never survival/tracking.
    
    The future caller must derive motion and nominal from the actual reset and
    pinned scheduler RNG, not the completed R2 trace or post-step evidence.
    """
    require(tuple(ids) == complement_pool(), 'POOL_IDENTITY')
    motion, actor_motion, nominal = map(np.asarray, (motion, actor_motion, nominal))
    shape = (2*POOL_PER_ROLE,)
    require(motion.shape == actor_motion.shape == nominal.shape == shape
            and motion.dtype == actor_motion.dtype == np.int32
            and nominal.dtype == np.bool_
            and np.all((motion >= 0)&(motion < 6))
            and np.all((actor_motion >= 0)&(actor_motion < 6)), 'POOL_SCHEMA')
    eligible = (motion == MOTION)&(actor_motion == MOTION)&nominal
    chosen = []
    for lo in (0, POOL_PER_ROLE):
        candidates = np.flatnonzero(eligible[lo:lo+POOL_PER_ROLE])+lo
        chosen.extend(int(ids[i]) for i in candidates[:SELECT_PER_ROLE])
    return dict(ids=tuple(chosen), eligible=int(eligible.sum()),
                eligible_by_role=[int(eligible[:POOL_PER_ROLE].sum()),
                                  int(eligible[POOL_PER_ROLE:].sum())],
                status='PREACTION_SELECTION_ONLY' if chosen else 'NO_SUPPORT_HOLD',
                training_authorized=False)


def reset_selection(jax, jp, coverage, initial, ids):
    """Read actual reset only; no change to scheduler, command, RNG or state.

    Uses pinned CoverageJoystick.step's first split and argmin classification.
    Reset pool/selected wrapper and DR construction remain held callsites.
    """
    pin(coverage, COVERAGE_BLOB)
    require(tuple(ids) == complement_pool(), 'RESET_POOL')
    n = len(ids)
    rng, steps, command = (initial.info[k] for k in ('rng','steps','command'))
    actor_command = initial.obs['state'][:,9:12]
    require(rng.shape == (n,2) and rng.dtype == jp.uint32
            and steps.shape == initial.done.shape == (n,)
            and bool(jp.all(steps == 0)) and bool(jp.all(initial.done == 0))
            and command.shape == actor_command.shape == (n,3)
            and command.dtype == actor_command.dtype == jp.float32
            and bool(jp.all(jp.isfinite(command)&jp.isfinite(actor_command)))
            and exact(command, actor_command), 'RESET_STATE')
    commands = coverage.COMMANDS
    require(commands.shape == (6,3), 'COMMANDS')
    classify = lambda x: jp.argmin(jp.sum(jp.abs(commands-x),axis=-1)).astype(jp.int32)
    no_push = lambda k: jax.random.bernoulli(jax.random.split(k,8)[1],p=.20)
    m,a,no = jax.device_get(jax.jit(jax.vmap(lambda x,y,k:
        (classify(x),classify(y),no_push(k))))(command,actor_command,rng))
    return choose_nominal(ids,m,a,no)


def nominal_complement(ids, trace, commands):
    """Read a complementary motion5 witness; do not rewrite R2 decision.

    Actual lane/DR/RNG, raw flags, action support and evidence admission remain
    separate. Includes every prospectively selected lane, not survivor sampling.
    """
    from .r6b4_diagnostic import numeric_contract
    c = numeric_contract(.02)
    pool = complement_pool()
    require(0 < len(ids) <= 2*SELECT_PER_ROLE and len(set(ids)) == len(ids)
            and all(i in pool for i in ids)
            and tuple(ids) == tuple(i for i in pool if i in set(ids))
            and sum(i in pool[:POOL_PER_ROLE] for i in ids) <= SELECT_PER_ROLE
            and sum(i in pool[POOL_PER_ROLE:] for i in ids) <= SELECT_PER_ROLE, 'NOMINAL_IDS')
    n = len(ids)
    shape = (2,WINDOW,n)
    bools = ('boundary','nominal','event','terminal','truncation','timeout','changed')
    ints = ('motion','actor_motion')
    floats = ('linear_error','yaw_error')
    require(set(trace) == set(bools+ints+floats), 'NOMINAL_FIELDS')
    for keys, dtype in ((bools,np.bool_),(ints,np.int32),(floats,np.float32)):
        for k in keys:
            a = trace[k]
            require(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(),
                    'NOMINAL_FIELD_'+k)
    require(commands.shape == shape+(3,) and commands.dtype == np.float32
            and np.isfinite(commands).all()
            and np.all(trace['boundary'][:,0]) and np.all(trace['nominal'][:,0])
            and np.all(trace['motion'][:,0] == MOTION)
            and np.all(trace['actor_motion'][:,0] == MOTION)
            and exact(commands[0,0],commands[1,0])
            and all(np.all(trace[k]>=0) for k in floats), 'NOMINAL_INITIAL')
    done = trace['terminal']|trace['truncation']
    require(not np.any(trace['terminal']&trace['truncation'])
            and np.array_equal(trace['boundary'][:,1:],done[:,:-1])
            and np.all(trace['nominal'][:,1:][~trace['boundary'][:,1:]] ==
                       trace['nominal'][:,:-1][~trace['boundary'][:,1:]])
            and not np.any(trace['nominal']&trace['event'])
            and all(np.all((trace[k]>=0)&(trace[k]<6)) for k in ints),
            'NOMINAL_CHRONOLOGY')
    survived = ~np.any(done,axis=1)&~np.any(trace['boundary'][:,1:],axis=1)
    full = survived&~np.any(trace['event']|trace['timeout']|trace['changed'],axis=1)
    full &= np.all(trace['nominal'],axis=1)
    full &= np.all((trace['motion']==MOTION)&(trace['actor_motion']==MOTION),axis=1)
    full &= np.all(commands.view(np.uint32)==commands[:,0:1].view(np.uint32),axis=(1,3))
    matched = full[0]&full[1]
    lost = survived[0]&~survived[1]
    rows = {}
    for k in floats:
        rms = np.sqrt(np.mean(trace[k].astype(np.float64)**2,axis=1))
        rows[k] = [[float(rms[a,i]) if full[a,i] else None for i in range(n)] for a in range(2)]
    metrics = None
    if np.any(matched):
        lin,yaw = [np.array([[v if v is not None else 0 for v in arm] for arm in rows[k]])
                   for k in floats]
        l0,l1 = lin[:,matched].mean(axis=1)
        y0,y1 = yaw[:,matched].mean(axis=1)
        metrics = dict(n=int(matched.sum()),reference_linear=float(l0),candidate_linear=float(l1),
                       reference_yaw=float(y0),candidate_yaw=float(y1))
        tracking = l1<=c['linear_multiplier']*l0+c['linear_add'] and y1<=c['yaw_multiplier']*y0+c['yaw_add']
    else:
        tracking = False
    status = ('HOLD_LOST_NOMINAL' if np.any(lost) else
              'INCONCLUSIVE_NO_COMMON_WINDOW' if not np.any(matched) else
              'HOLD_TRACKING' if not tracking else 'MOTION5_WINDOW_ONLY')
    return dict(status=status, ids=list(ids), survived=survived.tolist(), full=full.tolist(),
                matched_ids=[int(i) for i,m in zip(ids,matched) if m],
                lost_ids=[int(i) for i,m in zip(ids,lost) if m],
                lost_full_ids=[int(i) for i,m in zip(ids,full[0]&~full[1]) if m],
                rms=rows, metrics=metrics,
                raw_admission_verified=False, production_release_ready=False)


def transport_record(layout):
    """Versioned export metadata; not a policy checkpoint/export or approval."""
    from . import feasible_distribution as f
    pin(f, TRANSPORT_BLOB)
    cal = f.calibrate(*layout,band=.02)
    q,s,b,m = map(np.asarray,layout)
    return dict(schema=SCHEMA,transport_blob=TRANSPORT_BLOB,band=.02,
                calibration_sha256=cal.digest,pose=q.tolist(),scale=float(s),
                bounds=b.tolist(),limited=m.astype(np.int32).tolist())


def restore_transport(record, layout):
    """Recompute from independently admitted native layout; reject mismatch."""
    require(record == transport_record(layout), 'EXPORT_IDENTITY')
    from .feasible_distribution import calibrate
    return calibrate(*layout,band=.02)


def bind_stack(original, loss_fn, layout, distribution, ppo_networks, jp):
    """Return isolated feasible network and exact LC partial, no mutable trainer.

    The caller must admit original typed M30, real native layout and exact
    existing loss hyperparameters. Both future comparator arms use this SAME
    transported distribution (PPO-only here means LC PPO without CAP1 aux).
    """
    from ..lc.integration import build_shadow_loss
    from . import feasible_distribution as f
    require(type(loss_fn) is partial and loss_fn.func is build_shadow_loss()
            and not loss_fn.args and loss_fn.keywords.get('ppo_network') is original,
            'LC_LOSS_IDENTITY')
    record = transport_record(layout)
    cal = restore_transport(record, layout)
    network = f.bind_held(original,distribution,ppo_networks,jp,cal)
    new_loss = partial(loss_fn.func, **dict(loss_fn.keywords,ppo_network=network))
    return network,new_loss,record


def _policy_kl(network, distribution):
    """Same immutable transport on both old/new latent Gaussians."""
    from . import actor, feasible_distribution as f
    from .diagnostics import policy_displacement
    actor.verify_source(distribution)
    pin(f, TRANSPORT_BLOB)
    d = network.parametric_action_distribution
    require(type(d) is distribution.NormalTanhDistribution and d.param_size==58
            and d._event_ndims==1 and d._min_std==.001 and d._var_scale==1
            and type(d._postprocessor) is f.Transport, 'KL_TRANSPORT')
    transport = d._postprocessor
    require(type(transport._base) is distribution.TanhBijector, 'KL_BASE')
    def measure(old,new,norm,obs,valid):
        require(network.parametric_action_distribution is d
                and d._postprocessor is transport, 'KL_MUTATION')
        return policy_displacement(old.policy,new.policy,obs,valid,
            lambda p,o:network.policy_network.apply(norm,p,actor.native_policy_observation(norm,o)),d)
    return measure


def held_callbacks(network, *, loss_fn, optimizer, gradients, optax, axis,
                   networks, ppo_networks, statistics, linen):
    """Reuse exact callback code with only its KL bind line projected.

    No optimizer dispatch. Production_shape guards and original loss remain.
    No patch to historical pinned source; no relaxed original tanh guard.
    """
    from . import rollout_binding as rb
    from ..lc import held
    from ..lc.integration import build_shadow_loss
    pin(rb,CALLBACK_BLOB)
    pin(gradients,GRADIENTS_BLOB)
    require(type(loss_fn) is partial and loss_fn.func is build_shadow_loss()
            and not loss_fn.args and loss_fn.keywords.get('ppo_network') is network,
            'CALLBACK_LOSS')
    before = "    policy_kl=actor.bind_policy_kl(loss_fn.keywords['ppo_network'],distribution)\n"
    after = "    policy_kl=_held_policy_kl(loss_fn.keywords['ppo_network'],distribution)\n"
    source = held.project(inspect.getsource(rb.callbacks),((before,after),))
    scope = dict(vars(rb),_held_policy_kl=_policy_kl)
    exec(compile(source,'<R6B5 held callback>','exec'),scope)
    return scope['callbacks'](loss_fn=loss_fn,optimizer=optimizer,gradients=gradients,optax=optax,
        axis=axis,networks=networks,ppo_networks=ppo_networks,statistics=statistics,
        linen=linen,normalize_observations=True,production_integrity=True)


def make_retained_actor_replay(jax,jp,network,params,norm):
    """Frozen actor replay of one retained 128-lane tick, not a physics replay.

    No privileged simulator observation. Uses stored raw z, not inverse action.
    Exact installed source/typed payload/manifest/key admission is still needed.
    """
    from .actor import native_policy_observation
    from .r6b4_diagnostic import N
    d = network.parametric_action_distribution
    def read(obs,z):
        logits=network.policy_network.apply(norm,params.policy,native_policy_observation(norm,obs))
        return logits,d.postprocess(z),d.log_prob(logits,z)
    compiled=jax.jit(read)
    def replay(recorded):
        require(set(recorded)=={'actor_obs','logits','latent','action','logprob'},'ACTOR_FIELDS')
        for k,w in (('actor_obs',103),('logits',58),('latent',29),('action',29),('logprob',1)):
            a = np.asarray(recorded[k])
            require(a.shape==((N,) if w==1 else (N,w)) and a.dtype==np.float32
                    and np.isfinite(a).all(),'ACTOR_FIELD_'+k)
        got=jax.device_get(compiled(jp.asarray(recorded['actor_obs']),jp.asarray(recorded['latent'])))
        return dict(fields={k:exact(v,recorded[k]) for k,v in zip(('logits','action','logprob'),got)},
                    latent_rng_replayed=False, training_authorized=False)
    return replay


def retained_r2_identity(out):
    """Reuse original readback and exact R2 pins; no new physical transition.

    Caller supplies retained original directory, not an invented NPZ or prefix.
    Does not replay actor, reconstruct terminal vectors or admit old PPO samples.
    """
    from . import r6b4_diagnostic as d
    import json
    out=Path(out)
    require(d.file_digest(out/'attempt.json')==R2_ATTEMPT,'R2_ATTEMPT')
    report=d.read_raw_bundle(out,R2_MANIFEST,R2_ATTEMPT,R2_RELEASE)
    m=json.loads((out/'r6b4_raw_manifest.json').read_bytes())
    require(m['raw_sha256']==R2_RAW and m['trace_sha256']==R2_TRACE
            and report['raw_sha256']==R2_RAW,'R2_PIN')
    return report


def row_loss(loss_fn):
    """Exact LC loss plus stop-gradient per-row evidence for disposable witness.

    Aux arrays are time-major (32,1024), never added to objective, actor inputs
    or original gradient reduction. Compare loss and existing metrics to
    original before admitting this read-only projection.
    """
    from brax.training.agents.ppo import losses
    from ..lc import held
    from ..lc.integration import SHADOW_EDITS, build_shadow_loss, shadow_metrics
    require(type(loss_fn) is partial and loss_fn.func is build_shadow_loss()
            and not loss_fn.args,'ROW_LOSS')
    before='  return total_loss, {\n      **credit_aux,\n'
    extra=('  credit_aux.update({\n'
           "      'r6b5_raw': jax.lax.stop_gradient(raw_advantages),\n"
           "      'r6b5_advantage': jax.lax.stop_gradient(advantages),\n"
           "      'r6b5_base_raw': jax.lax.stop_gradient(base_raw),\n"
           "      'r6b5_base_advantage': jax.lax.stop_gradient(base_normalized),\n"
           "      'r6b5_ratio': jax.lax.stop_gradient(rho_s)})\n")
    projected=held._build(losses,'compute_ppo_loss',held.BRAX_LOSSES_BLOB,
        (*SHADOW_EDITS,(before,extra+before)),
        {'_lc_metrics':held.credit_metrics,'_lc_shadow':shadow_metrics})
    return partial(projected,**loss_fn.keywords)


def action_score(tag, raw, advantage, base_raw, base_advantage, ratio,
                 behavior, before, ppo_after, cap_after, epsilon):
    """Read-only, row-aligned actual action score differences; no new reward.

    All arrays must be independently source-admitted on the SAME fresh batch.
    Report sign strata, not choose rows based on observed score differences.
    """
    from ..lc.held import BITS
    shape = (32,1024)
    require(tag.shape==shape and tag.dtype==np.int32 and np.all((tag>=0)&(tag<=4095)), 'SCORE_TAG')
    for a in (raw,advantage,base_raw,base_advantage,ratio,behavior,before,ppo_after,cap_after):
        require(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),'SCORE_ARRAY')
    require(np.isfinite(epsilon) and 0<epsilon<1 and np.all(ratio>0),'SCORE_RATIO')
    # This is a numerical cross-check, not a substitute for exact JAX admission.
    expected=np.exp(before.astype(np.float64)-behavior.astype(np.float64))
    require(np.allclose(ratio,expected,rtol=2e-6,atol=1e-7),'SCORE_RATIO_BIND')
    has=lambda k:(tag&BITS[k])!=0
    safe=has('eligible')&has('safe')
    positive=has('progress_pos')|has('reserve_pos')|has('transfer_pos')|has('final_pos')|has('net_pos')
    require(not np.any(positive&~safe),'UNSAFE_POSITIVE_CREDIT')
    unsafe=has('eligible')&~has('safe')
    p=ppo_after.astype(np.float64)-before
    q=cap_after.astype(np.float64)-before
    d=q-p
    clipped=((ratio>1+epsilon)&(advantage>0))|((ratio<1-epsilon)&(advantage<0))
    masks={'all':np.ones(shape,bool),'safe_beneficial':safe&positive,'unsafe':unsafe}
    reports={}
    for name,mask in masks.items():
        reports[name]={}
        for sign,s in [('positive',advantage>0),('negative',advantage<0),('zero',advantage==0)]:
            m=mask&s
            n=int(m.sum())
            reports[name][sign]=dict(n=n,ppo_delta=float(p[m].mean()) if n else None,
                cap_delta=float(q[m].mean()) if n else None,
                incremental_delta=float(d[m].mean()) if n else None,
                sign_aligned_delta=float((np.sign(advantage[m])*d[m]).mean()) if n else None,
                raw_advantage=float(raw[m].mean()) if n else None,
                actual_advantage=float(advantage[m].mean()) if n else None,
                base_raw_advantage=float(base_raw[m].mean()) if n else None,
                base_advantage=float(base_advantage[m].mean()) if n else None,
                clipping_rows=int(clipped[m].sum()))
    return dict(groups=reports,qualification='DESCRIPTIVE_ONLY',
                learned_recovery=False,production_release_ready=False)


def build_disposable_pair(network, *, loss_fn, optimizer, gradients, optax, axis,
                          networks, ppo_networks, statistics, linen):
    """Held single-minibatch kernel, not a runtime or an admission mechanism.

    Must be called only inside a future authorized, source-bound single-device
    pmap on fresh feasible-policy data, with actual original shuffled masks,
    a frozen behavior normalizer and an independently admitted head/scale.
    The caller must discard both proposed states. PPO-only disables the CAP1
    auxiliary path, NOT LC reward/credit. No old PPO data, no checkpoint write.
    """
    import jax
    import jax.numpy as jp
    from .adapters import online_mask
    from .rollout_binding import adam_count
    head_opt, mb = held_callbacks(network,loss_fn=loss_fn,optimizer=optimizer,
        gradients=gradients,optax=optax,axis=axis,networks=networks,
        ppo_networks=ppo_networks,statistics=statistics,linen=linen)
    read_loss = row_loss(loss_fn)
    dist = network.parametric_action_distribution
    def pair(carry,data,norm,*,lanes,row_valid,selected,scale,provenance_ok):
        opt,params,key,head = carry
        if (lanes.shape!=(1024,) or lanes.dtype!=jp.int32
                or row_valid.shape!=(1024,32) or row_valid.dtype!=jp.bool_
                or selected.shape!=(1024,) or selected.dtype!=jp.bool_
                or scale.shape!=(67,) or scale.dtype!=jp.float32
                or provenance_ok.shape!=() or provenance_ok.dtype!=jp.bool_):
            raise ValueError('CAP1_R6B5_PAIR_SCHEMA')
        expected,lanes_ok = online_mask(jp,lanes)
        distinct = jp.all(jp.sort(lanes)[1:] != jp.sort(lanes)[:-1])
        # Admission of the real generated permutation and native row_mask is
        # external. Do not turn caller-supplied flags into provenance evidence.
        support = jp.any(row_valid&selected[:,None])
        raw = data.extras['policy_extras']['raw_action']
        action = data.action
        behavior = data.extras['policy_extras']['log_prob']
        if (raw.shape!=action.shape or action.shape!=(1024,32,29)
                or raw.dtype!=jp.float32 or action.dtype!=jp.float32
                or behavior.shape!=(1024,32) or behavior.dtype!=jp.float32):
            raise ValueError('CAP1_R6B5_PAIR_ACTION')
        def same(a,b):
            if a.shape!=b.shape or a.dtype!=b.dtype:
                raise ValueError('CAP1_R6B5_PAIR_EXACT_SCHEMA')
            ok=jp.isfinite(a)&jp.isfinite(b)&(a==b)
            if a.dtype.kind=='f':ok=ok&(jp.signbit(a)==jp.signbit(b))
            return jp.all(ok)
        def logp(par):
            return dist.log_prob(network.policy_network.apply(norm,par.policy,data.observation),raw)
        before=logp(params)
        key_next,key_loss=jax.random.split(key)
        loss,original=loss_fn(params,norm,data,key_loss)
        read_value,detail=read_loss(params,norm,data,key_loss)
        original_ok=same(loss,read_value)
        for k,v in original.items():
            original_ok=original_ok&same(v,detail[k])
        good=(provenance_ok&lanes_ok&distinct&jp.all(expected==selected)&support
              &jp.all(jp.isfinite(scale)&(scale>=1e-6))
              &(adam_count(opt,optax.ScaleByAdamState)==3920)
              &same(action,dist.postprocess(raw))&same(before,behavior)
              &original_ok&jp.isfinite(loss))
        common=dict(row_valid=row_valid,selected=selected,scale=scale,provenance_ok=good)
        ref,m0=mb(carry,data,norm,enabled=jp.asarray(False),**common)
        cap,m1=mb(carry,data,norm,enabled=jp.asarray(True),**common)
        ok=(good&m0['cap1_commit']&m1['cap1_commit']
            &~m0['cap1_head_update']&m1['cap1_head_update']
            &~m0['cap1_aux_active']&m1['cap1_aux_active']
            &jp.all(ref[2]==key_next)&jp.all(cap[2]==key_next)
            &(adam_count(ref[0],optax.ScaleByAdamState)==3921)
            &(adam_count(cap[0],optax.ScaleByAdamState)==3921)
            &(ref[3].count==head.count)&(cap[3].count==head.count+1))
        lp0,lp1=logp(ref[1]),logp(cap[1])
        ok=ok&jp.all(jp.isfinite(lp0)&jp.isfinite(lp1))
        # Return only measurement, not the disposable trained states.
        transpose=lambda x:jp.swapaxes(x,0,1)
        return dict(ok=ok,reference_metrics=m0,candidate_metrics=m1,
            tag=transpose(data.extras['state_extras']['iarl_lc_credit_tag']),
            raw=detail['r6b5_raw'],advantage=detail['r6b5_advantage'],
            base_raw=detail['r6b5_base_raw'],base_advantage=detail['r6b5_base_advantage'],
            ratio=detail['r6b5_ratio'],behavior=transpose(behavior),
            before=transpose(before),ppo_after=transpose(lp0),cap_after=transpose(lp1))
    return head_opt,pair


def score_disposable(result, epsilon):
    """Reject failed paired transaction before reporting signed action scores."""
    require(np.asarray(result['ok']).shape==() and
            np.asarray(result['ok']).dtype==np.bool_ and bool(result['ok']),
            'DISPOSABLE_TRANSACTION_HOLD')
    keys=('tag','raw','advantage','base_raw','base_advantage','ratio','behavior',
          'before','ppo_after','cap_after')
    return action_score(*(np.asarray(result[k]) for k in keys),epsilon)




# R6B.5 completion: held callsites. No existing marker can authorize these.
GENERATED_SHA='2fc9b2f33a80e9f30f15ded388f443d1a43129cd26a6963bcae9ea43257aadcb'
R5G2_BLOB='79047db0e2740e43b224f641e8f6d798b939c110'
R6B4_BLOB='2bc94ed575a6e3f9af1e42d19386aa9c573bbe63'
WRAPPER_BLOB='62e2823b80b692befe29e4640d0b7a816e52271c'
BRA_WRAPPER_BLOB='2c09c8268a29d14c832dd07050575e4541ee98af'
NATIVE_ID='H4IARL_CAP1_R6B5_NATIVE_R1_GO'
NATIVE_SCOPE=dict(reset_lanes=8192,collection_ticks=32,collection_steps=262144,
    complement_pool=256,complement_lanes_max=8,complement_ticks=500,
    complement_steps_max=8000,native_steps_max=270144,constructor_calls=1,
    abstract_reset_traces=1,actual_resets=1,watchdog_seconds=3600,
    optimizer_updates=0,normalizer_updates=0,
    production_committed_rollouts=0)
FIRST_MINIBATCH=0


def _native_context(root,ctx,payload,wrapped,initial):
    """Separate future release only; old R5F/G/R6B4 contexts cannot dispatch."""
    from . import production as p
    require(p.r5f_require_context(root) is ctx
            and ctx['authorization']['id']==NATIVE_ID
            and ctx['authorization']['scope']==NATIVE_SCOPE
            and ctx['training_authorized'] is False
            and ctx['r5f_typed_parent_verified'] is True
            and ctx['r5f_attempted'] is False
            and tuple(ctx['r5f_ids'])==tuple(range(8192))
            and ctx['r5f_wrapper'] is wrapped and ctx['r5f_reset_state'] is initial
            and ctx.get('r6b5_payload') is payload,'NATIVE_CONTEXT')
    from .r6b4_diagnostic import numeric_digest
    require(ctx['authorization'].get('numeric')==dict(band=.02,sha256=numeric_digest(.02)),
            'NATIVE_NUMERIC')
    require(ctx['authorization'].get('parent_sha256')==PARENT,'NATIVE_PARENT')
    ctx['r5f_attempted']=True


def take_reset(jax,jp,initial,positions,total):
    """Slice actual reset rows, including first_obs/first_data; no second reset."""
    ix=np.asarray(positions)
    require(ix.ndim==1 and ix.dtype.kind in 'iu' and len(ix)>0
            and len(set(map(int,ix)))==len(ix) and np.all((ix>=0)&(ix<total)),
            'RESET_INDICES')
    ix=jp.asarray(ix,jp.int32)
    def take(v):
        require(v.ndim>=1 and v.shape[0]==total,'RESET_LEAF')
        return v[ix]
    return jax.tree_util.tree_map(take,initial)


def dr_leaf_exact(axis, x, y):
    """Typed equality for DR only: never coerce metadata to physical numbers."""
    if x is None or y is None:
        return axis is None and x is None and y is None
    a,b=np.asarray(x),np.asarray(y)
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return False
    if a.dtype.kind in 'bifu':
        return exact(a,b)
    if axis is None and a.dtype.kind in 'SU':
        return np.array_equal(a,b)
    # Unknown/object/structured leaves are not silently accepted.
    return False


def check_selected_dr(jax,jp,full_dr,selected_dr,positions,total):
    """Compare every dynamic MJX leaf against original full reset DR rows.

    Static metadata and axis pytrees must also agree; no assumed all-batched
    model. A failed comparison is HOLD, not permission to regenerate reset.
    """
    ix=jp.asarray(positions,jp.int32)
    a,b=full_dr._mjx_model_v,selected_dr._mjx_model_v
    ax,bx=full_dr._in_axes,selected_dr._in_axes
    leaf=lambda x:x is None
    require(jax.tree_util.tree_structure(a,is_leaf=leaf)==jax.tree_util.tree_structure(b,is_leaf=leaf)
            and jax.tree_util.tree_structure(ax,is_leaf=lambda x:x is None)==
                jax.tree_util.tree_structure(bx,is_leaf=lambda x:x is None),'DR_TREE')
    aa=jax.tree_util.tree_leaves(ax,is_leaf=lambda x:x is None)
    bb=jax.tree_util.tree_leaves(bx,is_leaf=lambda x:x is None)
    require(len(aa)==len(bb) and all(x==y and (x is None or type(x) is int and x==0)
                                    for x,y in zip(aa,bb)),'DR_AXES')
    def compare(path,axis,x,y):
        label=jax.tree_util.keystr(path)
        if axis==0:
            require(x is not None and hasattr(x,'ndim') and x.ndim>0
                    and x.shape[0]==total,'DR_BATCH '+label)
            x=x[ix]
        require(dr_leaf_exact(axis,x,y),'DR_LEAF '+label+' '+
                str(type(x).__name__)+'/'+str(type(y).__name__)+' '+
                str(getattr(x,'dtype',None))+'/'+str(getattr(y,'dtype',None)))
        return True
    jax.tree_util.tree_map_with_path(compare,ax,a,b,is_leaf=leaf)
    return True


def select_native_reset(jax,jp,coverage,initial,wrapped,env,randomizer,wrap_fn,cfg):
    """Use the full fresh-collection reset as the only actual reset.

    Original DR key derivation is reused, and each selected rebuilt model leaf
    must be exactly the slice of the full DR model. No physics in this helper.
    """
    import functools
    from . import production as p
    from .r6b4_diagnostic import native_layout
    pool=complement_pool()
    subset=take_reset(jax,jp,initial,pool,8192)
    chosen=reset_selection(jax,jp,coverage,subset,pool)
    ids=chosen['ids']
    if not ids:
        return chosen,None,None
    full_dr=wrapped.env.env
    _,local=jax.random.split(jax.random.PRNGKey(1));local=jax.random.fold_in(local,0)
    _,key_env,_=jax.random.split(local,3)
    keys=jax.random.split(key_env,8192)[jp.asarray(ids,jp.int32)]
    original=env._mjx_model
    try:
        selected=wrap_fn(env,episode_length=cfg['episode_length'],
             action_repeat=cfg['action_repeat'],randomization_fn=functools.partial(randomizer,rng=keys))
    finally:
        env._mjx_model=original
    dr=selected.env.env
    require(type(selected) is type(wrapped) and type(selected.env) is type(wrapped.env)
            and type(dr) is type(full_dr) and dr.env is env and selected.unwrapped is env
            and selected.env.episode_length==1000 and selected.env.action_repeat==1,'SELECTED_WRAPPER')
    p.r5f_require_concrete(jax,(dr._mjx_model_v,env._mjx_model),'R6B5 selected DR')
    check_selected_dr(jax,jp,full_dr,dr,ids,8192)
    native_layout(env,dr)
    state=take_reset(jax,jp,initial,ids,8192)
    from .core import lane_plan
    role=jp.asarray([i in set(lane_plan()['learning']) for i in ids],jp.bool_)
    n=len(ids);info=dict(state.info)
    require(not any(k.startswith('cap1_') for k in info),'SELECTED_METADATA')
    info.update(cap1_lane=jp.asarray(ids,jp.int32),cap1_learning=role,
        cap1_epoch=jp.ones(n,jp.int32),cap1_tiers=jp.ones((n,6),jp.int32),
        cap1_tier=jp.zeros(n,jp.int32),cap1_episode=jp.full(n,-1,jp.int32),
        cap1_bad=jp.zeros(n,jp.bool_),cap1_checked=jp.zeros(n,jp.int32))
    return chosen,selected,state.replace(info=info)


def project_nominal_tick(ids):
    """Reuse exact R2 endpoint/LC projector with only lane identity and N scoped."""
    from . import r6b4_diagnostic as d
    from .core import lane_plan
    pin(d,R6B4_BLOB)
    role=np.asarray([i in set(lane_plan()['learning']) for i in ids],np.bool_)
    require(0<len(ids)<=8 and len(set(ids))==len(ids) and all(i in complement_pool() for i in ids),
            'PROJECT_IDS')
    scope=dict(vars(d),N=len(ids),online_identity=lambda:(tuple(ids),role))
    # No source edits: bind identical function body against private globals.
    exec(compile(inspect.getsource(d.project_tick),'<R6B5 selected endpoint>','exec'),scope)
    return scope['project_tick']


def run_nominal_complement(jax,jp,ctx,payload,original,feasible,chosen,wrapped,state,layout):
    """Held native callback; only called by the future admitted native pair."""
    from . import production as p, r6b4_diagnostic as d
    from ..lc.integration import transition
    from brax.training.agents.ppo import networks
    require(p.r5f_require_context(ctx['root']) is ctx and ctx['authorization']['id']==NATIVE_ID
            and ctx.get('r6b5_nominal_pending') is True,'NOMINAL_CONTEXT')
    ctx['r6b5_nominal_pending']=False
    ids=chosen['ids']
    if not ids:
        return dict(status='NO_SUPPORT_HOLD',native_steps=0,training_authorized=False)
    ts=payload['training_state']; params=(ts.normalizer_params,ts.params.policy)
    env=ctx['environment'];dr=wrapped.env.env
    def actor(net):
        policy=networks.make_inference_fn(net)(params,deterministic=False)
        dist=net.parametric_action_distribution
        def infer(obs,key):
            a,extras=policy(obs,key)
            z=extras['raw_action'];lp=extras['log_prob']
            logits=net.policy_network.apply(*params,obs)
            def same(x,y):
                return jp.all(jp.isfinite(x)&jp.isfinite(y)&(x==y)&(jp.signbit(x)==jp.signbit(y)))
            ok=same(a,dist.postprocess(z))&same(lp,dist.log_prob(logits,z))&jp.all(jp.isfinite(logits))
            return a,z,lp,logits,ok
        return jax.jit(infer)
    actors=[actor(net) for net in (original,feasible)]
    step=jax.jit(lambda s,a:wrapped.step(s,a))
    project=project_nominal_tick(ids)
    lc=d.make_lc_row_replay(jax,jp,transition())
    states=[jax.tree_util.tree_map(lambda x:x,state) for _ in range(2)]
    traces=[[],[]];raws=[[],[]]
    fields=('boundary','nominal','event','terminal','truncation','timeout','changed',
            'motion','actor_motion','linear_error','yaw_error')
    for tick in range(WINDOW):
        key=jax.random.fold_in(jax.random.fold_in(payload['local_key'],6505),tick)
        for arm,net in enumerate((original,feasible)):
            before=states[arm]
            action,z,lp,logits,ok=actors[arm](before.obs,key)
            require(bool(ok),'NOMINAL_POLICY')
            # The exact projector retains native endpoint and LC checks.
            after=p.r5f_model_call(jax,env,dr,
                lambda:jax.block_until_ready(step(before,action)),'R6B5 nominal step')
            row,_,raw=project(jax,before,after,action,layout,env.mjx_model,lc_replay=lc,
                failure_path=ctx['out']/'r6b5_lc_failure.npz',tick=tick,arm=arm)
            raw.update(jax.device_get(dict(action=action,logits=logits,latent=z,logprob=lp)))
            if arm==1:
                q,s,b,m=layout
                a=np.asarray(raw['action']);sep=q+s*a
                fused=(q.astype(np.float64)+float(s)*a.astype(np.float64)).astype(np.float32)
                require(not np.any(row['ctrl']) and all(not np.any((m!=0)&((v<b[:,0])|(v>b[:,1])))
                    for v in (sep,fused)),'NOMINAL_CANDIDATE_SUPPORT')
            traces[arm].append(row);raws[arm].append(raw);states[arm]=after
    trace={k:np.asarray([[row[k] for row in a] for a in traces]) for k in d.TRACE_FIELDS}
    raw={k:np.asarray([[row[k] for row in a] for a in raws]) for k in raws[0][0]}
    path=ctx['out']/'r6b5_nominal.npz'
    pin_value=write_capture(path,dict(**{'trace_'+k:v for k,v in trace.items()},
        **{'raw_'+k:v for k,v in raw.items()},ids=np.asarray(ids,np.int32)),16*1024**2)
    with np.load(path,allow_pickle=False) as saved:
        require(exact(saved['ids'],np.asarray(ids,np.int32)),'NOMINAL_READ_IDS')
        report=nominal_complement(ids,{k:saved['trace_'+k] for k in fields},saved['raw_command'])
    return dict(report,sha256=pin_value,native_steps=2*WINDOW*len(ids),training_authorized=False)


def write_capture(path,arrays,cap):
    """Exclusive bounded NPZ, exact independent readback; no checkpoint write."""
    import os
    from io import BytesIO
    path=Path(path)
    require(path.parent.is_dir() and not path.parent.is_symlink() and not path.exists()
            and not path.is_symlink() and all(np.asarray(a).dtype.kind in 'bifu'
            and np.isfinite(a).all() for a in arrays.values()),'CAPTURE_SCHEMA')
    buf=BytesIO();np.savez(buf,**arrays);raw=buf.getvalue()
    require(0<len(raw)<=cap,'CAPTURE_CAP')
    with path.open('xb') as fd:
        fd.write(raw);fd.flush();os.fsync(fd.fileno())
    reread=path.read_bytes()
    require(reread==raw,'CAPTURE_BYTES')
    with np.load(BytesIO(reread),allow_pickle=False) as data:
        require(set(data.files)==set(arrays) and all(exact(data[k],v) for k,v in arrays.items()),
                'CAPTURE_READBACK')
    return sha256(reread).hexdigest()


def project_fresh_scan(source):
    """Reuse exact generated acting/LC/precheck prefix; retain no training tail."""
    from . import r5g2_scan as g
    pin(g,R5G2_BLOB)
    require(sha256(source.encode()).hexdigest()==GENERATED_SHA,'FRESH_SOURCE')
    old=g.project_scan(source)
    cut='    return result\n'
    require(old.count(cut)==1,'FRESH_CUT')
    out=old.replace(cut,
        '    result["fresh"]=cap1_capture(data,key_sgd,result["scale"],result["valid"])\n'+cut,1)
    require(out.replace('    result["fresh"]=cap1_capture(data,key_sgd,result["scale"],result["valid"])\n','',1)==old,
            'FRESH_REVERSE')
    compile(out,'<R6B5 fresh generated collection>','exec')
    return out


def capture_first_minibatch(jax,jp,data,key_sgd,scale,valid,layout,postprocess):
    """Exact first-pass shuffle and first minibatch, no outcome-based selection."""
    from . import rollout_binding as rb,transaction
    from .core import lane_plan
    mask,mask_ok=rb.row_mask(data)
    ids=jp.asarray(lane_plan()['online'],jp.int32)
    selected=jp.zeros(8192,jp.bool_).at[ids].set(True)
    _,key_perm,key_grad=jax.random.split(key_sgd,3)
    permutation=jax.random.permutation(key_perm,jp.arange(8192,dtype=jp.int32))
    shuffled,masks,roles,perm_ok=transaction.shuffle_pass(data,mask,selected,permutation)
    q,s,b,m=map(jp.asarray,layout)
    action=data.action;raw=data.extras['policy_extras']['raw_action']
    sent=postprocess(raw)
    support=jp.all(jp.isfinite(action)&jp.isfinite(raw)&(action==sent)&
        (jp.signbit(action)==jp.signbit(sent))&(jp.abs(action)<=1))
    # Transport calibration has guarded float32 endpoints. Keep actual request
    # and source control flags; do not infer physical safety from support.
    requested=q+s*action
    support=support&jp.all((m==0)|((requested>=b[:,0])&(requested<=b[:,1])))
    ctrl=data.extras['state_extras']['r12_ctrl_excess']
    ok=valid&mask_ok&perm_ok&support&jp.all(ctrl==0)&jp.all(jp.isfinite(scale)&(scale>=1e-6))
    return dict(ok=ok,data=jax.tree_util.tree_map(lambda x:x[FIRST_MINIBATCH],shuffled),
        row_valid=masks[FIRST_MINIBATCH],selected=roles[FIRST_MINIBATCH],
        lanes=permutation.reshape(8,1024)[FIRST_MINIBATCH],permutation=permutation,
        key_grad=key_grad,scale=scale,selected_valid=jp.sum(mask[ids],dtype=jp.int32),
        selected_mb_valid=jp.sum(masks[FIRST_MINIBATCH]&roles[FIRST_MINIBATCH,:,None],dtype=jp.int32))


def collect_fresh(root,ctx,source,ppo,net,payload,wrapped,initial,cfg,layout):
    """Private generated full-shape ZERO SGD callback, future admission only."""
    from . import production as p,r5g2_scan as g,rollout_binding as rb,epoch_binding
    import jax
    import jax.numpy as jp
    import optax
    from brax.training.agents.ppo import networks
    require(p.r5f_require_context(root) is ctx and ctx['authorization']['id']==NATIVE_ID
            and ctx.get('r6b5_collection_pending') is True,'COLLECT_CONTEXT')
    ctx['r6b5_collection_pending']=False
    require(jax.__version__=='0.4.35' and jax.default_backend()=='gpu'
            and jax.local_device_count()==jax.process_count()==1
            and (cfg['num_envs'],cfg['batch_size'],cfg['num_minibatches'],cfg['unroll_length'])==(8192,1024,8,32),
            'COLLECT_CONFIG')
    from mujoco_playground._src import wrapper
    from mujoco_playground import registry
    from paper_config import ENV
    rb.validate_training_wrapper(wrapped,ctx['environment'],wrapper.wrap_for_brax_training,
        registry.get_domain_randomizer(ENV),cfg['episode_length'],cfg['action_repeat'],8192)
    head_opt=optax.adam(1e-4,b1=.9,b2=.999,eps=1e-8)
    side=rb.initial(head_opt)
    rep=lambda x:jax.device_put_replicated(x,jax.local_devices()[:1])
    state,side,_=epoch_binding.enter_epoch(rep(initial),side,lambda _:False)
    ts=payload['training_state']
    epoch_key,_=jax.random.split(payload['local_key'])
    key=jax.random.split(epoch_key,1)
    pre=g.project_precheck(inspect.getsource(rb.stage))
    detail_pins={}
    from . import census,experience
    for module,name,acc,bad in g.DETAIL_TARGETS:
        mod={'rollout_binding':rb,'census':census,'experience':experience}[module]
        detail_pins[module+'.'+name]=g.sha(g.detail_source(inspect.getsource(mod),name,acc,bad).encode())
    precheck=g.bind(pre,dict(vars(rb),cap1_details=g.make_details(detail_pins)),'stage')
    projected=project_fresh_scan(source)
    scope=dict(vars(ppo),env=wrapped,make_policy=networks.make_inference_fn(net),unroll_length=32,
        batch_size=1024,num_minibatches=8,num_envs=8192,env_step_per_training_step=262144,
        cap1_precheck=precheck,cap1_postprocess=net.parametric_action_distribution.postprocess,
        cap1_capture=partial(capture_first_minibatch,jax,jp,layout=layout,
                             postprocess=net.parametric_action_distribution.postprocess))
    collect=g.bind(projected,scope,'cap1_collect_only')
    execute=jax.pmap(lambda carry:collect(carry,None),axis_name=ppo._PMAP_AXIS_NAME)
    got=p.r5f_model_call(jax,ctx['environment'],wrapped.env.env,
        lambda:jax.block_until_ready(execute((rep(ts),state,key,rep(side)))),'R6B5 fresh generated scan')
    host=jax.tree_util.tree_map(lambda a:np.asarray(jax.device_get(a))[0],got)
    fresh=host.pop('fresh')
    witness=g.precheck_evidence(host,ctx,g.sha(source.encode()),g.sha(projected.encode()),g.sha(pre.encode()))
    from .qualification_admission import write_once
    witness_pin=write_once(ctx['out']/'r6b5_actual_precheck.json',witness)
    require(all(witness['checks'].values()) and bool(fresh['ok'])
            and int(host['protected_rows'])==245760 and int(host['learning_rows'])==16384,
            'FRESH_PRECHECK')
    # Retain exact source-bound data only for diagnostics. Later SGD requires
    # another fresh collection in the SAME separately authorized invocation;
    # never feed this saved NPZ to the disposable optimizer.
    leaves,tree=jax.tree_util.tree_flatten_with_path(fresh['data'])
    arrays={'data_%04d'%i:np.asarray(v) for i,(_,v) in enumerate(leaves)}
    for k in ('row_valid','selected','lanes','permutation','key_grad','scale'):
        arrays[k]=fresh[k]
    capture_pin=write_capture(ctx['out']/'r6b5_fresh_minibatch.npz',arrays,256*1024**2)
    # Reuse the accepted V4 independent reader for real dense/sparse/online
    # experience; this is one diagnostic prefix, not a production receipt.
    diagnostic=dict(status='DIAGNOSTIC_RAW_DESCRIPTOR',attempt_sha256=ctx['attempt_sha256'],
        generated_sha256=g.sha(source.encode()),projection_sha256=g.sha(projected.encode()),
        precheck_sha256=g.sha(pre.encode()),native_steps=262144,optimizer_updates=0,
        training_authorized=False,production_committed_rollouts=0,
        online_bits=host['bits'].tolist(),valid_rows=int(host['valid_rows']))
    diagnostic_pin=write_once(ctx['out']/'diagnostic_raw_descriptor.json',diagnostic)
    experience=g._diagnostic_row(host['payload'],host['seen'],host['bits'],ctx['out'],diagnostic_pin)
    require(experience['valid_rows']==int(fresh['selected_valid']),'FRESH_EXPERIENCE_COUNT')
    desc=dict(status='FRESH_COLLECTION_ONLY',attempt_sha256=ctx['attempt_sha256'],
        release_head=ctx['release_head'],precheck_sha256=witness_pin,
        raw_sha256=capture_pin,leaf_paths=[jax.tree_util.keystr(k) for k,_ in leaves],
        selected_valid=int(fresh['selected_valid']),selected_mb_valid=int(fresh['selected_mb_valid']),
        experience=experience,experience_descriptor_sha256=diagnostic_pin,
        predictor_D01_complete=False,fit_authorized=False,
        physical_transitions=262144,optimizer_updates=0,normalizer_updates=0,
        production_committed_rollouts=0,training_authorized=False,
        disposable_update_authorized=False)
    desc_pin=write_once(ctx['out']/'r6b5_fresh_descriptor.json',desc)
    return dict(desc,descriptor_sha256=desc_pin)


def native_qualification(root,ctx,source,ppo,original,payload,wrapped,initial,cfg):
    """Single held callback from future exact full typed bootstrap.

    No current release invokes this. Owner must separately approve native
    scope and numeric treatment; disposable update is NOT part of this scope.
    """
    _native_context(root,ctx,payload,wrapped,initial)
    import jax
    import jax.numpy as jp
    from flax import serialization
    from brax.training import distribution
    from brax.training.agents.ppo import networks
    from brax.envs.wrappers import training
    from mujoco_playground._src import wrapper
    from mujoco_playground import registry
    from paper_config import ENV
    from . import r6b4_diagnostic as d
    import m463_coverage_env as coverage
    pin(wrapper,WRAPPER_BLOB);pin(training,BRA_WRAPPER_BLOB)
    env=ctx['environment'];dr=wrapped.env.env
    require(type(wrapped) is wrapper.BraxAutoResetWrapper and type(wrapped.env) is training.EpisodeWrapper
            and type(dr) is wrapper.BraxDomainRandomizationVmapWrapper and dr.env is env
            and ctx['r5f_dr_model'] is dr._mjx_model_v and ctx['r5f_dr_axes'] is dr._in_axes,
            'FULL_WRAPPER')
    layout,_=d.native_layout(env,dr)
    from ..lc.integration import build_shadow_loss
    kw={k:cfg[k] for k in ('entropy_cost','discounting','reward_scaling','clipping_epsilon')}
    kw.update(gae_lambda=cfg.get('gae_lambda',.95),normalize_advantage=cfg.get('normalize_advantage',True),ppo_network=original)
    net,loss,record=bind_stack(original,partial(build_shadow_loss(),**kw),layout,distribution,networks,jp)
    require(d.transport_target_bound(layout,restore_transport(record,layout))<=d.numeric_contract(.02)['target_delta_rad'],
            'TARGET_BOUND')
    frozen=sha256(serialization.to_bytes(payload)).hexdigest()
    chosen,sub,state=select_native_reset(jax,jp,coverage,initial,wrapped,env,
        registry.get_domain_randomizer(ENV),wrapper.wrap_for_brax_training,cfg)
    from .qualification_admission import write_once
    selection_pin=write_once(ctx['out']/'r6b5_selection.json',dict(chosen,ids=list(chosen['ids']),
        pool=list(complement_pool()),attempt_sha256=ctx['attempt_sha256'],
        calibration=record,training_authorized=False))
    ctx.update(r6b5_nominal_pending=True,r6b5_collection_pending=True)
    nominal=run_nominal_complement(jax,jp,ctx,payload,original,net,chosen,sub,state,layout)
    nominal_pin=write_once(ctx['out']/'r6b5_nominal_report.json',nominal)
    require(nominal['status'] not in ('HOLD_LOST_NOMINAL','HOLD_TRACKING'),
            'NOMINAL_PRESERVATION_HOLD')
    fresh=collect_fresh(root,ctx,source,ppo,net,payload,wrapped,initial,cfg,layout)
    require(sha256(serialization.to_bytes(payload)).hexdigest()==frozen,'PARENT_MUTATED')
    return dict(status='NATIVE_QUALIFICATION_DESCRIPTIVE_ONLY',nominal=nominal,fresh=fresh,
        selection_sha256=selection_pin,nominal_report_sha256=nominal_pin,scope=NATIVE_SCOPE.copy(),
        physical_transitions=nominal['native_steps']+fresh['physical_transitions'],
        production_committed_rollouts=0,promotion_authorized=False,
        migration_approved=False,learning_verified=False,production_release_ready=False,
        parent_sha256=PARENT,typed_payload_unchanged=True,optimizer_updates=0,
        normalizer_updates=0,training_authorized=False)



BOOTSTRAP_BLOB='97014e14acf0569ea80a7c5b6cb7f68cb30e35ea'
CAPTURE_CAPS={'attempt.json':65536,'r6b5_selection.json':65536,
    'r6b5_nominal.npz':16*1024**2,'r6b5_nominal_report.json':256*1024,
    'r6b5_fresh_minibatch.npz':256*1024**2,
    'r6b5_actual_precheck.json':256*1024,'r6b5_fresh_descriptor.json':256*1024,
    'r6b5_lc_failure.npz':4*1024**2,'report.json':256*1024,'stop.json':256*1024,
    'diagnostic_raw_descriptor.json':256*1024,'cap1_experience_01.npz':48*1024**2}
NATIVE_STORAGE_CAP=336*1024**2


def native_storage(out):
    import shutil
    out=Path(out);total=0
    for path in out.iterdir():
        require(path.name in CAPTURE_CAPS and path.is_file() and not path.is_symlink()
                and path.stat().st_size<=CAPTURE_CAPS[path.name],'STORAGE_FILE')
        total+=path.stat().st_size
    require(total<=NATIVE_STORAGE_CAP and shutil.disk_usage(out).free>=2*1024**3,'STORAGE_TOTAL')
    return total


def project_native_bootstrap(source):
    """Exact full R5F typed reset and monitor, only new private callback route."""
    import ast
    from ..lc.held import project
    first="    if ctx.get('r5f_revision')=='G1':\n        from .storage import check as storage_check\n        storage_check(root/OUT,t.H4X_SPEC,initial=True,extended=True)\n        import shutil\n        require(shutil.disk_usage(root/OUT.parent).free>=2*1024**3+(848+17)*1024**2,'R5G1_DISK_RESERVE')"
    new="    require(ctx.get('r5f_revision')=='G1' and ctx['authorization']['id']==r6b5_id,'R6B5_SCOPE')\n    import shutil\n    require(shutil.disk_usage(ctx['out']).free>=2*1024**3+(336+17)*1024**2,'R6B5_DISK')"
    start="        if ctx.get('r5g2_scan') is not None:"
    end="        after=r5f_check_gpu(sample_gpu())"
    require(source.count(start)==source.count(end)==1 and source.index(start)<source.index(end),
            'BOOTSTRAP_ROUTE')
    old_route=source[source.index(start):source.index(end)]
    new_route=("        ctx['r6b5_payload']=payload\n"
               "        result=r6b5_native(root,ctx,source,ppo,net,payload,wrapped,initial,cfg)\n"
               "        result['diagnostic_bytes_before_report']=r6b5_storage(ctx['out'])\n")
    out=project(source,(("def r5f_run(root,args,ctx,evidence):","def r6b5_bootstrap(root,args,ctx,evidence):"),
        (first,new),(old_route,new_route),
        ('raw_budget=r5f_evidence_budget(lane_plan())','diagnostic_budget=r6b5_scope.copy()')))
    tree=ast.parse(out)
    require(len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
            and tree.body[0].name=='r6b5_bootstrap','BOOTSTRAP_AST')
    compile(tree,'<R6B5 held native bootstrap>','exec')
    return out


def held_native_bootstrap():
    """No dispatch here; future admission must create a distinct context."""
    from . import production as p
    pin(p,BOOTSTRAP_BLOB)
    source=project_native_bootstrap(inspect.getsource(p.r5f_run))
    scope=dict(vars(p),r6b5_id=NATIVE_ID,r6b5_native=native_qualification,
               r6b5_storage=native_storage,r6b5_scope=NATIVE_SCOPE)
    exec(compile(source,'<R6B5 held native bootstrap>','exec'),scope)
    return scope['r6b5_bootstrap']



SOURCE_BASE='7bac794b013f0d8ca2e22af4c793c8f69c192aa5'
ROOT='G1_RESEARCH_RULES.md'
ROOT_BLOB='09b3a8c0cf77ccd0433544f4448fb30566d743d7'
OLD=b'H4IARL_CAP1_R6B5_NATIVE_GO: '
CLOSED=b'H4IARL_CAP1_R6B5_NATIVE_CONSUMED: '
MARKER=b'H4IARL_CAP1_R6B5_NATIVE_R1_GO: '
OUT='m463_runs/m470_h4_m42_cap_r6b5_native_r1'
LAUNCHER='m463_iarl_cap1_r6b5_native_r1_launcher.sh'
SOURCE_FILES={'research/active_recovery/cap1/r6b5_qualification.py',
              'research/active_recovery/cap1/test_r6b5_qualification.py',LAUNCHER}
ALLOWED=SOURCE_FILES|{'docs/research_rules/'+k+'.md' for k in
    ('CURRENT_STATE','ACTIVE_EXPERIMENT','TASK_LEDGER','CHANGELOG','EVIDENCE_INDEX','M41_IARL_RAC')}


def marker_payload(source_head,launcher_sha):
    import re
    from .r6b4_diagnostic import numeric_digest
    require(re.fullmatch('[0-9a-f]{40}',source_head) and re.fullmatch('[0-9a-f]{64}',launcher_sha),
            'MARKER_PINS')
    return dict(id=NATIVE_ID,source_head=source_head,launcher_sha256=launcher_sha,
        parent_sha256=PARENT,output=OUT,scope=NATIVE_SCOPE.copy(),
        numeric=dict(band=.02,sha256=numeric_digest(.02)),training_authorized=False,
        promotion_authorized=False)


def release_marker(old,new,source_head,launcher_sha):
    """Pure exact root-only transition; no write or implicit approval."""
    import re
    from ..lc.held import git_blob
    from .qualification_admission import canonical
    require(git_blob(old)==ROOT_BLOB,'ROOT_PIN')
    active=lambda raw:re.findall(rb'(?m)^[A-Z0-9_]+_GO:.*$',raw)
    prior=active(old)
    require(len(prior)==1 and prior[0].startswith(OLD) and CLOSED not in old
            and MARKER not in old and old.endswith(b'\n'),'OLD_MARKER')
    auth=marker_payload(source_head,launcher_sha)
    expected=old.replace(prior[0],CLOSED+prior[0][len(OLD):],1)+MARKER+canonical(auth)
    require(new==expected and active(new)==[(MARKER+canonical(auth)).rstrip(b'\n')],'ROOT_DELTA')
    return auth


def prior_evidence(root):
    """Rehash retained R2 evidence; reuse accepted readback, no repeated native."""
    import json
    from .r6b4_diagnostic import file_digest
    base=Path(root)/'m463_runs/m470_h4_m42_cap_r6b4_r2'
    pins={'/attempt.json':R2_ATTEMPT,'/r6b4_raw.npy':R2_RAW,
          '/r6b4_trace.npz':R2_TRACE,'/r6b4_raw_manifest.json':R2_MANIFEST,
          '/report.json':'6c683149cc654cad38e706f2dfac1cba52cd1c7f312577e51f51e767fc34cafe',
          '_outer.log':'e664c1b9f440a579a338a786492900a6b598b530ad0f06a03e7d6752a8345dca',
          '_outer.receipt.json':'e9c7200f8ec7097f1f57a7cbaa9afad5776524254d23c01f077f5ff4d98b1f96'}
    for suffix,digest in pins.items():
        path=Path(str(base)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and file_digest(path)==digest,'PRIOR_PIN_'+suffix)
    r=json.loads((base/'report.json').read_bytes())
    a=json.loads(Path(str(base)+'_outer.receipt.json').read_bytes())
    require(r['release_head']==a['release_head']==R2_RELEASE
            and a['status']=='CAPTURE_COMPLETE' and a['outer_rc']==a['tee_rc']==0
            and r['status']=='DIAGNOSTIC_INCONCLUSIVE'
            and r['diagnostic_decision']['coverage']==dict(reached=True,nominal_windows=False,common_other_safety=True)
            and all(r['diagnostic_decision']['checks'].values())
            and r['physical_transitions']==155648 and r['optimizer_updates']==0
            and r['training_authorized'] is False,'PRIOR_RECONCILE')
    return dict(release_head=R2_RELEASE,pins=pins,prior_status=r['status'],repeated_native_steps=0)


def prior_failed_native(root):
    """Bind the consumed R6B5 STOP without replay or deleting evidence."""
    import json
    from .r6b4_diagnostic import file_digest
    base=Path(root)/'m463_runs/m470_h4_m42_cap_r6b5_native'
    pins={'/attempt.json':'47b6f4e6b2fb3bf00c59f0e7e8c40190c0e2a49b2e59fc47369e1e477b384e92',
          '/stop.json':'bc4c0caa697dc4f7f195f39aebcf324e74db6c8fbc32e88722bcffa94ed95acb',
          '_outer.log':'c9d3dfd69e0b8110617305f4d1a584763f3a3bba4e0bba19023e49fd5d77d23e',
          '_outer.receipt.json':'85d3552afff35d0de841c8d3b1c943a6966e8ae562ef42981de97fb80cda3a62'}
    for suffix,digest in pins.items():
        path=Path(str(base)+suffix)
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and file_digest(path)==digest,'FAILED_NATIVE_PIN '+suffix)
    attempt=json.loads((base/'attempt.json').read_bytes())
    stop=json.loads((base/'stop.json').read_bytes())
    receipt=json.loads(Path(str(base)+'_outer.receipt.json').read_bytes())
    require(attempt['release_head']==stop['release_head']==receipt['release_head']==SOURCE_BASE
            and attempt['authorization']['id']=='H4IARL_CAP1_R6B5_NATIVE_GO'
            and stop['attempt_sha256']==receipt['files']['attempt.json']==pins['/attempt.json']
            and receipt['files']['stop.json']==pins['/stop.json']
            and receipt['outer_log_sha256']==pins['_outer.log']
            and stop['status']==receipt['status']=='STOP'
            and receipt['outer_rc']==1 and receipt['tee_rc']==0
            and stop['training_authorized'] is receipt['training_authorized'] is False
            and all(v is None for k,v in receipt['files'].items()
                    if k not in ('attempt.json','stop.json')),'FAILED_NATIVE_RECONCILE')
    return dict(release_head=SOURCE_BASE,pins=pins,status='STOP_CONSUMED')


def release_admission(root,head):
    import re
    from .qualification_admission import git
    from .r6b4_diagnostic import file_digest
    from . import production as p
    root=Path(root).resolve()
    require(re.fullmatch('[0-9a-f]{40}',head) and git(root,'rev-parse','HEAD').decode().strip()==head
        and git(root,'symbolic-ref','--short','HEAD').decode().strip()=='experiment/b1-hardware-scaled'
        and not git(root,'status','--porcelain','--untracked-files=no')
        and not git(root,'ls-files','--others','--exclude-standard','--','research/active_recovery'),
        'RELEASE_HEAD')
    parents=git(root,'rev-list','--parents','-n','1',head).decode().split()
    require(len(parents)==2 and parents[0]==head,'RELEASE_PARENT')
    source=parents[1]
    require(git(root,'diff','--name-only',source,head).decode().splitlines()==[ROOT]
        and git(root,'rev-parse',source+':'+ROOT).decode().strip()==ROOT_BLOB
        and git(root,'merge-base',SOURCE_BASE,source).decode().strip()==SOURCE_BASE,'ROOT_ONLY')
    changes={}
    for line in git(root,'diff','--name-status','--no-renames',SOURCE_BASE,source).decode().splitlines():
        parts=line.split('\t')
        require(len(parts)==2 and parts[0] in ('A','M') and parts[1] in ALLOWED,'SOURCE_DELTA')
        changes[parts[1]]=parts[0]
    require(SOURCE_FILES<=set(changes) and changes[LAUNCHER]=='A','SOURCE_SCOPE')
    for name in SOURCE_FILES|{ROOT}:
        path=root/name
        require(path.is_file() and not path.is_symlink() and path.resolve()==path
                and path.read_bytes()==git(root,'show',head+':'+name),'SOURCE_BYTES')
        if name.endswith('.py'):compile(path.read_bytes(),name,'exec')
    auth=release_marker(git(root,'show',source+':'+ROOT),(root/ROOT).read_bytes(),
                        source,file_digest(root/LAUNCHER))
    raw=p.production_dependency_source(root);generated,_=p.production_generated_source(raw)
    projected=project_fresh_scan(generated)
    prior=prior_evidence(root)
    failed=prior_failed_native(root)
    return auth,dict(source_head=source,source_delta=sorted(changes),prior=prior,failed_native=failed,
        generated_sha256=sha256(generated.encode()).hexdigest(),
        fresh_projection_sha256=sha256(projected.encode()).hexdigest())


def main(argv=None):
    """Distinct future one-use ZERO SGD native entry; root-only GO required."""
    import argparse,os,shutil
    from . import production as p,qualification_admission as qa,edge_admission
    from .r6b4_diagnostic import LCRowReplayError
    import m463_push_ppo_train as t
    parser=argparse.ArgumentParser()
    parser.add_argument('--expected-head',required=True)
    for name in ('checkpoint','restore-report','reward-report'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args(argv);root=Path(__file__).resolve().parents[3]
    require(Path.cwd().resolve()==root and all(x is None for x in
        (p._R5F_CONTEXT,p._PRODUCTION_CONTEXT,qa._CONTEXT,edge_admission._CONTEXT))
        and t.ssrpc_static_no_native(),'ENTRY')
    auth,evidence=release_admission(root,args.expected_head)
    bootstrap=held_native_bootstrap()
    require(t.ssrpc_static_no_native(),'PREFLIGHT_NATIVE')
    out=root/OUT
    require(out.parent.is_dir() and not out.parent.is_symlink() and not out.exists()
            and not out.is_symlink() and shutil.disk_usage(out.parent).free>=2*1024**3+(336+17)*1024**2,
            'RESERVATION')
    out.mkdir(exist_ok=False)
    attempt=qa.write_once(out/'attempt.json',dict(authorization=auth,release_head=args.expected_head,pid=os.getpid()))
    fd=os.open(out,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    ctx=dict(root=root,out=out,pid=os.getpid(),authorization=auth,release_head=args.expected_head,
        attempt_sha256=attempt,args=args,qualification_role='CAP1_WRAPPED_DIFFERENTIAL',
        training_authorized=False,run_attempted=False,constructor_attempted=False,reset_attempted=False,
        r5f_attempted=False,r5f_scope=NATIVE_SCOPE.copy(),r5f_revision='G1',r5f_typed_parent_verified=False,
        environment=None,env_type=None,config=None)
    p._R5F_CONTEXT=ctx
    try:
        result=bootstrap(root,args,ctx,evidence)
        require(result['status']=='NATIVE_QUALIFICATION_DESCRIPTIVE_ONLY'
                and result['scope']==NATIVE_SCOPE
                and 262144<=result['physical_transitions']<=270144
                and result['physical_transitions']==262144+result['nominal']['native_steps']
                and result['optimizer_updates']==result['normalizer_updates']==result['production_committed_rollouts']==0
                and result['typed_payload_unchanged'] is True and result['typed_parent_verified'] is True
                and result['training_authorized'] is result['promotion_authorized'] is False
                and result['learning_verified'] is result['production_release_ready'] is False
                and p.r5f_require_context(root) is ctx,'RESULT')
        result.update(authorization=auth,release_head=args.expected_head,attempt_sha256=attempt)
        digest=qa.write_once(out/'report.json',result)
        native_storage(out)
        print('CAP1_R6B5_NATIVE_RESULT '+digest,flush=True)
    except BaseException as exc:
        stop=dict(status='STOP',release_head=args.expected_head,attempt_sha256=attempt,
                  error=repr(exc)[:2048],training_authorized=False)
        if isinstance(exc,LCRowReplayError):stop['lc_row_replay']=exc.witness
        qa.write_once(out/'stop.json',stop)
        raise
    finally:p._R5F_CONTEXT=None


def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_R6B5_EXECUTION_HOLD')
