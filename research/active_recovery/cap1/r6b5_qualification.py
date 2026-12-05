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



def runtime(*args, **kwargs):
    raise RuntimeError('CAP1_R6B5_EXECUTION_HOLD')
