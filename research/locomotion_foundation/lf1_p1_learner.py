"""Held P1 production-shape audit only; R15 initialization/network and gates.
No optimizer update, no runtime dispatch or authority. The pinned PPO objective is unchanged.
"""
from .lf1_p1 import PreSGDCapture,native_gae
from .foundation_contract import BLOCK_ROLLOUTS, LANES, UNROLL
from .learning_contract import rollout_shape
from .behavior_numerics import bind_behavior_numerics,capture_inference

BATCH=1024
MINIBATCHES=8
UPDATES=5
PPO=dict(entropy_cost=0.,discounting=.98,reward_scaling=.1,gae_lambda=.95,
         clipping_epsilon=.2,normalize_advantage=True)


def make_production_network(jax,jp,networks,stats):
    """Same pinned network factory for training and isolated evaluation."""
    network=networks.make_ppo_networks(
        {'state':(103,), 'privileged_state':(216,)},29,
        preprocess_observations_fn=stats.normalize,
        policy_hidden_layer_sizes=(512,256,64),value_hidden_layer_sizes=(256,)*4,
        policy_obs_key='state',value_obs_key='privileged_state')
    network=bind_behavior_numerics(jax,jp,network,stats.normalize)
    return network


def scientific_parameter_template(jax,jp,network,losses,stats,specs):
    """Abstract shapes only; no reset, actual seed draw, inference or SGD."""
    def shape():
        key=jax.random.PRNGKey(0)
        params=losses.PPONetworkParams(policy=network.policy_network.init(key),
                                      value=network.value_network.init(key))
        normalizer=stats.init_state({'state':specs.Array((103,),jp.float32),
                                     'privileged_state':specs.Array((216,),jp.float32)})
        return dict(params=params,normalizer=normalizer)
    return jax.eval_shape(shape)


def make_production_optimizer(optax):
    """Single unchanged optimizer factory, including restore template."""
    return optax.chain(optax.clip_by_global_norm(1.),optax.adam(1e-4))


def training_fullstate_template(jax,jp,optax,network,losses,stats,specs,env,*,qualification_only=False,lanes=LANES):
    """Abstract production carry and learner schema, not a native reset.

    eval_shape traces the pinned reset program without executing it. Actual
    native trace compatibility and device allocation require qualification.
    No collector init, reset RNG consumption, Adam update or integration.
    """
    if type(qualification_only) is not bool or type(lanes) is not int:
        raise ValueError('LF1 abstract template scope')
    if qualification_only:
        if lanes!=16 or env.lf0_qualification_only is not True or env.lf0_raw_trace is not True:
            raise ValueError('WP4 exact historical N4 template scope')
    elif (env.lf0_qualification_only is not False or env.lf0_raw_trace is not False
            or env.lf0_stage!='LF1' or env.lf0_tier!=0):
        raise ValueError('LF1 compact training template environment')
    rollout_shape(lanes,UNROLL,qualification_only=qualification_only)
    def shape():
        key=jax.random.PRNGKey(0)
        params=losses.PPONetworkParams(policy=network.policy_network.init(key),
                                      value=network.value_network.init(key))
        normalizer=stats.init_state({'state':specs.Array((103,),jp.float32),
                                     'privileged_state':specs.Array((216,),jp.float32)})
        return dict(params=params,normalizer=normalizer,
                    optimizer=make_production_optimizer(optax).init(params))
    learner=jax.eval_shape(shape)
    state=jax.eval_shape(jax.vmap(env.reset),jax.ShapeDtypeStruct((lanes,2),jp.uint32))
    if (state.obs['state'].shape!=(lanes,103)
            or state.obs['privileged_state'].shape!=(lanes,216)):
        raise ValueError('LF1 abstract observation shape')
    return dict(learner,environment=dict(state=state,
                reset_keys=jax.ShapeDtypeStruct((lanes,2),jp.uint32),
                episodes=jax.ShapeDtypeStruct((lanes,),jp.int32)),
                collector_key=jax.ShapeDtypeStruct((2,),jp.uint32),
                sgd_key=jax.ShapeDtypeStruct((2,),jp.uint32),
                env_steps=0,optimizer_updates=0,rollouts=0)


def make_production_audit(jax,jp,optax,networks,losses,stats,specs,*,return_network=False,wp5=False,pilot_held=False):
    if type(return_network) is not bool:raise ValueError('network return schema')
    if type(pilot_held) is not bool or (pilot_held and wp5 is not True):
        raise ValueError('WP5 pilot learner audit scope')
    lanes,unroll=LANES,UNROLL
    if pilot_held:
        from .lf1_r4_candidate import wp5_contract
        proposal=wp5_contract(pilot_held=True)
        lanes,unroll=proposal['lanes'],proposal['unroll']
        if (lanes,unroll,proposal['updates'])!=(256,UNROLL,MINIBATCHES*UPDATES):
            raise ValueError('WP5 pilot learner audit contract')
    else:
        rollout_shape(lanes,unroll,qualification_only=False)
    network=make_production_network(jax,jp,networks,stats)
    if wp5:
        from .lf1_r4_candidate import bind_candidate_network
        network=bind_candidate_network(jax,jp,network,wp4_sampling=True)
    optimizer=make_production_optimizer(optax)
    infer=networks.make_inference_fn(network)

    def finite(tree):
        # Preserve each predicate and dtype treatment, but transfer the scalar
        # results as one pytree rather than synchronizing once per leaf.
        flags=tuple(jp.all(jp.isfinite(x)) for x in jax.tree_util.tree_leaves(tree)
                    if hasattr(x,'dtype') and jp.issubdtype(x.dtype,jp.inexact))
        return all(bool(x) for x in jax.device_get(flags))

    def initialize(seed, reset):
        if type(seed) is not int or not 0<=seed<2**32:
            raise ValueError('seed')
        actor,critic,reset_key,collect,sgd=jax.random.split(jax.random.PRNGKey(seed),5)
        from contextlib import nullcontext
        with jax.experimental.disable_x64() if wp5 else nullcontext():
            params=losses.PPONetworkParams(policy=network.policy_network.init(actor),
                                          value=network.value_network.init(critic))
            normalizer=stats.init_state({'state':specs.Array((103,),jp.float32),
                                         'privileged_state':specs.Array((216,),jp.float32)})
        environment=reset(reset_key)
        obs=environment['state'].obs
        if obs['state'].shape!=(lanes,103) or obs['privileged_state'].shape!=(lanes,216):
            raise ValueError('actual observation shape')
        state=dict(params=params,optimizer=optimizer.init(params),normalizer=normalizer,
                   environment=environment,collector_key=collect,sgd_key=sgd,
                   env_steps=0,optimizer_updates=0,rollouts=0)
        if not finite(state):
            raise ValueError('nonfinite init')
        return state

    def audit_rollout(state, collect, *, capture):
        """Transactional host candidate: original state is returned only by caller.
        
        collect(env, policy, key) must return (next_env, data, witness).
        witness is a bool [lanes,unroll] array of actual validity (not safety success).
        Collector must preserve terminal/reset lineage and actual command/reward.
        A false witness or failed finite check raises before any committed update.
        """
        if not finite(state):
            raise ValueError('nonfinite input')
        if (type(state['rollouts']) is not int or state['rollouts']<0
            or state['env_steps']!=state['rollouts']*lanes*unroll
            or state['optimizer_updates']!=state['rollouts']*MINIBATCHES*UPDATES):
            raise ValueError('rollout counters')
        if type(capture) is not PreSGDCapture or (capture.lanes,capture.unroll)!=(lanes,unroll):
            raise ValueError('exclusive P1 capture required')
        ck,draw=jax.random.split(state['collector_key'])
        captured=[]
        maker=capture_inference(network,networks.make_inference_fn,captured)
        policy=maker((state['normalizer'],state['params'].policy,state['params'].value))
        env,data,valid=collect(state['environment'],policy,draw)
        if valid.shape!=(lanes,unroll) or valid.dtype!=jp.bool_ or not bool(jp.all(valid)):
            raise ValueError('invalid rollout before normalization/SGD')
        if any(x.shape[:2]!=(lanes,unroll) for x in jax.tree_util.tree_leaves(data)):
            raise ValueError('rollout shape')
        if not finite((env,data)):
            raise ValueError('nonfinite rollout')
        raw=data.extras['policy_extras']['raw_action']
        logp=data.extras['policy_extras']['log_prob']
        if raw.shape!=(lanes,unroll,29) or logp.shape!=(lanes,unroll) or data.action.shape!=raw.shape:
            raise ValueError('policy extras shape')
        if not bool(jp.all(jp.abs(data.action)<=1)):
            raise ValueError('action domain')
        # Recompute delivered normalized action from stored raw distribution.
        expected=network.parametric_action_distribution.postprocess(raw)
        if not bool(jp.all(jp.abs(expected-data.action)<=1e-6)):
            raise ValueError('postprocess identity')
        logits=network.policy_network.apply(state['normalizer'],state['params'].policy,data.observation)
        behavior=network.parametric_action_distribution.log_prob(logits,raw)
        # Retain the original stacked gate, never substitute a more favorable replay.
        if len(captured)!=unroll or any(x.shape!=(lanes,58) or x.dtype!=jp.float32 for x in captured):
            raise ValueError('actual inference logits coverage')
        delivered_logits=jp.stack(captured,axis=1)
        captured.clear()
        # Same per-tick batch shape as original inference; no RNG or physics.
        matched=[];matched_logits=[]
        for t in range(unroll):
            obs_t=jax.tree_util.tree_map(lambda x:x[:,t],data.observation)
            logits_t=network.policy_network.apply(state['normalizer'],state['params'].policy,obs_t)
            matched.append(network.parametric_action_distribution.log_prob(logits_t,raw[:,t]))
            matched_logits.append(logits_t)
        matched=jp.stack(matched,axis=1)
        # Capture before either numerical gate raises. All rows, bounded binary.
        gae=native_gae(jax,jp,network,losses,state,data)
        independent_pass=capture(state,env,data,behavior,matched,delivered_logits,logits,jp.stack(matched_logits,axis=1),gae)
        if not bool(jp.all(jp.abs(behavior-logp)<=1e-4)):
            raise ValueError('behavior logprob identity')
        if not bool(jp.all(jp.abs(matched-logp)<=1e-4)):
            raise ValueError('matched per-tick behavior logprob identity')
        if independent_pass is not True:
            raise ValueError('independent behavior logprob identity')
        trunc=data.extras['state_extras']['truncation']
        if not bool(jp.all((trunc==0)|(trunc==1))) or not bool(jp.all((data.discount==0)|(data.discount==1))) or not bool(jp.all((trunc==0)|(data.discount==0))):
            raise ValueError('boundary schema')
        return dict(environment=env,data=data,collector_key=ck,pre_sgd_measurements_pass=True,
                    committed=False,optimizer_updates=0)

    # Production transaction must use exactly this bound network instance.
    if return_network:return initialize,audit_rollout,network
    return initialize,audit_rollout


# The accepted host-assembled scratch parent is a fixed comparator, never
# the initial state of M37 adaptation. Preserve its historical authority.
M37_SCRATCH_COMPARATOR=dict(
    directory='lf1_parent_once_f8fbbf77fed0896ba2c780905212aad235c954625d8281dec04c45a6851452e3',
    fullstate=dict(bytes=46053829,sha256='389637aa35521d9ab6a78babcc0d9a645e39efd42df14874e0b5a7eb61340e8d'))


def prepare_m37_policy_pair(jax,jp,np,networks,losses,stats,specs,serialization,
                            root,device,*,wp5=False):
    """Prepare immutable M37 and LF1 comparator policies on one corrected ABI.

    No simulation, RNG sampling, optimizer or runtime grant. The external
    supervisor must separately bind semantic ABI, scope and assessment plan.
    The optional WP5 arithmetic is the same one used by actual LF1 PPO.
    """
    from pathlib import Path
    from .lf1_p0 import need
    from .lf1_p1_state import CAP,restore_m37_policy_projection,restore_policy_projection,sha
    from .lf1_p1_chain import read_packet
    from .fullstate import leaf_packet
    need(type(wp5) is bool,'M37 corrected network scope')
    network=make_production_network(jax,jp,networks,stats)
    with jax.experimental.disable_x64():
        template=scientific_parameter_template(jax,jp,network,losses,stats,specs)
    m37,receipt,evidence=restore_m37_policy_projection(
        jax,np,serialization,root,template,device)
    pin=M37_SCRATCH_COMPARATOR
    path=Path('/data/nguyenbui/iarl')/pin['directory']/'parent.leaf'
    raw=read_packet(path,pin['fullstate'],CAP)
    comparator=restore_policy_projection(jax,np,raw,pin['fullstate']['sha256'],
                                         1,template,device,pilot_held=True)
    need(float(np.asarray(comparator['normalizer'].count))==8192.,
         'M37 scratch comparator normalizer count')
    if wp5:
        from .lf1_r4_candidate import bind_candidate_network
        network=bind_candidate_network(jax,jp,network,wp4_sampling=True)
    # Preserve the legacy network factory for a same-input numerical comparison;
    # this does not construct the obsolete training environment.
    cfg=evidence['config']['network_factory']
    need(tuple(cfg['policy_hidden_layer_sizes'])==(512,256,64)
         and tuple(cfg['value_hidden_layer_sizes'])==(256,)*4
         and cfg['value_obs_key']=='privileged_state'
         and cfg.get('policy_obs_key','state')=='state','M37 historical network ABI')
    historical=networks.make_ppo_networks({'state':(103,),'privileged_state':(216,)},29,
        preprocess_observations_fn=stats.normalize,**dict(cfg))
    projections={'M37_CORRECTED':m37,'LF1_SCRATCH_CORRECTED':comparator}
    pair_receipt=dict(schema='LF1_M37_MATCHED_POLICY_PAIR_1',m37=receipt,
        comparator_fullstate=pin['fullstate'],comparator_projection_sha256=
        sha(leaf_packet(jax,np,comparator,CAP)),wp5=wp5,matched_physics_verified=False,
        runtime_authorized=False,new_optimizer_updates=0)
    return network,historical,projections,pair_receipt


def m37_policy_inference(network,networks,projection,*,deterministic):
    """Same pinned inference factory for evaluation or fresh on-policy capture."""
    if type(deterministic) is not bool or set(projection)!={'params','normalizer'}:
        raise ValueError('M37 inference projection scope')
    return networks.make_inference_fn(network)(
        (projection['normalizer'],projection['params'].policy),
        deterministic=deterministic)


def m37_retained_inference_probe(jax,jp,np,network,historical,projections,*,wp5):
    """Same-input forward attribution on authentic retained LF1 observations.

    All 256 lanes at the first and last tick; no physics, reset, training,
    optimizer, stochastic sampling or claim of behavioral transfer. Compare
    the two M37 inference arithmetic implementations before native assessment.
    """
    from pathlib import Path
    from .lf1_p0 import need
    from .lf1_p1_chain import manifest,MANIFEST_CAP
    from .lf1_p1 import packet_read
    need(type(wp5) is bool and (not wp5 or jax.config.x64_enabled),'M37 probe arithmetic scope')
    root=Path('/data/nguyenbui/iarl/lf1_wp5_once_eb1d7551ef4a22307ea59f22cc315263a0d243050af71c4b9bab2809bae1e614/rollout_00')
    receipt=dict(bytes=4319,sha256='b526a7df439dcb1d53779498b095e3f0bf7db1d10c841cdbaa3f7b64a29bd7e3')
    m=manifest(root/'manifest.json',receipt,MANIFEST_CAP)
    need(m['schema']=='LF1_P1_PRE_SGD_WP5_C2_LANE_LOCAL_1' and
         (m['lanes'],m['unroll'])==(256,32),'M37 probe observation provenance')
    r=m['artifacts']
    behavior=packet_read(root/'behavior.leaf',np,r['behavior.leaf'])
    gae=packet_read(root/'gae.leaf',np,r['gae.leaf'])
    a,b=behavior['obs'],gae['obs']
    need(a.shape==(256,32,103) and b.shape==(256,32,216) and
         a.dtype==b.dtype==np.float32 and np.isfinite(a).all() and np.isfinite(b).all(),
         'M37 probe observation ABI')
    obs=dict(state=jp.asarray(a[:,(0,31),:].reshape(512,103)),
             privileged_state=jp.asarray(b[:,(0,31),:].reshape(512,216)))
    need(np.array_equal(np.asarray(obs['state'])[:,9:12],
                        np.asarray(obs['privileged_state'])[:,9:12]),
         'M37 probe actor/critic command identity')
    def forward(net,params):
        logits=net.policy_network.apply(params['normalizer'],params['params'].policy,obs)
        action=net.parametric_action_distribution.mode(logits)
        logits,action=map(np.asarray,jax.device_get((logits,action)))
        need(logits.shape==(512,58) and action.shape==(512,29) and
             logits.dtype==action.dtype==np.float32 and np.isfinite(logits).all() and
             np.isfinite(action).all() and np.all(np.abs(action)<=1),'M37 probe finite action ABI')
        return logits,action
    m37=projections['M37_CORRECTED']
    with jax.experimental.disable_x64():old_logits,old_action=forward(historical,m37)
    new_logits,new_action=forward(network,m37)
    _,scratch_action=forward(network,projections['LF1_SCRATCH_CORRECTED'])
    def delta(x,y):
        d=x.astype(np.float64)-y.astype(np.float64)
        return dict(max_abs=float(np.max(np.abs(d))),rmse=float(np.sqrt(np.mean(d*d))))
    return dict(schema='LF1_M37_RETAINED_INFERENCE_PROBE_1',
        rollout_manifest=receipt,behavior_receipt=r['behavior.leaf'],gae_receipt=r['gae.leaf'],
        rows=512,ticks=[0,31],wp5=wp5,
        old_corrected_m37_logits=delta(old_logits,new_logits),
        old_corrected_m37_mode_action=delta(old_action,new_action),
        m37_scratch_mode_action=delta(new_action,scratch_action),
        new_physics_controls=0,new_optimizer_updates=0,
        observation_action_semantics_verified=False,matched_physics_verified=False,
        runtime_authorized=False)


def m37_transfer_cpu_check(root,out):
    """Single short lab-side preflight. Does not create a runtime claim.

    Must start in the existing pinned CPU bootstrap, before importing JAX.
    Compare the actual installed observation source with the WP5 projection,
    authenticate both frozen policies, then measure the same-input forward.
    """
    import ast,hashlib,os,subprocess,sys
    from pathlib import Path
    from research.active_recovery import hard30
    from .lf1_p0 import canonical,need
    from .lf1_p1_transaction import apply_lf1_nvcc_compat
    from .lf1_p1_chain import write_packet,MANIFEST_CAP
    from .source_inventory import host_bootstrap_identity
    from .source_projection import prepare_native_source
    from .lf1_r4_candidate import wp4_host_projection
    root=Path(root);out=Path(out)
    need(root==Path.cwd()==Path(__file__).resolve().parents[2] and
         out.parent==Path('/data/nguyenbui/iarl') and out.resolve()==out and
         out.is_dir() and not any(out.iterdir()),'M37 CPU preflight paths')
    def git(*args):return subprocess.check_output(['git',*args],cwd=root)
    source=git('rev-parse','HEAD').decode().strip()
    need(git('symbolic-ref','--short','HEAD').decode().strip()=='research/iarl-foundation-first'
         and not git('status','--porcelain','--untracked-files=no'),'M37 CPU preflight source')
    boot=host_bootstrap_identity(root,executable=sys.executable,prefix=sys.prefix,environ=os.environ)
    need(not boot['reasons'],'M37 pinned CPU bootstrap')
    prepared=prepare_native_source()
    raw=Path(prepared['source_path']).read_bytes()
    projected=wp4_host_projection((root/'research/locomotion_foundation/native_binding.py').read_bytes(),
        raw,research_batch=True,pilot_held=True,viability_terminal=True,
        viability_rule='ACCEPTED_BOUNDARY_JOINT_GEOMETRY_20MS_V3',lane_local=True)
    def body(s):
        matches=[n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name=='_get_obs']
        need(len(matches)==1,'M37 observation method inventory')
        return ast.dump(matches[0],include_attributes=False).encode()
    original,corrected=body(raw),body(projected['joystick'])
    legacy={}
    for name in ('m463_coverage_env.py','research/active_recovery/env.py'):
        old=git('show',hard30.BASE+':'+name)
        blob=hashlib.sha1(b'blob '+str(len(old)).encode()+b'\0'+old).hexdigest()
        need(blob==hard30.SOURCE_BLOBS[name],'M37 historical observation source '+name)
        overrides=[n.name for n in ast.walk(ast.parse(old))
                   if isinstance(n,ast.ClassDef) and any(isinstance(m,ast.FunctionDef)
                       and m.name=='_get_obs' for m in n.body)]
        legacy[name]=dict(blob=blob,observation_overrides=overrides)
    sources=dict(original_observation_ast_sha256=hashlib.sha256(original).hexdigest(),
        corrected_observation_ast_sha256=hashlib.sha256(corrected).hexdigest(),
        observation_method_body_identical=original==corrected,legacy_wrapper_sources=legacy,
        corrected_projection={k:hashlib.sha256(v.encode()).hexdigest() for k,v in projected.items()},
        full_semantic_abi_verified=False)
    nvcc=apply_lf1_nvcc_compat(root)
    import jax,jax.numpy as jp,numpy as np
    from flax import serialization
    from brax.training.acme import running_statistics as stats,specs
    from brax.training.agents.ppo import networks,losses
    need(jax.__version__=='0.4.35' and jax.default_backend()=='cpu' and
         not jax.config.x64_enabled,'M37 pinned CPU backend')
    with jax.experimental.enable_x64():
        network,historical,pair,receipt=prepare_m37_policy_pair(
            jax,jp,np,networks,losses,stats,specs,serialization,root,jax.devices('cpu')[0],wp5=True)
        probe=m37_retained_inference_probe(jax,jp,np,network,historical,pair,wp5=True)
    need(git('rev-parse','HEAD').decode().strip()==source and
         not git('status','--porcelain','--untracked-files=no'),'M37 CPU source unchanged')
    report=dict(schema='LF1_M37_CPU_TRANSFER_CHECK_1',source=source,nvcc=nvcc,
        source_review=sources,policy_pair=receipt,inference=probe,
        typed_projection_check_complete=True,matched_physics_verified=False,
        optimizer_restored=False,runtime_authorized=False,production_authorized=False,
        new_physics_controls=0,new_optimizer_updates=0)
    result=write_packet(out/'m37_transfer_check.json',canonical(report),MANIFEST_CAP)
    print('M37_CPU_TRANSFER_CHECK_COMPLETE '+canonical(result).decode(),flush=True)
    return report
