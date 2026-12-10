"""Held LF0 scratch PPO learner; no entrypoint, native imports or runtime authority.

Single-device candidate. Reuses pinned Brax networks/loss, not historical trainer.
A future collector must provide actual validated transitions and environment state.
"""
from .foundation_contract import BLOCK_ROLLOUTS, LANES, UNROLL
from .learning_contract import rollout_shape
from .behavior_numerics import bind_behavior_numerics,capture_inference

BATCH=1024
MINIBATCHES=8
UPDATES=5
PPO=dict(entropy_cost=0.,discounting=.98,reward_scaling=.1,gae_lambda=.95,
         clipping_epsilon=.2,normalize_advantage=True)


def make_learner(jax,jp,optax,networks,losses,stats,specs, *, qualification_only=True, lanes=LANES, unroll=UNROLL):
    rollout_shape(lanes,unroll,qualification_only=qualification_only)
    network=networks.make_ppo_networks(
        {'state':(103,), 'privileged_state':(216,)},29,
        preprocess_observations_fn=stats.normalize,
        policy_hidden_layer_sizes=(512,256,64),value_hidden_layer_sizes=(256,)*4,
        policy_obs_key='state',value_obs_key='privileged_state')
    network=bind_behavior_numerics(jax,jp,network,stats.normalize)
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(1e-4))
    infer=networks.make_inference_fn(network)

    def finite(tree):
        return all(bool(jp.all(jp.isfinite(x))) for x in jax.tree_util.tree_leaves(tree)
                   if hasattr(x,'dtype') and jp.issubdtype(x.dtype,jp.inexact))

    def initialize(seed, reset):
        if type(seed) is not int or not 0<=seed<2**32:
            raise ValueError('seed')
        actor,critic,reset_key,collect,sgd=jax.random.split(jax.random.PRNGKey(seed),5)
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

    def minibatch(params, optstate, normalizer, data, key):
        def loss(p):
            return losses.compute_ppo_loss(p,normalizer,data,key,network,**PPO)
        (value,metrics),grad=jax.value_and_grad(loss,has_aux=True)(params)
        updates,optstate=optimizer.update(grad,optstate,params)
        return optax.apply_updates(params,updates),optstate,(value,metrics,grad,updates)

    minibatch=jax.jit(minibatch)

    def audit_rollout(state, collect, *, gae_lanes=(), behavior_capture=None):
        """Transactional host candidate: original state is returned only by caller.
        
        collect(env, policy, key) must return (next_env, data, witness).
        witness is a bool [8192,32] array of actual validity (not safety success).
        Collector must preserve terminal/reset lineage and actual command/reward.
        A false witness or failed finite check raises before any committed update.
        """
        if not finite(state):
            raise ValueError('nonfinite input')
        if (type(state['rollouts']) is not int or state['rollouts']<0
            or state['env_steps']!=state['rollouts']*LANES*UNROLL
            or state['optimizer_updates']!=state['rollouts']*MINIBATCHES*UPDATES):
            raise ValueError('rollout counters')
        if qualification_only and state['rollouts']!=0:
            raise ValueError('qualification requires fresh state')
        if (type(gae_lanes) is not tuple or len(set(gae_lanes))!=len(gae_lanes)
            or any(type(i) is not int or not 0<=i<lanes for i in gae_lanes)
            or (gae_lanes and not qualification_only)):
            raise ValueError('GAE audit lane identity')
        ck,draw=jax.random.split(state['collector_key'])
        captured=[] if qualification_only and behavior_capture is not None else None
        maker=infer if captured is None else capture_inference(network,networks.make_inference_fn,captured)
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
        if qualification_only and behavior_capture is not None:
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
            independent_pass=behavior_capture(data,behavior,matched,delivered_logits,logits,jp.stack(matched_logits,axis=1))
            if not bool(jp.all(jp.abs(behavior-logp)<=1e-4)):
                raise ValueError('behavior logprob identity')
            if not bool(jp.all(jp.abs(matched-logp)<=1e-4)):
                raise ValueError('matched per-tick behavior logprob identity')
            if independent_pass is not True:
                raise ValueError('independent behavior logprob identity')
        elif not bool(jp.all(jp.abs(behavior-logp)<=1e-4)):
            raise ValueError('behavior logprob identity')
        trunc=data.extras['state_extras']['truncation']
        if not bool(jp.all((trunc==0)|(trunc==1))) or not bool(jp.all((data.discount==0)|(data.discount==1))) or not bool(jp.all((trunc==0)|(data.discount==0))):
            raise ValueError('boundary schema')
        gae_rows=[]
        if gae_lanes:
            from .learning_contract import gae_reference
            for i in gae_lanes:
                obs=jax.tree_util.tree_map(lambda x:x[i],data.observation)
                last=jax.tree_util.tree_map(lambda x:x[i,-1],data.next_observation)
                v=network.value_network.apply(state['normalizer'],state['params'].value,obs)
                boot=network.value_network.apply(state['normalizer'],state['params'].value,last)
                rew=data.reward[i]
                tr=trunc[i]
                term=(1-data.discount[i])*(1-tr)
                vs,adv=losses.compute_gae(tr,term,rew*PPO['reward_scaling'],v,boot,
                                         lambda_=PPO['gae_lambda'],discount=PPO['discounting'])
                if not finite((v,boot,vs,adv)):
                    raise ValueError('nonfinite GAE audit')
                ref_v,ref_a=gae_reference(tuple(map(float,rew)),tuple(map(float,v)),float(boot),
                                          tuple(map(bool,term)),tuple(map(bool,tr)),discount=PPO['discounting'],
                                          lambda_=PPO['gae_lambda'],reward_scaling=PPO['reward_scaling'])
                gae_rows.append(dict(lane=i,reward=rew.tolist(),values=v.tolist(),bootstrap=float(boot),
                                     termination=term.tolist(),truncation=tr.tolist(),
                                     native_values=vs.tolist(),native_advantage=adv.tolist(),
                                     reference_values=ref_v,reference_advantage=ref_a,
                                     max_value_error=max(abs(float(a)-b) for a,b in zip(vs,ref_v)),
                                     max_advantage_error=max(abs(float(a)-b) for a,b in zip(adv,ref_a))))
        return dict(environment=env,data=data,collector_key=ck,gae=gae_rows)

    def update_rollout(state, collect):
        if qualification_only:
            raise RuntimeError('LF0 ZERO SGD')
        audited=audit_rollout(state,collect)
        env,data,ck=audited['environment'],audited['data'],audited['collector_key']
        raw=data.extras['policy_extras']['raw_action']
        logp=data.extras['policy_extras']['log_prob']
        normalizer=stats.update(state['normalizer'],data.observation)
        if not finite(normalizer):
            raise ValueError('nonfinite normalizer')
        logits2=network.policy_network.apply(normalizer,state['params'].policy,data.observation)
        ratio=jp.exp(network.parametric_action_distribution.log_prob(logits2,raw)-logp)
        if not finite(ratio):
            raise ValueError('nonfinite normalization ratio')
        params,optstate,key=state['params'],state['optimizer'],state['sgd_key']
        metrics=[]
        for _ in range(UPDATES):
            key,kp=jax.random.split(key)
            order=jax.random.permutation(kp,LANES)
            for i in range(MINIBATCHES):
                key,kl=jax.random.split(key)
                idx=order[i*BATCH:(i+1)*BATCH]
                mb=jax.tree_util.tree_map(lambda x:x[idx],data)
                params,optstate,detail=minibatch(params,optstate,normalizer,mb,kl)
                if not finite((params,optstate,detail)):
                    raise ValueError('nonfinite SGD; reject candidate rollout')
                metrics.append(detail[1])
        result=dict(params=params,optimizer=optstate,normalizer=normalizer,
                    environment=env,collector_key=ck,sgd_key=key,
                    env_steps=state['env_steps']+LANES*UNROLL,
                    optimizer_updates=state['optimizer_updates']+MINIBATCHES*UPDATES,
                    rollouts=state['rollouts']+1)
        return result,dict(normalization_ratio_min=float(jp.min(ratio)),normalization_ratio_max=float(jp.max(ratio)),
                           minibatch_metrics=metrics)

    # Audit output is uncommitted evidence, not updated training state.
    return initialize,audit_rollout if qualification_only else update_rollout
