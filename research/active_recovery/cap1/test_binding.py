import unittest
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
from .rollout_binding import calibration, row_mask, FLAGS, wrapped_transition_witness
from .projection import _project, OLD_HOLD, HOLD, OLD_UPDATE

# Scaffold of exact LC generator anchors. Does not execute generated training.
SOURCE='def train(\n    r12_abort_fn=None,\n):\n'+OLD_HOLD+'''  reset_fn = jax.jit(jax.vmap(env.reset))
  training_walltime=0
  def training_step(carry):
    training_state, state, key = carry
'''+OLD_UPDATE+'''    return (new_training_state, state, new_key), metrics
  def h4_chunk(training_state, state, key, chunk_rollouts):
    (carry,failed), metrics = jax.lax.scan(
        r12_scan, ((training_state,state,key),jnp.asarray(False)),(),length=chunk_rollouts)
    reduced = jax.tree_util.tree_map(jnp.mean,metrics)
    for k,v in metrics.items():
      if k.startswith(('iarl3_','lc_')):
        reduced[k] = v
      elif k.startswith(('r12_','ptr_')):
        reduced[k] = jnp.sum(v,axis=0)
    return carry, metrics
  h4_chunk = jax.pmap(h4_chunk, axis_name=_PMAP_AXIS_NAME, static_broadcasted_argnums=(3,))
  def training_epoch_with_timing(training_state,env_state,key):
    nonlocal training_walltime
    carry = (training_state, env_state, key)
    for idx in range(4):
      h4x_audit_fn('chunk_before', index=idx+1, carry=carry)
      carry,metrics=h4_chunk(*carry,5)
      iarl_rollouts={k:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith(('iarl3_','lc_'))}
      if float(metrics['r12_chunk_failed']) != 0.:
        if r12_abort_fn is not None:
          r12_abort_fn(idx+1,carry,metrics)
      h4x_audit_fn('chunk_after', index=idx+1, carry=carry, metrics=metrics)
      h4_chunk_fn(idx+1, _unpmap(carry[0]), carry[1], {**metrics,**iarl_rollouts})
    training_state, env_state, _ = _strip_weak_type(carry)
'''

class Tests(unittest.TestCase):
    def test_projection(self):
        p=_project(SOURCE)
        self.assertEqual(p.count(HOLD),1);self.assertNotIn(OLD_HOLD,p)
        self.assertIn('cap_out,cap_sidecar_next,metrics,cap_receipt=cap1_stage(',p)
        self.assertLess(p.index('  validate_training_wrapper(env,'),p.index('  reset_fn ='))
        self.assertIn('_, cap_host_sidecar = _strip_weak_type(carry)',p)
        self.assertIn('static_broadcasted_argnums=(4,)',p)
        self.assertIn("if k.startswith(('iarl3_','lc_','cap1_')):",p)
        self.assertIn("{**cap_legacy_metrics(metrics),**iarl_rollouts}",p)
        self.assertIn("status='STOP'",p);self.assertIn("status='COMMITTED'",p)
        self.assertIn("experience=cap_experience",p)
        for k in ('grad_cosine','policy_kl','kl_rows'):
            self.assertIn('cap1_mb_'+k,p)
        self.assertIn("elif carry is not cap_raw_carry:",p)
        self.assertIn("h4x_audit_fn('chunk_before', index=idx+1, carry=cap_legacy_view)",p)
        self.assertIn("h4x_audit_fn('chunk_after', index=idx+1, carry=cap_legacy_view",p)
        self.assertIn("reduced.update({k:v for k,v in metrics.items() if k.startswith('cap1_x_')})",p)
    def test_anchor_reject(self):
        with self.assertRaises(ValueError):_project(SOURCE.replace(OLD_UPDATE,'    pass\n'))
        with self.assertRaises(ValueError):_project(SOURCE+OLD_HOLD)
    def test_calibration(self):
        o=jnp.zeros((3,103));n=jnp.stack([jnp.zeros(103),jnp.full(103,2.),jnp.full(103,jnp.nan)])
        scale,ok=calibration(o,n,jnp.array([True,True,False]));self.assertTrue(ok)
        np.testing.assert_array_equal(scale,np.ones(67))
    def test_calibration_floor_and_reject(self):
        o=jnp.zeros((2,103));m=jnp.ones(2,bool)
        scale,ok=calibration(o,o,m);self.assertTrue(ok);np.testing.assert_array_equal(scale,jnp.full(67,1e-6))
        self.assertFalse(calibration(o,o,~m)[1]);self.assertFalse(calibration(o,o.at[0,0].set(jnp.nan),m)[1])
    def test_row_mask(self):
        shape=(8192,32);o=np.broadcast_to(np.zeros(103,np.float32),shape+(103,));a=np.broadcast_to(np.zeros(29,np.float32),shape+(29,))
        flags={k:np.zeros(shape,np.int32) for k in (*FLAGS,'truncation')}
        for i,k in enumerate(flags):flags[k][i,0]=1
        d=np.ones(shape,np.float32);d[20,0]=0
        data=SimpleNamespace(observation={'state':o},next_observation={'state':o},action=a,discount=d,extras={'state_extras':flags})
        mask,ok=row_mask(data);self.assertTrue(ok);self.assertEqual(int(mask.sum()),8192*32-len(flags)-1)
        flags['m463_event'][0,0]=2;self.assertFalse(row_mask(data)[1])


    def test_wrapped_transition_witness(self):
        # Two lanes, three actual actor observation edges; lane 0 terminates
        # and AutoReset returns first_obs. Lane 1 reaches a time limit at end.
        o=np.zeros((2,3,103),np.float32)
        first=np.zeros((2,103),np.float32)
        o[0,1]=1; o[1,1]=3; o[1,2]=4
        n=np.zeros_like(o); n[:,:-1]=o[:,1:]; n[0,2]=2
        d=np.array([[1,0,1],[1,1,0]],np.float32)
        b=np.array([[1,0,1],[1,0,0]],np.int32)
        term=np.array([[0,1,0],[0,0,0]],np.int32)
        trunc=np.array([[0,0,0],[0,0,1]],np.float32)
        ex=dict(h4_boundary=b,h4_source_terminal=term,truncation=trunc)
        data=SimpleNamespace(observation={'state':o},next_observation={'state':n},discount=d,extras={'state_extras':ex})
        before=SimpleNamespace(obs={'state':o[:,0].copy()},done=np.zeros(2,np.float32),
            info={'steps':np.zeros(2,np.float32),'first_obs':{'state':first.copy()}})
        after=SimpleNamespace(obs={'state':n[:,-1].copy()},done=np.array([0,1],np.float32),
            info={'steps':np.array([1,3],np.float32),'first_obs':{'state':first.copy()}})
        def ok():return bool(wrapped_transition_witness(np,data,before,after))
        self.assertTrue(ok())
        # Source/discount, chronology, terminal reset, and endpoint mutation.
        for arr,index,value in ((b,(0,2),0),(term,(0,1),0),(trunc,(1,2),0),
              (d,(0,1),1),(o,(0,1,0),7),(n,(0,1,0),7),
              (after.obs['state'],(0,0),7),(after.info['first_obs']['state'],(0,0),7)):
            old=arr[index].copy();arr[index]=value
            self.assertFalse(ok());arr[index]=old
        # Both adjacent observations changed together: only AutoReset guard
        # can distinguish the wrong terminal successor.
        n[0,1,0]=o[0,2,0]=5
        self.assertFalse(ok())
        n[0,1,0]=o[0,2,0]=0
        self.assertTrue(ok())
        self.assertTrue(jax.jit(lambda:wrapped_transition_witness(jnp,data,before,after))())



    def test_protected_row_witness(self):
        from .rollout_binding import protected_row_witness
        learning=np.arange(8192)<512
        x=np.where(learning,0,576).astype(np.int32)
        y=np.where(learning,0,608).astype(np.int32)
        def state(c):
            return SimpleNamespace(info=dict(cap1_checked=c.copy(),
                cap1_bad=np.zeros(8192,bool),cap1_learning=learning.copy()))
        before=state(x)
        rows,ok=protected_row_witness(np,before,state(y),learning)
        self.assertTrue(ok);self.assertEqual(int(rows),245760)
        for key,i,value in (('cap1_checked',512,607),('cap1_checked',512,609),
                ('cap1_checked',0,32),('cap1_bad',512,True),('cap1_learning',512,True)):
            after=state(y);after.info[key][i]=value
            rows,ok=protected_row_witness(np,before,after,learning)
            self.assertFalse(ok);self.assertEqual(int(rows),0)
        after=state(y);after.info['cap1_checked'][512]-=1;after.info['cap1_checked'][513]+=1
        rows,ok=protected_row_witness(np,before,after,learning)
        self.assertFalse(ok);self.assertEqual(int(rows),0)
        after=state(y);after.info['cap1_checked']=after.info['cap1_checked'].astype(np.int64)
        with self.assertRaisesRegex(ValueError,'CAP1_PROTECTED_ENDPOINT_SCHEMA'):
            protected_row_witness(np,before,after,learning)

    def test_pack_online_witness(self):
        from .rollout_binding import pack_online_witness
        from .receipt import online_masks
        ids=np.arange(128,dtype=np.int32)
        shape=(128,32)
        o=np.zeros(shape+(103,),np.float32);n=o.copy()
        discount=np.ones(shape,np.float32);discount[0,0]=0;n[0,1,9]=1
        flags={k:np.zeros(shape,np.int32) for k in (*FLAGS,'truncation')}
        for i,k in enumerate(flags):flags[k][0,i+2]=1
        data=SimpleNamespace(observation={'state':o},next_observation={'state':n},
                             discount=discount,extras={'state_extras':flags})
        mask=np.ones((8192,32),bool);mask[0,:10]=False
        packed=pack_online_witness(np,data,mask,ids)
        np.testing.assert_array_equal(online_masks(packed),mask[ids])
        self.assertEqual(int(packed[-1,1]),-1)
        for i in range(11):
            bad=packed.copy();bad[i,1]^=1
            with self.assertRaisesRegex(ValueError,'ONLINE_MASK_REPLAY'):online_masks(bad)

    def test_online_action_witness(self):
        from .rollout_binding import online_action_witness
        ids=np.arange(128,dtype=np.int32)
        base=np.zeros((8192,1,29),np.float32);base[0,0,0]=.25
        raw=np.broadcast_to(base,(8192,32,29))
        action=np.broadcast_to(np.tanh(base),raw.shape)
        data=SimpleNamespace(action=action,extras={'policy_extras':{'raw_action':raw}})
        self.assertTrue(online_action_witness(np,data,ids,np.tanh))
        wrong=np.tanh(base);wrong[0,0,0]=0
        data.action=np.broadcast_to(wrong,raw.shape)
        self.assertFalse(online_action_witness(np,data,ids,np.tanh))

    def test_continuation_witness(self):
        from .rollout_binding import continuation_witness
        for n in (0,1,19,37):
            x=[np.int32(25690112+262144*n),np.int32(3920+40*n),
               np.float32(426770432+262144*n),np.int32(max(0,n-1)*40),
               np.int32(max(0,n-1)*40),np.int32(n)]
            self.assertTrue(continuation_witness(np,*x))
            for i,delta in ((0,1),(1,1),(2,262144),(3,1),(4,1)):
                bad=x.copy();bad[i]=x[i].dtype.type(x[i]+delta)
                self.assertFalse(continuation_witness(np,*bad))
        self.assertFalse(continuation_witness(np,np.int32(15728640),np.int32(2400),
            np.float32(416808960),np.int32(0),np.int32(0),np.int32(0)))
        self.assertFalse(continuation_witness(np,np.int32(35651584),np.int32(5440),
            np.float32(436731904),np.int32(0),np.int32(0),np.int32(38)))
        with self.assertRaisesRegex(ValueError,'COUNTER_SCHEMA'):
            continuation_witness(np,np.int32(25690112),np.int64(3920),np.float32(426770432),
                                 np.int32(0),np.int32(0),np.int32(0))

    def test_minibatch_support_witness(self):
        from .rollout_binding import minibatch_support_witness
        selected=np.arange(1024)<2
        mask=np.zeros((1024,32),bool);mask[0,:3]=True;mask[1,:5]=True;mask[2,:]=True
        m=dict(cap1_valid_rows=np.int32(8),cap1_kl_rows=np.int32(2),cap1_commit=np.bool_(True),
               cap1_head_update=np.bool_(True),cap1_aux_active=np.bool_(True),
               cap1_aux_loss=np.float32(.25),cap1_aux_norm=np.float32(2),
               cap1_ppo_norm=np.float32(1),cap1_alpha=np.float32(.05),
               cap1_contribution=np.float32(.1),cap1_policy_kl=np.float32(.01))
        self.assertTrue(minibatch_support_witness(np,mask,selected,np.bool_(True),m))
        for k,v in (('cap1_valid_rows',np.int32(40)),('cap1_kl_rows',np.int32(3)),
                    ('cap1_head_update',np.bool_(False)),('cap1_aux_active',np.bool_(False)),
                    ('cap1_contribution',np.float32(.2)),('cap1_alpha',np.float32(2)),
                    ('cap1_aux_loss',np.float32(np.nan))):
            self.assertFalse(minibatch_support_witness(np,mask,selected,np.bool_(True),dict(m,**{k:v})))
        off=dict(m,cap1_valid_rows=np.int32(0),cap1_kl_rows=np.int32(0),
                 cap1_head_update=np.bool_(False),cap1_aux_active=np.bool_(False),
                 cap1_aux_loss=np.float32(0),cap1_aux_norm=np.float32(0),cap1_alpha=np.float32(0),
                 cap1_contribution=np.float32(0),cap1_policy_kl=np.float32(0))
        self.assertTrue(minibatch_support_witness(np,mask,selected,np.bool_(False),off))
        self.assertFalse(minibatch_support_witness(np,mask,selected,np.bool_(False),m))
        self.assertTrue(minibatch_support_witness(np,mask,np.zeros_like(selected),np.bool_(True),off))

    def test_production_gradient_wiring(self):
        from typing import NamedTuple
        from unittest.mock import patch
        from . import actor
        class Params(NamedTuple):
            policy: object
            value: object
            def replace(self,**kw):return self._replace(**kw)
        p=Params({'params':{n:{'kernel':jnp.zeros(s,jnp.float32),
                    'bias':jnp.zeros(s[1],jnp.float32)} for n,s in zip(actor.NAMES,actor.SHAPES)}},
                    tuple(jnp.zeros(2,jnp.float32) for _ in range(10)))
        shared=jax.tree_util.tree_map(lambda x:x+1,actor.shared_get(p))
        result=actor.checked_shared_put(p,shared)
        self.assertIs(result.value,p.value)
        self.assertIs(result.policy['params']['hidden_3'],p.policy['params']['hidden_3'])
        got=jax.jit(actor.checked_shared_put)(p,shared)
        for x,y in zip(jax.tree_util.tree_leaves(got),jax.tree_util.tree_leaves(result)):
            np.testing.assert_array_equal(x,y)
        real=actor.shared_put
        def wrong_value(g,s):
            return real(g,s).replace(value=tuple(x+1 for x in g.value))
        def wrong_shared(g,s):
            return real(g,jax.tree_util.tree_map(lambda x:x+1,s))
        for bad,label in ((wrong_value,'FORBIDDEN'),(wrong_shared,'SHARED')):
            with patch.object(actor,'shared_put',bad):
                with self.assertRaisesRegex(ValueError,'CAP1_'+label+'_GRADIENT_WIRING'):
                    actor.checked_shared_put(p,shared)
        with self.assertRaisesRegex(ValueError,'CAP1_FORBIDDEN_GRADIENT_WIRING'):
            actor.checked_shared_put(p.replace(value=p.value[:-1]),shared)



    def test_r5g3_active_adam_bridge(self):
        """Synthetic active bridge with actual Optax Adam; no native PPO."""
        from typing import NamedTuple
        from functools import partial
        import optax
        from . import actor, learning
        from .rollout_binding import checked_learning_minibatch, adam_count
        class Params(NamedTuple):
            policy: object
            value: object
            def replace(self,**kw):return self._replace(**kw)
        params=Params({'params':{n:{'kernel':jnp.full(s,.01,jnp.float32),
            'bias':jnp.full(s[1],.01,jnp.float32)} for n,s in zip(actor.NAMES,actor.SHAPES)}},
            tuple(jnp.ones(2,jnp.float32) for _ in range(10)))
        optimizer=optax.adam(3e-4)
        head_opt=optax.adam(1e-4,b1=.9,b2=.999,eps=1e-8)
        opt=optimizer.init(params)
        opt=(opt[0]._replace(count=jnp.int32(3920)),*opt[1:])
        head=learning.init_head(head_opt)
        key=jax.random.PRNGKey(42)
        carry=(opt,params,key,head)
        grad=jax.tree_util.tree_map(lambda x:jnp.full_like(x,.001),params)
        obs=jnp.full((1024,32,103),.1,jnp.float32)
        data=SimpleNamespace(observation={'state':obs},next_observation={'state':obs+.2},
            action=jnp.full((1024,32,29),.2,jnp.float32))
        selected=jnp.arange(1024)<2
        mask=jnp.zeros((1024,32),bool).at[0,:3].set(True).at[1,:5].set(True).at[2,:].set(True)
        # A small synthetic latent isolates the real checked gradient/update path.
        def latent(shared,norm,x):
            z=jnp.mean(shared[0]['kernel'],axis=0)[:64]
            return jnp.broadcast_to(z,x.shape[:-1]+(64,))
        def pgrad(p,n,d,k):
            return (jnp.float32(1),{'fixture_loss':jnp.float32(1)}),grad
        def kl(old,new,n,o,v):
            return jnp.float32(.01),jnp.sum(jnp.any(v,axis=1),dtype=jnp.int32),jnp.asarray(True)
        mb=partial(learning.stage_lc_minibatch,loss_and_pgrad=pgrad,
            shared_get=actor.shared_get,shared_put=actor.checked_shared_put,
            latent_apply=latent,ppo_optimizer=optimizer,head_optimizer=head_opt,
            apply_updates=optax.apply_updates,policy_kl_fn=kl)
        kw=dict(row_valid=mask,selected=selected,scale=jnp.ones(67,jnp.float32),
            enabled=jnp.asarray(True),provenance_ok=jnp.asarray(True))
        def run(callback=mb,**changes):
            return checked_learning_minibatch(callback,optax.ScaleByAdamState,carry,data,None,
                **dict(kw,**changes))
        def exact(a,b):
            self.assertEqual(jax.tree_util.tree_structure(a),jax.tree_util.tree_structure(b))
            for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)):
                np.testing.assert_array_equal(x,y)
        updates,ref_opt=optimizer.update(grad,opt)
        ref_params=optax.apply_updates(params,updates)
        active,m=run()
        self.assertTrue(m['cap1_commit'])
        self.assertTrue(m['cap1_aux_active'])
        self.assertEqual(int(m['cap1_valid_rows']),8)
        self.assertEqual(int(m['cap1_kl_rows']),2)
        self.assertGreater(float(m['cap1_contribution']),0)
        self.assertEqual(int(adam_count(active[0],optax.ScaleByAdamState)),3921)
        self.assertEqual(int(adam_count(active[3].optimizer,optax.ScaleByAdamState)),1)
        self.assertEqual(int(active[3].count),1)
        exact(active[1].value,ref_params.value)
        exact(active[1].policy['params']['hidden_3'],ref_params.policy['params']['hidden_3'])
        self.assertFalse(np.array_equal(active[0][0].mu.policy['params']['hidden_0']['kernel'],
                                        ref_opt[0].mu.policy['params']['hidden_0']['kernel']))
        exact(active[2],jax.random.split(key)[0])
        for changes in (dict(enabled=jnp.asarray(False)),dict(selected=jnp.zeros_like(selected))):
            off,m=run(**changes)
            self.assertTrue(m['cap1_commit'])
            self.assertFalse(m['cap1_aux_active'])
            exact(off,(ref_opt,ref_params,jax.random.split(key)[0],head))
        def corrupt(c,*a,**k):
            out,m=mb(c,*a,**k)
            return out,dict(m,cap1_valid_rows=m['cap1_valid_rows']+jnp.int32(1))
        rejected,m=run(corrupt)
        self.assertFalse(m['cap1_commit'])
        exact(rejected,carry)
        rejected,m=run(provenance_ok=jnp.asarray(False))
        self.assertFalse(m['cap1_commit'])
        exact(rejected,carry)

    def test_production_adam_counters(self):
        from typing import NamedTuple
        from .rollout_binding import checked_minibatch,adam_count
        class Adam(NamedTuple):
            count: object
        class Head(NamedTuple):
            optimizer: object
            count: object
        base=(Adam(jnp.int32(3920)),jnp.int32(7),jnp.int32(8),
              Head(Adam(jnp.int32(0)),jnp.int32(0)))
        def run(mode,enabled=True,valid=True,carry=base):
            def mb(c,*,provenance_ok):
                opt,p,key,head=c
                commit=provenance_ok
                active=commit&jnp.asarray(enabled)
                n=commit.astype(jnp.int32)
                hn=active.astype(jnp.int32)
                out=(Adam(opt.count+n+(mode==1)*n),p+n,key,
                    Head(Adam(head.optimizer.count+hn+(mode==2)*n),head.count+hn+(mode==3)*n))
                return out,dict(cap1_commit=commit,cap1_head_update=active,cap1_aux_active=active)
            return checked_minibatch(mb,Adam,carry,provenance_ok=jnp.asarray(valid))
        for enabled in (True,False):
            out,m=run(0,enabled)
            self.assertTrue(m['cap1_commit'])
            self.assertEqual(int(out[0].count),3921)
            self.assertEqual(int(out[3].count),int(enabled))
        for mode in (1,2,3):
            out,m=run(mode)
            self.assertFalse(m['cap1_commit'])
            for x,y in zip(jax.tree_util.tree_leaves(out),jax.tree_util.tree_leaves(base)):
                np.testing.assert_array_equal(x,y)
        out,m=run(0,valid=False)
        self.assertFalse(m['cap1_commit'])
        self.assertEqual(int(out[0].count),3920)
        out,m=run(0,carry=(Adam(jnp.int32(5440)),*base[1:]))
        self.assertFalse(m['cap1_commit'])
        self.assertEqual(int(out[0].count),5440)
        out,m=run(0,carry=(Adam(jnp.int32(5439)),*base[1:]))
        self.assertTrue(m['cap1_commit'])
        self.assertEqual(int(out[0].count),5440)
        out,m=run(0,carry=(Adam(jnp.int32(2400)),*base[1:]))
        self.assertFalse(m['cap1_commit'])
        self.assertEqual(int(out[0].count),2400)
        with self.assertRaisesRegex(ValueError,'CAP1_ADAM_STATE_COUNT'):
            adam_count((base[0],base[0]),Adam)
        with self.assertRaisesRegex(ValueError,'CAP1_ADAM_COUNTER_SCHEMA'):
            adam_count(Adam(jnp.float32(3920)),Adam)


if __name__=='__main__':unittest.main()
