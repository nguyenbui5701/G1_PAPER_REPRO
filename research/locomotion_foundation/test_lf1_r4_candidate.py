import unittest
from collections import namedtuple
import numpy as np
from .lf1_r4_candidate import actor_apply,density_reference,project_c1,read_projection,substep_screen,warning_operand

def model():
    return dict(compiled_schema_pass=True,neutral=[0.]*36,timestep=.002,rows=[
        dict(joint=i+1,actuator=i,qpos=i+7,dof=i+6,gear=[1.,0.,0.,0.,0.,0.],gain=[75.]+[0.]*9,bias=[0.,-75.]+[0.]*8,
             joint_range=[-.3,.3],control_range=[-.3,.3],joint_force_range=[-10.,10.],actuator_force_limited=False,actuator_force_range=[0.,0.])
        for i in range(29)])

class R4CandidateTest(unittest.TestCase):
    def test_projection_force(self):
        q=np.zeros(29,np.float32);a=np.ones_like(q);p=project_c1(np,model(),a,q,q,q,q)
        self.assertTrue(np.all(p['applied'].astype(np.float64)<=10/75))
        self.assertTrue(read_projection(np,model(),a,q,q,q,q,p)['measurement_valid'])
    def test_robust_interval(self):
        q=np.zeros(29,np.float32);a=np.ones_like(q);p=project_c1(np,model(),a,q,q,q-.05,q+.05)
        self.assertTrue(np.all(p['applied'].astype(np.float64)<=10/75-float(np.float32(.05))))
        self.assertTrue(read_projection(np,model(),a,q,q,q-.05,q+.05,p)['measurement_valid'])
    def test_neutral_conflict(self):
        q=np.full(29,.2,np.float32);a=np.zeros_like(q);p=project_c1(np,model(),a,q,a,q,q)
        self.assertTrue(p['neutral_conflict'].all());self.assertTrue((p['applied']>0).all())
    def test_empty_interval(self):
        q=np.zeros(29,np.float32)
        with self.assertRaises(ValueError):project_c1(np,model(),q,q,q,q-.2,q+.2)
        with self.assertRaises(ValueError):project_c1(np,model(),q,q,q,q+.1,q+.2)
    def test_mutated_target(self):
        q=np.zeros(29,np.float32);p=project_c1(np,model(),q,q,q,q,q);p['applied'][0]=.01
        with self.assertRaises(ValueError):read_projection(np,model(),q,q,q,q,q,p)
    def test_transmission_rejection(self):
        m=model();m['rows'][0]['bias'][2]=-1.;q=np.zeros(29,np.float32)
        with self.assertRaises(ValueError):project_c1(np,m,q,q,q,q,q)
    def test_substep_crossing(self):
        q=np.zeros((11,29),np.float32);v=q.copy();u=q[0].copy();q[-1,0]=.4;r=np.zeros((10,29),np.float32)
        p=substep_screen(np,model(),u,q,v,r,r,r,r,r,u,u)
        self.assertEqual(p['new_crossing'],1);self.assertFalse(p['strict_range_screen_pass']);self.assertFalse(p['physical_safety_qualified'])
    def test_substep_target_identity(self):
        q=np.zeros((11,29),np.float32);u=q[0].copy();r=np.zeros((10,29),np.float32);c=r.copy();c[3,0]=.01
        with self.assertRaises(ValueError):substep_screen(np,model(),u,q,q,c,r,r,r,r,u,u)
    def test_density_reference(self):
        z=np.zeros((2,29),np.float32);p=np.zeros((2,58),np.float32)
        np.testing.assert_allclose(density_reference(np,z,p),29*(-.5*np.log(2*np.pi)-np.log(np.log(2)+.001)),rtol=0,atol=1e-12)
        p[0,0]=np.nan
        with self.assertRaises(ValueError):density_reference(np,z,p)
    def test_cast_operand(self):
        p=warning_operand(np,np.array([1e100],np.float64),np.float32,active=True,site='synthetic')
        self.assertFalse(p['valid']);self.assertFalse(p['actual_r2_warning_origin_verified'])
    def test_actor_cpu_gradient(self):
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        self.assertEqual(jax.default_backend(),'cpu');original=jax.config.x64_enabled
        with enable_x64():
            Norm=namedtuple('Norm','mean std');norm=Norm({'state':j.zeros(103,j.float32)},{'state':j.ones(103,j.float32)})
            params={'params':{'hidden_'+str(i):{'kernel':j.zeros((n,k),j.float32),'bias':j.zeros(k,j.float32)}
                              for i,(n,k) in enumerate(zip((103,512,256,64),(512,256,64,58)))}}
            fn=actor_apply(jax,j);obs={'state':j.ones((2,103),j.float32)}
            out=fn(norm,params,obs);self.assertEqual(out.dtype,j.float32);np.testing.assert_array_equal(out,np.zeros((2,58)))
            grad=jax.grad(lambda p:j.sum(fn(norm,p,obs)))(params)
            np.testing.assert_array_equal(grad['params']['hidden_3']['bias'],np.full(58,2,np.float32))
            self.assertTrue(all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(grad)))
        self.assertEqual(jax.config.x64_enabled,original)

    def test_forward_bootstrap_rejects_preimport(self):
        import os,sys
        from unittest.mock import patch
        from .lf1_r4_cpu import bootstrap_cpu
        with patch.dict(os.environ,{'JAX_PLATFORMS':'cpu','CUDA_VISIBLE_DEVICES':''}),patch.dict(sys.modules,{'jax':None}):
            self.assertNotIn('LF0_NATIVE_ROLE',os.environ)
            with self.assertRaisesRegex(ValueError,'fresh JAX process'):
                bootstrap_cpu('/nonexistent')
    def test_forward_bootstrap_rejects_bad_shim(self):
        import tempfile
        from pathlib import Path
        from .lf1_r4_cpu import read_pinned_shim
        from .native_qualification import NVCC_REL
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'repo';root.mkdir()
            shim=Path(tmp)/NVCC_REL;shim.parent.mkdir(parents=True)
            shim.write_bytes(b'raise AssertionError("must never execute")')
            with self.assertRaisesRegex(ValueError,'exact digest'):
                read_pinned_shim(root)

    def test_candidate_actual_production_factory_binding(self):
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        from brax.training.agents.ppo import networks
        from brax.training.acme import running_statistics as stats
        from .lf1_p1_learner import make_production_network
        from .lf1_r4_candidate import bind_candidate_network
        from .behavior_numerics import StableDensity
        self.assertEqual(jax.default_backend(),'cpu')
        original=jax.config.x64_enabled
        with enable_x64():
            base=make_production_network(jax,j,networks,stats)
            candidate=bind_candidate_network(jax,j,base)
            d=base.parametric_action_distribution
            self.assertIs(type(d),StableDensity)
            self.assertIs(candidate.parametric_action_distribution,d)
            self.assertIs(candidate.value_network,base.value_network)
            self.assertIs(candidate.policy_network.init,base.policy_network.init)
            self.assertIsNot(candidate.policy_network.apply,base.policy_network.apply)
            Norm=namedtuple('Norm','mean std')
            norm=Norm({'state':j.zeros(103,j.float32)},{'state':j.ones(103,j.float32)})
            params={'params':{'hidden_'+str(i):{'kernel':j.zeros((n,k),j.float32),
                        'bias':j.full((k,),.1 if i==3 else 0.,j.float32)}
                        for i,(n,k) in enumerate(zip((103,512,256,64),(512,256,64,58)))}}
            logits=candidate.policy_network.apply(norm,params,{'state':j.ones((2,103),j.float32)})
            raw=j.full((2,29),.3,j.float32)
            lp,action=map(np.asarray,jax.device_get((d.log_prob(logits,raw),d.postprocess(raw))))
            logits,raw=map(np.asarray,jax.device_get((logits,raw)))
            self.assertEqual(logits.dtype,np.float32)
            self.assertEqual(lp.dtype,np.float32)
            self.assertEqual(action.dtype,np.float32)
            self.assertEqual(lp.shape,(2,))
            self.assertTrue(np.isfinite(lp).all())
            self.assertLessEqual(float(np.max(abs(lp-density_reference(np,raw,logits)))),1e-4)
            np.testing.assert_array_equal(action,np.asarray(jax.device_get(base.parametric_action_distribution.postprocess(j.asarray(raw)))))
        self.assertEqual(jax.config.x64_enabled,original)

    def test_candidate_rejects_unbound_or_wrong_distribution(self):
        from dataclasses import replace
        import jax
        import jax.numpy as j
        from jax.experimental import enable_x64
        from brax.training.agents.ppo import networks
        from brax.training.acme import running_statistics as stats
        from .lf1_p1_learner import make_production_network
        from .lf1_r4_candidate import bind_candidate_network
        self.assertEqual(jax.default_backend(),'cpu')
        with enable_x64():
            base=make_production_network(jax,j,networks,stats)
            d=base.parametric_action_distribution
            for wrong in (d._base,object()):
                with self.assertRaisesRegex(ValueError,'exact production StableDensity'):
                    bind_candidate_network(jax,j,replace(base,parametric_action_distribution=wrong))
