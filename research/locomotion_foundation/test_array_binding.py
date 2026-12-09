"""Pure JAX array fixtures on CPU. No model import, simulator or SGD."""
import unittest
from types import SimpleNamespace
from .native_binding import mjx_contact_witness,fresh_boundary
from .learning_contract import command_hooks,residual_array


class ArrayBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as jp
        if jax.default_backend()!='cpu':
            raise RuntimeError('host array fixtures require explicit CPU backend')
        cls.jax,cls.jp=jax,jp

    def test_fresh_boundary_metadata(self):
        jax,jp=self.jax,self.jp
        old={'command':jp.int32(7),'history':jp.int32(9)}
        key=jax.random.PRNGKey(7)
        def reset(k):
            return {'command':jp.int32(1),'history':jp.int32(0)}
        state,k,ep=fresh_boundary(jax,jp,reset,old,key,jp.int32(3),jp.array(True))
        self.assertEqual(int(state['history']),0)
        self.assertEqual(int(ep),4)
        self.assertFalse(bool(jp.all(k==key)))
        state,k,ep=fresh_boundary(jax,jp,reset,old,key,jp.int32(3),jp.array(False))
        self.assertEqual(int(state['history']),9)
        self.assertEqual(int(ep),3)
        self.assertTrue(bool(jp.all(k==key)))

    def test_array_target_guard(self):
        jp=self.jp
        q=jp.zeros(29,jp.float32)
        lo=jp.full((29,),-.2618,jp.float32)
        hi=-lo
        span=jp.full((29,),.5,jp.float32)
        target,valid=residual_array(jp,jp.ones(29,jp.float32),q,lo,hi,span,span)
        self.assertTrue(bool(valid))
        self.assertTrue(bool(jp.all(target==hi)))
        _,valid=residual_array(jp,jp.full((29,),1.01,jp.float32),q,lo,hi,span,span)
        self.assertFalse(bool(valid))

    def test_command_assignment_boundary(self):
        jax,jp=self.jax,self.jp
        a=(100,0,0)
        assign,advance=command_hooks(jax,jp,[a],[(a,a,a)])
        state,cmd=assign(jax.random.PRNGKey(3))
        self.assertAlmostEqual(float(cmd[0]),.1,places=6)
        state={**state,'tick':jp.int32(499)}
        nxt,c=advance({'lf0_assignment':state,'command':cmd},jp.array(True))
        self.assertEqual(int(nxt['tick']),499)
        nxt,c=advance({'lf0_assignment':state,'command':cmd},jp.array(False))
        self.assertEqual(int(nxt['tick']),0)
        self.assertAlmostEqual(float(c[0]),.1,places=6)

    def test_contact_slot_and_velocity(self):
        jax,jp=self.jax,self.jp
        def force(m,d,i):
            return jp.stack((jp.sum(d.efc_force[i*4:(i+1)*4]),*([jp.float32(0)]*5)))
        def jac(m,d,p,b):
            row=jp.stack((b.astype(jp.float32),jp.float32(0),jp.float32(0)))[None,:]
            return row,jp.zeros_like(row)
        support=SimpleNamespace(contact_force=force,jac=jac)
        model=SimpleNamespace(ngeom=3,geom_bodyid=[0,1,2],body_mass=[0.,2.,2.],
                              opt=SimpleNamespace(cone=0,gravity=[0.,0.,-10.]))
        c=SimpleNamespace(geom=jp.array([[0,1],[2,0]],jp.int32),
                          dist=jp.array([-.01,-.01],jp.float32),
                          includemargin=jp.zeros(2,jp.float32),
                          efc_address=(0,4),dim=(3,3),pos=jp.zeros((2,3),jp.float32),
                          frame=jp.array([[[0,0,1],[1,0,0],[0,1,0]],
                                          [[0,0,-1],[1,0,0],[0,-1,0]]],jp.float32))
        d=SimpleNamespace(ncon=2,contact=c,efc_force=jp.ones(8,jp.float32),qvel=jp.ones(1,jp.float32))
        ids={'floor':0,'left_foot':1,'right_foot':2}
        w=mjx_contact_witness(jax,jp,support,model,d,ids)
        self.assertTrue(bool(w['valid']))
        self.assertAlmostEqual(float(w['slip']),3.)
        self.assertTrue(bool(jp.allclose(w['load_bw'],jp.array([.1,.1]))))
        d.efc_force=jp.zeros(8,jp.float32)
        self.assertFalse(bool(mjx_contact_witness(jax,jp,support,model,d,ids)['valid']))
