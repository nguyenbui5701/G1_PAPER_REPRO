import unittest, struct, os
from unittest.mock import patch
try:
    from . import scphc_r4_bridge_projection as b
except ImportError:
    import scphc_r4_bridge_projection as b

class BridgeProjectionTests(unittest.TestCase):
    def test_reversible_multiple(self):
        self.assertEqual(b.checked_edit('a xx b xx c new', 'xx', 'new', 2), 'a new b new c new')
    def test_anchor_failure(self):
        with self.assertRaisesRegex(ValueError,'ANCHOR'): b.checked_edit('a xx','xx','new',2)
    def test_inventory(self):
        with self.assertRaisesRegex(ValueError,'INVENTORY'): b.project_sources({})
    def test_pin_failure(self):
        with self.assertRaisesRegex(ValueError,'PIN'): b.project_sources({k:b'forged' for k in b.PINS})
    def test_compiler_rejects_bad_patch(self):
        raw=b'x=1\n'; name='fixture.py'
        with patch.object(b,'PINS',{name:b.git_blob(raw)}), patch.object(b,'EDITS',{name:(('x=1','x=',1),)}):
            with self.assertRaises(SyntaxError): b.project_sources({name:raw})
    def test_compile_only(self):
        raw=b"raise RuntimeError('never execute')\nx=1\n"; name='fixture.py'
        with patch.object(b,'PINS',{name:b.git_blob(raw)}),patch.object(b,'EDITS',{name:(('x=1','x=2',1),)}):
            self.assertIn('x=2',b.project_sources({name:raw})[name])
    def test_bridge_identity(self):
        f32=lambda v:struct.unpack('f',struct.pack('f',v))[0]
        right=(0.,f32(-.175),0.);left=(0.,f32(.175),0.)
        self.assertEqual(b.bridge_witness(3,7,1,15,right,right,right)['original_dose_credit'],0)
        self.assertEqual(b.bridge_witness(2,5,1,12,left,left,left)['variant'],12)
        for args in [(3,7,1,14,right,right,right),(3,7,4,15,right,right,right),(3,7,1,15,right,left,right)]:
            with self.assertRaises(ValueError):b.bridge_witness(*args)
    @unittest.skipUnless(os.getenv('R4_EXACT_REPO_ROOT'),'exact repository checkout not mounted')
    def test_exact_source_bundle(self):
        p=b.read_pinned_sources(os.environ['R4_EXACT_REPO_ROOT']);self.assertEqual(set(p),set(b.PINS));self.assertIn('RIGHT_EASY = 0, 12, 13, 15',p['scphc_r4_treatment.py'])
    @unittest.skipUnless(os.getenv('R4_EXACT_REPO_ROOT'),'exact repository checkout not mounted')
    def test_exact_kernel_jax_cpu_parity(self):
        # Execute only the pure functions of the two exact pinned sources.
        # No native imports, environment construction, PPO or global rebinding.
        import ast
        from pathlib import Path
        import numpy as np
        import jax
        import jax.numpy as jp
        self.assertEqual(jax.default_backend(),'cpu')
        root=Path(os.environ['R4_EXACT_REPO_ROOT'])
        raw=(root/'research/active_recovery/scphc_r4_treatment.py').read_bytes()
        self.assertEqual(b.git_blob(raw),b.PINS['scphc_r4_treatment.py'])
        projected=b.read_pinned_sources(root)['scphc_r4_treatment.py']
        funcs={'require','quota_step','replay_tick','direction_preview','motion_valid',
               'actual_motion','canonical_motion_command','native_identity_bad','actual_identity_bad'}
        constants={'RNG_TAG','DENOM','ORIGINAL','LEFT_EASY','LEFT_MID','RIGHT_MID',
                   'RIGHT_EASY','BRIDGES','BINS','MAX_OPPORTUNITIES'}
        def load(source):
            tree=ast.parse(source)
            nodes=[]
            for n in tree.body:
                if isinstance(n,ast.FunctionDef) and n.name in funcs:nodes.append(n)
                elif isinstance(n,ast.Assign):
                    names={x.id for t in n.targets for x in ast.walk(t) if isinstance(x,ast.Name)}
                    if names and names<=constants:nodes.append(n)
            self.assertEqual({n.name for n in nodes if isinstance(n,ast.FunctionDef)},funcs)
            ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),'<R4 exact pure kernel>','exec'),ns)
            return ns
        old,new=load(raw.decode('utf-8')),load(projected)
        rng=np.random.default_rng(31); n=128
        run_old=jax.jit(lambda *v:old['quota_step'](jax,jp,*v[:-1],tick=v[-1]))
        run_new=jax.jit(lambda *v:new['quota_step'](jax,jp,*v[:-1],tick=v[-1]))
        counts=np.zeros((16,2),np.int32); total=0
        for tick in (0,1,30,160,161,162,607):
            p=rng.choice([2,3],n).astype(np.int32);m=np.where(p==2,5,7).astype(np.int32)
            l=rng.integers(0,6,n,dtype=np.int32);boundary=rng.random(n)<.9
            remaining=rng.integers(440,501,n,dtype=np.int32);draw=rng.uniform(0,.2,n).astype(np.float32)
            args=(p,m,l,boundary,remaining,draw,counts,np.array(tick,np.int32))
            a,z=run_old(*args),run_new(*args)
            self.assertFalse(bool(a['bad']));self.assertFalse(bool(z['bad']))
            np.testing.assert_array_equal(np.where(np.asarray(a['variant'])==14,15,a['variant']),z['variant'])
            np.testing.assert_array_equal(a['counts'],z['counts'])
            np.testing.assert_array_equal(a['opportunity'],z['opportunity'])
            ids,c=new['replay_tick'](*[x.tolist() for x in args[:-1]],tick)
            np.testing.assert_array_equal(z['variant'],ids);np.testing.assert_array_equal(z['counts'],c)
            total+=np.count_nonzero(np.asarray(z['variant'])==15);counts=np.asarray(z['counts'])
        self.assertGreater(total,0)
        commands=np.array(((0.,0.,0.),(.2,0.,0.),(.6,0.,0.),(.4,0.,.8),(.4,0.,-.8),
                           (0.,.35,0.),(-.2,0.,0.),(0.,-.35,0.),(.3,.2,0.),(.3,-.2,0.),
                           (0.,0.,.8),(0.,0.,-.8)),np.float32)
        np.testing.assert_array_equal(new['actual_motion'](np,commands,commands),np.arange(12))
        np.testing.assert_array_equal(new['canonical_motion_command'](np,np.arange(12),commands),commands)
        ids=np.array([15],np.int32);right=np.array([[0.,-.175,0.]],np.float32)
        diagonal=np.array([[.15,-.275,0.]],np.float32)
        self.assertEqual(int(new['actual_motion'](np,right,commands)[0]),15)
        self.assertFalse(new['actual_identity_bad'](np,right,right,ids,ids,commands)[0])
        self.assertTrue(new['actual_identity_bad'](np,right,diagonal,ids,ids,commands)[0])
        np.testing.assert_array_equal(new['motion_valid'](np,np.array([12,13,14,15],np.int32)),[True,False,False,True])
        np.testing.assert_array_equal(new['direction_preview'](np,np.array([15,15,14],np.int32),
                                      np.array([[-.1]*10,[.1]*10,[-.1]*10],np.float32)),[True,False,False])
if __name__=='__main__':unittest.main()
