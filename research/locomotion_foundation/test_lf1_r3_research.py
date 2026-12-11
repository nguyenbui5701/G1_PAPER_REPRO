import unittest,tempfile,io,hashlib,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .lf1_r3_research import density_terms,envelope,actor_candidate,projection_screen,density_float32_screen
from .lf1_r3_archive import parse_manifest,safe_path,stream,LEAVES,R2Archive,sha,SLOT,P

class R3ResearchTest(unittest.TestCase):
    def model(self):
        r=dict(gear=[1.,0.,0.,0.,0.,0.],gain=[75.]+[0.]*9,bias=[0.,-75.]+[0.]*8,
               joint_range=[-.3,.3],control_range=[-.3,.3],joint_force_range=[-10.,10.],
               actuator_force_limited=False,actuator_force_range=[0.,0.])
        return dict(rows=[dict(r) for _ in range(29)],neutral=[0.]*36,timestep=.002)
    def test_actual_failed_component(self):
        z=np.array([-.7208687663078308])
        a=density_terms(np,z,[-.7010821104049683,-4.649336814880371])
        b=density_terms(np,z,[-.7010815443573967,-4.649336655138439])
        self.assertAlmostEqual(float((b-a)[0]),-.0001007923053936,places=12)
        self.assertGreater(abs(float((b-a)[0])),1e-4)
    def test_density_reject_nonfinite(self):
        with self.assertRaises(ValueError):density_terms(np,[0.],[np.nan,0.])
    def test_force_envelope(self):
        q=np.zeros((1,29));r=envelope(np,self.model(),q,q,np.full_like(q,.3))
        self.assertTrue(r['feasible'].all());self.assertTrue(r['force_excess'].all())
        np.testing.assert_allclose(r['proposal'],10/75,rtol=0,atol=1e-15)
    def test_outward_risk_and_empty_intersection(self):
        q=np.full((1,29),.29);v=np.ones_like(q)
        r=envelope(np,self.model(),q,v,np.full_like(q,.3))
        self.assertTrue(r['outward_risk'].all());self.assertTrue(np.all(r['proposal']<=q))
        r=envelope(np,self.model(),np.ones_like(q),v,q)
        self.assertFalse(r['feasible'].any());self.assertTrue(np.isnan(r['proposal']).all())
    def test_bad_transmission(self):
        m=self.model();m['rows'][0]['gear']=[2.,0.,0.,0.,0.,0.]
        q=np.zeros((1,29))
        with self.assertRaises(ValueError):envelope(np,m,q,q,q)
    def test_manifest_rejects_duplicate_traversal(self):
        h='0'*64
        for raw in (f'{h}  slot/../bad\n',f'{h}  slot/a\n{h}  slot/a\n',f'{h}  /etc/passwd\n'):
            with self.assertRaises(ValueError):parse_manifest(raw.encode())
        self.assertEqual(parse_manifest(f'{h}  slot/a\n'.encode()),{'slot/a':h})
    def test_safe_path_and_bounded_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();(root/'link').symlink_to('/tmp')
            with self.assertRaises(ValueError):safe_path(root,'link/x')
            with self.assertRaises(ValueError):safe_path(root,'../x')
            self.assertEqual(stream(io.BytesIO(b'ab'),2),(2,hashlib.sha256(b'ab').hexdigest()))
            with self.assertRaises(ValueError):stream(io.BytesIO(b'ab'),1)
    def test_exact_leaf_inventory(self):
        self.assertEqual(len(LEAVES),39)
        self.assertNotIn('slot/stop.json',LEAVES)
    def test_actor_conditioning_zero(self):
        w={"['normalizer'].mean['state']":np.zeros(103),"['normalizer'].std['state']":np.ones(103)}
        for i,(n,k) in enumerate(zip((103,512,256,64),(512,256,64,58))):
            prefix="['params'].policy['params']['hidden_%d']"%i
            w[prefix+"['kernel']"]=np.zeros((n,k));w[prefix+"['bias']"]=np.zeros(k)
        for rounded in (False,True):
            np.testing.assert_array_equal(actor_candidate(np,w,np.zeros((2,103)),round_layers=rounded),np.zeros((2,58)))
    def test_restore_exclusive_and_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();name=P+'start.leaf';raw=b'synthetic leaf'
            dest=root/SLOT/'candidate/rollout/start.leaf';dest.parent.mkdir(parents=True)
            f=io.BytesIO()
            with zipfile.ZipFile(f,'w') as z:z.writestr(name,raw)
            with zipfile.ZipFile(f) as z:
                a=R2Archive(root);a.z=z;a.pins={name:sha(raw)};a.verified=True
                # Isolate restoration primitive; real archive pin verified on lab.
                with patch.object(a,'check'):
                    self.assertEqual(a.rollout_get(dest.parent,'start.leaf',dict(bytes=len(raw),sha256=sha(raw))),raw)
                    with self.assertRaises(ValueError):a.rollout_get(dest.parent,'start.leaf',dict(bytes=1,sha256=sha(raw)))
                    self.assertEqual(a.restore(name),str(dest))
                    self.assertEqual(dest.read_bytes(),raw)
                    with self.assertRaises(ValueError):a.restore(name)
                    with self.assertRaises(ValueError):a.restore('slot/stop.json')
    def test_packet_receipt_mutation(self):
        from .lf1_p1 import packet_decode
        with self.assertRaises(ValueError):packet_decode(np,b'abc',dict(bytes=3,sha256='0'*64))

    def test_projection_inward_rounding(self):
        lo=np.array([[.1]]);hi=np.array([[.2]])
        r=projection_screen(np,[[.3]],lo,hi)
        self.assertEqual(r['representable'][0],1)
        self.assertEqual(r['changed'][0],1)
        self.assertGreater(r['abs_delta_max'][0],.1-1e-15)
        self.assertAlmostEqual(r['ideal_delta_max'][0],.1)
    def test_projection_empty_float32_interval(self):
        a=float(np.float32(1));b=float(np.nextafter(np.float32(1),np.float32(2)))
        r=projection_screen(np,[[a,a]],[[a+(b-a)/4,b]],[[a+3*(b-a)/4,a]])
        np.testing.assert_array_equal(r['exact_infeasible'],[0,1])
        np.testing.assert_array_equal(r['fp32_infeasible'],[1,0])
        np.testing.assert_array_equal(r['representable'],[0,0])
        np.testing.assert_array_equal(r['abs_delta_sum'],[0,0])
    def test_projection_counts_and_empty_batch(self):
        r=projection_screen(np,[[0.,2.],[.5,-2.]],[[0.,-1.],[0.,-1.]],[[1.,1.],[1.,1.]])
        np.testing.assert_array_equal(r['changed'],[0,2])
        np.testing.assert_array_equal(r['abs_delta_sum'],[0,2])
        z=np.empty((0,2));r=projection_screen(np,z,z,z)
        np.testing.assert_array_equal(r['abs_delta_max'],[0,0])
        with self.assertRaises(ValueError):projection_screen(np,[[np.nan]],[[0]],[[1]])
    def test_density_float32_screen(self):
        z=np.array([[0.]],np.float32);x=np.array([[0.,0.]],np.float32)
        y=density_float32_screen(np,z,x)
        self.assertEqual(y.dtype,np.float32)
        self.assertAlmostEqual(float(y[0]),float(-.5*np.log(2*np.pi)-np.log(np.log(2)+.001)),places=6)
        with self.assertRaises(ValueError):density_float32_screen(np,z,[[np.inf,0]])
