import unittest
import tempfile
from pathlib import Path
import numpy as np
try:
    from . import scphc_r4b6_ancestry as a
except ImportError:
    import scphc_r4b6_ancestry as a

class Tests(unittest.TestCase):
    def setUp(self):
        # Shape of commands matters; construct an explicit fixture for windows.
        dt=np.dtype([(k,'<f4',(1,)) for k in a.INITIAL_BASE if k!='pre_commands']+[('pre_commands','<f4',(3,3)),('post_commands','<f4',(3,3)),('velocity','<f4',(3,)),('flags','u1',(16,)),('track_l','<f4'),('track_a','<f4'),('post_sample','<f4',(20,)),('tilt','<f4')])
        self.b=np.zeros(447,dt);self.b['track_l']=1;self.b['track_a']=.75;self.b['post_sample'][:,0]=.1
        self.x=np.zeros(447,[(k,'<f4',(2,)) for k in a.INITIAL_EXTRA]+[('action','<f4',(29,))])
        self.u=np.ones(447,bool)
    def test_plan(self):
        p=a.plan();self.assertEqual((p['groups'],p['schedule_cap'],p['physical_cap']),(192,85824,96000));self.assertEqual(len(set(p['keys'])),192);self.assertEqual(len(a.keys()),96)
    def test_action_difference_allowed(self):
        x=self.x.copy();x['action'][0]=1
        self.assertTrue(a.initial_match(self.b,self.x,self.b,x)['initial_observables_match'])
    def test_initial_mismatch(self):
        x=self.x.copy();x['pre_qvel'][0]=1
        c=a.compare(self.b,self.x,self.b,x,self.u,self.u,[0,0,0]);self.assertEqual(c['mismatch'],['pre_qvel']);self.assertIsNone(c['windows']['190_199']['delta'])
    def test_post_initial_divergence_allowed(self):
        x=self.x.copy();x['pre_qpos'][1:]=1
        self.assertTrue(a.initial_match(self.b,self.x,self.b,x)['initial_observables_match'])
    def test_compare_delta(self):
        b=self.b.copy();b['velocity'][:,1]=.2
        c=a.compare(self.b,self.x,b,self.x,self.u,self.u,[0,0,0]);self.assertAlmostEqual(c['windows']['200_299']['delta']['bias_xy'],.2);self.assertFalse(c['numerical_approved']);self.assertIsNone(c['mastery'])
    def test_incomplete_window(self):
        u=self.u.copy();u[199]=False
        c=a.compare(self.b,self.x,self.b,self.x,self.u,u,[0,0,0]);self.assertFalse(c['windows']['190_199']['comparable']);self.assertIsNone(c['windows']['100_199']['candidate']['metrics'])
    def test_proxy_separate_from_tracking(self):
        b=self.b.copy();b['flags'][150,7]=1
        c=a.window(b,self.u,[0,0,0],100,200)['metrics'];self.assertTrue(c['instant_tracking_all_ticks']);self.assertFalse(c['strict_all_ticks']);self.assertAlmostEqual(c['request_fraction'],.01)
    def test_pin_mutation_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'f';p.write_bytes(b'x');h=a.digest(b'x');self.assertEqual(a.read_pinned(p,h,1),b'x');p.write_bytes(b'y')
            with self.assertRaises(ValueError):a.read_pinned(p,h,1)
            s=Path(tmp)/'link';s.symlink_to(p)
            with self.assertRaises(OSError):a.read_pinned(s,a.digest(b'y'),1)
    def test_signed_zero_initial(self):
        x=self.x.copy();x['pre_actor'][0,0]=-0.0
        self.assertFalse(a.initial_match(self.b,self.x,self.b,x)['initial_observables_match'])
    def test_exact_strict_threshold(self):
        self.assertEqual(a.TRACK_L.tobytes().hex(),'18265a3f')
        for field,threshold in (('track_l',a.TRACK_L),('track_a',a.TRACK_A)):
            b=self.b.copy();b[field][190]=threshold
            self.assertTrue(a.window(b,self.u,[0,0,0],190,200)['metrics']['strict_all_ticks'])
            b[field][190]=np.nextafter(threshold,np.float32(-np.inf))
            self.assertFalse(a.window(b,self.u,[0,0,0],190,200)['metrics']['strict_all_ticks'])
    def test_censor_before_window(self):
        u=self.u.copy();u[50]=False
        self.assertFalse(a.window(self.b,u,[0,0,0],190,200)['complete'])
    def test_command_mismatch(self):
        with self.assertRaises(ValueError):a.window(self.b,self.u,[.2,0,0],190,200)
if __name__=='__main__':unittest.main()
