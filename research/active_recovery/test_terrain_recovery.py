import unittest
import math
import numpy as np
from .terrain_recovery import (RecoverySpec, recovery_initial, recovery_transition,
    slope_quaternion, plane_height, development_contract, FLAT, FALLEN, STABILIZE, RESUMED)


class TerrainRecoveryTest(unittest.TestCase):
    def test_slope_sign(self):
        for deg in (0,5,-5,10,-10,15,-15):
            w,x,y,z=slope_quaternion(deg)
            self.assertAlmostEqual(w*w+x*x+y*y+z*z,1.)
            self.assertAlmostEqual(2*w*y,-math.sin(math.radians(deg)))
            self.assertAlmostEqual(plane_height(1,0,0,deg),math.tan(math.radians(deg)))
        with self.assertRaises(ValueError):slope_quaternion(21)
        with self.assertRaises(ValueError):slope_quaternion(float('nan'))

    def tick(self,old,**kw):
        args=dict(height=.75,up=.98,angular_speed=.1,tracking_error=.05,
                  command_norm=.3,nonfoot_ground_contact=False,both_feet=True,
                  valid=True,reset=False,seeded_fallen_reset=False)
        args.update(kw)
        return recovery_transition(np,old,**{k:np.asarray(v) for k,v in args.items()},
                                  spec=RecoverySpec(stable_ticks=3,resume_ticks=4,recovery_timeout_ticks=20))

    def fallen(self,old,**kw):
        return self.tick(old,height=.2,up=.1,nonfoot_ground_contact=True,both_feet=False,**kw)

    def test_real_fall_then_resume(self):
        s=recovery_initial(np)
        for _ in range(10):
            s,r=self.tick(s)
            self.assertFalse(r['success'])
        s,r=self.fallen(s)
        self.assertTrue(r['fall_event'])
        self.assertEqual(s['phase'],FALLEN)
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        self.assertEqual(s['phase'],STABILIZE)
        for k in range(4):
            s,r=self.tick(s,both_feet=False)
            self.assertEqual(bool(r['success']),k==3)
        self.assertTrue(r['physical_fall_success'])
        self.assertEqual(s['phase'],RESUMED)
        s,r=self.tick(s)
        self.assertFalse(r['success'])

    def test_reset_is_not_recovery(self):
        s,_=self.fallen(recovery_initial(np))
        s,r=self.tick(s,reset=True)
        self.assertEqual(s['phase'],FLAT)
        self.assertFalse(r['success'])
        for _ in range(10):s,r=self.tick(s)
        self.assertFalse(r['success'])

    def test_seeded_fall_and_invalid(self):
        s,r=self.fallen(recovery_initial(np),reset=True,seeded_fallen_reset=True)
        self.assertFalse(r['fall_event'])
        self.assertTrue(s['seeded_fall'])
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        for _ in range(4):s,r=self.tick(s,both_feet=False)
        self.assertTrue(r['seeded_getup_success'])
        self.assertFalse(r['physical_fall_success'])
        s,r=self.tick(s,valid=False)
        self.assertTrue(r['fatal'])
        self.assertFalse(r['success'])

    def test_relapse_timeout_and_budget(self):
        s,_=self.fallen(recovery_initial(np))
        for _ in range(3):s,r=self.tick(s,command_norm=0.)
        s,r=self.fallen(s)
        self.assertEqual(s['phase'],FALLEN)
        self.assertEqual(s['tracking'],0)
        for _ in range(20):s,r=self.fallen(s)
        self.assertTrue(r['timeout'])
        self.assertFalse(r['success'])
        c=development_contract()
        self.assertEqual(c['envs']*c['unroll'],c['steps_per_rollout'])
        self.assertEqual(c['minibatches']*c['epochs'],c['updates_per_rollout'])
        self.assertFalse(c['runtime_authorized'])


if __name__=="__main__":
    unittest.main()
