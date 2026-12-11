"""Pure NumPy necessary-condition fixtures; no JAX/native/SGD."""
import unittest
import numpy as np
from .lf1_r4_endpoint_research import endpoint_screen
from .test_lf1_r4_candidate import model

class R4EndpointResearchTest(unittest.TestCase):
    def inputs(self):
        q=np.zeros((2,29),np.float32);return q,q.copy(),q.copy(),np.zeros(q.shape,np.int32)

    def test_force_span_impossible(self):
        a,b,u,c=self.inputs();a[0,0]=-.2;b[0,0]=.2
        flags,gap,width=endpoint_screen(np,model(),a,b,u,c)
        self.assertTrue(flags['force_span_empty'][0,0])
        self.assertTrue(flags['static_force_intersection_empty'][0,0])
        self.assertGreater(gap[0,0],0);self.assertEqual(width[0,0],0)

    def test_static_interval_conflict_without_force_span(self):
        a,b,u,c=self.inputs();a[0,0]=b[0,0]=.5
        flags,_,_=endpoint_screen(np,model(),a,b,u,c)
        self.assertFalse(flags['force_span_empty'][0,0])
        self.assertTrue(flags['static_force_intersection_empty'][0,0])

    def test_inside_endpoints_hide_substep_excess(self):
        a,b,u,c=self.inputs();c[0,0]=1;b[0,1]=.4
        flags,_,_=endpoint_screen(np,model(),a,b,u,c)
        self.assertTrue(flags['both_endpoints_inside_substep_excess'][0,0])
        self.assertFalse(flags['endpoint_new_outside'][0,0])
        self.assertTrue(flags['endpoint_new_outside'][0,1])

    def test_scalar_necessary_interval_reference(self):
        a,b,u,c=self.inputs();a[0]=np.linspace(-.3,.3,29,dtype=np.float32)
        b[0]=a[0][::-1];u[0]=.1
        flags,gap,width=endpoint_screen(np,model(),a,b,u,c)
        for ix in np.ndindex(a.shape):
            lo=max(-.3,float(a[ix])-10/75,float(b[ix])-10/75)
            hi=min(.3,float(a[ix])+10/75,float(b[ix])+10/75)
            self.assertEqual(bool(flags['static_force_intersection_empty'][ix]),lo>hi)
            self.assertEqual(gap[ix],max(lo-hi,0.))
            self.assertEqual(width[ix],max(hi-lo,0.))

    def test_malformed_inputs_rejected(self):
        a,b,u,c=self.inputs();c[0,0]=11
        with self.assertRaises(ValueError):endpoint_screen(np,model(),a,b,u,c)
        c[0,0]=0;b[0,0]=np.nan
        with self.assertRaises(ValueError):endpoint_screen(np,model(),a,b,u,c)


class R4ConditionalMotionTest(unittest.TestCase):
    def inputs(self):
        q=np.zeros(29,np.float32);v=q.copy()
        z=np.zeros((10,29),np.float64)
        return q,v,z.copy(),z.copy(),z.copy(),z.copy()

    def test_motion_constant_and_scalar_replay(self):
        from .lf1_r4_candidate import conditional_motion_envelope,read_motion_envelope
        a=self.inputs();a[1][:]=1.
        p=conditional_motion_envelope(np,*a)
        from fractions import Fraction
        for k in range(11):
            exact=k*Fraction.from_float(.002)
            self.assertLessEqual(Fraction.from_float(float(p['q_lower'][k,0])),exact)
            self.assertGreaterEqual(Fraction.from_float(float(p['q_upper'][k,0])),exact)
        self.assertTrue(read_motion_envelope(np,*a,p)['measurement_valid'])
        self.assertFalse(p['reachability_certified'])

    def test_motion_signed_increment_and_defect(self):
        from .lf1_r4_candidate import conditional_motion_envelope,read_motion_envelope
        a=self.inputs();a[2][:]=-.2;a[3][:]=.3;a[4][:]=-.00001;a[5][:]=.00002
        p=conditional_motion_envelope(np,*a)
        self.assertLess(p['reach_lo'][0],-.0221)
        self.assertGreater(p['reach_hi'][0],.0332)
        self.assertTrue(read_motion_envelope(np,*a,p)['measurement_valid'])

    def test_motion_tamper_and_false_certificate_rejected(self):
        from .lf1_r4_candidate import conditional_motion_envelope,read_motion_envelope
        a=self.inputs();p=conditional_motion_envelope(np,*a)
        p['q_upper'][5,0]=1.
        with self.assertRaises(ValueError):read_motion_envelope(np,*a,p)
        p=conditional_motion_envelope(np,*a);p['bounds_verified']=True
        with self.assertRaises(ValueError):read_motion_envelope(np,*a,p)

    def test_motion_invalid_bounds_and_nonfinite_rejected(self):
        from .lf1_r4_candidate import conditional_motion_envelope
        a=self.inputs();a[2][0,0]=1.
        with self.assertRaises(ValueError):conditional_motion_envelope(np,*a)
        a=self.inputs();a[5][0,0]=np.inf
        with self.assertRaises(ValueError):conditional_motion_envelope(np,*a)

    def test_motion_trace_checks_exact_increment_and_defect(self):
        from .lf1_r4_candidate import screen_motion_trace
        a=self.inputs();q=np.zeros((11,29),np.float32);v=q.copy()
        self.assertTrue(screen_motion_trace(np,q,v,*a[2:])['trace_within_supplied_bounds'])
        v[1,0]=1.
        p=screen_motion_trace(np,q,v,*a[2:])
        self.assertEqual(p['velocity_increment_violations'],2)
        self.assertEqual(p['position_defect_violations'],1)
        self.assertFalse(p['bounds_verified'])
