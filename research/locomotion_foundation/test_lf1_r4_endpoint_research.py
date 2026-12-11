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
