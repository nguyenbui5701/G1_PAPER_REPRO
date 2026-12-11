import unittest
import numpy as np
from .lf1_r4_solver_witness import SCHEMA2, read_solver_witness
from .lf1_r4_euler_attribution import read_euler
from .lf1_r4_lineage import inventory, compare_template_leaves
from .test_lf1_r4_solver_attribution import pair_fixture


def normalized_fixture():
    p,a=pair_fixture();p['schema']=SCHEMA2;t=p['trace']
    p['start_qpos'][3]=2.;t['pre_qpos'][:,3]=1.;t['post_qpos'][:,3]=1.
    p['terminal_qpos'][3]=p['successor_qpos'][3]=1.
    a['input_qpos'][0,3]=2.;a['input_qpos'][1:,3]=1.
    l=dict(input_qpos=a['input_qpos'].copy(),input_qvel=a['input_qvel'].copy(),
           endpoint_qpos=p['terminal_qpos'].copy(),endpoint_qvel=p['terminal_qvel'].copy())
    return p,a,l


class R4LineageTest(unittest.TestCase):
    def read(self,p,l):return read_solver_witness(p,constraint_rows=2,lineage=l)

    def test_normalization_does_not_break_input_lineage(self):
        p,a,l=normalized_fixture()
        r=read_euler(p,a,constraint_rows=2,raw_mass=a['mass'],sparse=False,parents=None,addresses=None,damping=np.zeros(35,np.float32),eulerdamp_disabled=False,lineage=l)
        self.assertTrue(r['input_lineage_verified']);self.assertFalse(r['quaternion_transform_verified'])
        self.assertFalse(r['quaternion_normalization_residual'].any())
        self.assertFalse(r['runtime_authorized'])

    def test_input_or_nonquaternion_change_rejected(self):
        for mode in range(3):
            p,a,l=normalized_fixture()
            if mode==0:l['input_qpos'][1,3]=2
            if mode==1:p['trace']['pre_qpos'][0,7]=1
            if mode==2:p['trace']['pre_qvel'][0,0]=-0.
            with self.assertRaises(ValueError):self.read(p,l)

    def test_endpoint_view_never_carried(self):
        p,a,l=normalized_fixture();p['terminal_qpos'][3]=p['successor_qpos'][3]=p['trace']['post_qpos'][-1,3]=2.
        r=self.read(p,l);self.assertTrue(r['endpoint_view_not_carried'])
        p['successor_qpos'][3]=1.
        with self.assertRaises(ValueError):self.read(p,l)

    def test_bad_quaternion_and_schema_rejected(self):
        for x in (0.,-1.):
            p,a,l=normalized_fixture();p['trace']['pre_qpos'][0,3]=x
            with self.assertRaises(ValueError):self.read(p,l)
        p,a,l=normalized_fixture()
        with self.assertRaises(ValueError):read_solver_witness(p,constraint_rows=2)

    def test_residual_not_normalization_certificate(self):
        p,a,l=normalized_fixture();p['trace']['pre_qpos'][0,4]=.5
        r=self.read(p,l);self.assertFalse(r['quaternion_transform_verified']);self.assertNotEqual(r['quaternion_normalization_residual'][0,1],0.)

    def test_template_exact_schema_and_no_restore(self):
        a={str(i):np.zeros((2,),np.float32) for i in range(122)};b={k:v.copy() for k,v in a.items()}
        self.assertFalse(compare_template_leaves(a,b)['fullstate_restored'])
        b['0']=b['0'].astype(np.float64)
        with self.assertRaises(ValueError):compare_template_leaves(a,b)
        with self.assertRaises(ValueError):inventory(b'bad',None)
