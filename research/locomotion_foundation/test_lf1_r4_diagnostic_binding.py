import unittest
import numpy as np
from .lf1_r4_diagnostic_binding import (HeldLedger, ROWS, check_reference_schema,
    bind_template, compare_restored, compare_effective_binding, assemble_control,
    exact_physical, read_control, lane_digest, DAMPING, restore_candidate, sha)
from .test_lf1_r4_lineage import normalized_fixture


def leaves():
    a={str(i):np.zeros((2,),np.float32) for i in range(121)}
    a['.efc_type']=np.array([1,2],np.int32)
    return a


def receipts():
    return {k:{'exact':k} for k in ('config_sha256','projection_sha256','reset_projection',
        'model_copy','collision_adapter','solver_adapter','spatial_force_adapter')}


class R4DiagnosticBindingTest(unittest.TestCase):
    def test_unbatched_reference_metadata_and_rejection(self):
        a=leaves();b={k:v.copy() for k,v in a.items()};b['.efc_type']=b['.efc_type'].astype(np.int64)
        self.assertEqual(check_reference_schema(a,b),['.efc_type'])
        b['.efc_type'][0]=2
        with self.assertRaises(ValueError):check_reference_schema(a,b)
        b=leaves();b['0']=b['0'].astype(np.float64)
        with self.assertRaises(ValueError):check_reference_schema(a,b)

    def test_static_template_mismatch_and_no_authority(self):
        a=leaves();h='a'*64
        r=bind_template(a,a,h,h,a)
        self.assertFalse(r['fullstate_restored']);self.assertFalse(r['runtime_authorized'])
        with self.assertRaises(ValueError):bind_template(a,a,h,'b'*64,a)

    def test_roundtrip_signed_zero_and_digest(self):
        a=leaves();b={k:v.copy() for k,v in a.items()}
        self.assertEqual(lane_digest(a),lane_digest(b));self.assertTrue(compare_restored(a,b)['dynamic_leaf_identity'])
        b['0'][0]=-0.
        self.assertNotEqual(lane_digest(a),lane_digest(b))
        with self.assertRaises(ValueError):compare_restored(a,b)

    def test_typed_reconstruction_mock(self):
        a=leaves();names=list(a);h=sha(b'template')
        class Tree:
            def tree_flatten_with_path(self,x):return [(k,x[k]) for k in names],'template'
            def keystr(self,k):return k
            def tree_unflatten(self,structure,values):return dict(zip(names,values))
        out,r=restore_candidate(Tree(),lambda x:x,lambda x:x,a,a,a,h)
        self.assertEqual(lane_digest(out),lane_digest(a));self.assertTrue(r['dynamic_leaf_identity'])
        self.assertFalse(r['fullstate_restored'])
        def corrupt(x):x['0'][0]=-0.;return x
        with self.assertRaises(ValueError):restore_candidate(Tree(),corrupt,lambda x:x,a,a,a,h)

    def test_effective_binding_drift(self):
        a=receipts();b=receipts()
        self.assertFalse(compare_effective_binding(a,b)['effective_adapters_verified'])
        b['solver_adapter']['exact']='other'
        with self.assertRaises(ValueError):compare_effective_binding(a,b)

    def test_exact_physical_fp32_and_bool(self):
        a={'x':np.array([0.,-0.],np.float32),'flag':np.array(True),'count':np.array(3,np.int32)}
        b={k:v.tolist() for k,v in a.items()};exact_physical(a,b)
        b['x'][1]=0.
        with self.assertRaises(ValueError):exact_physical(a,b)
        b={k:v.tolist() for k,v in a.items()};b['flag']=1
        with self.assertRaises(ValueError):exact_physical(a,b)

    def test_fixed_reservations_and_stop_no_reuse(self):
        l=HeldLedger();r=l.begin(4,0);self.assertEqual(r['reserved_forwards'],11)
        self.assertEqual(r['completed_controls'],0)
        with self.assertRaises(ValueError):l.begin(4,1)
        l.stop()
        with self.assertRaises(ValueError):l.end(4,0)
        self.assertFalse(l.receipt()['ledger_coverage_complete']);self.assertEqual(l.receipt()['reserved_integrations'],10)

    def test_exact_full_budget(self):
        l=HeldLedger()
        for lane,tick in ROWS:l.begin(lane,tick);r=l.end(lane,tick)
        self.assertEqual((r['completed_controls'],r['completed_integrations'],r['completed_forwards']),(49,490,539))
        self.assertTrue(r['ledger_coverage_complete']);self.assertFalse(r['runtime_authorized'])
        with self.assertRaises(ValueError):l.begin(7,19)

    def test_assembled_control_reader_and_tamper(self):
        p,a,lineage=normalized_fixture();t=p['trace']
        t.update(efc_J=np.zeros((10,96,35),np.float32),efc_force=np.zeros((10,96),np.float32),
                 efc_aref=np.zeros((10,96),np.float32),efc_type=np.zeros((10,96),np.int32))
        tr=dict(trace=t,input_qpos=a['input_qpos'],input_qvel=a['input_qvel'],mass=a['mass'],
                raw_mass=a['mass'],physical=a['physical'],contact={})
        pack,aux,lin=assemble_control(tr,p['start_qpos'],p['start_qvel'],p['terminal_qpos'],p['terminal_qvel'],
                                      lineage['endpoint_qpos'],lineage['endpoint_qvel'],p['target'])
        endpoint={k:v[-1].copy() for k,v in aux['physical'].items()}
        row=dict(lane=4,index=0,extras=dict(lf0_episode=0,lf0_tick=0,lf0_closed=False,
                 lf0_target=p['target'].tolist(),lf0_substeps=dict(trace={k:v.tolist() for k,v in aux['physical'].items()}),
                 lf0_physical={k:v.tolist() for k,v in endpoint.items()},lf0_successor_qpos=p['successor_qpos'].tolist(),
                 lf0_successor_qvel=p['successor_qvel'].tolist()))
        args=(pack,aux,lin,tr['raw_mass'],endpoint,row,4,0,np.array((0.,)*6+DAMPING,np.float32),16384,32768,{}, {},lambda *x:0.)
        r=read_control(*args);self.assertTrue(r['historical_physical_identity']);self.assertFalse(r['exact_replay_verified'])
        row['extras']['lf0_physical']['requested_force'][0]=1.
        with self.assertRaises(ValueError):read_control(*args)
