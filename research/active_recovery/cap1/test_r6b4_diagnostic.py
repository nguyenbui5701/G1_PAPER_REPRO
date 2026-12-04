"""Focused host tests for R6B.4 only; no JAX import/native dispatch."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import r6b4_diagnostic as d

def trace():
    shape=(d.TICKS,d.N)
    x={k:np.zeros(shape,np.bool_) for k in d.BOOL_FIELDS}
    x.update({k:np.zeros(shape,np.int32) for k in d.INT_FIELDS})
    x.update({k:np.zeros(shape,np.float32) for k in d.FLOAT_FIELDS})
    x['boundary'][0]=True
    x['age'][:]=np.arange(d.TICKS,dtype=np.int32)[:,None]
    x['motion'][:]=np.arange(d.N,dtype=np.int32)[None,:]%6
    x['nominal'][:]=True
    for lane,tick in ((0,300),(64,20)):
        x['nominal'][:,lane]=False
        x['assigned'][0,lane]=True
        x['event'][tick,lane]=True
        x['direction'][tick,lane]=1
        x['phase'][tick,lane]=2
        x['dose'][tick,lane]=np.float32(.25)
        x['eligible'][tick+1:tick+3,lane]=True
        x['attain'][tick+2,lane]=4
        x['close_reason'][tick+2,lane]=7
    return x

class Tests(unittest.TestCase):
    def test_fixed_mixed_subset(self):
        ids,role=d.online_identity()
        self.assertEqual(len(set(ids)),128)
        np.testing.assert_array_equal(role,np.arange(128)>=64)
        # Use a simple mutable-info-free state analogue.
        class S:
            def __init__(self,info):self.info=info;self.done=np.zeros(d.N,np.float32)
            def replace(self,**kw):return S(kw['info'])
        a=S({'steps':np.zeros(d.N,np.int32)})
        b=d.attach_online(np,a,ids)
        self.assertNotIn('cap1_lane',a.info)
        np.testing.assert_array_equal(b.info['cap1_lane'],ids)
        np.testing.assert_array_equal(b.info['cap1_learning'],role)
        with self.assertRaises(ValueError):d.attach_online(np,a,ids[::-1])
        with self.assertRaises(ValueError):d.attach_online(np,b,ids)

    def test_h10_not_completion_and_censor(self):
        x=trace()
        q=d.read_trace(x)['lanes']
        self.assertEqual(q[0]['events'][0]['h10'],'SAFE')
        self.assertEqual(q[0]['first_status'],'SUCCESS')
        # A later unsafe flag inside H10 cannot be ignored even if completion
        # was recorded earlier. Completion and H10 have distinct horizons.
        x['ctrl'][307,0]=True
        q=d.read_trace(x)['lanes']
        self.assertEqual(q[0]['events'][0]['h10'],'UNSAFE')
        self.assertEqual(q[0]['first_status'],'SUCCESS')
        x['ctrl'][301,0]=True
        q=d.read_trace(x)['lanes']
        self.assertEqual(q[0]['first_status'],'UNSAFE')
        x['changed'][21,64]=True
        q=d.read_trace(x)['lanes']
        self.assertEqual(q[64]['first_status'],'CENSORED')
        self.assertEqual(q[64]['events'][0]['h10'],'CENSORED')

    def test_nominal_loss_and_unmatched_event(self):
        a=trace();b=trace()
        b['terminal'][100,1]=True
        b['boundary'][101,1]=True
        b['age'][101:,1]=np.arange(d.TICKS-101,dtype=np.int32)
        b['episode'][101:,1]=1
        b['direction'][20,64]=2
        q=d.compare_traces(a,b)
        self.assertEqual(q['lost_nominal_lanes'],[d.online_identity()[0][1]])
        self.assertEqual(len(q['matched_first_events']),1)
        self.assertEqual(len(q['discordant_first_events']),1)
        self.assertFalse(q['native_provenance_verified'])
        self.assertFalse(q['training_authorized'])

    def test_mutations(self):
        x=trace();x['episode'][10,0]=4
        with self.assertRaisesRegex(ValueError,'TRACE_CHRONOLOGY'):d.read_trace(x)
        x=trace();x['repeat'][20,64]=True
        with self.assertRaisesRegex(ValueError,'TRACE_EVENT'):d.read_trace(x)
        x=trace();x['close_reason'][302,0]=0
        with self.assertRaisesRegex(ValueError,'TRACE_COMPLETION'):d.read_trace(x)
        x=trace();x['event']=x['event'][:-1]
        with self.assertRaisesRegex(ValueError,'TRACE_SHAPE'):d.read_trace(x)

    def test_persist_readback(self):
        a=trace();b=trace()
        with TemporaryDirectory() as root:
            p=Path(root)/'r6b4_trace.npz'
            pin,summary=d.persist_pair(p,a,b)
            self.assertEqual(summary,d.read_pair_file(p,pin))
            self.assertEqual(summary['physical_transitions'],155648)
            with self.assertRaisesRegex(ValueError,'TRACE_SHA'):d.read_pair_file(p,'0'*64)
            with self.assertRaisesRegex(ValueError,'TRACE_PATH'):d.persist_pair(p,a,b)

if __name__=='__main__':unittest.main()
