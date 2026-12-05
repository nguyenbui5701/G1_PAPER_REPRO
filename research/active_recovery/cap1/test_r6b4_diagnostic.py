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
    x['actor_motion'][:]=x['motion']
    x['assign_motion'][:]=x['motion']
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
    def test_lc_replay_failure_capture(self):
        a=dict(f=np.array([1.,0.,np.nan],np.float32),i=np.array([0,1],np.int32))
        b=dict(f=np.array([1.,-0.,np.nan],np.float32),i=np.array([0,2],np.int32))
        got=d.lc_replay_diff(a,b)
        self.assertEqual(set(got),{'f','i'})
        self.assertEqual(got['f']['elements'],2)
        self.assertEqual(got['f']['first_index'],[1])
        self.assertEqual(got['f']['nonfinite'],1)
        self.assertEqual(got['i']['first_index'],[1])
        self.assertEqual(d.lc_replay_diff({'x':np.ones(1,np.float32)},{'x':np.ones(1,np.float32)}),{})
        self.assertEqual(d.lc_replay_diff({'x':np.ones(1,np.int32)},{'x':np.ones(1,np.int64)})['x']['observed_dtype'],'int64')
        with TemporaryDirectory() as root:
            p=Path(root)/'fail.npz'
            kwargs=dict(tick=1,arm=0,old={'a':a['i']},w={'a':a['f']},source={'a':b['i']},expected=a,observed=b)
            result=d.capture_lc_failure(p,**kwargs)
            self.assertEqual(result['bundle_sha256'],d.file_digest(p))
            self.assertEqual((result['tick'],result['arm']),(1,0))
            with np.load(p,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['observed__i'],b['i'])
                self.assertEqual(len(z.files),7)
            with self.assertRaises(FileExistsError):d.capture_lc_failure(p,**kwargs)

    def test_lc_variant_summary_and_r2_scope(self):
        actual=dict(f=np.array([1.,0.],np.float32),bad=np.zeros(2,np.int32),
            __reward=np.ones(2,np.float32),__bad_positive=np.zeros(2,np.bool_))
        eager=dict(actual,f=np.array([1.,-0.],np.float32))
        got=d.lc_variant_summary(actual,actual,eager)
        self.assertEqual(got['native_difference'],{})
        self.assertEqual(got['eager_difference']['f']['first_index'],[1])
        self.assertFalse(got['acceptance_authorized'])
        bad=dict(actual,bad=np.ones(2,np.int32))
        got=d.lc_variant_summary(bad,actual,eager)
        self.assertEqual(got['replay_bad_nonzero'],2)
        self.assertIn('bad',got['native_difference'])
        auth=d.marker_payload('a'*40,'b'*64)
        self.assertEqual(auth['id'],'H4IARL_CAP1_R6B4_R2_GO')
        self.assertTrue(auth['output'].endswith('_r6b4_r2'))
        self.assertEqual(auth['scope']['native_steps'],155648)
        self.assertEqual(auth['scope']['lc_failure_max_bytes'],4*1024**2)
        self.assertFalse(auth['training_authorized'])

    def test_lc_primary_strict(self):
        a=dict(f=np.array([1.,0.],np.float32),bad=np.zeros(2,np.int32),
               __reward=np.ones(2,np.float32),__bad_positive=np.zeros(2,np.bool_))
        self.assertEqual(d.lc_primary_diff(a,a),{})
        for b,key in ((dict(a,f=np.array([1.,-0.],np.float32)),'f'),
                      (dict(a,f=np.nextafter(a['f'],np.float32(2))),'f'),
                      (dict(a,f=a['f'].astype(np.float64)),'f'),
                      (dict(a,f=np.array([1.,np.nan],np.float32)),'f'),
                      (dict(a,__reward=np.zeros(2,np.float32)),'__reward'),
                      (dict(a,bad=np.array([1,0],np.int32)),'bad'),
                      (dict(a,__bad_positive=np.array([True,False])),'__bad_positive')):
            self.assertIn(key,d.lc_primary_diff(a,b))
        bad=dict(a,bad=np.ones(2,np.int32))
        self.assertIn('__native_bad_nonzero',d.lc_primary_diff(bad,bad))
        negative=dict(a,bad=-np.ones(2,np.int32))
        self.assertIn('__expected_bad_nonzero',d.lc_primary_diff(negative,negative))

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

    def test_early_unsafe_is_not_censored(self):
        x=trace()
        x['terminal'][301,0]=True
        x['boundary'][302,0]=True
        x['age'][302:,0]=np.arange(d.TICKS-302,dtype=np.int32)
        x['episode'][302:,0]=1
        x['nominal'][302:,0]=True
        x['eligible'][302:,0]=False
        x['attain'][302,0]=0;x['close_reason'][302,0]=0
        got=d.read_trace(x)['lanes'][0]
        self.assertEqual(got['first_status'],'UNSAFE')
        self.assertEqual(got['events'][0]['h10'],'UNSAFE')
        self.assertFalse(got['events'][0]['full_h10'])
        self.assertTrue(got['events'][0]['other_unsafe_h10'])

    def test_raw_endpoint_and_math_mutations(self):
        record=raw_layout()
        q,s,ranges,c=d.read_layout(record)
        self.assertLessEqual(d.transport_target_bound((q,s,*ranges['ctrl']),c),.01001)
        tr=trace();row=raw_row()
        good=d.raw_row_metrics(row,tr,0,(q,s,ranges,c),1)
        self.assertEqual(good['live'],d.N)
        self.assertEqual(good['requested_excess_rows'],0)
        self.assertLess(good['action_residual'],1e-6)
        self.assertLess(good['logprob_residual'],1e-5)
        self.assertEqual(good['tracking_residual'],0.)
        offsets={k:sum(w for _,w in d.RAW_FIELDS[:i]) for i,(k,_) in enumerate(d.RAW_FIELDS)}
        z=row.copy();z[0,offsets['ctrl']]=.2
        with self.assertRaisesRegex(ValueError,'RAW_CTRL_VALUE'):
            d.raw_row_metrics(z,tr,0,(q,s,ranges,c),1)
        z=row.copy();z[0,offsets['force']]=3
        with self.assertRaisesRegex(ValueError,'RAW_FLAG_force'):
            d.raw_row_metrics(z,tr,0,(q,s,ranges,c),1)
        tr['terminal'][0,0]=True
        with self.assertRaisesRegex(ValueError,'RAW_TERMINAL_PLACEHOLDER_force'):
            d.raw_row_metrics(z,tr,0,(q,s,ranges,c),1)
        record['calibration_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'RAW_CALIBRATION'):d.read_layout(record)

    def test_bootstrap_and_held_marker(self):
        from . import production as p
        import inspect
        src=inspect.getsource(p.r5f_run)
        projected=d.project_bootstrap(src)
        self.assertIn('ids=r6b4_online_identity()[0]',projected)
        self.assertNotIn('r5g2_scan.run(',projected)
        self.assertEqual(d.held_bootstrap().__name__,'r6b4_bootstrap')
        with self.assertRaisesRegex(ValueError,'BOOTSTRAP_ANCHOR'):
            d.project_bootstrap(src.replace('def r5f_run','def unexpected'))
        auth=d.marker_payload('a'*40,'b'*64)
        self.assertEqual(auth['numeric']['sha256'],d.numeric_digest(.02))
        self.assertEqual(auth['scope']['native_steps'],155648)
        self.assertFalse(auth['training_authorized'])
        with self.assertRaisesRegex(ValueError,'PROPOSED_BAND'):d.numeric_digest(.03)
        with self.assertRaisesRegex(ValueError,'ROOT_PIN'):
            d.release_marker(b'not the pinned root',b'','a'*40,'b'*64)

    def test_full_raw_readback_and_nonpromotion(self):
        from .qualification_admission import write_once
        a=trace();b=trace()
        with TemporaryDirectory() as root:
            root=Path(root)
            pin,report=d.persist_pair(root/'r6b4_trace.npz',a,b)
            raw=root/'r6b4_raw.npy'
            buf=d.reserve_raw(raw)
            # Synthetic exact-width fixture, no native claim.
            row=raw_row()
            for arm in (0,1):
                for tick in range(d.TICKS):buf[arm,tick]=row
            buf.flush();del buf
            manifest=dict(raw_sha256=d.file_digest(raw),trace_sha256=pin,
                attempt_sha256='a'*64,release_head='b'*40,numeric_sha256=d.numeric_digest(.02),
                layout=raw_layout())
            m=write_once(root/'r6b4_raw_manifest.json',manifest)
            got=d.read_raw_bundle(root,m,'a'*64,'b'*40)
            self.assertTrue(got['native_live_flags_recomputed'])
            self.assertEqual([q['live'] for q in got['arms']],[d.N*d.TICKS]*2)
            self.assertFalse(got['full_actor_replay_verified'])
            self.assertFalse(got['training_authorized'])
            self.assertEqual(d.diagnostic_decision(report,got,.02)['status'],'DIAGNOSTIC_INCONCLUSIVE')
            with self.assertRaisesRegex(ValueError,'RAW_LINEAGE'):
                d.read_raw_bundle(root,m,'c'*64,'b'*40)
            with self.assertRaisesRegex(ValueError,'RAW_PATH'):d.reserve_raw(raw)
            with raw.open('r+b') as f:f.seek(-1,2);f.write(b'\\x01')
            with self.assertRaisesRegex(ValueError,'RAW_FILE'):
                d.read_raw_bundle(root,m,'a'*64,'b'*40)


def raw_layout():
    from .feasible_distribution import calibrate
    q=np.zeros(29,np.float32);s=np.array(.5,np.float32)
    bounds=np.tile(np.array([-2,2],np.float32),(29,1));bounds[[5,11]]=[-.25,.25]
    limited=np.ones(29,np.int32)
    cal=calibrate(q,s,bounds,limited,band=.02)
    record=dict(pose=q.tolist(),scale=float(s),ctrlrange=bounds.tolist(),
        ctrllimited=limited.tolist(),band=.02,calibration_sha256=cal.digest)
    for k in ('force','joint'):
        record[k+'range']=np.tile(np.array([-2,2],np.float32),(29,1)).tolist()
        record[k+'limited']=limited.tolist()
    return record


def raw_row():
    fields={k:np.zeros((d.N,) if k in ('logprob','reward') else (d.N,w),np.float32)
        for k,w in d.RAW_FIELDS}
    _,lp=d.independent_policy_math(fields['logits'],fields['latent'])
    fields['logprob']=lp.astype(np.float32)
    return d.pack_raw(fields)


if __name__=='__main__':unittest.main()
