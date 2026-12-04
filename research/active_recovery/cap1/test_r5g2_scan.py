import unittest
from . import r5g2_scan as s


class R5G2ScanTests(unittest.TestCase):
    def test_unpinned_generated_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'SCAN_SOURCE_PIN'):
            s.project_scan('def train(): pass')

    def test_unbound_closure_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'UNBOUND'):
            s.bind('def f():\n    return missing()\n',{},'f')
        self.assertEqual(s.bind('def f():\n    return x+1\n',{'x':2},'f')(),3)

    def test_zero_update_scope(self):
        self.assertEqual(s.SCOPE['optimizer_updates'],0)
        self.assertEqual(s.SCOPE['native_steps'],8192*32)

    def test_precheck_cut_required(self):
        with self.assertRaisesRegex(RuntimeError,'PRECHECK_CUT'):
            s.project_precheck('def stage(): pass')


class OnlineCaptureRegression(unittest.TestCase):
    def fixture(self):
        import numpy as np
        from types import SimpleNamespace
        shape=(8192,32)
        zero=lambda:np.zeros(shape,np.int32)
        flags=('h4_boundary','m463_event','m463_repeat','h4_source_terminal',
            'r12_timeout','h4_changed','h4_refresh','h4_command_mismatch','m463_no_push',
            'truncation','r12_terminal','h4_motion','h4_actor_motion','r12_joint_excess',
            'r12_ctrl_excess','r12_force_excess','r12_foot_foot')
        x={k:zero() for k in flags}
        x['h4_age']=np.broadcast_to(np.arange(32,dtype=np.int32),shape)
        x['h4_boundary'][:,0]=1;x['m463_event'][:,12]=1
        kind=zero();kind[:,12:]=1
        age=zero();age[:,12:]=np.arange(20,dtype=np.int32)
        o={k:zero() for k in ('eligible','attain','close_reason','step_trace')}
        o['eligible'][:,13:]=1
        mask=np.ones(shape,bool);mask[:,0]=mask[:,12]=False
        obs=np.zeros((8192,1,103),np.float32);obs[:,0,0]=np.arange(8192)
        obs=np.broadcast_to(obs,shape+(103,))
        action=np.broadcast_to(np.float32(.25),shape+(29,))
        raw=np.broadcast_to(np.float32(.125),shape+(29,))
        data=SimpleNamespace(observation={'state':obs},action=action,
            next_observation={'state':obs},discount=np.ones(shape,np.float32),
            extras={'state_extras':x,'policy_extras':{'raw_action':raw}})
        before=SimpleNamespace(info={'cap1_episode':np.full(8192,-1,np.int32)})
        return data,(o,{'event_kind':kind,'event_age':age},{}),before,mask

    def test_actual_online_metadata_contract(self):
        import numpy as np
        from . import experience as e
        from .core import lane_plan
        data,derived,before,mask=self.fixture()
        plan=lane_plan()
        missing=np.asarray([i for i in plan['online'] if i not in set(plan['dense'])],np.int32)
        payload,ok=e.collect_online(np,data,derived,before,np.int32(0),mask)
        self.assertEqual(np.shape(ok),())
        self.assertTrue(ok)
        self.assertEqual(payload['online_missing_raw'].shape,(118,32,235))
        self.assertEqual(payload['online_missing_meta'].shape,(118,32,12))
        self.assertEqual(payload['online_raw_action'].shape,(128,32,29))
        self.assertEqual(payload['online_source_flags'].shape,(128,32,10))
        np.testing.assert_array_equal(payload['online_missing_meta'][:,0,0],missing)
        np.testing.assert_array_equal(payload['online_missing_raw'][:,0,0],missing)
        self.assertTrue(np.all(payload['online_raw_action']==np.float32(.125)))
        self.assertTrue(np.all(payload['online_source_flags'][:,12,1]==1))
        data.extras['state_extras']['m463_repeat'][missing[0],13]=2
        _,bad=e.collect_online(np,data,derived,before,np.int32(0),mask)
        self.assertEqual(np.shape(bad),())
        self.assertFalse(bad)

    def test_full_diagnostic_raw_roundtrip(self):
        import numpy as np
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from . import experience as e
        from .core import lane_plan
        data,derived,before,mask=self.fixture()
        seen,payload,ok=e.collect(np,data,derived,before,np.int32(0),mask,np.zeros((2048,2),bool))
        online,online_ok=e.collect_online(np,data,derived,before,np.int32(0),mask)
        self.assertTrue(ok and online_ok)
        payload.update(online)
        ids=np.asarray(lane_plan()['online'],np.int32)
        flags=online['online_source_flags']
        planes=[flags[...,0]==1,np.ones((128,32),bool)]
        planes.extend(flags[...,i]==0 for i in range(1,9))
        planes.append(mask[ids])
        bits=np.stack([np.sum(p.astype(np.uint32)*np.left_shift(np.uint32(1),np.arange(32,dtype=np.uint32)),axis=1,dtype=np.uint32) for p in planes]).view(np.int32)
        with TemporaryDirectory() as directory:
            out=Path(directory)
            desc=dict(status='DIAGNOSTIC_RAW_DESCRIPTOR',training_authorized=False,
                production_committed_rollouts=0,optimizer_updates=0,native_steps=262144,
                generated_sha256=s.GENERATED_SHA,online_bits=bits.tolist(),valid_rows=int(mask[ids].sum()))
            raw=s.json.dumps(desc,sort_keys=True).encode()
            (out/'diagnostic_raw_descriptor.json').write_bytes(raw)
            pin=s.sha(raw)
            result=s._diagnostic_row(payload,seen,bits,out,pin)
            self.assertEqual(result['online_rows'],4096)
            self.assertEqual(result['valid_rows'],3840)
            self.assertEqual(result['production_committed_rollouts'],0)
            self.assertEqual(result,s.read_diagnostic(out,pin))
            with self.assertRaisesRegex(RuntimeError,'DESCRIPTOR_PIN'):
                s.read_diagnostic(out,'0'*64)


class PrecheckEvidenceTests(unittest.TestCase):
    def test_independent_predicate_counts(self):
        import numpy as np
        from .r5g2_scan import predicate_projection,bind
        raw="""def f(x):
    def nested(y):return y>0
    ok=np.asarray(True)
    ok=ok&nested(x)&(x<3)
    return ok
"""
        f=bind(predicate_projection(raw,'f','ok'),{'np':np,'jnp':np},'f')
        value,counts=f(np.asarray([-1,1,4]))
        np.testing.assert_array_equal(value,[False,True,False])
        self.assertEqual(list(counts.values()),[0,1,1])

    def test_bad_predicate_counts(self):
        import numpy as np
        from .r5g2_scan import predicate_projection,bind
        raw="""def f(x):
    bad=(x<0)|(x>3)
    return bad
"""
        f=bind(predicate_projection(raw,'f','bad',True),{'jnp':np},'f')
        value,counts=f(np.asarray([-1,1,4]))
        np.testing.assert_array_equal(value,[True,False,True])
        self.assertEqual(list(counts.values()),[1,1])
