import copy
import unittest
import numpy as np
try:
    from . import scphc_r4_learning as l
except ImportError:
    import scphc_r4_learning as l


def fixture():
    x = {k: np.zeros(4, np.int32) for k in ('ext_pre_profile', 'ext_pre_motion', 'r4_variant', 'sc3_pre_level',
         'ext_pre_age', 'ext_post_count', 'ext_post_last', 'sc3_pre_outcome', 'ext_row_executed',
         'iarl_post_valid', 'ptr_coherent', 'r12_terminal', 'r12_timeout', 'h4_changed', 'h4_refresh',
         'ext_row_outcome', 'iarl_safe', 'r12_ctrl_excess', 'r12_joint_excess', 'r12_force_excess', 'r12_foot_foot')}
    x.update(ext_pre_profile=np.array([2, 2, 3, 3], np.int32), ext_pre_motion=np.array([5, 5, 7, 7], np.int32),
             r4_variant=np.array([0, 12, 0, 14], np.int32), ext_pre_age=np.array([190, 191, 400, 400], np.int32),
             ext_post_count=np.array([0, 0, 2, 2], np.int32), ext_post_last=np.array([0, 0, 309, 309], np.int32),
             iarl_post_valid=np.ones(4, np.int32), ptr_coherent=np.ones(4, np.int32), iarl_safe=np.array([1, 0, 1, 1], np.int32),
             r12_ctrl_excess=np.array([0, 1, 0, 0], np.int32), iarl_post_sample=np.ones((4, 20), np.float32),
             ptr_tilt=np.zeros(4, np.float32), iarl_track_l=np.array([1, .2, .2, 1], np.float32),
             iarl_track_a=np.array([.75, .2, .75, .75], np.float32), r12_terminal=np.array([0, 0, 0, 1], np.int32))
    return x


def reduce(x, accepted=True):
    return l.reduce_ticks(np, x, load=.05, track_l=.85, track_a=.52, accepted=np.asarray(accepted))


class LearningTests(unittest.TestCase):
    def test_phase_overlap(self):
        z, bad = reduce(fixture()); self.assertFalse(bad); l.read_ticks(np, z, 4)
        self.assertEqual(int(z[0, 0, 1, 3]), 1)
        self.assertEqual(z[1, 0, 1, [1, 6, 12, 13]].tolist(), [1, 1, 1, 1])
        self.assertEqual(z[2, 0, 2, [3, 4, 5]].tolist(), [0, 1, 0])
        self.assertEqual(z[3, 0, 2, :2].tolist(), [1, 0])
    def test_reject(self):
        z, bad = reduce(fixture(), False); self.assertFalse(bad); self.assertFalse(z.any())
        x = fixture(); x['r4_variant'][1] = 14
        z, bad = reduce(x); self.assertTrue(bad); self.assertFalse(z.any())
    def test_host_mutation(self):
        z, _ = reduce(fixture()); z[0, 0, 1, 6] = 1
        with self.assertRaises(ValueError): l.read_ticks(np, z, 4)
    def test_physical(self):
        x = fixture(); x['q4_request'] = np.zeros((4, 29), np.float32); x['q4_ctrl'] = x['q4_request'].copy()
        x['q4_request'][0, 5] = -.5; x['q4_request'][0, 11] = .75
        rng = np.tile([-.25, .25], (29, 1)); limited = np.ones(29, np.int32)
        result = l.physical_rows(np, x, rng, limited)[0, 0]
        self.assertEqual(result['request']['any_excess'], 1)
        self.assertEqual(result['request']['low_max'][5], .25)
        self.assertEqual(result['request']['high_max'][11], .5)
        self.assertEqual(result['stored']['any_excess'], 0)
        x['q4_ctrl'][0, 0] = np.nan
        with self.assertRaises(ValueError): l.physical_rows(np, x, rng, limited)
    def test_chain(self):
        z, _ = reduce(fixture()); host = dict(index=1, source='TRAIN', committed=True, guarded=True, previous_sha256=None)
        host['sha256'] = l.receipt_sha(host); row = l.learning_receipt(np, z, host, [])
        self.assertEqual(l.read_learning_prefix(np, [row], [host])['receipt_count'], 1)
        altered = copy.deepcopy(row); altered['ticks'][0][0][0][0] += 1
        with self.assertRaises(ValueError): l.read_learning_prefix(np, [altered], [host])
    def test_jit(self):
        import jax, jax.numpy as jnp
        x = fixture(); want, _ = reduce(x)
        fn = jax.jit(lambda data: l.reduce_ticks(jnp, data, load=.05, track_l=.85, track_a=.52, accepted=jnp.asarray(True)))
        got, bad = fn({k: jnp.asarray(v) for k, v in x.items()})
        self.assertFalse(bool(bad)); np.testing.assert_array_equal(got, want)

    def test_held_publish(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        z, _ = reduce(fixture())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'report.json'; report = {'r4_records': []}
            class Controller:
                failed = False
                def __init__(self): self.rows = []
                def publish(self, row):
                    report['r4_records'].append(row); path.write_text(json.dumps(report)); return row['sha256']
                def commit(self, training, state, epoch, chunk, metrics, all_packed, carry, payload):
                    assert 'learning_ticks' not in payload
                    row = dict(index=len(self.rows)+1, source='TRAIN', committed=True, guarded=True,
                               previous_sha256=self.rows[-1]['sha256'] if self.rows else None)
                    row['sha256'] = l.receipt_sha(row); self.publish(row); self.rows.append(row)
            ctl = Controller(); noop = lambda *a: None
            cb = dict(r4_prepare_fn=noop, r4_collect_fn=noop, r4_reduce_fn=noop, r4_commit_fn=ctl.commit, ext_epoch_fn=noop)
            wrapped = l.attach_held_learning_callbacks(np, SimpleNamespace(device_get=lambda x:x), ctl, cb, report, path,
                                                       xp=np, load=.05, track_l=.85, track_a=.52)
            wrapped['r4_commit_fn'](None, None, 1, 1, {}, {}, {}, {'learning_ticks':z})
            self.assertEqual(l.read_learning_prefix(np, report['r4_learning_records'], report['r4_records'])['receipt_count'], 1)
            self.assertEqual(json.loads(path.read_bytes()), report)
            with self.assertRaises(ValueError): wrapped['r4_commit_fn'](None, None, 1, 2, {}, {}, {}, {})
            self.assertTrue(ctl.failed)

    def test_epoch_summary(self):
        z, _ = reduce(fixture()); rows = []; host = []
        keys = ('iarl_eligible', 'iarl_unsafe_eligible', 'iarl_net', 'iarl_completion_credit')
        keys += tuple('iarl_' + c + '_marginal_sum' for c in ('stability', 'placement', 'transfer', 'priority', 'completion'))
        for j in range(1, 5):
            counts = np.zeros((2, 24, 6, 2, 2, 2, 9), np.int32); counts[0, 5, 1, 0, 0, 1, 3] = 1
            cal = np.zeros((48, 2), np.int32); cal[10] = (3, 2)
            row = dict(index=j, source='TRAIN', committed=True, guarded=True,
                       previous_sha256=host[-1]['sha256'] if host else None,
                       payload=dict(identity_counts=counts.tolist(), original_sc3_cal=cal.tolist(), variant_sc3_cal=np.zeros_like(cal).tolist()),
                       legacy=dict(iarl={k: 1 for k in keys}))
            row['sha256'] = l.receipt_sha(row); rows.append(l.learning_receipt(np, z, row, rows)); host.append(row)
        result = l.epoch_summary(np, rows, host, 1)
        self.assertEqual(result['groups'][0]['strict_by_level'][1], 4)
        self.assertEqual(result['groups'][0]['pre_cal_end_observed'], 12)
        self.assertEqual(result['groups'][0]['pre_cal_strict'], 8)
        self.assertEqual(result['groups'][1]['strict_by_level'], [0]*6)
        self.assertIsNone(result['mastery'])



def native_fixture():
    x = fixture()
    x.update({k: np.zeros((4,) + tail, np.float32) for k, tail in l.NATIVE.items()})
    x['q4_request'][1, 5] = -.5; x['q4_request'][1, 11] = .75
    x['q4_ctrl'] = x['q4_request'].copy()
    x['q4_velocity'][:, 1] = [.2, .1, -.2, -.2]
    x['q4_joint'][1, 5] = -.7; x['q4_demand'][1, 6] = 15.; x['q4_applied'][1, 6] = 8.
    x['ptr_pre_native_0'] = np.array([0, 0, 0, .15], np.float32)
    x['ptr_pre_native_1'] = np.array([.35, .175, -.35, -.275], np.float32)
    x['ptr_pre_native_2'] = np.zeros(4, np.float32)
    rng = np.tile(np.array([-.25, .25], np.float32), (29, 1)); limited = np.ones(29, bool)
    return x, rng, limited


class NativeLearningTests(unittest.TestCase):
    def test_native_reducer_and_denom(self):
        x, rng, limited = native_fixture(); t, _ = reduce(x)
        (c, s), bad = l.reduce_physical(np, x, rng, limited, accepted=np.asarray(True))
        self.assertFalse(bad); l.read_physical(np, c, s, t, 4)
        self.assertEqual(c[1, 0, 0, 0], 1); self.assertEqual(c[1, 0, 0, 6], 1)
        self.assertEqual(c[1, 0, 0, 41], 1); self.assertAlmostEqual(s[1, 0, 0, 5], .25)
        self.assertAlmostEqual(s[1, 0, 0, 40], .5)
        self.assertEqual(c[2, 0, 2, -1], 1); self.assertEqual(c[3, 0, 2, -1], 0)
        self.assertAlmostEqual(s[2, 0, 2, 280], -.2)
        self.assertAlmostEqual(s[1, 0, 0, 116+5], .7)
        self.assertEqual(s[1, 0, 0, 116+58+6], 15.)
        self.assertEqual(s[1, 0, 0, 116+58+35+6], 8.)
        c2 = c.copy(); c2[1, 0, 1, 0] = 0
        with self.assertRaises(ValueError): l.read_physical(np, c2, s, t, 4)
    def test_native_reject_and_jit(self):
        import jax, jax.numpy as jnp
        x, rng, limited = native_fixture(); want, _ = l.reduce_physical(np, x, rng, limited, accepted=np.asarray(True))
        fn = jax.jit(lambda data, ok: l.reduce_physical(jnp, data, jnp.asarray(rng), jnp.asarray(limited), accepted=ok))
        data = {k:jnp.asarray(v) for k,v in x.items()}; got, bad = fn(data, jnp.asarray(True))
        self.assertFalse(bool(bad)); np.testing.assert_array_equal(got[0], want[0]); np.testing.assert_allclose(got[1], want[1], rtol=1e-6, atol=1e-7)
        got, bad = fn(data, jnp.asarray(False)); self.assertFalse(any(np.asarray(z).any() for z in got))
        x['q4_ctrl'][1, 5] = 0.; got, bad = l.reduce_physical(np, x, rng, limited, accepted=np.asarray(True))
        self.assertTrue(bad); self.assertFalse(any(z.any() for z in got))
        x, rng, limited = native_fixture(); x['q4_velocity'][3, 0] = np.nan
        got, bad = l.reduce_physical(np, x, rng, limited, accepted=np.asarray(True)); self.assertTrue(bad)
    def test_native_receipts_and_model_chain(self):
        x, rng, limited = native_fixture(); t, _ = reduce(x); physical, _ = l.reduce_physical(np, x, rng, limited, accepted=np.asarray(True))
        host = dict(index=1, source='TRAIN', committed=True, guarded=True, previous_sha256=None); host['sha256'] = l.receipt_sha(host)
        row = l.learning_receipt(np, t, host, [], physical=physical, model=(rng, limited))
        self.assertEqual(l.read_learning_prefix(np, [row], [host], native=True)['receipt_count'], 1)
        old = l.learning_receipt(np, t, host, [])
        with self.assertRaises(ValueError): l.read_learning_prefix(np, [old], [host], native=True)
        forged = copy.deepcopy(row); forged['physical_counts'][1][0][1][0] = 0; forged['sha256'] = l.receipt_sha(forged)
        with self.assertRaises(ValueError): l.read_learning_prefix(np, [forged], [host], native=True)
        host2 = dict(host, index=2, previous_sha256=host['sha256']); host2['sha256'] = l.receipt_sha(host2)
        rng2 = rng.copy(); rng2[0, 0] = -.5
        with self.assertRaises(ValueError): l.learning_receipt(np, t, host2, [row], physical=physical, model=(rng2, limited))
    def test_failed_publish_no_orphan(self):
        from types import SimpleNamespace
        from pathlib import Path
        import tempfile
        t, _ = reduce(fixture())
        with tempfile.TemporaryDirectory() as d:
            report = {'r4_records': []}
            class Controller:
                failed = False
                rows = []
                def publish(self, host): raise OSError('simulated persist failure')
                def commit(self, *args):
                    host = dict(index=1, source='TRAIN', committed=True, guarded=True, previous_sha256=None)
                    host['sha256'] = l.receipt_sha(host); self.publish(host)
            ctl = Controller(); noop = lambda *a: None
            cb = dict(r4_prepare_fn=noop, r4_collect_fn=noop, r4_reduce_fn=noop, r4_commit_fn=ctl.commit, ext_epoch_fn=noop)
            wrapped = l.attach_held_learning_callbacks(np, SimpleNamespace(device_get=lambda x:x), ctl, cb, report, Path(d)/'report.json', xp=np, load=.05, track_l=.85, track_a=.52)
            with self.assertRaises(OSError): wrapped['r4_commit_fn'](None,None,1,1,{},{},{},{'learning_ticks':t})
            self.assertTrue(ctl.failed); self.assertEqual(report['r4_learning_records'], []); self.assertEqual(report['r4_records'], [])
            self.assertEqual(report['r4_learning_failed_publish']['index'], 1)


    def test_held_generated_guard_order(self):
        # Exact source anchors, not the installed target generator.
        src = '''def train():
    raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')
    def training_step():
        r12_bad=jnp.broadcast_to(r4_collect_bad,data.discount.shape)
        r12_valid=~jnp.any(r12_bad)
        for leaf in jax.tree_util.tree_leaves((data,training_state,state)):
            r12_valid=r12_valid & jnp.all(jnp.isfinite(leaf))
        r12_valid=jax.lax.pmin(r12_valid.astype(jnp.int32),axis)==1
        def r12_update(_):
            norm=running_statistics.update(training_state.normalizer_params,data.observation)
        opt,par,norm,metrics=jax.lax.cond(r12_valid,r12_update,r12_reject,None)
        for leaf in jax.tree_util.tree_leaves((data,new_training_state,state,metrics)):
            pass
        r4_ok=r12_valid&(metrics['h4x_finite']==1)
        metrics.update({'r4_'+k:jnp.where(r4_ok,z,jnp.zeros_like(z)) for k,z in r4_payload.items()})
        return atomic_batch_carry(jax,jnp,r4_ok,r4_old,r4_new),metrics
    def h4_chunk():
        for k,v in metrics.items():
            if k.startswith(('r12_','ptr_','iarl_','hard30_','ext_cell_','sc3_','r4_')):
                reduced[k] = jnp.sum(v,axis=0)
        metrics['r12_chunk_failed'] = failed
    r4_payload={k[3:]:metrics.pop(k)[0] for k in tuple(metrics) if k.startswith('r4_')}
    r4_commit_fn(carry[0],carry[1],ext_epoch_index,idx+1,metrics,sc3_payload,r4_state,r4_payload)
'''
        self.assertTrue(l.held_generated_audit(src))
        for mutant in (src.replace("jnp.sum(v,axis=0)", "jnp.mean(v,axis=0)"),
                       src.replace("raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')", 'pass'),
                       src.replace('r12_valid=~jnp.any(r12_bad)', 'r12_valid=True'),
                       src.replace("jnp.where(r4_ok,z,jnp.zeros_like(z))", 'z')):
            with self.assertRaises(ValueError): l.held_generated_audit(mutant)


class CompleteWindowTests(unittest.TestCase):
    def make(self, start, first, last, *, phase=1, vy=-.2):
        x,_,_=native_fixture(); shape=(1,32)
        y={k:np.zeros(shape+v.shape[1:],v.dtype) for k,v in x.items()}
        y['sc3_post_outcome']=np.zeros(shape,np.int32)
        for tick in range(first,last+1):
            j=tick-start; age=tick-40; k=age-300-91
            for name,value in dict(ext_pre_profile=3,ext_pre_motion=7,r4_variant=14,sc3_pre_level=1,
                                   ext_pre_age=age,ext_post_count=2,ext_post_last=300,iarl_post_valid=1,
                                   ptr_coherent=1,iarl_safe=1,ptr_pre_native_0=.15,ptr_pre_native_1=-.275,
                                   iarl_track_l=1,iarl_track_a=.75,sc3_post_outcome=int(k==9)).items(): y[name][0,j]=value
            y['iarl_post_sample'][0,j,:2]=1; y['q4_velocity'][0,j,1]=vy
        return y

    def test_cross_chunk_window_and_direction(self):
        # assignment40, last push age300 => absolute recovery tail431..440,
        # use a chunk edge at 480 in a second scenario with assignment89.
        a=self.make(416,431,440); a['ext_pre_age'][0,15:25]-=0
        (r,v),bad=l.reduce_windows(np,a,np.asarray(416,np.int32),load=.05,track_l=.85,track_a=.52,accepted=np.asarray(True))
        self.assertFalse(bad)
        t,_=reduce(a);rr=np.zeros((8192,2,10,l.WINDOW_COLS),np.int32);vv=np.zeros(rr.shape[:-1],np.float32);rr[:1]=r;vv[:1]=v
        rows=l.window_sparse(np,rr,vv,3,t);self.assertEqual(len(rows),10)
        self.assertEqual(l.summarize_windows(np,rows)[3,1,1].tolist(),[1,1,1,1,1,1])
        # Move the same chronological window across the 480 boundary, then
        # validate each fragment against its own independently derived counts.
        for row in rows: row[3]+=44;row[4]+=44
        left=[row for row in rows if row[3]-1<480];right=[row for row in rows if row[3]-1>=480]
        for chunk,part in ((3,left),(4,right)):
            z=np.zeros(l.SHAPE,np.int64);z[3,1,2,:2]=len(part);z[3,1,2,3:6]=len(part)
            l.validate_window_records(np,part,chunk,z)
        self.assertEqual(l.summarize_windows(np,left+right)[3,1,1].tolist(),[1,1,1,1,1,1])
        self.assertEqual(l.summarize_windows(np,left)[3,1,1].tolist(),[1,0,0,0,0,0])
        wrong=copy.deepcopy(rows)
        for row in wrong:row[-1]=.2
        self.assertEqual(l.summarize_windows(np,wrong)[3,1,1,5],0)
        forged=copy.deepcopy(rows);forged[-1][8]=3
        with self.assertRaises(ValueError):l.summarize_windows(np,forged)
        forged=copy.deepcopy(rows);forged[-1][5]=3
        with self.assertRaises(ValueError):l.summarize_windows(np,forged)

    def test_window_physical_velocity_binding(self):
        a=self.make(416,431,440); t,_=reduce(a)
        rng=np.tile(np.array([-.25,.25],np.float32),(29,1)); limited=np.ones(29,bool)
        physical,bad=l.reduce_physical(np,a,rng,limited,accepted=np.asarray(True)); self.assertFalse(bad)
        (r,v),bad=l.reduce_windows(np,a,np.asarray(416,np.int32),load=.05,track_l=.85,track_a=.52,accepted=np.asarray(True));self.assertFalse(bad)
        rr=np.zeros((8192,2,10,l.WINDOW_COLS),np.int32); vv=np.zeros(rr.shape[:-1],np.float32); rr[:1]=r;vv[:1]=v
        rows=l.window_sparse(np,rr,vv,3,t,physical=physical)
        changed=copy.deepcopy(rows);changed[0][-1]=float(np.float32(-.3))
        with self.assertRaises(ValueError):l.validate_window_records(np,changed,3,t,physical=physical)
        changed=copy.deepcopy(rows);changed[0][-1]=float(np.float32(.2))
        with self.assertRaises(ValueError):l.validate_window_records(np,changed,3,t,physical=physical)

    def test_window_jit_and_reject(self):
        import jax,jax.numpy as jp
        a=self.make(416,431,440)
        fn=jax.jit(lambda x,ok:l.reduce_windows(jp,x,jp.asarray(416,jp.int32),load=.05,track_l=.85,track_a=.52,accepted=ok))
        (r,v),bad=fn({k:jp.asarray(z) for k,z in a.items()},jp.asarray(True));self.assertFalse(bool(bad));self.assertEqual(int(r[...,0].sum()),10)
        (r,v),bad=fn({k:jp.asarray(z) for k,z in a.items()},jp.asarray(False));self.assertFalse(bool(r.any()));self.assertFalse(bool(v.any()))
        a['ptr_pre_native_1'][0,15]=.275
        (r,v),bad=fn({k:jp.asarray(z) for k,z in a.items()},jp.asarray(True));self.assertTrue(bool(bad));self.assertFalse(bool(r.any()))

    def test_window_epoch_denominators(self):
        host=[];learning=[]
        for j in range(4):
            counts=np.zeros((2,24,6,2,2,2,9),np.int32);events=np.zeros((24,6,3),np.int32)
            if j==0:counts[1,7,1,0,0,1,0]=2;events[7,0,1]=1
            host.append(dict(payload=dict(identity_counts=counts.tolist(),original_events=np.zeros_like(events).reshape(-1).tolist(),variant_events=events.reshape(-1).tolist())))
            learning.append(dict(windows=[]))
        out=l.epoch_window_evidence(np,learning,host)
        self.assertEqual(out['pre_not_observed'][3][1],2);self.assertEqual(out['tail_not_observed'][3],1);self.assertIsNone(out['mastery'])

    def test_controlled_route_held(self):
        import tempfile
        from pathlib import Path
        manifest=dict(status='R4_L1_SOURCE_MANIFEST_HELD',head='a'*40,generator_sha256='b'*64,production_authorized=False,native_verified=False,backward_resource_verified=False)
        prior=b'rules\n'+(l.L1_PREDECESSOR+': {}\n').encode();closed=b'rules\n'
        d=l.controlled_route_draft(manifest,prior,'c'*40,'d'*64,parent_sha256='e'*64,policy_sha256='f'*64)
        opened=closed+(l.L1_MARKER+': ').encode()+l.canonical_bytes(d)+b'\n'
        self.assertTrue(l.root_closure_projection(prior,closed,opened,d));self.assertFalse(d['production_authorized'])
        with self.assertRaises(ValueError):l.root_closure_projection(prior,closed+b'X',opened,d)
        with self.assertRaises(ValueError):l.root_closure_projection(prior,closed,opened,dict(d,production_authorized=True))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(l.controlled_reservation_status(tmp)['available'])
            path=Path(tmp)/l.L1_OUTPUT;path.mkdir(parents=True)
            with self.assertRaises(ValueError):l.controlled_reservation_status(tmp)
        with self.assertRaisesRegex(RuntimeError,'EXECUTION_HELD'):l.controlled_ppo_entry()

    def test_controlled_namespace_projection(self):
        from pathlib import Path
        from types import SimpleNamespace
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();ctx=SimpleNamespace(root=root,environment=None,config=None,callbacks=None,failed=False)
            ns=dict(r4_constructor_context=ctx,ptr_clear_lat_spec=lambda:dict(id='old',output='old',arm='cand'))
            src=dict(ptr_clear_lat_worker="def ptr_clear_lat_worker(a,auth,root,out):\n    raise RuntimeError('SCPHC_R4_MIXED_WORKER_EXECUTION_HELD')\n",
                     ptr_clear_lat_runtime_main="def ptr_clear_lat_runtime_main(argv=None):\n    raise RuntimeError('SCPHC_R4_MIXED_SUPERVISOR_EXECUTION_HELD')\n")
            got,workers=l.bind_controlled_namespace(root,ns,src)
            self.assertIs(got,ns);self.assertEqual(ctx.out,root/l.L1_OUTPUT)
            self.assertEqual(ns['ptr_clear_lat_spec']()['output'],l.L1_OUTPUT)
            self.assertEqual(ns['PTR_CLEAR_LAT_ROLE'],l.L1_ROLE)
            self.assertIs(ctx.authorize,ns['ptr_clear_lat_authorization'])
            for k,args in (('ptr_clear_lat_worker',(None,None,None,None)),('ptr_clear_lat_runtime_main',()),('ptr_clear_lat_authorization',()),('ptr_clear_lat_reservation',())):
                with self.assertRaisesRegex(RuntimeError,'SCPHC_R4_L1_.*HELD'):ns[k](*args)
            mutant=dict(src,ptr_clear_lat_worker=src['ptr_clear_lat_worker'].replace('    raise','    pass\n    raise'))
            with self.assertRaises(ValueError):l.project_controlled_workers(mutant)

if __name__ == '__main__': unittest.main()
