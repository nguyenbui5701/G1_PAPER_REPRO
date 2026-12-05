"""Focused source/NumPy tests; no native, fit, actor inference or SGD."""
import unittest
import numpy as np
from . import r6b5_qualification as q
from .core import lane_plan
from ..lc.held import BITS


def nominal_fixture(n=2):
    ids=q.complement_pool()[:n]
    shape=(2,q.WINDOW,n)
    x={k:np.zeros(shape,np.bool_) for k in
       ('boundary','nominal','event','terminal','truncation','timeout','changed')}
    x.update({k:np.full(shape,5,np.int32) for k in ('motion','actor_motion')})
    x.update({k:np.full(shape,.1,np.float32) for k in ('linear_error','yaw_error')})
    x['boundary'][:,0]=True
    x['nominal'][:]=True
    cmd=np.zeros(shape+(3,),np.float32);cmd[...,1]=.35
    return ids,x,cmd


def score_fixture():
    shape=(32,1024)
    tag=np.zeros(shape,np.int32)
    tag[0,0]=BITS['eligible']|BITS['safe']|BITS['net_pos']
    tag[1,0]=BITS['eligible']
    adv=np.zeros(shape,np.float32);adv[0,0]=1;adv[1,0]=-1
    zero=np.zeros(shape,np.float32)
    p=zero.copy();p[0,0]=.1;p[1,0]=-.1
    c=p.copy();c[0,0]=.2;c[1,0]=-.2
    return dict(tag=tag,raw=adv.copy(),advantage=adv,base_raw=zero.copy(),
                base_advantage=zero.copy(),ratio=np.ones(shape,np.float32),
                behavior=zero.copy(),before=zero.copy(),ppo_after=p,cap_after=c)


class Tests(unittest.TestCase):
    def test_fixed_pool_and_preaction_selection(self):
        pool=q.complement_pool();p=lane_plan()
        self.assertEqual(len(pool),256)
        self.assertEqual(len(set(pool)),256)
        self.assertFalse(set(pool)&set(p['online']))
        self.assertTrue(all(p['split'][i]=='train' for i in pool))
        self.assertFalse(set(pool[:128])&set(p['learning']))
        self.assertTrue(set(pool[128:])<=set(p['learning']))
        m=np.full(256,5,np.int32);a=m.copy();nom=np.zeros(256,bool)
        self.assertEqual(q.choose_nominal(pool,m,a,nom)['status'],'NO_SUPPORT_HOLD')
        nom[[0,2,4,6,8,128,130,132,134,136]]=True;a[0]=1
        got=q.choose_nominal(pool,m,a,nom)
        self.assertEqual(got['ids'],tuple(pool[i] for i in (2,4,6,8,128,130,132,134)))
        self.assertEqual(got['eligible_by_role'],[4,5])
        with self.assertRaises(ValueError):q.choose_nominal(pool[::-1],m,a,nom)
        with self.assertRaises(ValueError):q.choose_nominal(pool,m.astype(float),a,nom)

    def test_nominal_success_and_lost(self):
        ids,x,cmd=nominal_fixture()
        got=q.nominal_complement(ids,x,cmd)
        self.assertEqual(got['status'],'MOTION5_WINDOW_ONLY')
        self.assertEqual(got['metrics']['n'],2)
        self.assertFalse(got['production_release_ready'])
        x['terminal'][1,12,0]=True;x['boundary'][1,13,0]=True
        got=q.nominal_complement(ids,x,cmd)
        self.assertEqual(got['status'],'HOLD_LOST_NOMINAL')
        self.assertEqual(got['lost_ids'],[ids[0]])
        self.assertEqual(got['matched_ids'],[ids[1]])

    def test_nominal_censor_tracking_and_mutations(self):
        ids,x,cmd=nominal_fixture()
        x['changed'][1,200,:]=True
        self.assertEqual(q.nominal_complement(ids,x,cmd)['status'],'INCONCLUSIVE_NO_COMMON_WINDOW')
        ids,x,cmd=nominal_fixture()
        x['linear_error'][1]=.2
        self.assertEqual(q.nominal_complement(ids,x,cmd)['status'],'HOLD_TRACKING')
        ids,x,cmd=nominal_fixture()
        cmd[1,100:,0,1]=.4
        got=q.nominal_complement(ids,x,cmd)
        self.assertEqual(got['lost_full_ids'],[ids[0]])
        x['event'][0,10,0]=True
        with self.assertRaises(ValueError):q.nominal_complement(ids,x,cmd)
        ids,x,cmd=nominal_fixture()
        x['boundary'][0,5,0]=True
        with self.assertRaises(ValueError):q.nominal_complement(ids,x,cmd)
        ids,x,cmd=nominal_fixture();cmd[1,0,0,1]=.4
        with self.assertRaises(ValueError):q.nominal_complement(ids,x,cmd)

    def test_transport_metadata_identity(self):
        pose=np.zeros(29,np.float32);scale=np.asarray(.5,np.float32)
        bounds=np.tile(np.array([-2,2],np.float32),(29,1))
        bounds[5]=[-.2618,.2618]
        limited=np.ones(29,np.int32);layout=(pose,scale,bounds,limited)
        rec=q.transport_record(layout)
        self.assertEqual(q.restore_transport(rec,layout).digest,rec['calibration_sha256'])
        with self.assertRaises(ValueError):q.restore_transport(dict(rec,band=.03),layout)
        with self.assertRaises(ValueError):q.restore_transport(dict(rec,transport_blob='0'*40),layout)
        changed=bounds.copy();changed[5,0]=-.25
        with self.assertRaises(ValueError):q.restore_transport(rec,(pose,scale,changed,limited))

    def test_signed_action_score(self):
        a=score_fixture()
        got=q.action_score(**a,epsilon=.3)
        p=got['groups']['safe_beneficial']['positive']
        n=got['groups']['unsafe']['negative']
        self.assertEqual(p['n'],1);self.assertEqual(n['n'],1)
        self.assertGreater(p['incremental_delta'],0)
        self.assertLess(n['incremental_delta'],0)
        self.assertGreater(n['sign_aligned_delta'],0)
        self.assertFalse(got['learned_recovery'])
        self.assertFalse(got['production_release_ready'])
        self.assertIsNone(got['groups']['unsafe']['positive']['incremental_delta'])
        result=dict(a,ok=np.asarray(True))
        self.assertEqual(q.score_disposable(result,.3),got)
        with self.assertRaises(ValueError):q.score_disposable(dict(result,ok=np.asarray(False)),.3)

    def test_score_rejects_unsafe_positive_credit_and_invalid_ratio(self):
        a=score_fixture();a['tag'][1,0]|=BITS['progress_pos']
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)
        a=score_fixture();a['ratio'][1,0]=2
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)
        a=score_fixture();a['cap_after'][1,0]=np.nan
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)
        a=score_fixture();a['before']=a['before'].T
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)

    def test_exact_and_execution_hold(self):
        self.assertTrue(q.exact(np.zeros(2,np.float32),np.zeros(2,np.float32)))
        self.assertFalse(q.exact(np.zeros(2,np.float32),np.zeros(2,np.float64)))
        self.assertFalse(q.exact(np.array([-0.],np.float32),np.array([0.],np.float32)))
        self.assertFalse(q.exact(np.array([np.nan]),np.array([np.nan])))
        with self.assertRaisesRegex(RuntimeError,'EXECUTION_HOLD'):q.runtime()


    def test_reset_slice_and_dr_axis_mutations(self):
        # Existing pinned G1 import contract: compatibility must precede JAX.
        # Array/tree checks only; no simulator, optimizer or native step.
        import os
        import sys
        from pathlib import Path
        from types import SimpleNamespace
        self.assertEqual(os.environ.get('JAX_PLATFORMS'),'cuda')
        self.assertNotIn('jax',sys.modules)
        compat_dir=Path(__file__).resolve().parents[4]/'G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1'
        compat_file=compat_dir/'nvcc_compat.py'
        self.assertTrue(compat_file.is_file(),str(compat_file))
        sys.path.insert(0,str(compat_dir))
        import nvcc_compat
        self.assertEqual(Path(nvcc_compat.__file__).resolve(),compat_file.resolve())
        print('R6B5_NVCC_COMPAT',nvcc_compat.apply(),flush=True)
        import jax
        import jax.numpy as jp
        self.assertEqual(jax.__version__,'0.4.35')
        self.assertEqual(jax.default_backend(),'gpu')
        self.assertEqual(jax.local_device_count(),1)
        self.assertEqual(jax.process_count(),1)
        print('R6B5_JAX_BACKEND',jax.default_backend(),jax.devices(),flush=True)
        x={'obs':jp.arange(12).reshape(4,3),
           'info':{'first_obs':jp.arange(12).reshape(4,3),'steps':jp.zeros(4)}}
        y=q.take_reset(jax,jp,x,(3,1),4)
        np.testing.assert_array_equal(y['obs'],np.array([[9,10,11],[3,4,5]]))
        np.testing.assert_array_equal(y['info']['first_obs'],y['obs'])
        for ids in ((1,1),(4,),()):
            with self.assertRaises(ValueError):q.take_reset(jax,jp,x,ids,4)
        with self.assertRaises(ValueError):q.take_reset(jax,jp,{'a':jp.ones(2)},(1,),4)
        a=SimpleNamespace(_mjx_model_v={'batched':jp.arange(12).reshape(4,3),
            'static':jp.array([2.,3.])},_in_axes={'batched':0,'static':None})
        b=SimpleNamespace(_mjx_model_v={'batched':a._mjx_model_v['batched'][jp.array([3,1])],
            'static':jp.array([2.,3.])},_in_axes={'batched':0,'static':None})
        self.assertTrue(q.check_selected_dr(jax,jp,a,b,(3,1),4))
        with self.assertRaises(ValueError):q.check_selected_dr(jax,jp,a,b,(1,3),4)
        b._mjx_model_v['static']=jp.array([2.,4.])
        with self.assertRaises(ValueError):q.check_selected_dr(jax,jp,a,b,(3,1),4)
        b._mjx_model_v['static']=jp.array([2.,3.]);b._in_axes['static']=0
        with self.assertRaises(ValueError):q.check_selected_dr(jax,jp,a,b,(3,1),4)

        # Mixed dynamic/static native-shaped pytree, including absent metadata.
        a._mjx_model_v.update(optional=None,label=np.array(['world','robot']),
                             tag=b'fixed',signed=jp.array([-0.,3.]))
        b._mjx_model_v.update(optional=None,label=np.array(['world','robot']),
                             tag=b'fixed',signed=jp.array([-0.,3.]))
        a._in_axes.update(optional=None,label=None,tag=None,signed=None)
        b._in_axes=dict(a._in_axes)
        self.assertTrue(q.check_selected_dr(jax,jp,a,b,(3,1),4))
        for k,v in [('optional',0),('label',np.array(['world','wrong'])),
                    ('tag',b'other'),('signed',jp.array([0.,3.])),
                    ('signed',jp.array([np.nan,3.])),
                    ('label',np.array(['world','robot'],dtype=object)),
                    ('batched',a._mjx_model_v['batched'][jp.array([1,3])])]:
            old=b._mjx_model_v[k];b._mjx_model_v[k]=v
            try:
                with self.assertRaisesRegex(ValueError,'DR_LEAF'):
                    q.check_selected_dr(jax,jp,a,b,(3,1),4)
            finally:b._mjx_model_v[k]=old
        self.assertFalse(q.dr_leaf_exact(None,np.array([None],object),np.array([None],object)))
        self.assertFalse(q.dr_leaf_exact(0,np.array(['x']),np.array(['x'])))
        self.assertFalse(q.dr_leaf_exact(None,np.array([np.inf]),np.array([np.inf])))
        self.assertFalse(q.dr_leaf_exact(None,np.array([1],np.int32),np.array([1],np.int64)))
        self.assertFalse(q.dr_leaf_exact(None,np.array([1]),np.array([[1]])))
        self.assertFalse(q.exact(np.array([-0.]),np.array([0.])))

    def test_capture_exclusive_and_budget(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hashlib import sha256
        with TemporaryDirectory() as root:
            p=Path(root)/'x.npz';arrays={'x':np.array([0.,-0.,2.],np.float32),'y':np.array([True])}
            digest=q.write_capture(p,arrays,65536)
            self.assertEqual(digest,sha256(p.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):q.write_capture(p,arrays,65536)
            with self.assertRaises(ValueError):q.write_capture(Path(root)/'y.npz',arrays,1)
            with self.assertRaises(ValueError):q.write_capture(Path(root)/'z.npz',{'x':np.array([np.nan])},65536)
            self.assertFalse((Path(root)/'y.npz').exists())
            self.assertFalse((Path(root)/'z.npz').exists())

    def test_exact_bootstrap_and_nominal_projection(self):
        import inspect
        from . import production as p,r6b4_diagnostic as d
        q.pin(p,q.BOOTSTRAP_BLOB)
        source=q.project_native_bootstrap(inspect.getsource(p.r5f_run))
        compile(source,'<test R6B5 bootstrap>','exec')
        self.assertIn('result=r6b5_native(root,ctx,source,ppo,net,payload,wrapped,initial,cfg)',source)
        self.assertNotIn('r5g2_scan.run(',source)
        self.assertNotIn('r5g1_full_shape(',source)
        with self.assertRaises((RuntimeError,ValueError)):q.project_native_bootstrap(source)
        f=q.project_nominal_tick(q.complement_pool()[:2])
        self.assertEqual(f.__globals__['N'],2)
        self.assertEqual(f.__globals__['online_identity']()[0],q.complement_pool()[:2])
        self.assertEqual(d.N,128)
        self.assertEqual(d.online_identity()[0],tuple(lane_plan()['online']))

    def test_fresh_generated_source_projection(self):
        from pathlib import Path
        from hashlib import sha256
        from . import production as p,r5g2_scan as g
        root=Path(__file__).resolve().parents[3]
        generated,_=p.production_generated_source(p.production_dependency_source(root))
        self.assertEqual(sha256(generated.encode()).hexdigest(),q.GENERATED_SHA)
        old=g.project_scan(generated);new=q.project_fresh_scan(generated)
        anchor='    result["fresh"]=cap1_capture(data,key_sgd,result["scale"],result["valid"])\n'
        self.assertEqual(new.count(anchor),1)
        self.assertEqual(new.replace(anchor,'',1),old)
        compile(new,'<test fresh collection>','exec')
        with self.assertRaises(ValueError):q.project_fresh_scan(generated+'\n')

    def test_distinct_native_scope_marker(self):
        from .r6b4_diagnostic import numeric_digest
        a=q.marker_payload('1'*40,'2'*64)
        self.assertEqual(a['id'],q.NATIVE_ID)
        self.assertEqual(a['scope']['native_steps_max'],270144)
        self.assertEqual(a['scope']['optimizer_updates'],0)
        self.assertEqual(a['scope']['normalizer_updates'],0)
        self.assertEqual(a['numeric']['sha256'],numeric_digest(.02))
        self.assertFalse(a['training_authorized'])
        self.assertFalse(a['promotion_authorized'])
        with self.assertRaises(ValueError):q.marker_payload('x','2'*64)


    def test_release_marker_exact_delta(self):
        """Catch malformed regex and prove unrelated markers/bytes reject."""
        from unittest.mock import patch
        from ..lc.held import git_blob
        from .qualification_admission import canonical
        source,launcher='1'*40,'2'*64
        old=b'# fixture\n'+q.OLD+b'{}\n'
        auth=q.marker_payload(source,launcher)
        expected=b'# fixture\n'+q.CLOSED+b'{}\n'+q.MARKER+canonical(auth)
        with patch.object(q,'ROOT_BLOB',git_blob(old)):
            self.assertEqual(q.release_marker(old,expected,source,launcher),auth)
            for bad in (expected+b'\n', expected.replace(q.CLOSED,q.OLD,1),
                        expected+b'UNRELATED_GO: {}\n'):
                with self.assertRaises(ValueError):
                    q.release_marker(old,bad,source,launcher)
        extra=old+b'UNRELATED_GO: {}\n'
        with patch.object(q,'ROOT_BLOB',git_blob(extra)):
            with self.assertRaises(ValueError):
                q.release_marker(extra,expected,source,launcher)
        with patch.object(q,'ROOT_BLOB','0'*40):
            with self.assertRaises(ValueError):
                q.release_marker(old,expected,source,launcher)


if __name__=='__main__':
    unittest.main()
