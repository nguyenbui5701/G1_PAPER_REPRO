"""Focused negative regressions for the distinct NDC1 route (no native execution)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import scphc_r4_ndc_authority as a, scphc_r4_ndc_runtime as rt, scphc_r4_ndc_live_sources as p

FOCUSED_COUNT=26


def seal():
    return dict(status='NDC1_FINAL_LIVE_STATIC_HELD_PASS',source_head='a'*40,
        static_receipt_sha256=p.RECEIPT_SHA,
        projection_sha256={k:'b'*64 for k in ('worker','reader','generated','supervisor','factory')},
        runtime_sources={k:'c'*64 for k in ('authority','runtime','launcher','focused_tests')},
        numerical_approved=True,empirical_b8_exception_approved=True,b8_closed=False,native_verified=False,
        typed_restore_verified=False,marker_issued=False,production_authorized=False)


def model():
    names=['joint'+str(i) for i in range(29)]
    names[5]='left_ankle_roll_joint';names[11]='right_ankle_roll_joint'
    r=np.array([[-.261799,.261799]]*29,np.float32);lim=np.ones(29,np.int32)
    m=SimpleNamespace(nu=29,njnt=29,actuator_trntype=np.zeros(29,np.int32),
        actuator_trnid=np.stack([np.arange(29),np.full(29,-1)],axis=-1),
        actuator_ctrlrange=r,actuator_ctrllimited=lim,joint=lambda i:SimpleNamespace(name=names[i]))
    q=SimpleNamespace(actuator_ctrlrange=r.copy(),actuator_ctrllimited=lim.copy())
    return SimpleNamespace(mj_model=m,mjx_model=q),SimpleNamespace(device_get=lambda x:x)


class Tests(unittest.TestCase):
    def test_seal_scope(self):
        r=seal();self.assertEqual(a.seal_value(p.canonical(r)+b'\n'),r)
        for k in ('native_verified','typed_restore_verified','production_authorized','marker_issued','b8_closed'):
            with self.assertRaisesRegex(ValueError,'SEAL_SCOPE'):a.seal_value(p.canonical(dict(r,**{k:True}))+b'\n')
        with self.assertRaisesRegex(ValueError,'SEAL_CANONICAL'):a.seal_value(p.canonical(r))
    def test_seal_inventory(self):
        r=seal();r['projection_sha256'].pop('factory')
        with self.assertRaisesRegex(ValueError,'PROJECTIONS'):a.seal_value(p.canonical(r)+b'\n')
    def test_root_transition(self):
        old=b'rules\n'+(a.OLD+': {}\n').encode();closed=b'rules\n';auth={'id':a.ID}
        opened=closed+(a.MARKER+': ').encode()+p.canonical(auth)+b'\n'
        with patch.object(a,'OLD_ROOT_BLOB',a.blob(old)):
            a.root_transition(old,closed,opened,auth)
            with self.assertRaisesRegex(ValueError,'EXACT_CLOSE'):a.root_transition(old,closed+b'x',opened,auth)
            with self.assertRaisesRegex(ValueError,'EXACT_OPEN'):a.root_transition(old,closed,opened+old,auth)
    def test_no_seal(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.object(a,'owner'),patch.object(p,'load_contract'),patch.object(a,'git',side_effect=FileNotFoundError('missing seal')):
                with self.assertRaises(FileNotFoundError):a.payload(Path(d),'a'*40)
    def test_actual_model_fixture(self):
        env,jax=model();w=rt.native_model_witness(env,jax,np)
        self.assertEqual(w['joint_names'][5],'left_ankle_roll_joint')
        self.assertEqual(w['joint_names'][11],'right_ankle_roll_joint')
    def test_mjx_model_mismatch(self):
        env,jax=model();env.mjx_model.actuator_ctrlrange[5,1]=.3
        with self.assertRaisesRegex(ValueError,'MODEL_MJX_PARITY'):rt.native_model_witness(env,jax,np)
    def test_model_reader(self):
        env,jax=model();w=rt.native_model_witness(env,jax,np)
        m={k:w[k] for k in ('ctrlrange','limited')}
        r=dict(ndc_native_model=w,r4_learning_records=[dict(model=m) for _ in range(24)],
            operational_rows=[dict(event='restore_payload',policy_exact=True,fullstate_exact=True)])
        rt.verify_model_report(r)
        r['r4_learning_records'][23]={'model':{}}
        with self.assertRaisesRegex(ValueError,'READER_MODEL_CHAIN'):rt.verify_model_report(r)
    def test_foreign_output_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'RESERVATION_PATH'):rt.reservation(Path(d),Path(d),{},require_worker=False)

    def test_global_inventory(self):
        source='def f():\n    def g(): return dependency()\n    return g()\n'
        rt.global_inventory(source,{'dependency':lambda:None})
        with self.assertRaisesRegex(ValueError,'UNBOUND_GLOBALS_dependency'):rt.global_inventory(source,{})
    def test_invalid_joint_transmission(self):
        env,jax=model();env.mj_model.actuator_trnid[11,0]=5
        with self.assertRaisesRegex(ValueError,'MODEL_TRANSMISSION'):rt.native_model_witness(env,jax,np)
    def test_missing_outer_descriptors(self):
        import os
        with patch.dict(os.environ,{'R4_NDC1_LAUNCHER_PID':str(os.getppid())},clear=True):
            with self.assertRaisesRegex(ValueError,'OUTER_FD_SCHEMA'):rt.outer_reservation(Path('.'))
    def test_outer_descriptor_binding(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/rt.OUT;out.parent.mkdir(parents=True)
            paths=[Path(str(out)+suffix) for suffix in ('_outer.log','_outer.receipt.json')]
            with paths[0].open('xb') as log, paths[1].open('xb') as rec:
                fds=[os.dup(log.fileno()),os.dup(rec.fileno())]
                env=dict(zip(rt.OUTER_FDS,map(str,fds)));env['R4_NDC1_LAUNCHER_PID']=str(os.getppid())
                try:
                    with patch.dict(os.environ,env,clear=True):
                        rt.outer_reservation(root)
                        self.assertTrue(all(k not in os.environ for k in rt.OUTER_FDS))
                    for fd in fds:
                        with self.assertRaises(OSError):os.fstat(fd)
                finally:
                    for fd in fds:
                        try:os.close(fd)
                        except OSError:pass

    def test_role_environment(self):
        for role in ('static','outer','supervisor'):
            rt.require_role_environment(role,{})
            for k in ('PTR_CLEAR_LAT_V1_CHILD_ROLE','HARD30_BOOTSTRAP_SHA256','R4_L1_LAUNCHER_PID',p.ROLE,p.BOOT_ROLE):
                with self.assertRaisesRegex(ValueError,'LEGACY_ROLE_CONFLICT'):
                    rt.require_role_environment(role,{k:'stale'})
        for role in ('focused','producer','reader'):
            env={p.ROLE:role,p.BOOT_ROLE:rt.BOOT}
            rt.require_role_environment(role,env)
            with self.assertRaisesRegex(ValueError,'ROLE_ENVIRONMENT'):
                rt.require_role_environment(role,dict(env,**{p.ROLE:'foreign'}))
            with self.assertRaisesRegex(ValueError,'LEGACY_ROLE_CONFLICT'):
                rt.require_role_environment(role,dict(env,PTR_CLEAR_LAT_V1_CHILD_ROLE='producer'))

    def test_unused_route(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/rt.OUT;out.parent.mkdir(parents=True)
            rt.require_unused_route(root)
            for pth in (Path(str(out)+'_outer.log'),Path(str(out)+'_outer.receipt.json')):
                pth.touch()
                with self.assertRaisesRegex(ValueError,'UNUSED_OUTPUT'):
                    rt.require_unused_route(root)
                pth.unlink()
                pth.symlink_to(out.parent/'missing')
                with self.assertRaisesRegex(ValueError,'UNUSED_OUTPUT'):
                    rt.require_unused_route(root)
                pth.unlink()
            out.mkdir()
            with self.assertRaisesRegex(ValueError,'UNUSED_OUTPUT'):
                rt.require_unused_route(root)


    def test_overflow_child_environment(self):
        env={'JAX_TRACEBACK_FILTERING':'auto'}
        self.assertEqual(rt.child_environment('producer',env)['JAX_TRACEBACK_FILTERING'],'off')
        self.assertEqual(env['JAX_TRACEBACK_FILTERING'],'auto')
        self.assertEqual(rt.child_environment('reader',env),env)

    def test_overflow_scalar_provenance(self):
        import warnings
        ns={'__name__':'jax.synthetic','np':np}
        exec('def cast(value,dtype):\n    return np.asarray(value,dtype=dtype)',ns)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message='overflow encountered in cast',category=RuntimeWarning)
            try:
                ns['cast'](1e300,np.dtype('float32'))
            except RuntimeWarning as e:
                r=rt.overflow_frame_witness(e)
                self.assertEqual(r['frames'][-1]['operands']['value']['value'],'1e+300')
                self.assertEqual(r['frames'][-1]['operands']['dtype']['dtype'],'float32')
                self.assertFalse(r['promotion_authorized'])
                json.dumps(r,allow_nan=False)
            else:self.fail('expected warning')

    def test_overflow_array_metadata_only(self):
        ns={'__name__':'jax.synthetic'}
        exec('def fail(x):\n    raise RuntimeWarning("overflow encountered in cast")',ns)
        try:ns['fail'](np.ones((20,20)))
        except RuntimeWarning as e:
            self.assertEqual(rt.overflow_frame_witness(e)['frames'][-1]['operands']['x'],
                             {'dtype':'float64','shape':[20,20]})
        else:self.fail('expected warning')

    def test_overflow_missing_dependency_frame(self):
        try:raise RuntimeWarning('overflow encountered in cast')
        except RuntimeWarning as e:
            self.assertEqual(rt.overflow_frame_witness(e)['frames'],[])


    @staticmethod
    def sentinel_fixture(second='_convex_convex'):
        return ('def _box_box(dist):\n    '+rt.MJX_SENTINEL_OLD+'\n    return dist\n\ndef '+second+'(dist):\n    '+rt.MJX_SENTINEL_OLD+'\n    return dist\n').encode()

    @staticmethod
    def sentinel_pin(raw):
        import hashlib
        return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()

    def test_sentinel_projection(self):
        raw=self.sentinel_fixture()
        with patch.object(rt,'MJX_COLLISION_BLOB',self.sentinel_pin(raw)):
            candidate,r=rt.project_mjx_collision_sentinel(raw)
        self.assertEqual(candidate.replace(rt.MJX_SENTINEL_CANDIDATE,rt.MJX_SENTINEL_OLD).encode(),raw)
        self.assertFalse(r['production_authorized']);self.assertFalse(r['physical_parity_verified'])

    def test_sentinel_mutation(self):
        raw=self.sentinel_fixture()
        with patch.object(rt,'MJX_COLLISION_BLOB',self.sentinel_pin(raw)):
            with self.assertRaisesRegex(ValueError,'SOURCE_PIN'):rt.project_mjx_collision_sentinel(raw+b'\n')

    def test_sentinel_wrong_scope(self):
        raw=self.sentinel_fixture('other')
        with patch.object(rt,'MJX_COLLISION_BLOB',self.sentinel_pin(raw)):
            with self.assertRaisesRegex(ValueError,'ANCHORS'):rt.project_mjx_collision_sentinel(raw)

    def test_sentinel_legacy_overflow(self):
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message='overflow encountered in cast',category=RuntimeWarning)
            with self.assertRaisesRegex(RuntimeWarning,'overflow encountered in cast'):
                np.asarray(np.finfo(np.float64).max,dtype=np.float32)

    def test_sentinel_candidate_jit(self):
        import warnings
        import jax
        import jax.numpy as jp
        x=jp.array([.25,-.25,jp.inf,-jp.inf,jp.nan],dtype=jp.float32)
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message='overflow encountered in cast',category=RuntimeWarning)
            result=np.asarray(jax.jit(lambda dist:jp.where(jp.isinf(dist),jp.finfo(dist.dtype).max,dist))(x))
        self.assertEqual(result.dtype,np.float32)
        np.testing.assert_array_equal(result[:4],np.array([.25,-.25,np.finfo(np.float32).max,np.finfo(np.float32).max],np.float32))
        self.assertTrue(np.isnan(result[-1]))

    def test_sentinel_not_equivalent_to_old_float32(self):
        # Only the synthetic reference uses errstate, never the live guard.
        with np.errstate(over='ignore'):
            old=np.asarray(np.finfo(np.float64).max,dtype=np.float32)
        self.assertTrue(np.isposinf(old));self.assertTrue(np.isfinite(np.finfo(np.float32).max))


    def test_sentinel_equivalent_float32_jit(self):
        import warnings
        import jax
        import jax.numpy as jp
        enable_x64=getattr(jax,'enable_x64',None)
        if enable_x64 is None:enable_x64=jax.experimental.enable_x64
        legacy=lambda dist:jp.where(jp.isinf(dist),jp.finfo(float).max,dist)
        candidate=lambda dist:jp.where(jp.isinf(dist),(jp.inf if not jax.config.x64_enabled and dist.dtype==jp.float32 else jp.finfo(float).max),dist)
        with enable_x64(False):
            x=jp.array([0.,-0.,.25,-.25,jp.inf,-jp.inf,jp.nan],dtype=jp.float32)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always',RuntimeWarning)
                old=np.asarray(jax.jit(legacy)(x))
            self.assertTrue(any(str(w.message)=='overflow encountered in cast' for w in seen))
            with warnings.catch_warnings():
                warnings.filterwarnings('error',message='overflow encountered in cast',category=RuntimeWarning)
                new=np.asarray(jax.jit(candidate)(x))
            self.assertEqual(old.dtype,new.dtype)
            np.testing.assert_array_equal(old.view(np.uint32),new.view(np.uint32))
            self.assertTrue(np.isnan(new[-1]))

    def test_sentinel_x64_unchanged(self):
        import warnings
        import jax
        import jax.numpy as jp
        enable_x64=getattr(jax,'enable_x64',None)
        if enable_x64 is None:enable_x64=jax.experimental.enable_x64
        legacy=lambda dist:jp.where(jp.isinf(dist),jp.finfo(float).max,dist)
        candidate=lambda dist:jp.where(jp.isinf(dist),(jp.inf if not jax.config.x64_enabled and dist.dtype==jp.float32 else jp.finfo(float).max),dist)
        with enable_x64(True):
            for dtype in (jp.float32,jp.float64):
                x=jp.array([.25,-.25,jp.inf,-jp.inf,jp.nan],dtype=dtype)
                with warnings.catch_warnings():
                    warnings.filterwarnings('error',message='overflow encountered in cast',category=RuntimeWarning)
                    old=np.asarray(jax.jit(legacy)(x));new=np.asarray(jax.jit(candidate)(x))
                self.assertEqual(old.dtype,new.dtype)
                np.testing.assert_array_equal(old,new)

if __name__=='__main__':unittest.main()
