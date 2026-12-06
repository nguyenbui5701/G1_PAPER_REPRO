import unittest,tempfile
from pathlib import Path
import numpy as np
from . import nq1_core as n

def fixture():
    z={k:np.zeros((n.LANES,n.TICKS)+tail,dtype=d) for k,(tail,d) in n.sample_schema().items()}
    for k in ('discount','iarl_safe','iarl_pre_valid','iarl_post_valid','nq1_valid'):z[k][...]=1
    z['nq1_contacts'][...]=True;z['iarl_post_sample'][...,:2]=.5;z['iarl_pre_sample'][...,:2]=.5;z['nq1_mass'][...]=35
    z['nq1_force_limits'][...]=[-2,4];z['nq1_force_limited'][...]=1;z['nq1_force_known'][...]=True
    z['nq1_force_meta_valid'][...]=True;z['nq1_momentum_valid'][...]=True
    return z
class TestCore(unittest.TestCase):
    def test_chain_across_unrolls(self):
        z=[fixture() for _ in range(4)];z[0]['m463_event'][0,20]=1
        z[1]['iarl_eligible'][0,0]=1;z[1]['reward'][0,0]=.001
        r=n.trace_summary(np,z);self.assertEqual(r['counts']['SAFE_RESUMPTION'],1);self.assertEqual(r['positive_credit_events']['SAFE_RESUMPTION'],1)
    def test_censor_repeat(self):
        z=fixture();z['m463_event'][0,20]=1;z['m463_event'][0,25]=1;z['m463_repeat'][0,25]=1
        self.assertEqual(n.trace_summary(np,[z])['counts']['CENSORED'],2)
    def test_terminal_and_unsafe(self):
        z=fixture();z['m463_event'][0,2]=1;z['r12_terminal'][0,5]=1;z['discount'][0,5]=0
        z['m463_event'][1,2]=1;z['nq1_force_ratio'][1,3,0]=1.1;z['nq1_force_raw'][1,3,0]=4.4;z['r12_force_excess'][1,3]=1
        r=n.trace_summary(np,[z]);self.assertEqual(r['counts']['TERMINATED'],1);self.assertEqual(r['counts']['UNSAFE'],1)
    def test_mutations(self):
        for k,v in [('discount',.5),('reward',1.),('nq1_mass',np.nan)]:
            z=fixture();z[k][0,0]=v
            with self.assertRaises(RuntimeError):n.check_sample(np,z)
    def test_schema(self):
        z=fixture();z['actor']=z['actor'][...,:102]
        with self.assertRaises(RuntimeError):n.check_sample(np,z)
    def test_receipt_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json';n.write_json(p,{'n':1});self.assertEqual(n.read_json(p),{'n':1})
            with self.assertRaises(FileExistsError):n.write_json(p,{'n':2})
    def test_evidence(self):
        e=dict(valid=np.bool_(True),bad_rows=np.int32(0),gae=np.zeros((8,7),np.float32),lanes=np.arange(0,8192,128,dtype=np.int32),ledger={'a':np.float32(0)},sample=fixture());e['gae'][:,6]=1
        self.assertTrue(n.check_evidence(np,e));e['gae'][0,4]=32769
        with self.assertRaises(RuntimeError):n.check_evidence(np,e)

class ReplayTests(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        e=dict(valid=np.bool_(True),bad_rows=np.int32(0),gae=np.zeros((8,7),np.float32),lanes=np.arange(0,8192,128,dtype=np.int32),ledger={'a':np.float32(0)},sample=fixture());e['gae'][:,6]=1
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r=n.save_unroll(np,p,1,e);self.assertEqual(n.replay_unrolls(np,p,[r])['native_rows'],262144)
            with (p/'unroll_01.npz').open('ab') as f:f.write(b'bad')
            with self.assertRaisesRegex(RuntimeError,'REPLAY_PIN'):n.replay_unrolls(np,p,[r])
    def test_physical_witness(self):
        from types import SimpleNamespace as S
        F=np.float32;m=S(body_mass=F([0]+[1]*30),body_inertia=np.ones((31,3),F),actuator_forcerange=np.tile(F([-2,4]),(29,1)),actuator_forcelimited=np.ones(29,np.int32))
        d=S(xipos=np.zeros((31,3),F),cvel=np.zeros((31,6),F),subtree_com=np.zeros((31,3),F),ximat=np.tile(np.eye(3,dtype=F),(31,1,1)),contact=S(geom=np.array([[0,1],[2,0]],np.int32),efc_address=np.array([0,4]),dist=F([0,0]),includemargin=F([0,0])),actuator_force=F([-1]+[2]*28))
        d.cvel[1:,0]=1;v=n.physical_witness(np,m,d,(1,2),0,np.repeat(np.arange(3),10),F([0,0,0]));self.assertTrue(v['nq1_valid']);np.testing.assert_allclose(v['nq1_total_hxy'],[30,0]);np.testing.assert_allclose(v['nq1_group_hxy'],[[10,0]]*3);np.testing.assert_allclose(v['nq1_force_ratio'],.5);self.assertTrue(v['nq1_contacts'].all())
        m.actuator_forcelimited[0]=0;v=n.physical_witness(np,m,d,(1,2),0,np.repeat(np.arange(3),10),F([0,0,0]))
        self.assertTrue(v['nq1_valid']);self.assertTrue(v['nq1_force_meta_valid']);self.assertFalse(v['nq1_force_known'][0]);self.assertEqual(v['nq1_force_ratio'][0],-1)

class EdgeTests(unittest.TestCase):
    def test_cross_unroll_mutation(self):
        a,b=fixture(),fixture();b['iarl_pre_sample'][0,0,0]=.4
        with self.assertRaisesRegex(RuntimeError,'TRACE_UNROLL_EDGE'):n.trace_summary(np,[a,b])
        b['h4_boundary'][0,0]=1;self.assertEqual(n.trace_summary(np,[a,b])['ticks'],64)

class TestLegacyBindings(unittest.TestCase):
    def fixture(self):
        from types import SimpleNamespace
        from . import nq1
        return SimpleNamespace(**{k:(lambda:None) for k in nq1.CALLS},
                               **{k:'x' for k in nq1.CONSTS})

    def test_known_blob_and_real_exports(self):
        from . import nq1
        import m463_push_ppo_train as t
        from m463_instrument_brax import h4c_git_blob
        self.assertTrue(t.ssrpc_static_no_native())
        self.assertEqual(h4c_git_blob(b''),'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391')
        nq1.legacy_bindings(t)
        self.assertTrue(t.ssrpc_static_no_native())

    def test_complete_fixture(self):
        from . import nq1
        nq1.legacy_bindings(self.fixture())

    def test_missing_binding(self):
        from . import nq1
        t=self.fixture();del t.ptr_clear_bootstrap
        with self.assertRaisesRegex(RuntimeError,'LEGACY_BINDING ptr_clear_bootstrap'):
            nq1.legacy_bindings(t)

    def test_noncallable_binding(self):
        from . import nq1
        t=self.fixture();t.h4x_file_pin=3
        with self.assertRaisesRegex(RuntimeError,'LEGACY_BINDING h4x_file_pin'):
            nq1.legacy_bindings(t)

    def test_wrong_wrapper_fails_closed(self):
        from . import nq1
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'wrapper.py';p.write_bytes(b'bad')
            with self.assertRaisesRegex(RuntimeError,'NQ1_WRAPPER'):
                nq1.verify_wrapper(p)


class TestNativeModuleBinding(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        self.pins={'m463_coverage_env':'/pinned/m463_coverage_env.py','train':'/pinned/train.py'}
        self.mods={'train':SimpleNamespace(__file__=self.pins['train'])}

    def bind(self,coverage):
        import importlib
        from types import SimpleNamespace
        from unittest.mock import patch
        from . import nq1
        def load(name):
            self.assertEqual(name,'m463_coverage_env')
            self.mods[name]=coverage
            return coverage
        with patch.object(nq1,'sys',SimpleNamespace(modules=self.mods)),patch.object(nq1,'resolve_module'),patch.object(importlib,'import_module',side_effect=load) as imp:
            nq1.bind_native_modules(self.pins)
            imp.assert_called_once_with('m463_coverage_env')

    def test_missing_coverage_is_loaded_before_check(self):
        from types import SimpleNamespace
        self.bind(SimpleNamespace(__file__=self.pins['m463_coverage_env']))

    def test_wrong_coverage_origin(self):
        from types import SimpleNamespace
        with self.assertRaisesRegex(RuntimeError,'NQ1_MODULE m463_coverage_env'):
            self.bind(SimpleNamespace(__file__='/wrong/m463_coverage_env.py'))

    def test_missing_origin(self):
        from types import SimpleNamespace
        with self.assertRaisesRegex(RuntimeError,'NQ1_MODULE m463_coverage_env'):
            self.bind(SimpleNamespace())

    def test_other_pin_missing(self):
        from types import SimpleNamespace
        self.mods.pop('train')
        with self.assertRaisesRegex(RuntimeError,'NQ1_MODULE train'):
            self.bind(SimpleNamespace(__file__=self.pins['m463_coverage_env']))

    def test_missing_coverage_pin(self):
        import importlib
        from unittest.mock import patch
        from . import nq1
        self.pins.pop('m463_coverage_env')
        with patch.object(importlib,'import_module') as imp:
            with self.assertRaisesRegex(RuntimeError,'NQ1_MODULE_PIN m463_coverage_env'):
                nq1.bind_native_modules(self.pins)
            imp.assert_not_called()

class TestIntegratedLegacy(unittest.TestCase):
    def test_real_static_surface(self):
        from . import nq1
        t=nq1.static_legacy_admission(nq1.ROOT)
        self.assertTrue(t.ssrpc_static_no_native())

    def test_signature_keyword_contract(self):
        from . import nq1
        def good(x,*,reset):pass
        def bad(x,reset_missing):pass
        nq1.signature_bind(good,'fixture',1,('reset',))
        with self.assertRaisesRegex(RuntimeError,'NQ1_LEGACY_SIGNATURE fixture'):
            nq1.signature_bind(bad,'fixture',1,('reset',))

    def test_shadow_rejected_before_import(self):
        import importlib
        from types import SimpleNamespace as S
        from unittest.mock import patch
        from . import nq1
        with patch.object(nq1,'sys',S(path=[],modules={})),patch.object(nq1.PathFinder,'find_spec',return_value=S(origin='/wrong.py')),patch.object(importlib,'import_module') as imp:
            with self.assertRaisesRegex(RuntimeError,'NQ1_MODULE coverage'):
                nq1.import_pinned('coverage','/pinned.py')
            imp.assert_not_called()

    def test_cached_shadow_rejected(self):
        from types import SimpleNamespace as S
        from unittest.mock import patch
        from . import nq1
        with patch.object(nq1,'sys',S(path=[],modules={'coverage':S(__file__='/wrong.py')})),patch.object(nq1.PathFinder,'find_spec',return_value=S(origin='/pinned.py')):
            with self.assertRaisesRegex(RuntimeError,'NQ1_MODULE coverage'):
                nq1.resolve_module('coverage','/pinned.py')

    def test_native_mro_and_sample(self):
        from types import SimpleNamespace as S
        from . import nq1
        class C:pass
        class P(C):pass
        class R(P):pass
        class M(R):pass
        legacy=S(CoverageJoystick=C,PTRHeldCoverageJoystick=P,PTRRedHeldCoverageJoystick=R,
                 PTRClearHeldCoverageJoystick=M,r11_sample=lambda a,b,c,d,e:None)
        self.assertIs(nq1.native_coverage_surface(legacy),M)
        legacy.PTRClearHeldCoverageJoystick=P
        with self.assertRaisesRegex(RuntimeError,'NQ1_COVERAGE_MRO'):
            nq1.native_coverage_surface(legacy)

    def test_generated_import_wrong_owner(self):
        from types import SimpleNamespace as S
        from unittest.mock import patch
        from . import nq1
        with patch.object(nq1.rt,'constructor_source',return_value='def r11_sample(): pass'),patch.object(nq1,'sys',S(modules={'m463_push_ppo_train':S(),'m463_instrument_brax':S(h4c_git_blob=lambda x:None)})):
            nq1.generated_legacy_imports('from m463_instrument_brax import h4c_git_blob',None)
            with self.assertRaisesRegex(RuntimeError,'NQ1_GENERATED_LEGACY_IMPORT'):
                nq1.generated_legacy_imports('from m463_push_ppo_train import h4c_git_blob',None)
            with self.assertRaisesRegex(RuntimeError,'NQ1_GENERATED_LEGACY_IMPORT'):
                nq1.generated_legacy_imports('from m463_coverage_env import missing',None)

    def test_generated_callback_contract(self):
        from . import nq1
        source='\n'.join('h4x_audit_fn('+repr(event)+','+','.join(k+'=None' for k in fields)+')'
                         for event,fields in nq1.CALLBACK_FIELDS.items())
        nq1.verify_generated_callbacks(source)
        with self.assertRaisesRegex(RuntimeError,'NQ1_GENERATED_CALLBACK_FIELDS'):
            nq1.verify_generated_callbacks(source.replace('keys=None,','',1))
        with self.assertRaisesRegex(RuntimeError,'NQ1_GENERATED_CALLBACK_ORDER'):
            nq1.verify_generated_callbacks('\n'.join(reversed(source.splitlines())))

    def test_real_constructor_projection(self):
        import ast
        from types import SimpleNamespace as S
        from . import nq1
        rt=nq1.rt
        source=rt.constructor_source(nq1.ROOT)
        tree=ast.parse(source)
        stages=next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node,ast.Assign) and any(isinstance(k,ast.Name) and k.id=='STAGES' for k in node.targets))
        calls=[]
        class Base:
            def __init__(self,*,task,config):
                calls.append(('base',self,task,config))
        class C(Base):pass
        class P(C):pass
        class R(P):pass
        class M(R):pass
        cfg=S(push_config=S(enable=False),reward_config=S(scales={str(i):0 for i in range(24)}),
              episode_length=1000,ctrl_dt=.02,action_repeat=1)
        legacy={'CoverageJoystick':C,'STAGES':stages}
        init=rt.project_constructors(rt.constructor_definitions(source),legacy,C,
                                     lambda env,config:calls.append(('claim',env,config)))
        env=M.__new__(M)
        init(env,arm='ctrl',config=cfg)
        self.assertEqual(calls,[('claim',env,cfg),('base',env,'flat_terrain',cfg)])
        self.assertEqual(env._PTRHeldCoverageJoystick__ptr_arm,'ctrl')
        self.assertEqual(env._h4_arm,'control')
        self.assertTrue(env._r12 and env._r12_red_timing)
        self.assertEqual((env._m463_min_mag,env._m463_max_mag,env._m463_repeat_probability),stages['easy_repeat_support'])
        self.assertEqual(set(legacy),{'CoverageJoystick','STAGES'})

class TestPhysicalProjection(unittest.TestCase):
    def test_numpy_schema(self):
        expected={'nq1_contacts':((2,),'bool'),'nq1_group_hxy':((3,2),'float32'),
                  'nq1_total_hxy':((2,),'float32'),'nq1_force_ratio':((29,),'float32'),
                  'nq1_mass':((),'float32'),'nq1_velocity':((3,),'float32'),'nq1_valid':((),'bool'),
                   'nq1_force_raw':((29,),'float32'),'nq1_force_limits':((29,2),'float32'),
      'nq1_force_limited':((29,),'int32'),'nq1_force_known':((29,),'bool'),
      'nq1_force_meta_valid':((),'bool'),'nq1_momentum_valid':((),'bool')}
        schema=n.physical_schema(np)
        self.assertEqual(set(schema),set(expected))
        for k,(shape,dtype) in expected.items():
            self.assertEqual((schema[k].shape,schema[k].dtype),(shape,np.dtype(dtype)))
            self.assertFalse(schema[k].any())

    def test_backend_without_dtype_aliases(self):
        from types import SimpleNamespace as S
        schema=n.physical_schema(S(zeros=np.zeros))
        for k,v in n.physical_schema(np).items():
            np.testing.assert_array_equal(schema[k],v)

    @staticmethod
    def state_fixture():
        from .state import fields_init
        from .reward_extension import binding_fields
        class State:
            def __init__(self,info):self.info=info
            def replace(self,*,info):return State(info)
        schema={**fields_init(np),**binding_fields(np),**n.physical_schema(np)}
        info={k:np.zeros((1,8192)+v.shape,dtype=v.dtype) for k,v in schema.items()}
        for k,v in schema.items():info[k][...]=v
        info['legacy_sentinel']=object()
        return State(info)

    def test_project_reset_and_live(self):
        from types import SimpleNamespace as S
        from unittest.mock import patch
        from . import nq1
        import m463_push_ppo_train as legacy
        state=self.state_fixture();jax=S(device_get=lambda x:x)
        original=dict(state.info)
        with patch.object(legacy,'ptr_clear_project_state',side_effect=lambda s,*a,**kw:s) as downstream:
            result=nq1.project_state(state,jax,np,True)
            self.assertEqual(result.info,{'legacy_sentinel':original['legacy_sentinel']})
            downstream.assert_called_once()
            self.assertTrue(downstream.call_args.kwargs['reset'])
            state.info['nq1_valid'][...]=True
            result=nq1.project_state(state,jax,np,False)
            self.assertEqual(result.info,{'legacy_sentinel':original['legacy_sentinel']})
            self.assertFalse(downstream.call_args.kwargs['reset'])
        self.assertEqual(set(state.info),set(original))

    def test_project_rejects_mutations(self):
        from types import SimpleNamespace as S
        from unittest.mock import patch
        from . import nq1
        import m463_push_ppo_train as legacy
        jax=S(device_get=lambda x:x)
        for key,value,error in (
            ('nq1_valid',None,'STATE_KEYS'),
            ('nq1_extra',np.zeros(1),'STATE_KEYS'),
            ('nq1_contacts',np.zeros((8192,2),bool),'STATE_SCHEMA'),
            ('nq1_valid',np.zeros((1,8192),np.int32),'STATE_SCHEMA'),
            ('nq1_valid',np.ones((1,8192),bool),'STATE_RESET')):
            with self.subTest(key=key,error=error):
                state=self.state_fixture()
                if value is None:del state.info[key]
                else:state.info[key]=value
                with patch.object(legacy,'ptr_clear_project_state') as downstream:
                    with self.assertRaisesRegex(RuntimeError,'NQ1_'+error):
                        nq1.project_state(state,jax,np,True)
                    downstream.assert_not_called()

class TestRetainedPhysicalAudit(unittest.TestCase):
    def test_all_invalid_not_reclassified(self):
        z=fixture();z['nq1_valid'][...]=False
        z['nq1_force_ratio'][...,0]=2
        z['iarl_eligible'][0,0]=1;z['reward'][0,0]=.001
        r=n.retained_physical_audit(np,[z])
        self.assertTrue(r['all_invalid'])
        self.assertEqual(r['ratio_flag_disagreements'],n.LANES*n.TICKS)
        self.assertEqual(r['invalid_credit_rows'],1)
        self.assertFalse(z['nq1_valid'].any())
    def test_valid_and_mixed(self):
        z=fixture()
        self.assertFalse(n.retained_physical_audit(np,[z])['all_invalid'])
        z['nq1_valid'][0,0]=False;z['nq1_force_ratio'][0,0,0]=2
        r=n.retained_physical_audit(np,[z])
        self.assertEqual(r['valid_rows'],n.LANES*n.TICKS-1)
        self.assertEqual(r['ratio_flag_disagreements'],1)
    def test_empty_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'AUDIT_BLOCKS'):
            n.retained_physical_audit(np,[])

class TestPhysicalSemanticCorrection(unittest.TestCase):
    def test_bounds(self):
        force=np.zeros(29,np.float32);limits=np.tile(np.float32([-2,4]),(29,1));limited=np.ones(29,np.int32)
        force[:5]=[78,-3,4,2,2];limited[0]=0;limits[0]=[0,0];limits[3]=[1,2];limits[4]=[2,2]
        ratio,known,meta,excess=n.force_witness(np,force,limits,limited)
        self.assertTrue(meta);self.assertTrue(excess)
        np.testing.assert_array_equal(known[:5],[False,True,True,False,False])
        np.testing.assert_allclose(ratio[:5],[-1,1.5,1,-1,-1])
        force[1]=-2;self.assertFalse(n.force_witness(np,force,limits,limited)[3])
        force[4]=3;self.assertTrue(n.force_witness(np,force,limits,limited)[3])
    def test_invalid_metadata(self):
        force=np.zeros(29,np.float32);limits=np.tile(np.float32([-2,4]),(29,1));limited=np.ones(29,np.int32)
        limited[0]=2;self.assertFalse(n.force_witness(np,force,limits,limited)[2])
        limited[0]=1;limits[0]=[4,-2];self.assertFalse(n.force_witness(np,force,limits,limited)[2])
    def test_nonvacuous_and_tamper(self):
        z=fixture();self.assertEqual(n.physical_qualification(np,z)['geometry_valid'],n.LANES*n.TICKS)
        z['nq1_valid'][...]=False
        with self.assertRaisesRegex(RuntimeError,'PHYSICAL_ALL_INVALID'):n.physical_qualification(np,z)
        z['nq1_valid'][0,0]=True;z['r12_force_excess'][1,1]=1
        with self.assertRaisesRegex(RuntimeError,'FORCE_NATIVE_FLAG'):n.physical_qualification(np,z)
        z['r12_force_excess'][1,1]=0;z['nq1_velocity'][1,1,0]=1
        with self.assertRaisesRegex(RuntimeError,'PHYSICAL_LIVE_VELOCITY'):n.physical_qualification(np,z)
    def test_unknown_reserve(self):
        z=fixture();z['nq1_force_limited'][...,0]=0;z['nq1_force_known'][...,0]=False;z['nq1_force_ratio'][...,0]=-1
        r=n.physical_qualification(np,z)
        self.assertEqual(r['geometry_valid'],n.LANES*n.TICKS);self.assertEqual(r['full_force_reserve'],0)
        z['nq1_force_ratio'][0,0,0]=0
        with self.assertRaisesRegex(RuntimeError,'FORCE_RATIO'):n.physical_qualification(np,z)
    def test_terminal_not_hidden(self):
        z=fixture();z['m463_event'][0,2]=1;z['nq1_valid'][0,3]=False
        z['r12_terminal'][0,4]=1;z['discount'][0,4]=0
        r=n.trace_summary(np,[z]);self.assertEqual(r['counts']['TERMINATED'],1);self.assertEqual(r['invalid_chains'],1)
    def test_legacy(self):
        z={k:v for k,v in fixture().items() if k in n.sample_schema(legacy=True)}
        z['nq1_valid'][...]=False;self.assertTrue(n.retained_physical_audit(np,[z])['all_invalid'])

if __name__=='__main__':unittest.main()


class TestR03R05Audit(unittest.TestCase):
    def test_requested_range(self):
        c=np.zeros((2,29),np.float32);lim=np.tile(np.float32([-1,1]),(2,29,1));mask=np.ones((2,29),np.int32)
        c[0,0]=2;c[1,0]=100;mask[1,0]=0;c[1,1]=1
        r=n.requested_control_audit(np,c,lim,mask,np.array([1,0]))
        self.assertEqual(r['excess_entries'],1);self.assertEqual(r['unknown_entries'],1)
        self.assertEqual(r['effective_force_reserve'],'UNKNOWN')

    def test_requested_mismatch_and_metadata(self):
        c=np.zeros(29,np.float32);lim=np.tile(np.float32([-1,1]),(29,1));mask=np.ones(29,np.int32)
        c[0]=2
        for flag in (0,2):
            with self.assertRaises(RuntimeError):n.requested_control_audit(np,c,lim,mask,np.array(flag))
        lim[0]=[2,-1]
        with self.assertRaises(RuntimeError):n.requested_control_audit(np,c,lim,mask,np.array(1))

    def test_censor_unsafe_separate(self):
        z=fixture();z['m463_event'][0,1]=1;z['r12_ctrl_excess'][0,2]=1;z['iarl_safe'][0,2]=0
        z['iarl_eligible'][0,3]=1;z['reward'][0,3]=.001
        r=n.retained_r03_r05_audit(np,[z]);e=r['events'][0]
        self.assertEqual(e['horizon'],'ARTIFACT_END');self.assertTrue(e['unsafe'])
        self.assertFalse(e['full_safe_resumption']);self.assertGreater(e['credit_after_unsafe'],0)
        self.assertEqual(r['credit']['unlinked'],0);self.assertEqual(r['actual_event_aligned_gae'],'NOT_RETAINED')

    def test_unsafe_credit_rejected(self):
        z=fixture();z['m463_event'][0,1]=1;z['iarl_eligible'][0,2]=1;z['r12_ctrl_excess'][0,2]=1
        z['reward'][0,2]=.001
        with self.assertRaisesRegex(RuntimeError,'R35_UNSAFE_CREDIT'):n.retained_r03_r05_audit(np,[z])

class TestUH02(unittest.TestCase):
    def test_u_recomposition_and_signed_zero(self):
        b=np.array([1.,-0.,2.],np.float32);e=np.array([True,False,True])
        s=np.array([.001,0,.001],np.float32);z=np.zeros_like(b);u=np.array([-.0015,0,-.001],np.float32)
        actual=np.where(e&((s+u)!=0),b+(s+u),b).astype(np.float32)
        q=n.u_zero_shadow(np,b,(s,z,z,u,z),actual,e)
        np.testing.assert_array_equal(q,np.where(e,b+s,b));self.assertTrue(np.signbit(q[1]))
        with self.assertRaisesRegex(RuntimeError,'UH_U_V1_IDENTITY'):
            n.u_zero_shadow(np,b,(s,z,z,u,z),actual+np.float32(.1),e)

    def test_h_interrupted_streak_and_no_farming(self):
        b=np.array([0,1,2,0,1,2],np.int32);a=np.array([1,2,0,1,2,0],np.int32)
        e=np.ones(6,bool);safe=a!=0;z=np.zeros(6,bool)
        r=n.h_progress_shadow(np,b,a,e,safe,z,z,scale=.01)
        self.assertTrue(np.all(r['delta'][~safe]<0))
        self.assertAlmostEqual(float(np.sum(.98**np.arange(6)*r['delta'])),0.,places=14)

    def test_h_completion_and_repeat(self):
        b=np.array([9,9],np.int32);a=np.zeros_like(b);e=np.ones(2,bool)
        r=n.h_progress_shadow(np,b,a,e,e,e,np.array([False,True]),scale=.01)
        np.testing.assert_array_equal(r['completion_paid'],[True,False])
        np.testing.assert_array_equal(r['completion_suppressed'],[False,True])
        self.assertTrue(np.all(r['delta']<0))

    def test_h_ineligible_cancellation_and_invalid(self):
        b=np.array([3],np.int32);a=np.array([0],np.int32);z=np.zeros(1,bool)
        r=n.h_progress_shadow(np,b,a,z,z,z,z,scale=.01)
        self.assertTrue(r['identity_conflict'][0]);self.assertLess(r['delta'][0],0)
        with self.assertRaisesRegex(RuntimeError,'UH_H_CHRONOLOGY'):
            n.h_progress_shadow(np,b,np.array([4],np.int32),z,z,z,z,scale=.01)

    def test_h_budget_novel_progress_and_completion(self):
        m=np.array([0],np.int32);yes=np.ones(1,bool);no=~yes;total=0.
        # 1..5, interruption, repeated 1..5, then 6..9 and true completion.
        seq=[1,2,3,4,5,0,1,2,3,4,5,6,7,8,9,0]
        for i,k in enumerate(seq):
            done=i==len(seq)-1
            r=n.h_budget_shadow(np,m,np.array([k],np.int32),yes,yes if k or done else no,
                                yes if done else no,no,no,advance=.01)
            if 5<=i<=10:self.assertEqual(float(r['desired'][0]),0.)
            total+=float(r['desired'][0]);m=r['highwater']
        self.assertAlmostEqual(total,.04,places=14);self.assertEqual(m[0],10)
        r=n.h_budget_shadow(np,m,np.array([1],np.int32),yes,yes,no,yes,no,advance=.01)
        self.assertEqual(r['desired'][0],0.)

    def test_h_budget_boundary_and_unsafe(self):
        m=np.array([4],np.int32);zero=np.zeros(1,np.int32);yes=np.ones(1,bool);no=~yes
        r=n.h_budget_shadow(np,m,zero,yes,no,no,no,no,advance=.01)
        self.assertEqual(r['desired'][0],0.);self.assertEqual(r['highwater'][0],4)
        r=n.h_budget_shadow(np,m,zero,no,no,no,no,yes,advance=.01)
        self.assertEqual(r['desired'][0],0.);self.assertEqual(r['highwater'][0],0)
        with self.assertRaisesRegex(RuntimeError,'UH_H_BUDGET_GATE'):
            n.h_budget_shadow(np,m,np.array([5],np.int32),yes,no,no,no,no,advance=.01)


class TestUH03(unittest.TestCase):
    def fixture(self, stable, completed, done, boundary=None):
        from . import config as c
        f,i=np.float32,np.int32
        s=np.asarray(stable,i)[None,:]; shape=s.shape
        d=np.asarray(done,i)[None,:]; p=np.asarray(completed,i)[None,:]
        z=np.zeros(shape,i); one=np.ones(shape,i)
        b=z if boundary is None else np.asarray(boundary,i)[None,:]
        E=1-b
        x={'h4_boundary':b,'ptr_tilt':np.zeros(shape,f)}
        def setv(k,a):x[c.PREFIX+k]=a
        for k,a in dict(base=np.full(shape,1.,f),eligible=E,safe=one,mode=one,
                        risk_post=np.zeros(shape,f),track_l=np.ones(shape,f),
                        track_a=np.full(shape,.75,f),stable=s,completed=p,
                        complete_event=d,latest_age=np.where(E,10,0).astype(i),
                        chain_age=np.where(E,10,0).astype(i)).items():setv(k,a)
        for k in c.COMPONENTS:setv(k,np.zeros(shape,f))
        setv('priority',np.where(E,f(-.001),f(0)))
        first=(d==1)&(np.concatenate((np.zeros((1,1),i),p[:,:-1]),axis=1)==0)
        setv('completion',np.where(first,f(.04),f(0)))
        setv('delivered',(x['iarl_base']+(x['iarl_priority']+x['iarl_completion'])).astype(f))
        return x,{'iarl_stable':np.zeros(1,i),'iarl_completed':np.zeros(1,i)}

    def test_uh03_cross_unroll_and_budget(self):
        import jax
        import jax.numpy as jp
        from .instrumentation import uh_shadow_batch
        x,b=self.fixture(list(range(1,10))+[0],[0]*9+[1],[0]*9+[1])
        # Exact same fixture in one block or split after 4 ticks.
        call=jax.jit(lambda a,z,m:uh_shadow_batch(jax,jp,a,z,m,advance=.01))
        full=call(x,b,np.zeros(1,np.int32))
        self.assertTrue(full['valid']);self.assertAlmostEqual(float(full['h_credit'].sum()),.04,places=7)
        a=call({k:v[:,:4] for k,v in x.items()},b,np.zeros(1,np.int32))
        b2={k:x[k][:,3] for k in b}
        q=call({k:v[:,4:] for k,v in x.items()},b2,a['watermark'])
        self.assertTrue(a['valid'] and q['valid']);self.assertEqual(int(q['watermark'][0]),10)
        lost=call({k:v[:,4:] for k,v in x.items()},b2,np.zeros(1,np.int32))
        self.assertFalse(lost['valid'])
        np.testing.assert_array_equal(np.concatenate((a['h_credit'],q['h_credit']),axis=1),full['h_credit'])
        self.assertTrue(np.all(np.asarray(full['u0'])>=x['iarl_delivered']))

    def test_uh03_h_gate_and_invalid_completion(self):
        import jax
        import jax.numpy as jp
        from .instrumentation import uh_shadow_batch
        x,b=self.fixture([1,0,1],[0]*3,[0]*3)
        x['ptr_tilt'][0,1]=16
        q=uh_shadow_batch(jax,jp,x,b,np.zeros(1,np.int32),advance=.01)
        self.assertTrue(q['valid']);self.assertEqual(int(q['blockers'][0,1,3]),1)
        self.assertAlmostEqual(float(q['h_credit'].sum()),.001,places=7)
        x['iarl_complete_event'][0,1]=1
        self.assertFalse(uh_shadow_batch(jax,jp,x,b,np.zeros(1,np.int32),advance=.01)['valid'])

    def test_uh03_control_witness(self):
        from types import SimpleNamespace as S
        m=S(actuator_ctrlrange=np.tile(np.float32([-1,1]),(29,1)),actuator_ctrllimited=np.ones(29,np.int32),
            jnt_range=np.tile(np.float32([-2,2]),(30,1)),jnt_limited=np.ones(30,np.int32))
        ctrl=np.zeros(29,np.float32);ctrl[0]=2
        d=S(ctrl=ctrl,qpos=np.zeros(36,np.float32));targets=ctrl.copy()
        r=n.uh_control_witness(np,m,d,targets,0,1)
        self.assertTrue(r['valid'] and r['target_ctrl_match'])
        targets[0]=1
        r=n.uh_control_witness(np,m,d,targets,0,1)
        self.assertTrue(r['valid']);self.assertFalse(r['target_ctrl_match'])
        self.assertFalse(n.uh_control_witness(np,m,d,targets,0,0)['valid'])

    def test_uh03_signed_gae_lane_restore(self):
        import jax
        import jax.numpy as jp
        from types import SimpleNamespace as S
        from .instrumentation import uh_signed_gae
        from . import config as c
        # Test-double GAE validates argument/axis/permutation/normalization only.
        # Actual Brax loss is deliberately NOT substituted in native admission.
        base=jp.arange(c.SHAPE[0],dtype=jp.float32)[:,None]*jp.ones(c.SHAPE,jp.float32)*.0001
        shadow=dict(valid=jp.asarray(True),u0=base+base*.2,h_budget=base-base*.1)
        obs={'state':jp.zeros(c.SHAPE+(1,),jp.float32)}
        data=S(reward=base,observation=obs,next_observation=obs,discount=jp.ones_like(base),
               extras={'state_extras':{'iarl_delivered':base,'truncation':jp.zeros_like(base)}})
        ts=S(normalizer_params=None,params=S(value=None))
        net=S(value_network=S(apply=lambda n,p,o:jp.zeros(o['state'].shape[:-1],jp.float32)))
        def fake_gae(**kw):
            self.assertEqual(kw['lambda_'],.95);self.assertEqual(kw['discount'],.98)
            return kw['rewards'],kw['rewards']
        q=uh_signed_gae(jax,jp,net,ts,data,jax.random.PRNGKey(7),shadow,compute_gae=fake_gae,
                         gamma=.98,scaling=.1,gae_lambda=.95,normalize_advantage=True)
        self.assertTrue(q['valid']);self.assertEqual(q['signed'].shape,c.SHAPE+(8,))
        np.testing.assert_allclose(q['signed'][...,2],(shadow['u0']*.1-base*.1),atol=1e-8,rtol=1e-5)
        np.testing.assert_allclose(q['signed'][...,4],(shadow['h_budget']*.1-base*.1),atol=1e-8,rtol=1e-5)


class TestUH04(unittest.TestCase):
    def test_exact_generated_projection(self):
        from unittest.mock import patch
        from . import nq1
        with patch.object(nq1,'_UH',True):
            ready,pins=nq1.source_projection(nq1.ROOT)
            self.assertEqual(pins['held_sha256'],'29737809f669f0940d1b6c1908dd2e5d1762e47426be1b4fd64900474315bf64')
            self.assertEqual(pins['generated_sha256'],'e7a727db097dd6f5711833c66d1fd564337f9b6fbcd2a7df6761de00ba497215')
            self.assertEqual(pins['contract_sha256'],'5aa3a214f80b3ecf28023fac335552334e5bce97fc628f9ecf47c518bf0a79ca')
            self.assertEqual(pins['launcher_sha256'],'b6af524144682ee2d82c5291a6b9c0737a7e8e0394c21c9158fe785668b1c413')
            self.assertEqual(ready.count('for nq1_index in range(6):'),1)
            self.assertIn('watermark=watermark',ready)
            self.assertIn('extension_actual_batch,enabled=False,',ready)
            self.assertFalse(nq1.contract()['enabled'])

    def evidence(self):
        from brax.training.agents.ppo.losses import compute_gae
        import jax.numpy as jp
        f,i=np.float32,np.int32
        z=fixture();sh=(n.LANES,n.TICKS)
        for k,(tail,dtype) in n.uh_sample_schema().items():
            if k not in z:z[k]=np.zeros(sh+tail,dtype)
        z['uh_valid'][...]=z['uh_target_ctrl_match'][...]=True
        for k in ('uh_ctrl_range','uh_joint_range'):z[k][...]=[-1,1]
        for k in ('uh_ctrl_limited','uh_joint_limited'):z[k][...]=1
        z['iarl_mode'][...]=3;z['iarl_track_l'][...]=1;z['iarl_track_a'][...]=.75
        z['iarl_base'][...]=1;z['iarl_eligible'][0,1:11]=1;z['m463_event'][0,0]=1
        z['iarl_latest_age'][0,1:11]=z['iarl_chain_age'][0,1:11]=np.arange(1,11)
        z['iarl_stable'][0,1:10]=np.arange(1,10);z['iarl_complete_event'][0,10]=1
        z['iarl_completed'][0,10:]=1;z['iarl_completion'][0,10]=f(.04)
        z['iarl_priority'][0,1:11]=f(-.001)
        z['uh_stable_before'][:,1:]=z['iarl_stable'][:,:-1]
        z['uh_paid_before'][:,1:]=z['iarl_completed'][:,:-1]==1
        z['uh_h_credit'][0,1:10]=f(.001);z['uh_h_credit'][0,10]=f(.04)-f(9)*f(.001)
        E=z['iarl_eligible']==1;b=z['iarl_base'];u=z['iarl_priority'];h=z['iarl_completion'];hb=z['uh_h_credit']
        def compose(a):return np.where(E&(a!=0),b+a,b).astype(f)
        z['reward']=z['v1_reward']=compose(u+h);z['uh_u0']=compose(h)
        z['uh_h_budget']=compose(u+hb);z['uh_combined']=compose(hb)
        z['uh_values'][...]=np.linspace(-.2,.4,n.TICKS,dtype=f)[None,:]
        z['truncation'][1,-1]=1;z['discount'][1,-1]=0;z['r12_terminal'][1,-1]=1
        bootstrap=np.full(n.LANES,.4,f);vals=jp.asarray(z['uh_values'].T)
        trunc=jp.asarray(z['truncation'].T);term=(1-jp.asarray(z['discount'].T))*(1-trunc)
        def gae(k):
            v,a=compute_gae(truncation=trunc,termination=term,rewards=jp.asarray(z[k].T)*.1,
                           values=vals,bootstrap_value=jp.asarray(bootstrap),lambda_=.95,discount=.98)
            return np.asarray(v.T),np.asarray(a.T)
        v0,a0=gae('v1_reward');vu,au=gae('uh_u0');vh,ah=gae('uh_h_budget');vb,ab=gae('uh_combined')
        stat=np.array([[a.mean(),a.std()] for a in (a0,au,ah,ab)],f);stats=np.tile(stat[None,...],(8,1,1))
        norm=lambda a,j:(a-stat[j,0])/(stat[j,1]+f(1e-8))
        z['uh_signed']=np.stack((a0,norm(a0,0),au-a0,norm(au,1)-norm(a0,0),
            ah-a0,norm(ah,2)-norm(a0,0),vu-v0,vh-v0,ab-a0,norm(ab,3)-norm(a0,0),vb-v0),axis=-1)
        # Synthetic unsampled rows are nominal with zero shadow deltas.
        safe=z['iarl_safe']==1;nom=z['m463_no_push']==1
        ledger={'iarl_eligible':int(E.sum()),'iarl_unsafe_eligible':int((E&~safe).sum())}
        for j,(label,mask) in enumerate(zip(n.UH_STRATA,(nom,~nom&E&safe,~nom&E&~safe,~nom&~E))):
            ledger['uh_'+label+'_rows']=int(mask.sum())+(n.ROWS-E.size if j==0 else 0)
            for tr,k,l,reward in (('u0',2,3,'uh_u0'),('h',4,5,'uh_h_budget'),('both',8,9,'uh_combined')):
                for metric,val in (('reward_delta',z[reward]-z['v1_reward']),('raw_delta',z['uh_signed'][...,k]),('norm_delta',z['uh_signed'][...,l])):
                    ledger['uh_'+label+'_'+tr+'_'+metric+'_sum']=float(val[mask].sum())
                    ledger['uh_'+label+'_'+tr+'_'+metric+'_positive']=int((mask&(val>0)).sum())
        m=np.zeros(8192,i);m[0]=10
        return dict(valid=np.bool_(True),bad_rows=np.int32(0),lanes=np.arange(0,8192,128,dtype=i),
                    ledger=ledger,sample=z,watermark=m,watermark_before=np.zeros_like(m),
                    gae_bootstrap=bootstrap,gae_batch_id=np.zeros(n.LANES,i),gae_stats=stats)

    def test_reader_pinned_gae_and_mutations(self):
        e=self.evidence();self.assertTrue(n.uh_check_evidence(np,e))
        with tempfile.TemporaryDirectory() as d:
            row=n.uh_save_unroll(np,Path(d),1,e)
            self.assertEqual(row['sha256'],n.sha(Path(d)/'unroll_01.npz'))
        ledger=e['ledger']
        for changes,tag in (
            ({'iarl_eligible':ledger['iarl_eligible']+1},'UH_STRATA_V1_BIND'),
            ({'uh_other_rows':ledger['uh_other_rows']-1,'uh_nominal_rows':ledger['uh_nominal_rows']+1},'UH_STRATA_SAMPLE_COUNT'),
            ({'uh_eligible_safe_u0_reward_delta_positive':0},'UH_STRATA_SAMPLE_POSITIVE'),
            ({'uh_eligible_safe_u0_reward_delta_positive':ledger['uh_eligible_safe_rows']+1},'UH_STRATA_SAMPLE_POSITIVE')):
            with self.assertRaisesRegex(RuntimeError,tag):
                n.uh_check_evidence(np,{**e,'ledger':{**ledger,**changes}})
        e['sample']['uh_signed'][0,4,2]+=.01
        with self.assertRaisesRegex(RuntimeError,'UH_GAE_DELTA_REPLAY'):n.uh_check_evidence(np,e)

    def test_reader_h_and_ctrl_mutations(self):
        e=self.evidence();e['sample']['uh_h_credit'][0,4]+=.01
        with self.assertRaisesRegex(RuntimeError,'UH_H_REPLAY'):n.uh_check_evidence(np,e)
        e=self.evidence();e['sample']['uh_ctrl'][0,1,0]=2
        with self.assertRaisesRegex(RuntimeError,'UH_CTRL_BINDING'):n.uh_check_evidence(np,e)

    def test_actual_model_snapshot_and_range_replay(self):
        from types import SimpleNamespace as S
        e=self.evidence();z=e['sample'];f=np.float32
        m={k:np.zeros(t,f) for k,t in n.UH_MODEL_FIELDS.items()}
        m['actuator_trnid'][:,0]=np.arange(1,30)
        m['actuator_trnid'][[0,1],0]=m['actuator_trnid'][[1,0],0]
        m['jnt_qposadr'][1:]=np.arange(7,36);m['jnt_dofadr'][1:]=np.arange(6,35)
        m['actuator_ctrlrange'][...]=[-1,1];m['jnt_range'][...]=[-1,1]
        m['actuator_forcerange'][...]=[-2,4]
        for k in ('actuator_ctrllimited','actuator_forcelimited','jnt_limited'):m[k][...]=1
        # Both shared and genuinely batched model fields are exercised.
        m['actuator_gainprm']=np.zeros((8192,29,10),f)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pin=n.uh_model_snapshot(S(device_get=lambda a:a),np,S(**m),S(actuator_gainprm=0),p)
            audit=n.uh_model_replay(np,p,pin,[z])
            self.assertTrue(audit['joint_transmission_mapping_verified'])
            self.assertEqual(audit['actuator_to_joint_ids'][:2],[2,1])
            ids=np.tile(m['actuator_trnid'][:,0],(n.LANES,1))
            ids[1,[0,1]]=ids[1,[1,0]]
            with self.assertRaisesRegex(RuntimeError,'UH_MODEL_MAPPING_LANE_DRIFT'):
                n.uh_ordered_mapping(np,ids)
            z['uh_ctrl_range'][0,0,0,1]=2
            with self.assertRaisesRegex(RuntimeError,'UH_MODEL_TRANSITION'):n.uh_model_replay(np,p,pin,[z])


class TestUHPHeld(unittest.TestCase):
    def test_row_matches_qualified_scan_and_preserves_u(self):
        import jax
        import jax.numpy as jp
        from .reward import uhp_row
        from .instrumentation import uh_shadow_batch
        x,b=TestUH03().fixture(list(range(1,10))+[0],[0]*9+[1],[0]*9+[1])
        x['iarl_bad']=np.zeros_like(x['iarl_stable'])
        shadow=uh_shadow_batch(jax,jp,x,b,jp.zeros(1,jp.int32),advance=.01)
        m=jp.zeros(1,jp.int32);prev=jp.zeros(1,jp.int32);paid=jp.zeros(1,jp.bool_)
        call=jax.jit(lambda row,m,prev,paid:uhp_row(jp,row,m,prev,paid,advance=.01))
        for t in range(10):
            row={k:v[:,t] for k,v in x.items()}
            q=call(row,m,prev,paid)
            self.assertTrue(bool(q['uhp_valid'].all()))
            np.testing.assert_array_equal(q['uhp_credit'],shadow['h_credit'][:,t])
            np.testing.assert_array_equal(q['uhp_delivered'],shadow['h_budget'][:,t])
            m=q['uhp_watermark'];prev=row['iarl_stable'];paid=row['iarl_completed']==1
        np.testing.assert_array_equal(m,shadow['watermark'])

    def test_row_rejects_lost_watermark_and_preserves_signed_zero(self):
        from .reward import uhp_row
        x,b=TestUH03().fixture([0],[0],[0],[1])
        x['iarl_bad']=np.zeros_like(x['iarl_stable'])
        x['iarl_base'][:]=np.float32(-0.0);x['iarl_delivered'][:]=np.float32(-0.0)
        q=uhp_row(np,x,np.zeros((1,1),np.int32),np.zeros((1,1),np.int32),np.zeros((1,1),bool))
        self.assertTrue(bool(q['uhp_valid'].all()))
        self.assertTrue(bool(np.signbit(q['uhp_delivered']).all()))
        x['h4_boundary'][:]=0;x['iarl_eligible'][:]=1
        q=uhp_row(np,x,np.zeros((1,1),np.int32),np.ones((1,1),np.int32),np.zeros((1,1),bool))
        self.assertFalse(bool(q['uhp_valid'].any()))


class TestUHPLedger(unittest.TestCase):
    def test_actual_early_credit_not_completion_and_mutations(self):
        from unittest.mock import patch
        from . import ledger
        import copy
        z={f'uhp_{k}':0 for k in ('early','finish','unsafe','forbidden','delta_pos','delta_neg',
            'early_marginal','finish_marginal','net','credit_sum','delta_sum','delta_abs_sum','final_sum','final_abs_sum')}
        v={'iarl_eligible':50,'iarl_unsafe_eligible':10,'iarl_completion_desired_pos':1,
           'iarl_final_sum':1.,'iarl_final_abs_sum':2.}
        for m in range(6):
            for k in (1,2):
                z[f'uhp_net_motion_{m}_{k}']=0
                v[f'iarl_eligible_motion_{m}_kind_{k}']=10 if (m,k)==(0,1) else (40 if (m,k)==(1,1) else 0)
        z.update(uhp_early=9,uhp_finish=1,uhp_early_marginal=9,uhp_finish_marginal=1,
                 uhp_delta_pos=9,uhp_delta_neg=1,uhp_credit_sum=.04,uhp_delta_sum=0.,
                 uhp_delta_abs_sum=.018,uhp_final_sum=1.,uhp_final_abs_sum=2.,
                 uhp_net=10,uhp_net_motion_0_1=10)
        r=dict(iarl=v,uhp=z)
        with patch.object(ledger,'check_chunk',return_value=True):
            self.assertTrue(ledger.uhp_check_chunk(r))
            for key,value in [('uhp_unsafe',1),('uhp_forbidden',1),('uhp_finish',2),
                ('uhp_early_marginal',10),('uhp_delta_neg',2),('uhp_net',11),
                ('uhp_credit_sum',.1),('uhp_final_sum',1.5)]:
                q=copy.deepcopy(r);q['uhp'][key]=value
                with self.assertRaises(RuntimeError):ledger.uhp_check_chunk(q)
            # Aggregate counts still reconcile, but the actual V1 origin cell is too small.
            q=copy.deepcopy(r);q['uhp'].update(uhp_net=11,uhp_net_motion_0_1=11)
            with self.assertRaisesRegex(RuntimeError,'UHP_LEDGER_ORIGIN'):
                ledger.uhp_check_chunk(q)


class TestUHPBatch(unittest.TestCase):
    def test_candidate_actual_reward_and_mutations_rejected(self):
        import jax
        import jax.numpy as jp
        from collections import namedtuple
        from unittest.mock import patch
        from . import instrumentation as ins, config as c
        from .reward import uhp_row,uhp_fields
        x,b=TestUH03().fixture(list(range(1,10))+[0],[0]*9+[1],[0]*9+[1])
        x['iarl_bad']=np.zeros_like(x['iarl_stable'])
        before={**b,**{k:np.broadcast_to(v,(1,)).copy() for k,v in uhp_fields(np).items()}}
        m=before['uhp_watermark'];prev=b['iarl_stable'];paid=b['iarl_completed']==1
        parts={k:[] for k in uhp_fields(np)}
        for t in range(10):
            row={k:v[:,t] for k,v in x.items()}
            q=uhp_row(jp,row,m,prev,paid)
            for k,v in q.items():parts[k].append(v)
            m=q['uhp_watermark'];prev=row['iarl_stable'];paid=row['iarl_completed']==1
        x.update({k:jp.stack(v,axis=1) for k,v in parts.items()})
        after={k:v[:,-1] for k,v in x.items() if k.startswith('uhp_')}
        D=namedtuple('Transition','reward extras')
        data=D(x['uhp_delivered'],{'state_extras':x})
        def original_checker(xp,d,*args):
            return d.reward!=d.extras['state_extras']['iarl_delivered']
        with patch.object(c,'SHAPE',(1,10)),patch.object(ins,'actual_batch',side_effect=original_checker):
            def audit(d,a=after):
                return ins.uhp_actual_batch(jax,jp,d,before,a,jp.zeros(1),jp.zeros(1))
            self.assertFalse(bool(jp.any(audit(data))))
            self.assertTrue(bool(jp.any(audit(data._replace(reward=data.reward.at[0,0].add(.01))))))
            for k in ('uhp_credit','uhp_watermark'):
                z={**x,k:x[k].at[0,0].set(0)}
                self.assertTrue(bool(jp.any(audit(data._replace(extras={'state_extras':z})))))
            self.assertTrue(bool(jp.any(audit(data,{**after,'uhp_watermark':jp.zeros(1,jp.int32)}))))

class TestUHPCandidateOnly(unittest.TestCase):
    def test_external_receipt_storage(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from . import runtime as rt
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/rt.uhp_output('cand');out.parent.mkdir()
            historical=out.parent/'historical.msgpack'
            with historical.open('wb') as f:f.truncate(600*1024**2)
            p=rt.uhp_regression_path(root)
            with patch('shutil.disk_usage',return_value=SimpleNamespace(free=4*1024**3)):
                rt.uhp_write_regression_receipt(root,{'status':'PASS'})
                self.assertEqual(n.read_json(p,cap=65536),{'status':'PASS'})
                self.assertEqual(historical.stat().st_size,600*1024**2)
                with self.assertRaisesRegex(RuntimeError,'UHP_REGRESSION_STORAGE_PATH'):
                    rt.uhp_write_regression_receipt(root,{'status':'STOP'})
                p.unlink();p.symlink_to(historical)
                with self.assertRaisesRegex(RuntimeError,'UHP_REGRESSION_STORAGE_PATH'):
                    rt.uhp_write_regression_receipt(root,{})
                p.unlink()
                with self.assertRaisesRegex(RuntimeError,'NQ1_JSON_CAP'):
                    rt.uhp_write_regression_receipt(root,{'x':'x'*65536})
                self.assertFalse(p.exists())
                with self.assertRaises(ValueError):rt.uhp_write_regression_receipt(root,{'x':float('nan')})
                self.assertFalse(p.exists())
                out.mkdir()
                with self.assertRaisesRegex(RuntimeError,'UHP_REGRESSION_STORAGE_PATH'):
                    rt.uhp_write_regression_receipt(root,{})
                out.rmdir()
            with patch('shutil.disk_usage',return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(RuntimeError,'UHP_REGRESSION_DISK_RESERVE'):
                    rt.uhp_write_regression_receipt(root,{})
            self.assertFalse(p.exists());self.assertFalse(out.exists())
            self.assertEqual(historical.stat().st_size,600*1024**2)

    def test_no_new_control_route(self):
        from pathlib import Path
        from unittest.mock import patch
        from . import runtime as rt
        from .train import uhp_matched_contract
        contract=uhp_matched_contract()
        self.assertEqual(set(contract['arms']),{'cand'})
        self.assertEqual(contract['arm_order'],['cand'])
        self.assertEqual(contract['regression_tests'],rt.UHP_REGRESSION_COUNT)
        self.assertEqual(contract['historical_control']['parent_sha256'],contract['parent_sha256'])
        self.assertEqual(contract['historical_control']['training'],contract['per_arm']['training'])
        self.assertEqual(contract['historical_control']['optimizer'],contract['per_arm']['optimizer'])
        self.assertEqual(rt.uhp_regression_path(Path('/tmp')),Path('/tmp')/(
            contract['arms']['cand']['output']+'_regression.json'))
        self.assertEqual(set(rt.UHP_ADAPTER_PINS),{'cand'})
        self.assertEqual(rt.UHP_SOURCE_PINS['adapter_sha256'],rt.UHP_ADAPTER_PINS['cand'])
        self.assertEqual(len(contract['evaluation_contract']['frozen_gates']),14)
        self.assertFalse(contract['evaluation_contract']['evaluation_authorized'])
        # Exercise actual parent-comparison path using synthetic immutable fingerprints.
        from . import train
        from . import acceptance as acc
        parent=dict(parent_pins={'m470_fullstate_step_025690112.msgpack':contract['parent_sha256']},
            config={'num_timesteps':1,'num_evals':1},reward={'r':1},dependencies={'d':'pin'})
        ref={k+'_sha256':acc.sha(acc.canon(v).encode()) for k,v in
             dict(config=dict(parent['config'],num_timesteps=9961472,num_evals=3),
                  reward=parent['reward'],dependencies=parent['dependencies']).items()}
        with patch.object(train,'uhp_matched_contract',return_value={'historical_control':ref}), \
             patch.object(rt,'parent_evidence',return_value=parent):
            self.assertIs(rt.uhp_parent_match(Path('/tmp')),parent)
            parent['reward']={'r':2}
            with self.assertRaisesRegex(RuntimeError,'UHP_HISTORICAL_CONFIG'):
                rt.uhp_parent_match(Path('/tmp'))
        with self.assertRaisesRegex(RuntimeError,'UHP_ARM'):
            rt.uhp_output('ctrl')
        with patch.object(rt,'uhp_authorization') as auth:
            with self.assertRaisesRegex(RuntimeError,'UHP_CLI_ARM'):
                rt.uhp_runtime_main(['ctrl'])
            auth.assert_not_called()
