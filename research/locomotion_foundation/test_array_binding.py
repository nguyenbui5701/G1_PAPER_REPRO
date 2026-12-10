"""Pure JAX array fixtures on CPU. No model import, simulator or SGD."""
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace
from .native_binding import mjx_contact_witness,fresh_boundary
from .learning_contract import command_hooks,residual_array


class ArrayBindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse only the pinned R4 process-local compatibility shim, never
        # the historical trainer, launcher, markers, or native dispatcher.
        if os.environ.get('JAX_PLATFORMS')!='cpu' or 'jax' in sys.modules or 'jaxlib' in sys.modules:
            raise RuntimeError('LF0 requires a fresh explicit CPU test process')
        root=Path(__file__).resolve().parents[2]
        shim=root.parent/'G1_M4_0_G1_PPO_ONE_UPDATE_SMOKE_V1'/'nvcc_compat.py'
        raw=shim.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if digest!='c92cd0f79e04acc409c4d0d52c7b1cc2c5b71822aafbd1e4d957a949f5044e8f':
            raise RuntimeError('LF0 NVCC compatibility source identity')
        module=ModuleType('lf0_pinned_nvcc_compat')
        module.__file__=str(shim)
        exec(compile(raw,str(shim),'exec'),module.__dict__)
        receipt=module.apply()
        print('LF0_NVCC_COMPAT',json.dumps(dict(shim_sha256=digest,receipt=receipt),sort_keys=True),flush=True)
        import jax
        import jaxlib
        import jax.numpy as jp
        if jax.__version__!= '0.4.35' or jaxlib.__version__!='0.4.35' or jax.default_backend()!='cpu':
            raise RuntimeError('LF0 pinned CPU backend mismatch')
        print('LF0_CPU_PIN_PASS',jax.__version__,jaxlib.__version__,jax.devices(),flush=True)
        cls.jax,cls.jp=jax,jp


    def test_spatial_ordered_accumulation_jit_vmap(self):
        import numpy as np
        from .model_binding import ordered_normal_sum,ordered_body_add,ordered_body_tree
        jax,jp=self.jax,self.jp
        p=jp.asarray([1e8,1.,-1e8,2.],dtype=jp.float32)
        normal=jax.jit(lambda x:ordered_normal_sum(jax,jp,x,4))
        self.assertEqual(float(normal(p)),2.)
        self.assertEqual(np.asarray(jax.jit(jax.vmap(normal))(jp.stack((p,p)))).tolist(),[2.,2.])
        # R6 N2_02 pre-solver rows 64:80, exact persisted Float32 inputs.
        raw=jp.asarray([[12.331265449523926,30.189435958862305,16.513084411621094,26.007598876953125],
                        [21.568086624145508,0.,0.,8.893776893615723],
                        [13.021929740905762,30.856781005859375,25.90854835510254,17.970027923583984],
                        [22.25893783569336,0.,9.209183692932129,.8561318516731262]],jp.float32)
        nested=jax.jit(lambda x:ordered_normal_sum(jax,jp,jax.vmap(normal)(x),4))
        self.assertEqual(float(nested(raw)),235.5847930908203)
        ids=jp.asarray([1,1,2,1],dtype=jp.int32)
        base=jp.zeros((3,6),jp.float32)
        rows=jp.zeros((4,6),jp.float32).at[:,0].set(p)
        add=jax.jit(lambda x:ordered_body_add(jax,jp,base,ids,x))
        expected=np.zeros((3,6),np.float32)
        for i,x in zip(np.asarray(ids),np.asarray(rows)):expected[i]+=x
        np.testing.assert_array_equal(add(rows),expected)
        np.testing.assert_array_equal(jax.jit(jax.vmap(add))(jp.stack((rows,rows))),np.stack((expected,expected)))
        parents=jp.asarray([0,0,1],jp.int32)
        tree=jax.jit(lambda x:ordered_body_tree(jax,jp,x,parents))
        expected[1]+=expected[2];expected[0]+=expected[1]
        np.testing.assert_array_equal(tree(add(rows)),expected)
        np.testing.assert_array_equal(jax.jit(jax.vmap(tree))(jp.stack((add(rows),add(rows)))),np.stack((expected,expected)))

    def test_euler_substep_evidence_no_extra_integration(self):
        from typing import NamedTuple
        from .native_binding import euler_step_evidence, SUBSTEP_EXCESS_FIELDS
        jax,jp=self.jax,self.jp
        class Data(NamedTuple):
            qpos: object
            qvel: object
            ctrl: object
            forwards: object
            integrations: object
            def replace(self,**kw): return self._replace(**kw)
        d=Data(jp.zeros(29),jp.ones(29),jp.zeros(29),jp.int32(0),jp.int32(0))
        def forward(m,d): return d.replace(forwards=d.forwards+1)
        def euler(m,d): return d.replace(qpos=d.qpos+d.qvel,integrations=d.integrations+1)
        def sample(d):
            row={k:jp.maximum(d.qpos-4,0) for k in SUBSTEP_EXCESS_FIELDS}
            return dict(**row,foot_foot_contact=d.qpos[0]==3,non_foot_floor_contacts=jp.int32(0))
        def run(mode):
            return euler_step_evidence(jax,jp,forward,euler,None,d,jp.ones(29),10,sample,qualification_only=mode)
        q,a=run(True)
        p,b=run(False)
        self.assertEqual(int(q.forwards),10)
        self.assertEqual(int(q.integrations),10)
        self.assertTrue(bool(jp.all(q.qpos==p.qpos)))
        self.assertEqual(int(a['count']),10)
        self.assertEqual(int(a['foot_foot_ticks']),1)
        self.assertEqual(float(a['maxima']['joint_excess'][0]),5.)
        self.assertEqual(int(a['positive_counts']['joint_excess'][0]),5)
        self.assertEqual(a['trace']['joint_excess'].shape,(10,29))
        self.assertNotIn('trace',b)

    def test_matched_euler_scan_reference_and_instrumented(self):
        from typing import NamedTuple
        import numpy as np
        from .native_binding import paired_euler_states,SUBSTEP_EXCESS_FIELDS
        from .fullstate import compare_actual_trees
        jax,jp=self.jax,self.jp
        class Data(NamedTuple):
            qpos: object
            qvel: object
            ctrl: object
            efc_type: object
            forwards: object
            integrations: object
            def replace(self,**kw):return self._replace(**kw)
        d=Data(jp.zeros(29),jp.ones(29),jp.zeros(29),np.array([1,6,6],dtype=np.int64),jp.int32(0),jp.int32(0))
        m=SimpleNamespace(actuator_ctrlrange=jp.stack((-jp.ones(29),jp.ones(29)),axis=1))
        def forward(m,d):return d.replace(forwards=d.forwards+1)
        def euler(m,d):return d.replace(qpos=d.qpos+d.qvel,integrations=d.integrations+1)
        def step(m,d):return euler(m,forward(m,d))
        def sample(d):
            return dict(**{k:jp.maximum(d.qpos-4,0) for k in SUBSTEP_EXCESS_FIELDS},
                        foot_foot_contact=d.qpos[0]==3,non_foot_floor_contacts=jp.int32(0))
        target=jp.zeros(29,dtype=jp.float32)
        r=paired_euler_states(jax,jp,step,forward,euler,m,d,target,sample)
        for k in ('original','instrumented','original_view','instrumented_view'):
            self.assertEqual(np.asarray(r[k].efc_type).dtype,np.dtype('int32'))
            np.testing.assert_array_equal(r[k].efc_type,d.efc_type)
            self.assertEqual(int(r[k].integrations),10)
            self.assertEqual(int(r[k].forwards),11 if k.endswith('_view') else 10)
        self.assertTrue(compare_actual_trees(jax,np,r['original'],r['instrumented'])['exact'])
        self.assertTrue(compare_actual_trees(jax,np,r['original_view'],r['instrumented_view'])['exact'])
        self.assertEqual(int(r['substeps']['count']),10)
        def wrong_step(m,d):
            x=step(m,d)
            return x.replace(qpos=x.qpos+jp.float32(.125))
        wrong=paired_euler_states(jax,jp,wrong_step,forward,euler,m,d,target,sample)
        report=compare_actual_trees(jax,np,wrong['original'],wrong['instrumented'])
        self.assertGreater(max(x['max_abs_error'] for x in report['leaves']),1e-6)
        self.assertEqual(int(d.integrations),0)
        self.assertEqual(np.asarray(d.efc_type).dtype,np.dtype('int64'))
        with self.assertRaises(ValueError):
            paired_euler_states(jax,jp,step,forward,euler,m,
                d.replace(efc_type=np.array([4294967297,6,6],dtype=np.int64)),target,sample)

    def test_fullstate_comparator_keeps_inactive_contact_leaves(self):
        import numpy as np
        from .fullstate import compare_actual_trees
        jax,jp=self.jax,self.jp
        a=dict(contact=dict(dist=jp.ones(4),pos=jp.zeros((4,3))),efc_type=np.array([6],dtype=np.int64))
        b=dict(contact=dict(dist=jp.ones(4),pos=jp.ones((4,3))),efc_type=np.array([6],dtype=np.int32))
        with self.assertRaises(ValueError):compare_actual_trees(jax,np,a,b)
        b['efc_type']=a['efc_type']
        report=compare_actual_trees(jax,np,a,b)
        self.assertFalse(report['exact'])
        self.assertEqual(max(x['max_abs_error'] for x in report['leaves']),1.)

    def test_dynamic_reset_projection_preserves_rng_and_joints(self):
        from typing import NamedTuple
        import numpy as np
        from .source_projection import project_geometry_reset,project_dynamic_reset
        jax,jp=self.jax,self.jp
        class Data(NamedTuple):
            qpos: object
            qvel: object
        source=('def reset(self,rng):\n'
                '    rng,key = jax.random.split(rng)\n'
                '    qpos = jax.random.uniform(key,(36,))\n'
                '    rng,key = jax.random.split(rng)\n'
                '    qvel = jp.zeros(35).at[:6].set(jax.random.uniform(key,(6,),minval=-.5,maxval=.5))\n'
                '    data = mjx_env.init(self.mjx_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:])\n'
                '    assignment = jp.int32(0)\n'
                '    reset_load = jp.ones(2)\n'
                '    info = {\n'
                '        "lf0_assignment": assignment,\n'
                '    }\n'
                '    return data,info,rng\n')
        r4=project_geometry_reset(source)
        r6=project_dynamic_reset(r4)
        self.assertEqual(r6.count('mjx_env.init('),1)
        self.assertEqual(r6.count('jax.random.'),source.count('jax.random.'))
        with self.assertRaises(ValueError):project_dynamic_reset(r6)
        env=SimpleNamespace(mjx_model=None,
            _lf0_align_reset=lambda q:(q.at[2].add(.01),{}),
            _lf0_reset_geometry=lambda d,p,l:dict(valid=jp.array(True)))
        def build(code):
            scope=dict(jax=jax,jp=jp,mjx_env=SimpleNamespace(init=lambda m,qpos,qvel,ctrl:Data(qpos,qvel)))
            exec(compile(code,'<synthetic-reset>','exec'),scope)
            return jax.jit(jax.vmap(lambda k:scope['reset'](env,k)))
        keys=jax.random.split(jax.random.PRNGKey(54),16)
        before,_,kb=build(r4)(keys)
        after,info,ka=build(r6)(keys)
        np.testing.assert_array_equal(before.qpos,after.qpos)
        np.testing.assert_array_equal(kb,ka)
        np.testing.assert_array_equal(before.qvel,info['lf0_reset_geometry']['sampled_qvel'])
        self.assertTrue(bool(jp.any(before.qvel[:,:6]!=0)))
        self.assertTrue(bool(jp.all(after.qvel==0)))
        self.assertTrue(bool(jp.all(info['lf0_reset_geometry']['valid'])))

    def test_batch_reset_failure_records_all_invalid_ids(self):
        from typing import NamedTuple
        import numpy as np
        from .reset_geometry import batch_reset_failure
        jax,jp=self.jax,self.jp
        class Contact(NamedTuple):
            geom: object
            dist: object
            includemargin: object
            efc_address: object
            dim: object
        class Data(NamedTuple):
            qpos: object
            qvel: object
            efc_J: object
            efc_force: object
            contact: object
        class State(NamedTuple):
            data: object
            info: object
        n=12
        c=Contact(jp.tile(jp.array([[[0,17]]]),(n,1,1)),
                  jp.full((n,1),-.004),jp.zeros((n,1)),jp.zeros((n,1),dtype=jp.int32),
                  jp.full((n,1),3,dtype=jp.int32))
        d=Data(jp.zeros((n,36)),jp.zeros((n,35)).at[11,2].set(jp.nan),
               jp.zeros((n,4,35)),jp.ones((n,4)),c)
        state=State(d,dict(lf0_reset_geometry=dict(valid=jp.ones(n,dtype=jp.bool_)),
                           lf0_contact_valid=jp.ones(n,dtype=jp.bool_)))
        eligible=jp.arange(n)<10;valid=jp.zeros(n,dtype=jp.bool_)
        r=batch_reset_failure(jax,np,state,eligible,valid)
        self.assertEqual(r['invalid_lanes'],list(range(10))+[11])
        self.assertEqual(r['nonfinite_lanes'],[11])
        self.assertEqual([x['lane'] for x in r['detailed_lanes']],list(range(8)))
        # A nonfinite lane can still be serialized as diagnostic JSON.
        r=batch_reset_failure(jax,np,state,jp.zeros(n,dtype=jp.bool_),valid)
        self.assertEqual(r['detailed_lanes'][0]['reset']['qvel'][2],'nan')
        json.dumps(r,allow_nan=False)

    def test_fresh_boundary_metadata(self):
        jax,jp=self.jax,self.jp
        old={'command':jp.int32(7),'history':jp.int32(9)}
        key=jax.random.PRNGKey(7)
        def reset(k):
            return {'command':jp.int32(1),'history':jp.int32(0)}
        state,k,ep=fresh_boundary(jax,jp,reset,old,key,jp.int32(3),jp.array(True))
        self.assertEqual(int(state['history']),0)
        self.assertEqual(int(ep),4)
        self.assertFalse(bool(jp.all(k==key)))
        state,k,ep=fresh_boundary(jax,jp,reset,old,key,jp.int32(3),jp.array(False))
        self.assertEqual(int(state['history']),9)
        self.assertEqual(int(ep),3)
        self.assertTrue(bool(jp.all(k==key)))

    def test_array_target_guard(self):
        jp=self.jp
        q=jp.zeros(29,jp.float32)
        lo=jp.full((29,),-.2618,jp.float32)
        hi=-lo
        span=jp.full((29,),.5,jp.float32)
        target,valid=residual_array(jp,jp.ones(29,jp.float32),q,lo,hi,span,span)
        self.assertTrue(bool(valid))
        self.assertTrue(bool(jp.all(target==hi)))
        _,valid=residual_array(jp,jp.full((29,),1.01,jp.float32),q,lo,hi,span,span)
        self.assertFalse(bool(valid))

    def test_command_assignment_boundary(self):
        jax,jp=self.jax,self.jp
        a=(100,0,0)
        assign,advance=command_hooks(jax,jp,[a],[(a,a,a)])
        state,cmd=assign(jax.random.PRNGKey(3))
        self.assertAlmostEqual(float(cmd[0]),.1,places=6)
        state={**state,'tick':jp.int32(499)}
        nxt,c=advance({'lf0_assignment':state,'command':cmd},jp.array(True))
        self.assertEqual(int(nxt['tick']),499)
        nxt,c=advance({'lf0_assignment':state,'command':cmd},jp.array(False))
        self.assertEqual(int(nxt['tick']),0)
        self.assertAlmostEqual(float(c[0]),.1,places=6)

    def test_contact_slot_and_velocity(self):
        jax,jp=self.jax,self.jp
        def force(m,d,i):
            return jp.stack((jp.sum(d.efc_force[i*4:(i+1)*4]),*([jp.float32(0)]*5)))
        def jac(m,d,p,b):
            row=jp.stack((b.astype(jp.float32),jp.float32(0),jp.float32(0)))[None,:]
            return row,jp.zeros_like(row)
        support=SimpleNamespace(contact_force=force,jac=jac)
        model=SimpleNamespace(ngeom=3,geom_bodyid=[0,1,2],body_mass=[0.,2.,2.],
                              opt=SimpleNamespace(cone=0,gravity=[0.,0.,-10.]))
        c=SimpleNamespace(geom=jp.array([[0,1],[2,0]],jp.int32),
                          dist=jp.array([-.01,-.01],jp.float32),
                          includemargin=jp.zeros(2,jp.float32),
                          efc_address=(0,4),dim=(3,3),pos=jp.zeros((2,3),jp.float32),
                          frame=jp.array([[[0,0,1],[1,0,0],[0,1,0]],
                                          [[0,0,-1],[1,0,0],[0,-1,0]]],jp.float32))
        d=SimpleNamespace(ncon=2,contact=c,efc_force=jp.ones(8,jp.float32),qvel=jp.ones(1,jp.float32),
                          efc_J=jp.ones((8,1),jp.float32),qacc=jp.zeros(1,jp.float32),efc_aref=jp.ones(8,jp.float32),
                          efc_type=jp.full(8,6,jp.int32))
        ids={'floor':0,'left_foot':1,'right_foot':2}
        w=mjx_contact_witness(jax,jp,support,model,d,ids,raw_trace=False)
        self.assertTrue(bool(w['valid']))
        self.assertAlmostEqual(float(w['slip']),3.)
        self.assertTrue(bool(jp.allclose(w['load_bw'],jp.array([.1,.1]))))
        d.efc_force=jp.zeros(8,jp.float32)
        self.assertFalse(bool(mjx_contact_witness(jax,jp,support,model,d,ids,raw_trace=False)['valid']))


    def test_unilateral_native_contact_jit_vmap_and_strict_reset(self):
        jax,jp=self.jax,self.jp
        # Two contact slots in opposite geom ordering; no native model.
        def force(m,d,i):
            return jp.stack((jp.sum(d.efc_force[i*4:(i+1)*4]),*([jp.float32(0)]*5)))
        def jac(m,d,p,b):
            row=jp.stack((b.astype(jp.float32),jp.float32(0),b.astype(jp.float32)))[None,:]
            return row,jp.zeros_like(row)
        support=SimpleNamespace(contact_force=force,jac=jac)
        model=SimpleNamespace(ngeom=3,geom_bodyid=[0,1,2],body_mass=[0.,2.,2.],
                              opt=SimpleNamespace(cone=0,gravity=[0.,0.,-10.]))
        c=SimpleNamespace(geom=jp.array([[0,1],[2,0]],jp.int32),
                          dist=jp.array([-.001,-.001],jp.float32),includemargin=jp.zeros(2,jp.float32),
                          efc_address=(0,4),dim=(3,3),pos=jp.zeros((2,3),jp.float32),
                          frame=jp.array([[[0,0,1],[1,0,0],[0,1,0]],
                                          [[0,0,-1],[1,0,0],[0,-1,0]]],jp.float32))
        ids={'floor':0,'left_foot':1,'right_foot':2}
        def run(lam,aref,vel,row_sign=1.):
            d=SimpleNamespace(ncon=2,contact=c,efc_force=lam,qvel=vel,
                              efc_J=jp.asarray([[1.]]*4+[[2.]]*4,jp.float32)*row_sign,
                              qacc=jp.zeros(1,jp.float32),efc_aref=aref,efc_type=jp.full(8,6,jp.int32))
            return mjx_contact_witness(jax,jp,support,model,d,ids,raw_trace=False)
        fn=jax.jit(run)
        lam=jp.asarray([1.]*4+[0.]*4,jp.float32);aref=-jp.ones(8,jp.float32);vel=jp.ones(1,jp.float32)
        w=fn(lam,aref,vel)
        self.assertTrue(bool(w['valid']))
        self.assertFalse(bool(w['reset_valid']))
        self.assertEqual(w['contact_state'].tolist(),[1,2])
        self.assertEqual(w['slip_by_foot'].tolist(),[1.,0.])
        self.assertEqual(w['load_bw'].tolist()[1],0.)
        # R11 Owner-approved dynamics-only extension: negative velocity
        # with zero multipliers and nonnegative residual is not a reset waiver.
        batch=jax.jit(jax.vmap(run))(jp.stack([lam,lam,lam]),jp.stack([aref,-aref,aref]),jp.stack([vel,vel,-vel]))
        self.assertEqual(batch['valid'].tolist(),[True,False,True])
        self.assertEqual(batch['contact_state'].tolist(),[[1,2],[3,3],[1,4]])
        self.assertEqual(batch['reset_valid'].tolist(),[False,False,False])
        approaching=fn(lam,aref,-vel)
        self.assertTrue(bool(approaching['valid']))
        self.assertFalse(bool(approaching['reset_valid']))
        self.assertEqual(approaching['contact_state'].tolist(),[1,4])
        self.assertEqual(approaching['approach_count'].tolist(),[0,1])
        self.assertEqual(approaching['proof_count'].tolist(),[0,0])
        self.assertEqual(approaching['load_bw'].tolist()[1],0.)
        self.assertEqual(approaching['slip_by_foot'].tolist(),[1.,0.])
        self.assertFalse(bool(fn(lam,-aref,-vel)['valid']))
        # Negative geometric velocity with positive Jacobian row velocity
        # is unresolved, not a class-4 certificate.
        mismatch=fn(lam,aref,-vel,jp.float32(-1.))
        self.assertFalse(bool(mismatch['valid']))
        self.assertEqual(mismatch['contact_state'].tolist(),[3,3])
        self.assertFalse(bool(fn(lam.at[4].set(-1),aref,vel)['valid']))
        self.assertFalse(bool(fn(lam.at[4].set(jp.nan),aref,vel)['valid']))
        all_zero=fn(jp.zeros(8,jp.float32),aref,vel)
        self.assertEqual(all_zero['contact_state'].tolist(),[2,2])
        self.assertEqual(all_zero['load_bw'].tolist(),[0.,0.])
        self.assertFalse(bool(all_zero['reset_valid']))
        all_approach=fn(jp.zeros(8,jp.float32),aref,-vel)
        self.assertTrue(bool(all_approach['valid']))
        self.assertFalse(bool(all_approach['reset_valid']))
        self.assertEqual(all_approach['contact_state'].tolist(),[4,4])
        self.assertEqual(all_approach['load_bw'].tolist(),[0.,0.])
        self.assertEqual(all_approach['slip_by_foot'].tolist(),[0.,0.])
