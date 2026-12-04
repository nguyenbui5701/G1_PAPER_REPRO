import unittest
from . import production as p


class Env:
    pass


def fixture():
    c=p._Constructor();c.env_type=Env;e=Env();cfg=object()
    ctx=dict(constructor_attempted=False,environment=None,config=cfg,env_type=Env)
    calls=[]
    def init(env,*,arm,config):
        calls.append('init');env._PTRHeldCoverageJoystick__ptr_arm=arm;c.claim(env,config)
        env._r12_red_timing=True;env._r12=True;env._h4_arm='control';env._m463_stage='easy_repeat_support';env._ffe=False;env._mj_model=object()
    def layout(env,model):
        assert model is env._mj_model;calls.append('layout')
    return c,e,cfg,ctx,calls,init,layout


class Tests(unittest.TestCase):



    def test_r5g1_scope_marker_and_exact_leaf(self):
        import numpy as np
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        scope=p.r5g1_scope()
        self.assertEqual(scope['paired_native_steps'],524288)
        old=b'header\n'+p.R5F_R4_MARKER+b'{"old":true}\n'
        auth=dict(id='H4-M42-CAP1-R5G1',source_head='1'*40,launcher_sha256='2'*64,
                  parent_sha256=PARENT_SHA,output=str(p.R5G1_OUT),scope=scope,training_authorized=False)
        new=old.replace(p.R5F_R4_MARKER,p.R5G1_CLOSED)+p.R5G1_MARKER+canonical(auth)
        with patch.object(p,'R5G1_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5g1_marker(old,new,'1'*40,'2'*64),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true')):
                with self.assertRaises(RuntimeError):p.r5g1_marker(old,bad,'1'*40,'2'*64)
        mask=np.array([True,False])
        a=np.array([[0.,1.],[2.,3.]],np.float32);b=a.copy();b[1,0]=4.
        self.assertTrue(p.r5g1_leaf_ok(np,a,b,mask))
        b[0,0]=-0.
        self.assertFalse(p.r5g1_leaf_ok(np,a,b,mask))
        b=a.copy();b[1,0]=np.nan
        self.assertFalse(p.r5g1_leaf_ok(np,a,b,mask))
        self.assertIs(p.PRODUCTION_RELEASE_READY,True)

    def test_r5g1_trace_replay(self):
        import base64
        from .core import lane_plan
        enc=lambda n:base64.b64encode(n.to_bytes(1024,'little')).decode('ascii')
        z=enc(0);full=enc((1<<8192)-1)
        rows=[dict(tick=i,protected_rows=7680,learning_rows=512,
            protected_events=0,learning_events=0,protected_repeat=0,learning_repeat=0,
            boundary=8192 if i==1 else 0,done=0,truncation=0,
            learning_boundary=512 if i==1 else 0,compared_leaves=522,
            masks=[full if i==1 else z,z,z,z,z]) for i in range(1,33)]
        self.assertEqual(p.r5g1_replay(rows)[1],'FULL_SHAPE_COVERAGE_HOLD')
        l=set(lane_plan()['learning']);one=next(iter(l));other=next(i for i in range(8192) if i not in l)
        rows[16].update(protected_events=1,learning_events=1)
        rows[16]['masks'][1]=enc((1<<one)|(1<<other))
        counts,status=p.r5g1_replay(rows)
        self.assertEqual(status,'FULL_SHAPE_SCHEDULER_PASS')
        self.assertEqual(counts['protected_rows'],245760)
        for key,val in [('protected_rows',7679),('learning_repeat',1),('compared_leaves',521),('boundary',1),
                        ('learning_events',0),('masks',[z]*5)]:
            bad=[dict(row) for row in rows];bad[16][key]=val
            with self.assertRaises(RuntimeError):p.r5g1_replay(bad)


    def test_r5g_r4_rejects_unpinned_evidence(self):
        with self.assertRaisesRegex(RuntimeError,'R5G_R4_SHA'):
            p.r5g_r4_bytes_gate({})
        raw={k:b'changed' for k in p.R5G_R4_PASS_SHA}
        with self.assertRaisesRegex(RuntimeError,'R5G_R4_SHA'):
            p.r5g_r4_bytes_gate(raw)

    def test_r5g_production_scheduler_route_is_held(self):
        self.assertEqual(p.scheduler_revision_for_context(dict(
            qualification_role='CAP1_PRODUCTION',training_authorized=True)),'R1')
        self.assertEqual(p.scheduler_revision_for_context(dict(
            qualification_role='CAP1_WRAPPED_DIFFERENTIAL',training_authorized=False,r5f_revision='R4')),'R1')
        self.assertIsNone(p.scheduler_revision_for_context(dict(qualification_role='CAP1_NATIVE_EDGE')))
        for ctx in (dict(qualification_role='CAP1_PRODUCTION',training_authorized=False),
                    dict(qualification_role='CAP1_PRODUCTION',training_authorized=True,r5f_revision='R4'),
                    dict(qualification_role='CAP1_WRAPPED_DIFFERENTIAL',training_authorized=True,r5f_revision='R4')):
            with self.assertRaises(RuntimeError):
                p.scheduler_revision_for_context(ctx)
        self.assertIs(p.PRODUCTION_RELEASE_READY,True)

    def test_r5f_r4_held_coverage_scope(self):
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        from .core import lane_plan
        plan=lane_plan()
        old_ids=p.r5f_protected_ids(plan)
        ids=p.r5f_protected_ids(plan,offset=8)
        self.assertEqual(len(ids),8)
        self.assertFalse(set(ids)&(set(old_ids)|set(plan['learning'])))
        self.assertEqual(ids,tuple(i for i in range(8192) if i not in set(plan['learning']))[8:16])
        with self.assertRaises(RuntimeError):p.r5f_protected_ids(plan,offset=1)
        scope=dict(reset_lanes=8,ticks=1536,paired_native_steps=24576,
                   optimizer_updates=0,prephysics_prefix_pairs=1,protected_offset=8)
        self.assertEqual(p.r5f_revision_scope('R4'),scope)
        self.assertEqual(p.r5f_r3_scope()['ticks'],608)
        old=b'header\n'+p.R5F_R3_MARKER+b'{"historical":true}\n'
        source='1'*40;launcher='2'*64
        auth=dict(id='H4-M42-CAP1-R5F-R4',source_head=source,launcher_sha256=launcher,
            parent_sha256=PARENT_SHA,output=str(p.R5F_R4_OUT),scope=scope,training_authorized=False)
        new=old.replace(p.R5F_R3_MARKER,p.R5F_R4_CLOSED)+p.R5F_R4_MARKER+canonical(auth)
        with patch.object(p,'R5F_R4_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5f_r4_marker(old,new,source,launcher),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true'),new+b'\n'):
                with self.assertRaises(RuntimeError):p.r5f_r4_marker(old,bad,source,launcher)
        d='a'*64
        trace=[[d,d,0,0,0,0,0] for _ in range(1536)]
        trace[0][2]=255
        trace[1][3]=1
        trace[2][6]=2
        trace[3][2]=2
        self.assertEqual(p.r5f_replay_trace(trace,ticks=1536)[1],'WRAPPED_COVERAGE_HOLD')
        trace[4][3]=trace[4][4]=1
        self.assertEqual(p.r5f_replay_trace(trace,ticks=1536)[1],'WRAPPED_DIFFERENTIAL_PASS')
        with self.assertRaises(RuntimeError):p.r5f_replay_trace(trace)
        trace[-1][1]='b'*64
        with self.assertRaises(RuntimeError):p.r5f_replay_trace(trace,ticks=1536)

    def test_r5f_r3_held_marker_scope(self):
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        old=b'header\n'+p.R5F_R2E_MARKER+b'{"historical":true}\n'
        source='1'*40;launcher='2'*64
        scope=dict(reset_lanes=8,ticks=608,paired_native_steps=9728,optimizer_updates=0,prephysics_prefix_pairs=1)
        self.assertEqual(p.r5f_revision_scope('R3'),scope)
        auth=dict(id='H4-M42-CAP1-R5F-R3',source_head=source,launcher_sha256=launcher,
            parent_sha256=PARENT_SHA,output=str(p.R5F_R3_OUT),scope=scope,training_authorized=False)
        new=old.replace(p.R5F_R2E_MARKER,p.R5F_R3_CLOSED)+p.R5F_R3_MARKER+canonical(auth)
        with patch.object(p,'R5F_R3_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5f_r3_marker(old,new,source,launcher),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true'),new+b'\n'):
                with self.assertRaises(RuntimeError):p.r5f_r3_marker(old,bad,source,launcher)
        self.assertEqual(len(p.R5F_R2E_PASS_SHA),5)
        self.assertNotEqual(p.R5F_R3_OUT,p.R5F_R2E_OUT)

    def test_r5f_r2e_held_marker_flag_phases(self):
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        old=b'header\n'+p.R5F_R2D_MARKER+b'{"historical":true}\n'
        source='1'*40;launcher='2'*64
        auth=dict(id='H4-M42-CAP1-R5F-R2E',source_head=source,launcher_sha256=launcher,
            parent_sha256=PARENT_SHA,output=str(p.R5F_R2E_OUT),scope=p.r5f_r2_scope(),training_authorized=False)
        new=old.replace(p.R5F_R2D_MARKER,p.R5F_R2E_CLOSED)+p.R5F_R2E_MARKER+canonical(auth)
        with patch.object(p,'R5F_R2E_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5f_r2e_marker(old,new,source,launcher),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true'),new+b'\n'):
                with self.assertRaises(RuntimeError):p.r5f_r2e_marker(old,bad,source,launcher)
        self.assertEqual(p.r5f_revision_scope('R2E'),p.r5f_r2_scope())
        self.assertEqual(p.r5f_r2e_flag({'XLA_FLAGS':p.R5F_R2E_FLAG}),p.R5F_R2E_FLAG)
        for bad in ({},{'XLA_FLAGS':p.R5F_R2D_FLAG},
                    {'XLA_FLAGS':p.R5F_R2E_FLAG+',scatter_expander'},
                    {'XLA_FLAGS':p.R5F_R2E_FLAG.replace('true','false')}):
            with self.assertRaisesRegex(RuntimeError,'R5F_R2E_EXECUTION_FLAG'):p.r5f_r2e_flag(bad)
        ctx=dict(r5f_revision='R2E')
        with patch('builtins.print'):
            for stage in p.R5F_R2E_PHASES:p.r5f_r2e_phase(ctx,stage)
            with self.assertRaises(RuntimeError):p.r5f_r2e_phase(ctx,p.R5F_R2E_PHASES[-1])
            p.r5f_r2e_phase(dict(r5f_revision='R2D'),'ignored')
        raw=b''.join(('CAP1_R5F_R2E_PHASE '+s+'\n').encode() for s in p.R5F_R2E_PHASES)
        self.assertEqual(p.r5f_r2e_log_phases(raw),p.R5F_R2E_PHASES)
        self.assertEqual(p.r5f_r2e_log_phases(b''),())
        with self.assertRaises(RuntimeError):p.r5f_r2e_log_phases(raw+raw)


    def test_r5f_r2d_witness_gate(self):
        import copy
        row=lambda n:dict(exact=True,tree_equal=True,first_leaves=n,second_leaves=n,
            byte_mismatches=0,schema_mismatches=0,first_nonfinite=0,second_nonfinite=0)
        w=dict(status='OUTPUT_EXACT_FINITE',input_first=row(729),input_second=row(729),output=row(522))
        self.assertTrue(p.r5f_r2d_witness_gate(w))
        for key,field,value in (('input_first','first_leaves',728),
                ('input_second','byte_mismatches',1),('output','second_leaves',521),
                ('output','first_nonfinite',1),('output','exact',False)):
            bad=copy.deepcopy(w);bad[key][field]=value
            with self.assertRaisesRegex(RuntimeError,'R5F_R2D_STRICT_WITNESS'):
                p.r5f_r2d_witness_gate(bad)


    def test_r5f_r2d_marker_and_flag(self):
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        old=b'header\n'+p.R5F_R2C_MARKER+b'{"historical":true}\n'
        source='1'*40;launcher='2'*64;scope=p.r5f_r2d_scope()
        self.assertEqual(scope,p.r5f_r2_scope())
        self.assertEqual(p.r5f_revision_scope('R2D'),scope)
        auth=dict(id='H4-M42-CAP1-R5F-R2D',source_head=source,launcher_sha256=launcher,
            parent_sha256=PARENT_SHA,output=str(p.R5F_R2D_OUT),scope=scope,training_authorized=False)
        new=old.replace(p.R5F_R2C_MARKER,p.R5F_R2D_CLOSED)+p.R5F_R2D_MARKER+canonical(auth)
        with patch.object(p,'R5F_R2D_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5f_r2d_marker(old,new,source,launcher),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true'),new+b'\n',
                        new.replace(b'"reference_native_steps":16',b'"reference_native_steps":17')):
                with self.assertRaises(RuntimeError):p.r5f_r2d_marker(old,bad,source,launcher)
        self.assertEqual(p.r5f_r2d_flag({'XLA_FLAGS':p.R5F_R2D_FLAG}),p.R5F_R2D_FLAG)
        for bad in ({},{'XLA_FLAGS':''},{'XLA_FLAGS':'--xla_gpu_deterministic_ops=false'},
                    {'XLA_FLAGS':p.R5F_R2D_FLAG+' --other=true'}):
            with self.assertRaisesRegex(RuntimeError,'R5F_R2D_EXECUTION_FLAG'):p.r5f_r2d_flag(bad)


    def test_r5f_r2c_model_lifetime(self):
        from types import SimpleNamespace as S
        class Tracer: pass
        fake=S(core=S(Tracer=Tracer),tree_util=S(
            tree_flatten_with_path=lambda x: (list(enumerate(x)),None),keystr=str))
        model=object();batch=object()
        env=S(_mjx_model=model);dr=S(_mjx_model_v=batch)
        def trace():
            env._mjx_model=Tracer()
            return 'result'
        for label in ('reset','compile'):
            self.assertEqual(p.r5f_model_call(fake,env,dr,trace,label),'result')
            self.assertIs(env._mjx_model,model)
            self.assertIs(dr._mjx_model_v,batch)
        def failure():
            trace()
            raise ValueError('original')
        with self.assertRaisesRegex(ValueError,'original'):
            p.r5f_model_call(fake,env,dr,failure,'compile')
        self.assertIs(env._mjx_model,model)
        with self.assertRaisesRegex(RuntimeError,'R5F_R2C_TRACER fixture 1'):
            p.r5f_require_concrete(fake,(model,Tracer()),'fixture')
        env._mjx_model=Tracer()
        with self.assertRaisesRegex(RuntimeError,'R5F_R2C_TRACER reset before'):
            p.r5f_model_call(fake,env,dr,lambda:self.fail('called'),'reset')
        env._mjx_model=model
        def bad_dr():
            trace()
            dr._mjx_model_v=object()
        with self.assertRaisesRegex(RuntimeError,'R5F_R2C_DR_IDENTITY'):
            p.r5f_model_call(fake,env,dr,bad_dr,'compile')
        self.assertIs(env._mjx_model,model)

    def test_r5f_r2c_marker_and_scope(self):
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        old=b'header\n'+p.R5F_R2_MARKER+b'{"historical":true}\n'
        source='1'*40;launcher='2'*64;scope=p.r5f_r2c_scope()
        self.assertEqual(scope,p.r5f_r2_scope())
        self.assertEqual(p.r5f_revision_scope('R2C'),scope)
        auth=dict(id='H4-M42-CAP1-R5F-R2C',source_head=source,launcher_sha256=launcher,
            parent_sha256=PARENT_SHA,output=str(p.R5F_R2C_OUT),scope=scope,training_authorized=False)
        new=old.replace(p.R5F_R2_MARKER,p.R5F_R2C_CLOSED)+p.R5F_R2C_MARKER+canonical(auth)
        with patch.object(p,'R5F_R2C_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5f_r2c_marker(old,new,source,launcher),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true'),new+b'\n',
                        new.replace(b'"reference_native_steps":16',b'"reference_native_steps":17')):
                with self.assertRaises(RuntimeError):p.r5f_r2c_marker(old,bad,source,launcher)

    def test_r5f_r2_marker_and_scope(self):
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        old=b'header\n'+p.R5F_R1_MARKER+b'{"historical":true}\n'
        source='1'*40;launcher='2'*64
        scope=p.r5f_r2_scope()
        self.assertEqual(scope,dict(reset_lanes=8,reference_native_steps=16,paired_native_steps=0,
            prephysics_prefix_pairs=0,optimizer_updates=0,ticks=1))
        self.assertEqual(p.r5f_revision_scope('R2'),scope)
        self.assertEqual(p.r5f_revision_scope('R1'),p.r5f_r1_scope())
        self.assertEqual(p.r5f_revision_scope(None),p.r5f_scope())
        with self.assertRaises(RuntimeError):p.r5f_revision_scope('INVALID')
        auth=dict(id='H4-M42-CAP1-R5F-R2',source_head=source,launcher_sha256=launcher,
            parent_sha256=PARENT_SHA,output=str(p.R5F_R2_OUT),scope=scope,training_authorized=False)
        new=old.replace(p.R5F_R1_MARKER,p.R5F_R2_CLOSED)+p.R5F_R2_MARKER+canonical(auth)
        with patch.object(p,'R5F_R2_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5f_r2_marker(old,new,source,launcher),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true'),new+b'\n',
                        new.replace(b'"reference_native_steps":16',b'"reference_native_steps":17')):
                with self.assertRaises(RuntimeError):p.r5f_r2_marker(old,bad,source,launcher)
        with self.assertRaises(RuntimeError):p.r5f_r2_marker(old,new,source,launcher)

    def test_r5f_r2_reference_held(self):
        with self.assertRaisesRegex(RuntimeError,'R5F_CONTEXT'):
            p.r5f_r2_reference(None,None,None,None,None,None,None,None,None,None,None)

    def test_r5f_repeat_witness_held(self):
        import json
        import numpy as np
        from types import SimpleNamespace as S
        fake=S(device_get=lambda x:x,tree_util=S(
            tree_flatten_with_path=lambda x:(sorted(x.items()),tuple(sorted(x))),
            keystr=lambda x:x))
        snap=lambda x:p.r5f_repeat_snapshot(fake,np,x)
        a=np.array([0.,1.],np.float32)
        inp=snap({'state':a,'model':np.array([np.inf],np.float32)})
        first=snap({'qpos':a,'empty':np.zeros((8,0),np.float32)})
        self.assertEqual(p.r5f_repeat_witness(inp,inp,inp,first,first)['status'],'OUTPUT_EXACT_FINITE')
        a[0]=-0.
        changed=snap({'state':a,'model':np.array([np.inf],np.float32)})
        second=snap({'qpos':a,'empty':np.zeros((8,0),np.float32)})
        self.assertEqual(p.r5f_repeat_witness(inp,changed,inp,first,first)['status'],'INPUT_CHANGED')
        result=p.r5f_repeat_witness(inp,inp,inp,first,second)
        self.assertEqual(result['status'],'OUTPUT_BYTES_DIFFER')
        self.assertEqual(result['output']['byte_mismatches'],1)
        self.assertEqual(result['output']['details'][0]['path'],'qpos')
        self.assertFalse(result['training_authorized'])
        json.dumps(result,allow_nan=False)
        bad=snap({'qpos':np.array([np.nan,np.inf],np.float32),'empty':np.zeros((8,0),np.float32)})
        result=p.r5f_repeat_witness(inp,inp,inp,bad,bad)
        self.assertEqual(result['status'],'OUTPUT_NONFINITE')
        self.assertEqual(result['output']['first_nonfinite'],2)
        schema=snap({'qpos':a.astype(np.float64),'empty':np.zeros((8,0),np.float32)})
        self.assertEqual(p.r5f_repeat_witness(inp,inp,inp,first,schema)['status'],'OUTPUT_SCHEMA_MISMATCH')
        self.assertEqual(p.r5f_repeat_witness(inp,inp,inp,first,snap({'qpos':a}))['status'],'OUTPUT_SCHEMA_MISMATCH')
        many=snap({str(i):np.int32(i) for i in range(20)})
        other=snap({str(i):np.int32(i+1) for i in range(20)})
        result=p.r5f_repeat_witness(inp,inp,inp,many,other)
        self.assertEqual(result['output']['byte_mismatches'],20)
        self.assertEqual(len(result['output']['details']),16)
        with self.assertRaisesRegex(RuntimeError,'R5F_REPEAT_OBJECT'):
            snap({'bad':np.array([object()],dtype=object)})


    def test_r5f_r1_projection_and_prefix(self):
        from unittest.mock import patch
        from . import adapters
        source=("def step(self,state,action):\n"
                "    info = dict(state.info)\n"
                "    if 'cap1_lane' not in info:\n"
                "        return CoverageJoystick.step(self,state,action)\n"
                "    after = super(CoverageJoystick,self).step(state, action)\n"
                "    return after\n")
        with patch.object(adapters,'project_step',return_value=source):
            out=p.r5f_r1_projection(b'fixture')
        line="    state = state.replace(info={k:v for k,v in state.info.items() if k not in _cap1_fields})\n"
        self.assertEqual(out.replace(line,''),source)
        prefix=p.r5f_r1_prefix(out,'    after = super(CoverageJoystick,self).step(state, action)\n',True)
        self.assertNotIn('CoverageJoystick.step(',prefix)
        self.assertNotIn('super(',prefix)
        self.assertIn('world_delta=world_delta',prefix)
        self.assertIn('if k not in _cap1_fields',prefix)
        for bad in ('def step(): pass\n',source+source):
            with patch.object(adapters,'project_step',return_value=bad):
                with self.assertRaises(RuntimeError):p.r5f_r1_projection(b'fixture')
        self.assertEqual(p.r5f_r1_scope()['paired_native_steps'],9728)
        self.assertEqual(p.r5f_r1_scope()['repeatability_native_steps'],8)
        self.assertEqual(p.r5f_r1_scope()['optimizer_updates'],0)

    def test_r5f_r1_marker(self):
        from unittest.mock import patch
        from .qualification import blob
        from .qualification_admission import canonical
        from .checkpoint import PARENT_SHA
        old=b'header\n'+p.R5F_MARKER+b'{"historical":true}\n'
        source='1'*40;launcher='2'*64
        auth=dict(id='H4-M42-CAP1-R5F-R1',source_head=source,launcher_sha256=launcher,
            parent_sha256=PARENT_SHA,output=str(p.R5F_R1_OUT),scope=p.r5f_r1_scope(),training_authorized=False)
        new=old.replace(p.R5F_MARKER,p.R5F_R1_CLOSED)+p.R5F_R1_MARKER+canonical(auth)
        with patch.object(p,'R5F_R1_ROOT_BLOB',blob(old)):
            self.assertEqual(p.r5f_r1_marker(old,new,source,launcher),auth)
            for bad in (old,new+b'OTHER_GO: x\n',new.replace(b'false',b'true'),new+b'\n'):
                with self.assertRaises(RuntimeError):p.r5f_r1_marker(old,bad,source,launcher)
        with self.assertRaises(RuntimeError):p.r5f_r1_marker(old,new,source,launcher)

    def test_r5f_stop_witness(self):
        import numpy as np
        from types import SimpleNamespace as S
        class State:
            def __init__(self,info,data):
                self.info=info;self.data=data
            def replace(self,**kw):
                return State(kw.get('info',self.info),self.data)
        def flatten(x):
            return ([('.data.qpos',x.data)]+[(".info['"+k+"']",v)
                    for k,v in sorted(x.info.items())],tuple(sorted(x.info)))
        fake=S(tree_util=S(tree_flatten_with_path=flatten,keystr=lambda x:x))
        x=np.zeros((8,36),np.float32);y=x.copy();y[2,4]=1
        info={'m463_event':np.zeros(8,np.int32)}
        got=State(dict(info,cap1_bad=np.zeros(8,np.bool_),cap1_checked=np.ones(8,np.int32)),y)
        fields=('cap1_bad','cap1_checked')
        v=p.r5f_stop_witness(fake,np,State(info,x),got,fields,np.zeros((8,29),np.float32),1)
        self.assertTrue(v['tree_equal'])
        self.assertEqual(v['groups']['data']['mismatched'],1)
        self.assertEqual(v['groups']['data']['first_mismatch']['different_lanes'],[2])
        self.assertTrue(v['scheduler']['m463_event']['equal'])
        self.assertEqual(v['scheduler']['cap1_bad'],[False]*8)
        self.assertTrue(v['scheduler']['rng']['missing'])
        self.assertEqual(v['scheduler']['cap1_checked'],[1]*8)
        self.assertIsNone(v['scheduler']['cap1_lane'])
        self.assertEqual(len(v['action_sha256']),64)

    def test_claim_once(self):
        c,e,cfg,ctx,calls,init,layout=fixture();c.initialize(ctx,e,cfg,init,layout)
        self.assertIs(ctx['environment'],e);self.assertIsNone(c.context);self.assertEqual(calls,['init','layout'])
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,init,layout)
        self.assertEqual(calls,['init','layout'])
    def test_reject_context(self):
        c,e,cfg,ctx,calls,init,layout=fixture()
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,object(),init,layout)
        with self.assertRaises(RuntimeError):c.initialize(ctx,object(),cfg,init,layout)
        with self.assertRaises(RuntimeError):c.claim(e,cfg)
        self.assertEqual(calls,[]);self.assertFalse(ctx['constructor_attempted'])
    def test_fail_consumed(self):
        c,e,cfg,ctx,calls,init,layout=fixture()
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,lambda *a,**k:None,layout)
        self.assertTrue(ctx['constructor_attempted']);self.assertIsNone(c.context)
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,init,layout)
    def test_flags(self):
        c,e,cfg,ctx,calls,init,layout=fixture()
        def bad(*a,**k):init(*a,**k);e._ffe=True
        with self.assertRaises(RuntimeError):c.initialize(ctx,e,cfg,bad,layout)
        self.assertEqual(calls,['init']);self.assertIsNone(c.context)
    def test_r4_evidence(self):
        import tempfile
        import shutil
        from pathlib import Path
        root=Path(p.__file__).resolve().parents[3]
        accepted=p.read_r4_evidence(root)
        self.assertEqual(accepted['status'],'R4_EVIDENCE_ACCEPTED')
        self.assertTrue(accepted['disposable_learning_verified'])
        for key in ('native_scheduler_verified','production_typed_restore_verified','production_peak_vram_verified','training_authorized','promotion_authorized'):
            self.assertIs(accepted[key],False)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/p.R4_EVIDENCE
            dest.parent.mkdir(parents=True)
            shutil.copytree(root/p.R4_EVIDENCE,dest)
            for name in p.R4_PINS:
                target=dest/name
                raw=target.read_bytes()
                target.write_bytes(raw+b'x')
                with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_R4_SHA'):
                    p.read_r4_evidence(tmp)
                target.write_bytes(raw)
            target=dest/'attempt.json'
            target.unlink()
            target.symlink_to(root/p.R4_EVIDENCE/'attempt.json')
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_R4_FILE'):
                p.read_r4_evidence(tmp)

    def test_scheduler_cases(self):
        for support,phase in ((0,0),(1,1),(2,1),(3,2)):
            cases=p.scheduler_cases(phase,support)
            self.assertEqual(len(cases),10)
            for name,boundary,age,count,due,direction,target,nominal,event,repeat in cases:
                side={2:1,3:2}.get(direction,0)
                matched=support==side if count and side else target in (0,phase)
                actual=not boundary and not nominal and age>=due and (matched or age>=due+8) and count<2
                self.assertEqual(int(actual),event,(support,name))
                self.assertEqual(int(actual and count>0),repeat)
        for phase,support in ((2,1),(1,3),(3,0),(0,4)):
            with self.assertRaises(ValueError):p.scheduler_cases(phase,support)
    def test_scheduler_strip(self):
        from dataclasses import dataclass,replace
        @dataclass
        class State:
            info:dict
            def replace(self,**kw):return replace(self,**kw)
        s=State({'rng':object(),'cap1_lane':1})
        out=p.strip_scheduler_fields(s,('cap1_lane',))
        self.assertIs(out.info['rng'],s.info['rng'])
        self.assertIn('cap1_lane',s.info)
        for fields in ((),('cap1_lane','cap1_epoch')):
            with self.assertRaises(ValueError):p.strip_scheduler_fields(s,fields)
    def test_edge_context_collision(self):
        from unittest.mock import patch
        from . import edge_admission,qualification_admission
        with patch.object(edge_admission,'_CONTEXT',{}),patch.object(qualification_admission,'_CONTEXT',{}):
            with self.assertRaisesRegex(RuntimeError,'CONTEXT_COLLISION'):p.require_context(None)

    def test_scheduler_runtime_hold(self):
        with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):
            p.qualify_native_scheduler(None,None)

    def test_holds(self):
        from unittest.mock import patch
        with patch.object(p,'PRODUCTION_RELEASE_READY',False):
            for f in (lambda:p.require_context(None),lambda:p.make_environment(None,None),lambda:p.bind_callbacks(None,None,None,None,None),p.runtime_main):
                with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):f()


    def test_edge_r1_evidence(self):
        import shutil
        import tempfile
        from pathlib import Path
        root = Path(p.__file__).resolve().parents[3]
        accepted = p.read_edge_r1_evidence(root)
        self.assertEqual(accepted['status'],'R5B_R1_EVIDENCE_ACCEPTED')
        self.assertEqual((accepted['protected_cases'],accepted['learning_cases'],accepted['compared_leaves']),(10,4,5220))
        for k in ('wrapper_step_verified','production_native_scheduler_verified','production_typed_restore_verified',
                  'production_peak_vram_verified','training_authorized','promotion_authorized'):
            self.assertIs(accepted[k],False)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/p.EDGE_R1_EVIDENCE
            dest.parent.mkdir(parents=True)
            shutil.copytree(root/p.EDGE_R1_EVIDENCE,dest)
            for name in p.EDGE_R1_PINS:
                target = dest/name
                raw = target.read_bytes()
                target.write_bytes(raw+b'x')
                with self.assertRaisesRegex(RuntimeError,'EDGE_R1_SHA'):
                    p.read_edge_r1_evidence(tmp)
                target.write_bytes(raw)
            target = dest/'attempt.json'
            target.unlink()
            target.symlink_to(root/p.EDGE_R1_EVIDENCE/'attempt.json')
            with self.assertRaisesRegex(RuntimeError,'EDGE_R1_FILE'):
                p.read_edge_r1_evidence(tmp)



    def test_integrated_evidence(self):
        import shutil
        import tempfile
        from pathlib import Path
        root = Path(p.__file__).resolve().parents[3]
        accepted = p.read_integrated_evidence(root)
        self.assertEqual(accepted['status'],'INTEGRATED_SOURCE_EVIDENCE_ACCEPTED')
        self.assertEqual(accepted['source_head'],p.INTEGRATED_HEAD)
        self.assertEqual(accepted['compile_pass'],41)
        for k in ('production_native_scheduler_verified','production_typed_restore_verified',
                  'production_peak_vram_verified','training_authorized','promotion_authorized'):
            self.assertIs(accepted[k],False)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/p.INTEGRATED_EVIDENCE
            dest.parent.mkdir(parents=True)
            shutil.copytree(root/p.INTEGRATED_EVIDENCE,dest)
            for name in p.INTEGRATED_PINS:
                target = dest/name
                raw = target.read_bytes()
                target.write_bytes(raw+b'x')
                with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_EVIDENCE_SHA'):
                    p.read_integrated_evidence(tmp)
                target.write_bytes(raw)
            name = 'm470_h4_m42_cap1_integrated_source_qual_outer.receipt.json'
            target = dest/name
            target.unlink()
            target.symlink_to(root/p.INTEGRATED_EVIDENCE/name)
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_EVIDENCE_FILE'):
                p.read_integrated_evidence(tmp)
            target.unlink()
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_EVIDENCE_FILE'):
                p.read_integrated_evidence(tmp)


    def test_production_delta(self):
        required='research/active_recovery/cap1/production.py'
        p.production_delta({required,p.PRODUCTION_LAUNCHER},[])
        for changed,deleted in (({required,'m463_push_ppo_train.py'},[]),
                                ({required,p.PRODUCTION_ROOT},[]),
                                ({required},[required]),(set(),[])):
            with self.subTest(changed=changed,deleted=deleted):
                with self.assertRaisesRegex(RuntimeError,'RELEASE_SOURCE_DELTA'):
                    p.production_delta(changed,deleted)

    def test_r5g3_exact_inventory(self):
        baseline=['module_%02d.py'%i for i in range(45)]
        self.assertEqual(p.production_inventory_gate(baseline,baseline),baseline)
        for changed in (baseline[:-1],baseline[:-1]+['unknown.py'],
                        baseline[:-1]+[baseline[0]],list(reversed(baseline))):
            with self.assertRaisesRegex(RuntimeError,'RELEASE_COMPILE_INVENTORY'):
                p.production_inventory_gate(changed,baseline)
        required='research/active_recovery/cap1/production.py'
        for frozen in ('research/active_recovery/cap1/learning.py',
                       'research/active_recovery/cap1/rollout_binding.py',
                       'm463_iarl_cap1_r5g2_r3_launcher.sh'):
            with self.assertRaisesRegex(RuntimeError,'RELEASE_SOURCE_DELTA'):
                p.production_delta({required,frozen},[])

    def test_r5g3_host_log_rejects_mutation(self):
        for name in p.R5G3_HOST_LOGS:
            for raw in (b'',b'corrupt',b'x'*p.R5G3_HOST_LOGS[name][0]):
                with self.assertRaisesRegex(RuntimeError,'R5G3_HOST_LOG_PIN'):
                    p.r5g3_host_log_check(name,raw)
        with self.assertRaisesRegex(RuntimeError,'R5G3_HOST_LOG_NAME'):
            p.r5g3_host_log_check('unreviewed.log',b'PASS')

    def test_production_marker(self):
        import json
        from .checkpoint import PARENT_SHA
        auth=dict(id=p.ID,arm='cand',output=str(p.OUT),source_head='1'*40,
                  source_sha256='2'*64,generated_sha256=p.R5G3_GENERATED_SHA,parent_sha256=PARENT_SHA,
                  launcher_sha256='4'*64,
                  static_sha256=p.INTEGRATED_PINS['m470_h4_m42_cap1_integrated_source_qual.json'])
        old=b'fixture\n'+p.production_prior_marker()+b'\n'
        marker=lambda a:old.replace(p.PRODUCTION_OLD,p.PRODUCTION_CLOSED,1)+p.PRODUCTION_GO+json.dumps(a,sort_keys=True,separators=(',',':')).encode()+b'\n'
        self.assertEqual(p.production_marker(old,marker(auth),auth),auth)
        for mutation in (dict(auth,parent_sha256='0'*64),dict(auth,arm='ctrl'),
                         dict(auth,static_sha256='0'*64),dict(auth,generated_sha256='0'*64),dict(auth,unexpected='x')):
            with self.assertRaisesRegex(RuntimeError,'RELEASE_MARKER_SCHEMA'):
                p.production_marker(old,marker(mutation),mutation)
        with self.assertRaisesRegex(RuntimeError,'RELEASE_OLD_MARKER'):
            p.production_marker(old.replace(b'262144',b'262145'),marker(auth),auth)
        for altered in (marker(auth)+b'extra\n',marker(auth).replace(p.PRODUCTION_CLOSED,p.PRODUCTION_OLD)):
            with self.assertRaisesRegex(RuntimeError,'RELEASE_ROOT_DELTA'):
                p.production_marker(old,altered,auth)

    def test_production_worker_reservation(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import m463_push_ppo_train as t
        auth={'id':'synthetic'}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();out=root/p.OUT;out.mkdir(parents=True)
            attempt=dict(authorization=auth,authorization_head='synthetic',parent_pid=10)
            (out/'attempt.json').write_text(json.dumps(attempt))
            with patch.dict(os.environ,{p.ROLE:'producer',p.BOOT:'boot'},clear=True), \
                 patch.object(os,'getpid',return_value=20),patch.object(os,'getppid',return_value=10), \
                 patch.object(t,'PTR_R8A_STATIC_BOOT','boot'), \
                 patch.object(t,'ssrpc_bootstrap_identity',return_value='boot'), \
                 patch.object(t,'ptr_head',return_value='synthetic'):
                p.production_worker_reservation(root,out,auth,require_worker=False)
                w=out/'worker.started.json';w.write_text(json.dumps(dict(authorization=auth,pid=20)))
                p.production_worker_reservation(root,out,auth,require_worker=True)
                with self.assertRaisesRegex(RuntimeError,'RELEASE_WORKER_USED'):
                    p.production_worker_reservation(root,out,auth,require_worker=False)
                w.write_text(json.dumps(dict(authorization=auth,pid=21)))
                with self.assertRaisesRegex(RuntimeError,'RELEASE_WORKER_PID'):
                    p.production_worker_reservation(root,out,auth,require_worker=True)
                (out/'dispatch.started.json').symlink_to(out/'missing')
                with self.assertRaisesRegex(RuntimeError,'RELEASE_DISPATCH_USED'):
                    p.production_worker_reservation(root,out,auth,require_worker=True)


    def test_production_default_hold(self):
        from unittest.mock import patch
        self.assertIs(p.PRODUCTION_RELEASE_READY,True)
        with patch.object(p,'PRODUCTION_RELEASE_READY',False), \
             patch.object(p,'production_release_admission') as admit, patch.object(p,'build') as build:
            for fn in (lambda:p.runtime_main([]),lambda:p.production_authorization(None),
                       lambda:p.bind_production_namespace({},None,{})):
                with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):fn()
            admit.assert_not_called();build.assert_not_called()

    def test_r6_ready_requires_exact_authorization(self):
        from unittest.mock import patch
        from pathlib import Path
        import m463_push_ppo_train as legacy
        root=Path.cwd()
        self.assertIs(p.PRODUCTION_RELEASE_READY,True)
        with patch.object(legacy,'ptr_head',return_value='1'*40), \
             patch.object(p,'production_release_admission',side_effect=RuntimeError('fixture marker absent')) as admit, \
             patch.object(p,'build') as build:
            with self.assertRaisesRegex(RuntimeError,'fixture marker absent'):
                p.production_authorization(root)
            admit.assert_called_once_with(root,'1'*40)
            build.assert_not_called()

    def test_production_private_namespace(self):
        from unittest.mock import patch
        from pathlib import Path
        auth={'id':'fixture'}
        keys=('ptr_clear_lat_authorization','ptr_clear_lat_validate_inputs',
              'ptr_clear_lat_reservation','ptr_clear_lat_prepare_environment','ptr_clear_lat_bind_callbacks')
        ns={k:p.held for k in keys}
        ns['cap_bind_callbacks']=p.bind_callbacks
        ns['ptr_clear_lat_read_partial']=lambda *a:dict(status='STOP_PARTIAL',promotion_authorized=False)
        with patch.object(p,'PRODUCTION_RELEASE_READY',True),patch.object(p,'production_authorization',return_value=auth) as a:
            self.assertIs(p.bind_production_namespace(ns,Path.cwd(),auth),ns)
            self.assertIs(ns['ptr_clear_lat_authorization'],a)
            self.assertIs(ns['ptr_clear_lat_validate_inputs'],p.production_validate_inputs)
            self.assertIs(ns['ptr_clear_lat_reservation'],p.production_worker_reservation)
            self.assertIs(ns['ptr_clear_lat_prepare_environment'],p.production_prepare_environment)
            self.assertIs(ns['ptr_clear_lat_bind_callbacks'],p.held)
            self.assertIs(ns['ptr_clear_lat_guarded_generated_source'],p.production_generated_source)
            with self.assertRaisesRegex(RuntimeError,'PRODUCTION_NAMESPACE_HELD'):
                p.bind_production_namespace(ns,Path.cwd(),auth)

    def test_production_partial_reader(self):
        import io
        import json
        from contextlib import redirect_stdout
        result=dict(status='STOP_PARTIAL',promotion_authorized=False,cap1={'numeric_chunks':2})
        calls=[]
        def reader(*args):
            calls.append(args)
            return result
        with redirect_stdout(io.StringIO()) as output:
            self.assertIs(p.production_partial_reader(reader)('out','auth'),result)
        self.assertEqual(calls,[('out','auth')])
        self.assertEqual(json.loads(output.getvalue().split(' ',1)[1]),result)
        with self.assertRaisesRegex(RuntimeError,'PARTIAL_REPORT_STATUS'):
            p.production_partial_reader(lambda *a:dict(status='COMPLETE',promotion_authorized=False))(None,None)
        with self.assertRaisesRegex(RuntimeError,'PARTIAL_REPORT_CAP'):
            p.production_partial_reader(lambda *a:dict(status='STOP_PARTIAL',promotion_authorized=False,data='x'*(256*1024)))(None,None)

    def test_production_context_routes(self):
        from unittest.mock import patch
        from . import qualification_admission,edge_admission
        ctx={'fixture':True}
        with patch.object(p,'_PRODUCTION_CONTEXT',ctx),patch.object(p,'production_require_context',return_value=ctx) as f:
            self.assertIs(p.require_context(None),ctx)
            f.assert_called_once_with(None)
            with patch.object(edge_admission,'_CONTEXT',{}):
                with self.assertRaisesRegex(RuntimeError,'CONTEXT_COLLISION'):p.require_context(None)
            with patch.object(qualification_admission,'_CONTEXT',{}):
                with self.assertRaisesRegex(RuntimeError,'CONTEXT_COLLISION'):p.require_context(None)


    def test_production_guard_projection(self):
        from .projection import HOLD,OLD_HOLD
        raw='def train():\n'+HOLD+'  return 1\n'
        out=p.production_guard_projection(raw)
        self.assertEqual(out.replace(p.PRODUCTION_GUARD,HOLD),raw)
        for bad in (raw.replace(HOLD,''),raw+HOLD,raw+OLD_HOLD,raw+p.PRODUCTION_GUARD):
            with self.assertRaisesRegex(RuntimeError,'PRODUCTION_GENERATED_ANCHOR'):
                p.production_guard_projection(bad)

    def test_production_wrapper_projection(self):
        raw='def train():\n'+p.WRAPPER_OLD+'  return 1\n'
        result=p.production_wrapper_projection(raw)
        self.assertEqual(result.replace(p.WRAPPER_NEW,p.WRAPPER_OLD),raw)
        for bad in ('def train():\n  pass\n',raw+p.WRAPPER_OLD,raw+p.WRAPPER_NEW):
            with self.assertRaisesRegex(RuntimeError,'WRAPPER_ANCHOR'):
                p.production_wrapper_projection(bad)

    def test_production_wrapper_audit(self):
        from types import SimpleNamespace as S
        import numpy as np
        env=object();model=object();axes=object()
        dr=S(env=env,_mjx_model_v=model,_in_axes=axes)
        ep=S(env=dr,episode_length=1000,action_repeat=1)
        wrapped=S(env=ep,unwrapped=env)
        ctx=dict(environment=env,wrapper_binding=(wrapped,ep,dr,env,model,axes))
        p.production_wrapper_audit(ctx,'template_reset_before',dict(model=model,axes=axes))
        with self.assertRaisesRegex(RuntimeError,'WRAPPER_REQUIRED'):
            p.production_wrapper_audit({},'epoch',{})
        with self.assertRaisesRegex(RuntimeError,'WRAPPER_RESET_DR'):
            p.production_wrapper_audit(ctx,'reset_before',dict(model=object(),axes=axes))
        dr._mjx_model_v=object()
        with self.assertRaisesRegex(RuntimeError,'WRAPPER_IDENTITY'):
            p.production_wrapper_audit(ctx,'chunk_before',{})
        dr._mjx_model_v=model
        obs={'state':np.zeros((1,8192,103),np.float32)}
        state=S(done=np.zeros((1,8192)),obs=obs,
                info={'steps':np.zeros((1,8192)),'first_obs':obs.copy()})
        p.production_wrapper_audit(ctx,'reset_after',dict(env_state=state))
        state.info['cap1_lane']=0
        with self.assertRaisesRegex(RuntimeError,'WRAPPER_RESET_SCHEMA'):
            p.production_wrapper_audit(ctx,'reset_after',dict(env_state=state))

    def test_production_learning_projection(self):
        raw='def train():\n    cap_callbacks(\n'+p.LEARNING_OLD+'  return 1\n'
        # Use uniform two-space indentation at the function body.
        raw=raw.replace('    cap_callbacks','  cap_callbacks')
        out=p.production_learning_projection(raw)
        self.assertEqual(out.replace(p.LEARNING_NEW,p.LEARNING_OLD),raw)
        for bad in ('def train():\n  pass\n',raw+p.LEARNING_OLD,raw+p.LEARNING_NEW):
            with self.assertRaisesRegex(RuntimeError,'LEARNING_ANCHOR'):
                p.production_learning_projection(bad)

    def test_production_evidence_projection(self):
        raw=("def train():\n    result=f(\n        minibatch=cap1_mb)\n"
             "    cap_counts={\n        'cap1_first_failed_minibatch':cap_receipt['cap1_first_failed_minibatch'],\n    }\n")
        out=p.production_evidence_projection(raw)
        for old,new in reversed(p.EVIDENCE_EDITS):out=out.replace(new,old,1)
        self.assertEqual(out,raw)
        for old,new in p.EVIDENCE_EDITS:
            with self.assertRaisesRegex(RuntimeError,'ONLINE_GENERATED_ANCHOR'):
                p.production_evidence_projection(raw.replace(old,''))
            with self.assertRaisesRegex(RuntimeError,'ONLINE_GENERATED_ANCHOR'):
                p.production_evidence_projection(raw+old)

    def test_artifact_prefix_inventory(self):
        self.assertEqual(p.artifact_names_for_prefix(0),set())
        self.assertEqual(p.artifact_names_for_prefix(8),p.artifact_names())
        with self.assertRaisesRegex(RuntimeError,'PARTIAL_PREFIX_COUNT'):p.artifact_names_for_prefix(9)

    def test_production_generated_preflight(self):
        import hashlib
        from unittest.mock import patch
        raw=b'fixture'
        with patch.object(p,'production_dependency_source',return_value=raw), \
             patch.object(p,'production_generated_source',return_value=('fixture',None)) as gen:
            self.assertEqual(p.production_generated_preflight(None,dict(generated_sha256=hashlib.sha256(raw).hexdigest())),raw)
            gen.assert_called_once_with(raw)
            with self.assertRaisesRegex(RuntimeError,'PRODUCTION_GUARDED_GENERATED_PIN'):
                p.production_generated_preflight(None,dict(generated_sha256='0'*64))

    def test_production_restore_requires_dispatch(self):
        from unittest.mock import patch
        ctx={'typed_restore_attempted':False,'typed_restore_verified':False}
        audit=lambda *a,**k:None
        wrapped=p._parent_audit(None,audit,ctx)
        for event in ('initial','epoch','chunk_before','chunk_after','chunk_ledger','eval_before','finish'):
            with self.assertRaisesRegex(RuntimeError,'PARENT_REQUIRED'):wrapped(event)
        with patch.object(p,'production_restore_dispatch',side_effect=RuntimeError('fixture dispatch')):
            with self.assertRaisesRegex(RuntimeError,'fixture dispatch'):wrapped('restore_payload')
        self.assertIs(ctx['typed_restore_attempted'],False)
        self.assertIs(ctx['typed_restore_verified'],False)
        with patch.object(p,'PRODUCTION_RELEASE_READY',False), \
             self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_RUNTIME_HELD'):
            p.production_restore_dispatch(ctx)

    def test_production_generated_guard_callback_identity(self):
        from unittest.mock import patch
        auth={'id':'fixture'}
        env=object()
        def audit(*a,**kw):pass
        audit.ptr_auth=auth
        abort,legacy,chunk,epoch=(lambda:None for _ in range(4))
        ctx=dict(out=None,authorization=auth,environment=env,env_type=type(env),
                 constructor_attempted=True,callbacks=(audit,abort,legacy,chunk,epoch),
                 dispatch_receipt=None,typed_restore_attempted=False,typed_restore_verified=False)
        with patch.object(p,'production_require_context',return_value=ctx), \
             patch.object(p,'production_worker_reservation') as reservation:
            for i in range(5):
                c=list(ctx['callbacks']);c[i]=lambda:None
                with self.assertRaisesRegex(RuntimeError,'PRODUCTION_GENERATED_CALLBACKS'):
                    p.production_generated_guard(c[0],None,env,None,*c[1:])
            reservation.assert_not_called()
        self.assertIsNone(ctx['dispatch_receipt'])

    def test_integrated_delta(self):
        code=p.INTEGRATED_CODE
        docs=p.INTEGRATED_DOCS
        evidence={p.EDGE_R1_EVIDENCE+'/'+n for n in p.EDGE_R1_PINS}
        changed=code|docs|evidence|{p.INTEGRATED_LAUNCHER}
        recent={p.CAP_PREFIX+n for n in ('actor.py','rollout_binding.py','production.py',
            'test_binding.py','test_production.py')}|docs|{p.INTEGRATED_LAUNCHER}
        p.integrated_delta(changed,recent)
        for a,b in ((changed|{'G1_RESEARCH_RULES.md'},recent),
                    (changed-{'research/active_recovery/cap1/actor.py'},recent),
                    (changed,recent|{'m463_push_ppo_train.py'}),
                    (changed,recent-{'research/active_recovery/cap1/test_binding.py'})):
            with self.assertRaisesRegex(RuntimeError,'CAP1_PRODUCTION_INTEGRATED_'):
                p.integrated_delta(a,b)



    def test_r5f_protected_metadata_and_budget(self):
        import numpy as np
        from dataclasses import dataclass,replace
        @dataclass(frozen=True)
        class S:
            done:object
            info:dict
            def replace(self,**kw):return replace(self,**kw)
        plan={'learning':tuple(range(512)), 'online':tuple(range(128)), 'dense':tuple(range(118,246))}
        ids=p.r5f_protected_ids(plan);n=8
        self.assertEqual(ids,tuple(range(512,520)))
        self.assertEqual(p.r5f_scope()['paired_native_steps'],9728)
        raw=p.r5f_raw_budget(plan)
        self.assertEqual(raw['overlap'],10)
        self.assertEqual(raw['additional_raw_bytes'],141766144)
        self.assertFalse(raw['raw_union_fits'])
        z=np.zeros(n,np.int32);b=np.ones(n,np.int32)
        s=S(z.copy(),{'h4_boundary':b,'m463_event':z,'m463_repeat':z,'truncation':z})
        got=p.r5f_pair_metadata(np,s,ids)
        self.assertFalse(any(k.startswith('cap1_') for k in s.info))
        got=got.replace(info=dict(got.info,cap1_tier=b,cap1_episode=z,cap1_checked=b))
        prior=np.full(n,-1,np.int32);prev=np.zeros(n,np.bool_)
        self.assertEqual(p.r5f_step_counts(np,s,got,ids,1,prior,prev)['boundary'],8)
        for key,val in [('cap1_checked',z),('cap1_bad',np.ones(n,np.bool_)),
                        ('cap1_lane',np.arange(n,dtype=np.int32)),('cap1_episode',b),
                        ('cap1_tier',z),('cap1_epoch',z),('cap1_learning',np.ones(n,np.bool_)),
                        ('cap1_tiers',np.zeros((n,6),np.int32))]:
            with self.subTest(key=key),self.assertRaises(RuntimeError):
                p.r5f_step_counts(np,s,got.replace(info=dict(got.info,**{key:val})),ids,1,prior,prev)
        for key,val in [('m463_repeat',b),('truncation',b),('h4_boundary',z),('m463_event',b*2)]:
            with self.subTest(key=key),self.assertRaises(RuntimeError):
                p.r5f_step_counts(np,s.replace(info=dict(s.info,**{key:val})),got,ids,1,prior,prev)

    def test_r5f_driver_held_before_native_import(self):
        from unittest.mock import patch
        with patch.object(p,'require_context',return_value={'qualification_role':'CAP1_NATIVE_EDGE'}):
            with self.assertRaisesRegex(RuntimeError,'R5F_CONTEXT'):
                p.r5f_wrapped_differential(None,None,None,None)



    def test_r5f_trace_replay_and_budget(self):
        h='1'*64
        trace=[[h,h,255,0,0,0,0]]+[[h,h,0,0,0,0,0] for _ in range(607)]
        counts,status=p.r5f_replay_trace(trace)
        self.assertEqual(status,'WRAPPED_COVERAGE_HOLD')
        self.assertEqual(counts['ordinary'],607*8)
        trace[1]=[h,h,0,1,0,0,0];trace[2]=[h,h,0,1,1,0,1];trace[3]=[h,h,1,0,0,0,0]
        counts,status=p.r5f_replay_trace(trace)
        self.assertEqual(status,'WRAPPED_DIFFERENTIAL_PASS')
        self.assertEqual(counts['after_done'],1)
        for idx,val in [(0,'x'),(1,'2'*64),(2,256),(4,2),(5,2),(6,2)]:
            bad=[row.copy() for row in trace];bad[2][idx]=val
            with self.assertRaises(RuntimeError):p.r5f_replay_trace(bad)
        budget=p.r5f_evidence_budget({'online':tuple(range(128)),'dense':tuple(range(118,246))})
        self.assertEqual(budget['minimum_payload'],317648384)
        self.assertEqual(budget['proposed_required_payload'],323874304)
        self.assertTrue(budget['storage_change_authorized'])


if __name__=='__main__':unittest.main()
