import unittest
import numpy as np
if __package__:
    from . import scphc_r4_matched as m
else:
    import scphc_r4_matched as m


class Tests(unittest.TestCase):
    def test_plan(self):
        reg=list(range(149))+[18425001,18425003];p=m.plan(reg)
        self.assertEqual((len(p['keys']),p['schedule_cap'],p['physical_cap']),(288,128736,144000))
        self.assertFalse(p['native_authorized']);self.assertEqual(sum(k[3]=='OFF' for k in p['keys']),96)
        with self.assertRaises(ValueError):m.plan(reg+[m.CAL[0]])
    def test_descriptor(self):
        self.assertEqual(m.descriptor(('CAL',m.CAL[0],11,'RIGHT'))['profile'],3)
        with self.assertRaises(ValueError):m.descriptor(('VAL',m.CAL[0],0,'OFF'))
    def test_off(self):
        for x in (False,True):
            p=dict(event=np.bool_(x),expire=np.bool_(not x),pending=np.bool_(True),ordinal=np.int32(1),direction=np.int32(2))
            self.assertEqual(m.suppress_plan(np,p,np.bool_(False)),p)
            q=m.suppress_plan(np,p,np.bool_(True));self.assertFalse(any(q[k] for k in ('event','expire','pending','ordinal')));self.assertEqual(q['direction'],2)
    def test_anchor(self):
        a="def f():\n    event = jp.where(ext_hard,ext_plan['event'],event)\n"
        self.assertIn('mtr_suppress_plan',m.project_coverage(a))
        with self.assertRaises(ValueError):m.project_coverage(a+a)
    def test_tick_anchor(self):
        a="def tick():\n    action,_=policy(state.obs,jax.random.PRNGKey(0))\n    return after,row,dict(bad=bad,other=0)\n"
        self.assertEqual(m.project_tick(a).count('=policy('),1)
        with self.assertRaises(ValueError):m.project_tick(a.replace('policy','other'))
    def rows(self,n=447):
        b=np.zeros(n,dtype=[('request','<f4',(29,)),('pre_quat','<f4',(4,)),('joint','<f4',(29,)),('velocity','<f4',(3,)),('pre_commands','<f4',(3,3)),('post_commands','<f4',(3,3)),('ordinal','u1'),('magnitude','<f4'),('direction','i1'),('age','<u2')]);b['direction']=-1;b['age']=np.arange(n)
        return b,np.zeros(n,m.EXTRA),np.zeros(29,np.float32)
    def test_bind(self):
        b,x,p=self.rows();self.assertEqual(m.validate_extra(b,x,p,True),[])
        for k,idx in [('action',(1,2)),('injected',(1,0)),('pre_rng',(1,0)),('pre_qpos',(1,3)),('post_actor',(1,9)),('post_critic',(1,105))]:
            y=x.copy();y[k][idx]=1
            with self.assertRaises(ValueError):m.validate_extra(b,y,p,True)
    def test_off_event(self):
        b,x,p=self.rows();b['ordinal'][300]=1
        with self.assertRaises(ValueError):m.validate_extra(b,x,p,True)
    def test_match(self):
        _,x,_=self.rows();y=x.copy();y['pre_actor'][301,0]=1
        self.assertTrue(m.matched_prefix(x,y,300));y['pre_actor'][300,0]=1
        self.assertFalse(m.matched_prefix(x,y,300))
    def test_tail(self):
        _,x,_=self.rows();u=np.ones(len(x),bool);e=np.zeros((len(x),3));p=e.copy();p[421:431,0]=.2
        r=m.compare_tail(x,x,300,330,u,u,e,p);self.assertTrue(r['complete']);self.assertAlmostEqual(r['delta'][0],.2);self.assertIsNone(r['mastery'])
        u[430]=False;self.assertFalse(m.compare_tail(x,x,300,330,u,u,e,p)['complete'])

    def test_registry_real(self):
        reg=[0,1,2,3,4,5,10,13,14,16,17,19,22,30,40,123,223,323,423,523,623,1001,1038,1075,1112,1149,1186,1223,1260,1297,1334,1371,1408,1445,1482,1519,1556,1593,1630,1667,1704,1741,1778,1815,1852,1889,1926,1963,2000,2037,2074,2111,2148,3001,3038,3075,3112,3149,3186,3223,3260,3297,3334,3371,3408,3445,3482,3519,3556,3593,3630,3667,3704,3741,3778,3815,3852,3889,3926,3963,4000,4037,4074,4111,4148,5001,5038,5075,5112,5149,5186,5223,5260,5297,5334,5371,5408,5445,5482,5519,5556,5593,5630,5667,5704,5741,5778,5815,5852,5889,5926,5963,6000,6037,6074,6101,6111,6148,6203,6301,6407,7001,7075,7149,7186,7301,7303,7331,7357,7601,7613,8101,8102,8107,8209,8303,8407,8641,8647,8663,8669,42013,913811,913812,913813,18421001,18421003,18421007,18421009]
        e=reg+[18425001,18425003]
        self.assertFalse(m.bind_registry(e,reg)['registry_verified'])
        with self.assertRaises(ValueError):m.bind_registry(e[1:]+[99],reg)
        with self.assertRaises(ValueError):m.bind_registry(e,reg[1:]+[18422001])
    def test_constructor_projection(self):
        s="def construct(root,config,claim):\n    from . import scphc_r4b5_runtime as rt\n    rt.constructor_gate(root,config,claim)\n    code=project_sources(root,Path(inspect.getfile(joystick)).read_text())\n    for k in ('ptr_transition','coverage','ptr','clear'):\n        pass\n    return {'b5_level':jp.asarray(0,jp.int32),}\n"
        p=m.project_constructor(s);self.assertIn('mtr_constructor_gate',p);self.assertNotIn('scphc_r4b5_runtime',p);self.assertIn("'mtr_off'",p)
        with self.assertRaises(ValueError):m.project_constructor(s.replace('rt.constructor_gate','rt.bad'))
    def test_pack(self):
        dt=np.dtype([('a','<f4',(2,)),('b','u1')]);r={'a':np.zeros(2,np.float32),'b':np.int32(0)}
        self.assertEqual(m.pack(r,dt)['b'],0)
        for bad in (dict(r,a=np.zeros(2,np.float64)),dict(r,b=np.int32(256)),dict(r,a=np.zeros(3,np.float32))):
            with self.assertRaises(ValueError):m.pack(bad,dt)
    def test_extra_disk(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        with TemporaryDirectory() as d,patch('shutil.disk_usage') as disk:
            disk.return_value.free=4*1024**3
            x=np.zeros(3,m.EXTRA);r=m.write_extra(d,0,x)
            self.assertTrue(m.bits(m.read_extra(d,0,r),x))
            with self.assertRaises(FileExistsError):m.write_extra(d,0,x)
            with self.assertRaises(ValueError):m.read_extra(d,0,dict(r,rows=2))
            p=Path(d)/r['name'];raw=bytearray(p.read_bytes());raw[0]=1;p.write_bytes(raw)
            with self.assertRaises(ValueError):m.read_extra(d,0,r)
            p.unlink();p.symlink_to(Path(d)/'missing')
            with self.assertRaises(OSError):m.read_extra(d,0,r)
    def test_prefix_order(self):
        reg=list(range(149))+[18425001,18425003];p=m.plan(reg)
        args=(None,p['keys'],[],None,None,'0'*64,False)
        self.assertEqual(m.read_committed(*args,complete=False)['groups'],0)
        with self.assertRaises(ValueError):m.read_committed(*args,complete=True)
        with self.assertRaises(ValueError):m.read_committed(None,p['keys'][::-1],[],None,None,'0'*64,False,complete=False)

    def test_runtime_projections(self):
        # On the workstation, use the actual pinned B5 source. Offline when
        # only this delta is present, compile the isolated projection kernels.
        import ast
        from pathlib import Path
        source=Path(__file__).with_name('scphc_r4_matched_runtime.py').read_text()
        tree=ast.parse(source);ns={'req':m.req}
        funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('replace','target_source','worker_source')]
        exec(compile(ast.Module(body=funcs,type_ignores=[]),'<runtime projection kernels>','exec'),ns)
        if __package__:
            import inspect
            from . import scphc_r4b5_runtime as old, scphc_r4b5_native as native
            w=inspect.getsource(old.worker);t=inspect.getsource(old.target_inputs)
            compile(m.project_constructor(inspect.getsource(native.construct)),'<actual constructor>','exec')
        else:
            w="def worker():\n    from . import scphc_r4b5_native as native, hard30_extended as ext\n    with monitor:\n        env,code=native.construct(root,cfg,claim)\n        if R2:\n            historical=read_json(out/'historical_replay.json')\n        decoded=j.decode_model(model)\n        reset=jax.jit(wrap.reset);step=jax.jit(lambda s:native.tick(jp,jax,env,wrap,policy,s))\n"
            t="def target_inputs():\n    from . import scphc_runtime as old, scphc_r4b5_native as native, runtime as legacy_runtime\n    ns=dict(b5_seeds=b5.SEEDS)\n"
        w2=ns['worker_source'](w);t2=ns['target_source'](t)
        compile(w2,'<worker>','exec');compile(t2,'<target>','exec')
        self.assertNotIn('historical_replay.json',w2);self.assertIn('capture(root,auth',w2)
        self.assertIn('b5_seeds=m.CAL+m.VAL',t2)
        with self.assertRaises(ValueError):ns['worker_source'](w.replace('reset=jax.jit','reset=other'))

    @unittest.skipUnless(__package__,'requires actual repository scheduler')
    def test_actual_off_scheduler(self):
        from . import hard30_extended as ext
        for profile,motion in ((2,0),(3,6)):
            s=ext.begin(np,profile,motion,300,2)
            for age in range(m.CAP):
                p=ext.plan_row(np,s,matched=True,live=True,coherent=True,risk=np.float32(0),risk_valid=True)
                p=m.suppress_plan(np,p,True)
                s,row=ext.finish_row(np,s,p,actual=False,gap=30,terminal=False,timeout=False,coherent=True,refresh=False)
                self.assertFalse(bool(row['bad']));self.assertEqual(int(row['executed']),0)
                self.assertEqual(int(s['outcome']),ext.LIVE);self.assertEqual(int(s['count']),0);self.assertEqual(int(s['due']),300)

    @unittest.skipUnless(__package__,'requires actual repository B5 reader fixtures')
    def test_actual_matched_reader(self):
        from . import hard30_extended as ext, scphc_r4b5_journal as j
        from .test_scphc_r4b5_integration import scenario
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        left,_,model,_=scenario(2);right=left.copy()
        right['direction'][right['ordinal']>0]=3;right['pre_contact']=2
        off=np.repeat(left[:1],m.CAP);off['age']=np.arange(m.CAP);off['pre_step']=np.arange(m.CAP);off['post_step']=np.arange(1,m.CAP+1)
        def extra(b):
            x=np.zeros(len(b),m.EXTRA);x['pre_qpos'][:,3:7]=b['pre_quat'];x['post_qpos'][:,3:7]=b['pre_quat'];x['post_qpos'][:,7:]=b['joint'];x['action']=2*b['request']
            x['post_critic'][:,112:114]=b['velocity'][:,:2];x['post_critic'][:,105]=b['velocity'][:,2]
            x['pre_critic'][1:]=x['post_critic'][:-1]
            for i in np.flatnonzero(b['ordinal']):x['injected'][i,1]=b['magnitude'][i]*(1 if b['direction'][i]==2 else -1)
            return x
        pose=np.zeros(29,np.float32);key=('CAL',m.CAL[0],0)
        branches={b:(x,extra(x)) for b,x in zip(m.BRANCHES,(off,left,right))}
        v=m.review_block(key,branches,model,pose)
        self.assertEqual(v['branches']['OFF']['outcome'],'OFF_COMPLETE')
        for b in ('LEFT','RIGHT'):
            self.assertTrue(v['comparisons'][b]['complete']);self.assertTrue(v['comparisons'][b]['off_tail']['strict']);self.assertTrue(v['comparisons'][b]['push_tail']['strict'])
        self.assertIsNone(v['mastery'])
        bad=off.copy();bad['risk'][20]=np.float32(.99)
        with self.assertRaises(ValueError):m.review_branch(bad,branches['OFF'][1],key+('OFF',),model,pose)
        x=branches['OFF'][1];rng=(0,key[1])
        for _ in range(12):rng=j._split_key(rng,2,False)[0]
        phase_rng,target=j.phase_from_reset(list(rng),False);off['phase_target']=target;x['pre_rng']=x['post_rng']=rng
        with TemporaryDirectory() as folder,patch('shutil.disk_usage') as disk:
            disk.return_value.free=4*1024**3
            receipt=m.commit_branch(folder,0,key+('OFF',),off,x,model,pose,'a'*64,phase_rng,False,ext.LIVE)
            a,b,result=m.read_branch(folder,0,key+('OFF',),receipt,model,pose,'a'*64,False)
            self.assertEqual(len(a),m.CAP);self.assertTrue(m.bits(x,b));self.assertEqual(result[0]['outcome'],'OFF_COMPLETE')
            with self.assertRaises(ValueError):m.read_branch(folder,0,key+('LEFT',),receipt,model,pose,'a'*64,False)


if __name__=='__main__':unittest.main()
