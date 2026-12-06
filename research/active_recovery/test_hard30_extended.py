"""Focused pure kernels only; no native or PPO."""
import unittest
import numpy as np
try:
    from . import hard30_extended as h
except ImportError:
    import hard30_extended as h


class ExtendedTest(unittest.TestCase):
    def counts(self):
        return {(p,m):0 for p,ms in h.MOTIONS.items() for m in ms}

    def test_profile_partition(self):
        group = np.repeat([0,1,2],[200,480,320])
        draws = np.concatenate([np.zeros(680),(np.arange(320)+.5)/320])
        p = h.profile(np,True,group,0,draws)
        self.assertEqual(np.bincount(p).tolist(),[200,480,160,80,40,40])
        np.testing.assert_array_equal(h.base_group(np,p),group)
        np.testing.assert_array_equal(h.profile(np,False,group,p,0.),p)

    def test_commands(self):
        cdf = h.epoch_cdf(self.counts(),self.counts())
        d = (np.arange(1200)+.5)/1200
        for p in range(6):
            ids = h.motion(np,p,np.full(1200,5),d,cdf)
            self.assertEqual(set(ids),set(h.MOTIONS[p]) if p >= 2 else {5})
        self.assertEqual(h.command(np,6).dtype,np.float32)
        self.assertLess(h.command(np,6)[0],0)
        self.assertLess(h.command(np,7)[1],0)

    def test_failure_sampling(self):
        n = self.counts(); f = self.counts(); n[3,6]=n[3,7]=100; f[3,6]=100
        cdf = h.epoch_cdf(n,f)
        self.assertGreater(cdf[3][6],cdf[3][7]-cdf[3][6])
        f[3,6]=101
        with self.assertRaises(RuntimeError): h.epoch_cdf(n,f)
        del n[3,7]
        with self.assertRaises(RuntimeError): h.epoch_cdf(n,f)

    def test_direction_and_count(self):
        np.testing.assert_array_equal(h.push_limit(np,np.arange(6),2),[2,2,2,2,3,2])
        np.testing.assert_array_equal(h.next_direction(np,np.array([4,4,4,2]),True,np.array([0,1,2,0]),2,5),[5,5,2,2])
        self.assertFalse(h.ready(np,4,300,300,3,True,True,True,0.,True))
        self.assertFalse(h.ready(np,0,300,300,0,True,True,True,0.,True))

    def test_adaptive(self):
        r=lambda age,risk,valid=True,live=True: h.ready(np,5,age,300,1,False,live,True,risk,valid)
        self.assertFalse(r(299,.9)); self.assertTrue(r(300,.6))
        self.assertFalse(r(307,.5)); self.assertTrue(r(308,.5))
        self.assertFalse(r(309,.9)); self.assertFalse(r(308,np.nan))
        self.assertFalse(r(308,.9,False)); self.assertFalse(r(300,.9,True,False))
        self.assertFalse(r(300,1.1))
        self.assertLess(float(h.magnitude(np,0,.60,.35)),.60)

    def test_scenario_prefix(self):
        s=(4,3,240,(2,3,4),(15,30),(.5,.4,.4))
        self.assertEqual(h.replay_descriptor(7331,*s)["seed"],7331)
        with self.assertRaises(RuntimeError): h.replay_descriptor(-1,*s)
        for ticks in ((),(240,),(248,271),(248,271,309)):
            self.assertTrue(h.check_events(*s,ticks))
        for ticks in ((239,),(248,272),(248,271,310),(240,255,285,300)):
            with self.assertRaises(RuntimeError): h.check_events(*s,ticks)
        with self.assertRaises(RuntimeError): h.check_scenario(3,3,240,(2,2),(15,),(.5,.4))
        with self.assertRaises(RuntimeError): h.check_scenario(2,3,240,(2,3),(15,),(.5,.4))

    def test_jit(self):
        import jax
        import jax.numpy as jp
        self.assertEqual(jax.default_backend(),'cpu')
        cdf=jp.asarray(h.epoch_cdf(self.counts(),self.counts()),jp.float32)
        p=jax.jit(lambda x:h.profile(jp,True,2,0,x))(jp.asarray([.1,.6,.8,.9]))
        np.testing.assert_array_equal(p,[2,3,4,5])
        ids=jax.jit(h.motion,static_argnums=(0,))(jp,p,jp.zeros(4,jp.int32),jp.asarray([.1,.6,.8,.9]),cdf)
        self.assertIn(int(ids[1]),h.MOTIONS[3])
        self.assertTrue(bool(jax.jit(h.ready,static_argnums=(0,))(jp,5,308,300,1,False,True,True,.5,True)))


class E2Test(unittest.TestCase):
    def scalar_row(self,s,*,risk=.7,valid=True,terminal=False,timeout=False,refresh=False,coherent=True,matched=True,gap=15):
        plan=h.plan_row(np,s,matched=matched,live=True,coherent=coherent,risk=risk,risk_valid=valid)
        nxt,row=h.finish_row(np,s,plan,actual=plan['event'],gap=gap,terminal=terminal,timeout=timeout,coherent=coherent,refresh=refresh)
        self.assertFalse(row['bad'])
        return nxt,row

    def test_float32_descriptor_boundaries(self):
        self.assertTrue(h.check_scenario(4,3,240,(2,3,4),(15,30),(float(np.float32(.45)),float(np.float32(.35)),float(np.float32(.35)))))
        for x in (float(np.nextafter(np.float32(.45),np.float32(0))),.60,float('nan')):
            with self.assertRaises(RuntimeError): h.check_scenario(2,0,240,(2,2),(15,),(x,.4))

    def test_cdf_guard(self):
        c=h.epoch_cdf({(p,m):0 for p,ms in h.MOTIONS.items() for m in ms},{(p,m):0 for p,ms in h.MOTIONS.items() for m in ms})
        self.assertTrue(h.validate_cdf(c))
        a=[list(r) for r in c];a[3][0]=.001
        with self.assertRaises(RuntimeError):h.validate_cdf(a)
        self.assertFalse(h.selection_valid(np,3,5,.5));self.assertFalse(h.selection_valid(np,4,6,.5));self.assertFalse(h.selection_valid(np,4,1,1.))

    def test_command_bridge(self):
        p=np.array([0,1,3,3],np.int32);m=np.array([0,1,6,11],np.int32)
        native=np.arange(12,dtype=np.float32).reshape(4,3);a=np.arange(4*103,dtype=np.float32).reshape(4,103);c=np.arange(4*180,dtype=np.float32).reshape(4,180)
        u,b,d,good=h.deliver_command(np,p,m,native,a,c)
        self.assertTrue(good.all());np.testing.assert_array_equal(u[:2],native[:2]);np.testing.assert_array_equal(b[:2],a[:2]);np.testing.assert_array_equal(d[:2],c[:2]);np.testing.assert_array_equal(b[2:,9:12],u[2:]);np.testing.assert_array_equal(d[2:,9:12],u[2:]);np.testing.assert_array_equal(b[:,12:],a[:,12:]);np.testing.assert_array_equal(d[:,:9],c[:,:9])
        m[2]=99;u,b,d,good=h.deliver_command(np,p,m,native,a,c);self.assertFalse(good[2]);np.testing.assert_array_equal(b[2],a[2])

    def test_three_push_lifecycle_success(self):
        s=h.begin(np,4,3,240);events=[];assigned=[1];resolved=[]
        for i in range(400):
            s,row=self.scalar_row(s)
            if row['executed']:events.append((i,int(row['executed'])))
            if row['assigned']:assigned.append(int(row['assigned']))
            if row['outcome']:resolved.append((i,int(row['outcome'])))
        self.assertEqual(events,[(240,1),(255,2),(270,3)]);self.assertEqual(assigned,[1,2,3]);self.assertEqual(resolved,[(370,h.SUCCESS)])

    def test_adaptive_expiry_and_failure(self):
        s=h.begin(np,5,0,240)
        for i in range(264):
            s,row=self.scalar_row(s,valid=(i<241))
        self.assertEqual(int(s['count']),1);self.assertEqual(int(row['closed']),2);self.assertEqual(int(row['outcome']),h.CENSORED)
        s=h.begin(np,4,0,240)
        for i in range(256):
            s,row=self.scalar_row(s,terminal=i==255)
        self.assertEqual(int(row['executed']),2);self.assertEqual(int(row['assigned']),0);self.assertEqual(int(row['outcome']),h.FAILED)

    def test_censored_and_no_double_count(self):
        for kwargs in ({'terminal':True},{'timeout':True},{'refresh':True},{'coherent':False}):
            s,row=self.scalar_row(h.begin(np,2,0,240),**kwargs);self.assertEqual(int(row['closed']),1);self.assertEqual(int(row['outcome']),h.CENSORED)
            s,row=self.scalar_row(s,terminal=True);self.assertEqual(int(row['outcome']),0);self.assertEqual(int(row['closed']),0)
        s=h.begin(np,4,0,240);edge=h.host_reset_pending({k:int(v) for k,v in s.items()});self.assertEqual(edge,{'closed':1,'outcome':h.CENSORED})

    def test_actual_event_mismatch(self):
        s=h.begin(np,4,0,240);plan=h.plan_row(np,s,matched=True,live=True,coherent=True,risk=.8,risk_valid=True)
        _,row=h.finish_row(np,s,plan,actual=np.bool_(True),gap=15,terminal=False,timeout=False,coherent=True,refresh=False);self.assertTrue(row['bad'])

    def test_epoch_reader(self):
        cells=h.cell_counts(np,np.array([3,3,3]),np.array([6,6,7]),np.array([h.FAILED,h.CENSORED,h.SUCCESS]),True)
        z={k:int(v) for k,v in cells.items()};self.assertEqual(z['3_6_failed'],1);self.assertEqual(z['3_6_censored'],1)
        rows=[dict(epoch=1,chunk=i,source='TRAIN',committed=True,lifecycle_verified=True,counts=dict(z),ordinal={k:[0,0,0] for k in ('before','assigned','executed','closed','after')}) for i in range(1,5)]
        rows[0]['counts']['3_6_failed']=100;rows[0]['counts']['3_7_success']=100
        with self.assertRaises(RuntimeError): h.epoch_weights(rows,1)
        rows[0]['ordinal'].update(assigned=[220,120,0],executed=[216,120,0],closed=[4,0,0])
        result=h.epoch_weights(rows,1);self.assertEqual(result['apply_epoch'],2);self.assertGreater(result['cdf'][3][6],result['cdf'][3][7]-result['cdf'][3][6])
        rows[0]['ordinal']['assigned'][2]=1
        with self.assertRaises(RuntimeError): h.epoch_weights(rows,1)
        rows[0]['ordinal']['assigned'][2]=0
        rows[0]['source']='DEV'
        with self.assertRaises(RuntimeError): h.epoch_weights(rows,1)
        rows[0]['source']='TRAIN';rows[0]['committed']=False
        with self.assertRaises(RuntimeError): h.epoch_weights(rows,1)
        self.assertTrue(all(int(v)==0 for v in h.cell_counts(np,np.array([3]),np.array([6]),np.array([h.FAILED]),False).values()))

    def test_actual_direction_and_next_direction(self):
        s=h.begin(np,4,0,240,2);s['age']=np.int32(240)
        plan=h.plan_row(np,s,matched=True,live=True,coherent=True,risk=.7,risk_valid=True)
        args=dict(actual=True,gap=15,terminal=False,timeout=False,coherent=True,refresh=False,draw_direction=5)
        nxt,row=h.finish_row(np,s,plan,actual_direction=2,**args)
        self.assertFalse(row['bad']);self.assertEqual(int(row['actual_direction']),2);self.assertEqual(int(nxt['direction']),5)
        _,row=h.finish_row(np,s,plan,actual_direction=5,**args);self.assertTrue(row['bad'])

    def test_ordinal_conservation(self):
        row=dict(before=[0,0,0],assigned=[10,7,3],executed=[8,5,2],closed=[1,1,0],after=[1,1,1])
        self.assertEqual(h.check_ordinal_chunk(row,32,[0,0,0]),(1,1,1))
        row['closed'][2]=1
        with self.assertRaises(RuntimeError): h.check_ordinal_chunk(row,32)

    def test_jit_lifecycle(self):
        import jax,jax.numpy as jp
        s=h.begin(jp,4,3,240);s['age']=jp.int32(240)
        def step(s):
            plan=h.plan_row(jp,s,matched=True,live=True,coherent=True,risk=.7,risk_valid=True)
            return h.finish_row(jp,s,plan,actual=plan['event'],gap=15,terminal=False,timeout=False,coherent=True,refresh=False)
        nxt,row=jax.jit(step)(s);self.assertEqual(int(row['executed']),1);self.assertEqual(int(nxt['due']),255);self.assertFalse(bool(row['bad']))

    def test_projection_rejects_unpinned(self):
        with self.assertRaises(RuntimeError): h.project_v1_motion('kind=2,motion=5,side=6','from .state import initial,carry_valid,select')

class E2BindingTest(unittest.TestCase):
    def test_rounded_upper_bound(self):
        for v in (.60, .599999999, float(np.float32(.60))):
            with self.assertRaises(RuntimeError): h.check_scenario(2,0,240,(2,2),(15,),(v,.4))
        self.assertTrue(h.check_scenario(2,0,240,(2,2),(15,),(float(np.nextafter(np.float32(.60),np.float32(0))),.4)))

    def test_vector_begin_and_invalid_carry(self):
        s=h.begin(np,np.array([2,4]),np.array([0,3]),240,2)
        self.assertTrue(all(v.shape==(2,) and v.dtype==np.int32 for v in s.values()))
        s['count'][:]=1;s['last'][:]=300;s['age'][:]=250
        np.testing.assert_array_equal(s['outcome'],[h.LIVE,h.LIVE]);np.testing.assert_array_equal(s['count'],[1,1])
        plan=h.plan_row(np,s,matched=True,live=True,coherent=True,risk=.7,risk_valid=True)
        _,row=h.finish_row(np,s,plan,actual=plan['event'],gap=15,terminal=False,timeout=False,coherent=True,refresh=False)
        self.assertTrue(row['bad'].all())

    def test_pre_policy_and_rng(self):
        import jax,jax.numpy as jp
        from typing import NamedTuple
        try: from . import hard30_e2_binding as b
        except ImportError: import hard30_e2_binding as b
        class S(NamedTuple):
            info:dict;obs:dict;done:object;reward:object
            def replace(self,**kw):return self._replace(**kw)
        u=jp.asarray([.2,0.,0.],jp.float32);a=jp.arange(103,dtype=jp.float32).at[9:12].set(u);c=jp.arange(180,dtype=jp.float32).at[9:12].set(u)
        keys=jax.random.split(jax.random.PRNGKey(42),256)
        state=jax.vmap(lambda rng:S(b.init_info(jp,dict(command=u,rng=rng)),dict(state=a,privileged_state=c),jp.float32(0),jp.float32(2)))(keys)
        state=state.replace(info={**state.info,'first_obs':state.obs})
        out=jax.jit(lambda s:b.prepare_batch(jax,jp,s,jp.ones_like(s.done,dtype=jp.bool_)))(state)
        p=np.asarray(out.info['ext_prepared']['profile']);self.assertEqual(set(p),set(range(6)))
        np.testing.assert_array_equal(out.info['rng'],state.info['rng']);np.testing.assert_array_equal(out.reward,state.reward)
        np.testing.assert_array_equal(out.info['first_obs']['state'],state.obs['state']);np.testing.assert_array_equal(out.info['ext_carry']['profile'],state.info['ext_carry']['profile'])
        np.testing.assert_array_equal(out.obs['state'][p<2],state.obs['state'][p<2]);np.testing.assert_array_equal(out.info['command'][p>=2],out.obs['state'][p>=2,9:12]);np.testing.assert_array_equal(out.info['command'][p>=2],out.obs['privileged_state'][p>=2,9:12])
        def original_group(key):
            _,ks,*_=jax.random.split(key,8)
            return jp.where(jax.random.bernoulli(ks,p=.20),0,jp.where(jax.random.uniform(jax.random.fold_in(ks,30001),())<.40,2,1))
        np.testing.assert_array_equal(h.base_group(jp,p),jax.vmap(original_group)(keys))
        # AutoReset cached observation stays baseline; restore native shadow on
        # the next assignment and keep the old committed row unchanged.
        shadow=out.info['ext_baseline_command'];newkeys=jax.random.split(jax.random.PRNGKey(99),256)
        reset=out.replace(info={**out.info,'rng':newkeys},obs=state.obs,done=jp.ones_like(out.done))
        new=b.prepare_batch(jax,jp,reset,reset.done!=0)
        q=np.asarray(new.info['ext_prepared']['profile']);mask=(p>=2)&(q<2);self.assertTrue(mask.any());np.testing.assert_array_equal(new.info['command'][mask],shadow[mask]);np.testing.assert_array_equal(new.obs['state'][mask],state.obs['state'][mask])
        np.testing.assert_array_equal(new.info['ext_row_executed'],out.info['ext_row_executed'])

    def test_strict_reader_rejects_cell_reallocation(self):
        import copy
        keys={(p,m) for p,ms in h.MOTIONS.items() for m in ms}
        def ordinal():return {k:[0,0,0] for k in ('before','assigned','executed','closed','after')}
        def cell():return dict(ordinal=ordinal(),before_live=0,after_live=0,before_exposed=0,after_exposed=0,success=0,failed=0,censored=0,censored_exposed=0)
        rows=[]
        for i in range(1,5):
            counts={f'{p}_{m}_{k}':0 for p,m in keys for k in ('success','failed','censored')}
            rows.append(dict(summary=dict(epoch=1,chunk=i,source='TRAIN',committed=True,lifecycle_verified=True,counts=counts,ordinal=ordinal()),cells={k:cell() for k in keys}))
        v=rows[0]['cells'][3,6];v['ordinal'].update(assigned=[40,0,0],executed=[40,0,0]);v['failed']=40
        rows[0]['summary']['ordinal']=copy.deepcopy(v['ordinal']);rows[0]['summary']['counts']['3_6_failed']=40
        # A terminal first event needs no subsequent assignment.
        self.assertEqual(h.strict_epoch_weights(rows,1)['apply_epoch'],2)
        bad=copy.deepcopy(rows);bad[0]['summary']['counts']['3_6_failed']=0;bad[0]['summary']['counts']['3_7_failed']=40
        self.assertEqual(h.epoch_weights([x['summary'] for x in bad],1)['apply_epoch'],2)
        with self.assertRaises(RuntimeError):h.strict_epoch_weights(bad,1)
        bad=copy.deepcopy(rows);bad[0]['cells'][3,6]['failed']=39
        with self.assertRaises(RuntimeError):h.strict_epoch_weights(bad,1)

    def test_projection_native_refresh_fixture(self):
        try: from . import hard30_e2_binding as b
        except ImportError: import hard30_e2_binding as b
        fixture='def step(self,state,action):\n'+b.REFRESH_OLD+'  return state\n'
        result=b.patch(fixture,(('def step(','def ext_native_step('),(b.REFRESH_OLD,b.REFRESH_NEW)))
        self.assertIn('ext_baseline_command',result);self.assertIn('ext_p>=2',result)
        with self.assertRaises(RuntimeError):b.project_joystick('untrusted')


if __name__ == '__main__':
    unittest.main()
