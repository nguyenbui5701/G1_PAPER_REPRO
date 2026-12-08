import unittest
import numpy as np
try:
    from . import scphc_r4_treatment as t
except ImportError:
    import scphc_r4_treatment as t

class TestApprovedTreatment(unittest.TestCase):
    def fixture(self,n=16):
        return [np.full(n,2,np.int32),np.full(n,5,np.int32),np.ones(n,np.int32),np.ones(n,bool),np.full(n,500,np.int32),np.zeros(n,np.float32),np.zeros((16,2),np.int32)]
    def runq(self,x,tick=0):
        import jax
        import jax.numpy as xp
        with jax.default_device(jax.devices('cpu')[0]):
            q=jax.jit(lambda *a:t.quota_step(jax,xp,*a[:-1],tick=a[-1]))(*map(xp.asarray,x),xp.int32(tick))
            return jax.device_get(q)
    def test_parity(self):
        q=self.runq(self.fixture());self.assertFalse(q['bad']);self.assertEqual(np.flatnonzero(q['variant']).tolist(),[14,15]);self.assertEqual(q['counts'][2:4].tolist(),[[8,1],[8,1]])
    def test_prefix_random_replay(self):
        rng=np.random.default_rng(73); x=self.fixture(256)
        x[0][::3]=3;x[1][::3]=7;x[2][:]=rng.integers(0,6,256);x[3][:]=rng.random(256)<.8
        x[4][:]=rng.integers(430,501,256);x[5][:]=rng.random(256,dtype=np.float32)
        for k in range(5):
            q=self.runq(x,k);self.assertFalse(q['bad']);v,c=t.replay_tick(*x,k);np.testing.assert_array_equal(q['variant'],v);np.testing.assert_array_equal(q['counts'],c);x[-1]=q['counts']
    def test_no_queue_of_rejected_candidates(self):
        x=self.fixture(32);x[5][14:]=.9
        q=self.runq(x);self.assertEqual(np.count_nonzero(q['variant']),0)
        x[5][30:]=0.;q=self.runq(x);self.assertEqual(np.flatnonzero(q['variant']).tolist(),[30,31])
    def test_protected_and_temporal(self):
        for level in (4,5):
            x=self.fixture();x[2][:]=level;self.assertEqual(self.runq(x)['counts'].sum(),0)
        x=self.fixture();self.assertEqual(np.count_nonzero(self.runq(x,161)['variant']),2);self.assertEqual(np.count_nonzero(self.runq(x,162)['variant']),0)
        x[4][:]=446;self.assertEqual(self.runq(x)['counts'].sum(),0)
    def test_invalid_no_credit(self):
        x=self.fixture();x[-1][0]=[0,1];q=self.runq(x);self.assertTrue(q['bad']);self.assertEqual(q['variant'].sum(),0);np.testing.assert_array_equal(q['counts'],x[-1])
        x=self.fixture();x[5][0]=np.nan;self.assertTrue(self.runq(x)['bad'])
    def test_rng_domain(self):
        import jax
        import jax.numpy as xp
        keys=jax.random.split(jax.random.PRNGKey(1),16);d=t.variant_draws(jax,xp,keys)
        for k,v in zip(keys,d):
            ks=jax.random.split(k,8)[1];self.assertEqual(float(v),float(jax.random.uniform(jax.random.fold_in(ks,34073),(),dtype=xp.float32)))
    def test_latch_and_protection(self):
        import jax.numpy as xp
        x=self.fixture(2);p,m,l,b=map(xp.asarray,x[:4]);cmd=xp.array([[0.,.35,0.],[0.,.35,0.]],xp.float32);o=xp.zeros((2,12),xp.float32).at[:,9:12].set(cmd);obs=dict(state=o,privileged_state=o)
        q=t.command_binding(xp,cmd,obs,p,m,l,b,xp.array([12,0],xp.int32),xp.zeros(2,xp.int32));self.assertFalse(q['bad']);self.assertAlmostEqual(float(q['command'][0,1]),.175);np.testing.assert_array_equal(q['obs']['state'][:,9:12],q['command'])
        z=t.command_binding(xp,q['command'],q['obs'],p,m,l,xp.zeros(2,bool),xp.zeros(2,xp.int32),q['variant']);np.testing.assert_array_equal(z['variant'],[12,0]);np.testing.assert_array_equal(z['command'],q['command'])
        z=t.command_binding(xp,cmd,obs,p,m,l,b,xp.array([13,0],xp.int32),q['variant']);self.assertTrue(z['bad']);np.testing.assert_array_equal(z['command'],cmd)
    def test_direction(self):
        import jax.numpy as xp
        ids=xp.array([12,12,14,14,13],xp.int32);vy=xp.asarray([[.1]*10,[.01]*10,[-.15]*10,[.15]*10,[.2]*10],xp.float32)
        np.testing.assert_array_equal(t.direction_preview(xp,ids,vy),[True,False,True,False,False])
        vy=vy.at[0].set(xp.array([1.]+[0.]*9,xp.float32));self.assertFalse(bool(t.direction_preview(xp,ids,vy)[0]))

    def test_partition_excludes_bridge(self):
        import jax
        import jax.numpy as xp
        i=xp.int32
        fields=('ext_pre_profile','ext_pre_motion','sc3_pre_level','sc3_pre_half','sc3_pre_outcome','sc3_post_outcome','h4_boundary','m463_event','ext_pre_count','m463_direction')
        x={k:xp.zeros((2,2),i) for k in fields}
        for k,value in zip(fields[:4],(2,5,1,1)):x[k]=xp.full((2,2),value,i)
        x['h4_boundary']=x['h4_boundary'].at[:,0].set(1);x['m463_event']=x['m463_event'].at[:,1].set(1)
        x['m463_direction']=x['m463_direction'].at[:,1].set(2)
        ids=xp.array([[0,0],[12,12]],i);all_counts=xp.zeros((288,9),i).at[62,0:2].set(2)
        fn=jax.jit(lambda rows,v,c:t.compact_partition(xp,rows,v,c))
        q=fn(x,ids,all_counts);self.assertFalse(q['bad']);self.assertEqual(int(q['original_counts'].sum()),2);self.assertEqual(int(q['variant_counts'].sum()),2)
        self.assertEqual(int(q['original_events'].sum()),1);self.assertEqual(int(q['variant_events'].sum()),1)
        z=fn(x,ids.at[1,1].set(13),all_counts);self.assertTrue(z['bad']);self.assertEqual(int(z['original_events'].sum()),0)
        self.assertTrue(fn(x,ids,all_counts.at[62,0].add(1))['bad'])



import jax
import jax.numpy as xp

class TestTransaction(unittest.TestCase):
    def setup_rows(self):
        n=16;i=xp.int32
        return (xp.full(n,2,i),xp.full(n,5,i),xp.ones(n,i),xp.ones(n,bool),xp.full(n,500,i),xp.zeros(n,xp.float32))
    def carry(self,cursor=0,counts=None,variant=None):
        return dict(cursor=xp.int32(cursor),counts=xp.zeros((16,2),xp.int32) if counts is None else counts,variant=xp.zeros(16,xp.int32) if variant is None else variant)
    def run_tx(self,c,epoch,tick,*,bad=False,rows=None,actual=None):
        rows=self.setup_rows() if rows is None else rows
        base,_=t.transaction_context(xp,c,epoch=xp.int32(epoch),tick=xp.int32(tick))
        if actual is None:
            q=t.quota_step(jax,xp,*rows,base,tick=xp.int32(tick))
            actual=xp.where(rows[3],q['variant'],c['variant'])
        fn=jax.jit(lambda c,r,v,e,s,b:t.finish_transaction(jax,xp,c,*r,v,epoch=e,tick=s,guard_bad=b))
        return fn(c,rows,actual,xp.int32(epoch),xp.int32(tick),xp.asarray(bad))
    def test_duplicate_and_missing_tick(self):
        c=self.carry();q=self.run_tx(c,1,0);self.assertFalse(q['bad']);self.assertEqual(int(q['carry']['cursor']),1)
        for tick in (0,2):
            z=self.run_tx(q['carry'],1,tick);self.assertTrue(z['bad']);np.testing.assert_array_equal(z['carry']['counts'],q['carry']['counts'])
    def test_epoch_macrohalf(self):
        counts=xp.zeros((16,2),xp.int32).at[2:4].set(xp.array([[8,1],[8,1]],xp.int32))
        q=self.run_tx(self.carry(608,counts),2,0);self.assertFalse(q['bad']);np.testing.assert_array_equal(q['carry']['counts'][2:4],[[16,2],[16,2]])
        z=self.run_tx(self.carry(1824,counts),4,0);self.assertFalse(z['bad']);np.testing.assert_array_equal(z['carry']['counts'][2:4],[[8,1],[8,1]])
    def test_guard_reject_is_transactional(self):
        c=self.carry();q=self.run_tx(c,1,0,bad=True);self.assertTrue(q['bad']);self.assertEqual(int(q['carry']['cursor']),0);np.testing.assert_array_equal(q['carry']['counts'],c['counts'])
        z=self.run_tx(c,1,0,actual=xp.zeros(16,xp.int32));self.assertTrue(z['bad'])
    def test_latch_mutation_and_epoch_reset(self):
        q=self.run_tx(self.carry(),1,0)['carry'];rows=list(self.setup_rows());rows[3]=xp.zeros(16,bool)
        z=self.run_tx(q,1,1,rows=tuple(rows));self.assertFalse(z['bad']);np.testing.assert_array_equal(z['carry']['variant'],q['variant']);np.testing.assert_array_equal(z['carry']['counts'],q['counts'])
        self.assertTrue(self.run_tx(q,1,1,rows=tuple(rows),actual=xp.zeros(16,xp.int32))['bad'])
        self.assertTrue(self.run_tx(self.carry(608),2,0,rows=tuple(rows))['bad'])
    def test_canonical_not_just_equal(self):
        p=xp.array([2,2,3],xp.int32);m=xp.array([5,5,7],xp.int32);l=xp.ones(3,xp.int32);v=xp.array([0,12,14],xp.int32);live=xp.ones(3,bool)
        table=xp.zeros((12,3),xp.float32).at[5].set(xp.array([0,.35,0],xp.float32)).at[7].set(xp.array([0,-.35,0],xp.float32))
        u=xp.array([[0,.35,0],[0,.175,0],[.15,-.275,0]],xp.float32)
        fn=jax.jit(t.live_command_bad,static_argnums=0)
        self.assertFalse(bool(xp.any(fn(xp,p,m,l,v,live,u,u,u,table))))
        wrong=u.at[1,1].set(.35);np.testing.assert_array_equal(fn(xp,p,m,l,v,live,wrong,wrong,wrong,table),[False,True,False])
        np.testing.assert_array_equal(fn(xp,p,m,l,v,live.at[1].set(False),wrong,wrong,wrong,table),[False,False,False])



class TestNativeIdentity(unittest.TestCase):
    def table(self):
        return xp.asarray(((0.,0.,0.),(.2,0.,0.),(.6,0.,0.),(.4,0.,.8),(.4,0.,-.8),(0.,.35,0.),(-.2,0.,0.),(0.,-.35,0.),(.3,.2,0.),(.3,-.2,0.),(0.,0.,.8),(0.,0.,-.8)),xp.float32)
    def test_exact_identity_and_reserved(self):
        table=self.table();q=xp.concatenate((table,xp.asarray(t.BRIDGES,xp.float32)))
        ids=jax.jit(lambda u:t.actual_motion(xp,u,table))(q)
        np.testing.assert_array_equal(ids[:12],np.arange(12));self.assertEqual(int(ids[12]),12);self.assertEqual(int(ids[14]),14);self.assertNotEqual(int(ids[13]),13)
        self.assertFalse(bool(t.motion_valid(xp,xp.int32(13))))
        np.testing.assert_array_equal(t.canonical_motion_command(xp,ids[xp.array([0,5,7,12,14])],table),q[xp.array([0,5,7,12,14])])
    def test_anchor_alias_rejected(self):
        i=xp.int32;p=xp.array([2,2,3,2,0,2],i);m=xp.array([5,5,7,5,0,5],i);v=xp.array([12,12,14,0,0,13],i);u=xp.array([12,5,14,12,12,13],i);live=xp.ones(6,bool)
        fn=jax.jit(lambda *z:t.native_identity_bad(xp,*z))
        np.testing.assert_array_equal(fn(p,m,v,live,u,u),[False,True,False,True,True,True])
        np.testing.assert_array_equal(fn(p,m,v,live,u,u.at[0].set(5)),[True,True,False,True,True,True])
    def test_refresh_identity(self):
        i=xp.int32;p=xp.array([2,2,2,2],i);m=xp.full(4,5,i);v=xp.full(4,12,i);u=xp.array([5,14,12,5],i)
        np.testing.assert_array_equal(t.native_identity_bad(xp,p,m,v,xp.array([False,False,False,True]),u,u),[False,True,False,True])
    def test_exact_actual_witness(self):
        table=self.table();ids=xp.array([5,12,14,13],xp.int32)
        u=t.canonical_motion_command(xp,ids,table)
        fn=jax.jit(lambda a,b,m,n:t.actual_identity_bad(xp,a,b,m,n,table))
        np.testing.assert_array_equal(fn(u,u,ids,ids),[False,False,False,True])
        wrong=u.at[1,1].set(.175001).at[2,0].set(xp.nan)
        np.testing.assert_array_equal(fn(wrong,wrong,ids,ids),[False,True,True,True])
        np.testing.assert_array_equal(fn(u,u,ids,ids.at[1].set(5)),[False,True,False,True])
    def test_source_projection(self):
        steps={'coverage':"""def coverage():
    pre_motion = jp.argmin(jp.sum(jp.abs(COMMANDS - info['command']), axis=-1))
    actor_motion = jp.argmin(jp.sum(jp.abs(COMMANDS - state.obs['state'][9:12]), axis=-1))
    ext_bad = ext_bad|(ext_hard&boundary&(pre_motion!=ext_s['motion']))
    exact_pre = jp.all(COMMANDS[pre_motion] == pre_command)
    exact_actor = jp.all(COMMANDS[actor_motion] == state.obs['state'][9:12])
    out.update(sc3_fields)
""",'ptr':"def ptr():\n    coherent=jp.all(COMMANDS[motion]==pre)\n",'ptr_transition':"def ptr_transition():\n    carry_ok=(x('motion')>=0)&(x('motion')<12)\n    valid=(motion>=0)&(motion<12)\n",'state':"def carry_valid():\n    limits=dict(kind=2,motion=11,side=6)\n    p=s['positive_used']\n",'reward':'def reward():\n    pass\n'}
        guards={'legacy_ptr_batch_contract':"def guard():\n    bad=(motion<0)|(motion>=12)|(x('before_motion')<0)|(x('before_motion')>=12)\n",'legacy_ptr_r12_actual_batch_contract':"def guard():\n    coherent=xp.all(command[xp.clip(motion,0,11)]==pn,axis=-1)\n"}
        lifecycle="def lifecycle():\n    bad=bad|(hard&((pre['outcome']==e.LIVE)|boundary)&(~xp.all(command==native,axis=-1)|(x['h4_motion']!=m)))\n"
        def patch(s,edits):
            old=s
            for a,b in edits:
                if s.count(a)!=1 or b in s:raise ValueError('ANCHOR')
                s=s.replace(a,b,1)
            rev=s
            for a,b in reversed(edits):rev=rev.replace(b,a,1)
            self.assertEqual(rev,old);compile(s,'<fixture>','exec');return s
        s,g,l=t.project_identity_layers(steps,guards,lifecycle,patch)
        self.assertEqual(s['reward'],steps['reward']);self.assertIn('r4_variant_draw',s['coverage']);self.assertIn('live_command_bad',l);self.assertIn('r4t.motion_valid',g['legacy_ptr_batch_contract'])
        with self.assertRaises(ValueError):t.project_identity_layers({**steps,'coverage':steps['coverage'].replace('pre_motion =','wrong =')},guards,lifecycle,patch)

if __name__=='__main__':unittest.main()
