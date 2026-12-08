import unittest
import numpy as np
if __package__:
    from . import scphc_r4a as a
else:
    import scphc_r4a as a


def flags(**kw):
    return dict(dict(valid=True,sync=True,terminal=False,timeout=False,refresh=False,changed=False,ext_censored=False),**kw)


def fixture(n=24, outcome=a.SAFE):
    chunks=[dict(index=i+1,records=[],r3_counts=np.zeros((288,9),np.int64),r3_before=np.zeros((288,2),np.int64),r3_after=np.zeros((288,2),np.int64)) for i in range(4)]
    def add(tick,lane,kind,**kw):
        chunks[0 if tick<160 else 1 if tick<320 else 2 if tick<480 else 3]['records'].append(dict(tick=tick,lane=lane,kind=kind,**kw))
    for lane in range(n):
        add(0,lane,'assign',profile=2,motion=0,level=1,remaining=500)
        add(240,lane,'expose',ordinal=1); add(255,lane,'expose',ordinal=2)
        add(355,lane,'close',outcome=outcome,flags=flags())
    # A late assignment still contributes to old exposure/assignment accounting.
    add(320,n,'assign',profile=2,motion=0,level=1,remaining=500)
    add(560,n,'expose',ordinal=1)
    for c in chunks: c['records'].sort(key=lambda r:r['tick'])
    chunks[0]['r3_counts'][2,0]=n; chunks[1]['r3_counts'][2,1]=n
    chunks[2]['r3_counts'][2,{a.SAFE:3,a.UNSAFE:4,a.OTHER:5}[outcome]]=n
    chunks[2]['r3_counts'][3,0]=1; chunks[3]['r3_counts'][3,1]=1
    chunks[0]['r3_after'][2,0]=chunks[1]['r3_before'][2,0]=n
    chunks[1]['r3_after'][2,1]=chunks[2]['r3_before'][2,1]=n
    chunks[2]['r3_after'][3,0]=chunks[3]['r3_before'][3,0]=1
    chunks[3]['r3_after'][3,1]=1
    return chunks

class TestR4A(unittest.TestCase):
    def test_boundaries(self):
        for p,last in [(2,161),(3,161),(4,123),(5,161)]:
            need=a.required_steps(p)
            for tick,remaining,want in [(last,need,True),(last+1,need,False),(0,need-1,False),(320,1000,False)]:
                c,e=a.assignment_metadata(np,np.int32(tick),np.int32(1),np.int32(p),np.int32(remaining))
                self.assertEqual((int(c),bool(e)),(1,want))
    def test_lane_balance(self):
        lanes=np.arange(a.LANES,dtype=np.int32)
        c,e=a.assignment_metadata(np,0,lanes,np.full_like(lanes,2),500)
        self.assertEqual(np.bincount(c).tolist(),[4096,4096]); self.assertTrue(e.all())
    def test_projection_and_liveness_inputs(self):
        r=a.replay_epoch(np,fixture()); x=a.progression_inputs(np,r,dict.fromkeys(a.CELLS,1))[(2,0)]
        self.assertEqual([v['safe'] for v in x],[12,12]); self.assertEqual([v['assigned'] for v in x],[12,12])
        self.assertEqual(r['pending'].sum(),1); self.assertEqual(r['counts'][...,0].sum(),25)
    def test_unsafe_retained(self):
        r=a.replay_epoch(np,fixture(outcome=a.UNSAFE)); x=a.progression_inputs(np,r,dict.fromkeys(a.CELLS,1))[(2,0)]
        self.assertEqual([v['live_unsafe'] for v in x],[12,12]); self.assertEqual(sum(v['safe'] for v in x),0)
    def test_projection_mutation(self):
        c=fixture(); c[0]['r3_counts'][2,0]+=1
        with self.assertRaisesRegex(ValueError,'R3_PROJECTION'): a.replay_epoch(np,c)
    def test_early_success_mutation(self):
        c=fixture(); next(r for r in c[2]['records'] if r['kind']=='close')['tick']=354
        with self.assertRaisesRegex(ValueError,'RECOVERY_TAIL'): a.replay_epoch(np,c)
    def test_ordinal_mutation(self):
        c=fixture(); c[1]['records'][0]['ordinal']=2
        with self.assertRaisesRegex(ValueError,'ORDINAL'): a.replay_epoch(np,c)
    def test_clock_mutation(self):
        c=fixture(); c[0]['records'][0]['tick']=160
        with self.assertRaisesRegex(ValueError,'CLOCK_LANE'): a.replay_epoch(np,c)
    def test_early_terminal_not_censor(self):
        c=fixture(n=0); c[2]['records']=[dict(tick=320,lane=0,kind='assign',profile=2,motion=0,level=1,remaining=500)]
        c[3]['records'] += [dict(tick=561,lane=0,kind='close',outcome=a.TERMINAL,flags=flags(terminal=True))]
        c[3]['r3_counts'][3,6]=1; c[3]['r3_after'][3,1]=0
        r=a.replay_epoch(np,c); self.assertEqual(r['counts'][...,6].sum(),1); self.assertEqual(r['pending'].sum(),0)
        self.assertEqual(sum(v['terminal'] for v in a.progression_inputs(np,r,dict.fromkeys(a.CELLS,1))[(2,0)]),0)

    def test_edge_mutation(self):
        c=fixture(); c[1]['r3_before'][2,0]-=1
        with self.assertRaisesRegex(ValueError,'R3_EDGE_BIND'): a.replay_epoch(np,c)
    def test_close_cause_mutation(self):
        c=fixture(); r=next(r for r in c[2]['records'] if r['kind']=='close'); r['flags']['terminal']=True
        with self.assertRaisesRegex(ValueError,'CLOSE_CAUSE'): a.replay_epoch(np,c)
    def test_terminal_timeout_precedence(self):
        c=fixture(n=0); c[3]['records'] += [dict(tick=561,lane=0,kind='close',outcome=a.TERMINAL,flags=flags(terminal=True,timeout=True))]
        c[3]['r3_counts'][3,6]=1; c[3]['r3_after'][3,1]=0
        with self.assertRaisesRegex(ValueError,'CLOSE_CAUSE'): a.replay_epoch(np,c)
    def test_invalid_committed_rejected(self):
        c=fixture(); next(r for r in c[2]['records'] if r['kind']=='close')['flags']['valid']=False
        with self.assertRaisesRegex(ValueError,'INVALID_ROW'): a.replay_epoch(np,c)



class TestCompactEligibility(unittest.TestCase):
    def inputs(self, tick, profiles, boundary, age, clock, carry, *, old=None):
        i=np.int32; p=np.asarray(profiles,i); sh=p.shape
        x=dict(ext_pre_profile=p,ext_pre_motion=np.where(p==3,7,5).astype(i),
               ext_pre_age=np.asarray(age,i),ext_pre_count=np.zeros(sh,i),
               sc3_pre_level=np.ones(sh,i),sc3_pre_half=np.ones(sh,i),
               sc3_pre_outcome=np.zeros(sh,i),sc3_post_outcome=np.zeros(sh,i),
               h4_boundary=np.asarray(boundary,i),m463_event=np.zeros(sh,i),
               ptr_pre_step=np.asarray(clock,i))
        q=np.zeros((288,9),i)
        for pp,m,b in zip(p.flat,x['ext_pre_motion'].flat,x['h4_boundary'].flat):
            if pp>=2 and b:q[(((pp-2)*6+m%6)*6+1)*2,0]+=1
        return x,{k:np.asarray(v,i) for k,v in carry.items()},q if old is None else old
    def run_batch(self,tick,inputs):
        import jax
        import jax.numpy as xp
        with jax.default_device(jax.devices('cpu')[0]):
            x,c,q=jax.tree_util.tree_map(xp.asarray,inputs)
            fn=jax.jit(lambda xx,cc,qq,tt:a.compact_eligible_batch(jax,xp,xx,cc,qq,start_tick=tt))
            return jax.device_get(fn(x,c,q,xp.asarray(tick,xp.int32)))
    def test_assignment_horizon_and_lane_cohorts(self):
        x=self.inputs(0,[[2],[2],[4],[4]],[[1]]*4,[[0]]*4,[[53],[54],[15],[16]],dict(assigned=[-1]*4,remaining=[-1]*4))
        q=self.run_batch(0,x);self.assertFalse(q['bad'])
        self.assertEqual(q['counts'][:,:,:,:,1,0].sum(),2)
        self.assertEqual(q['counts'][:,:,:,0,1,0].sum(),2)
        self.assertEqual(q['carry']['remaining'].tolist(),[447,446,485,484])
    def test_cross_batch_latch_and_temporal_cutoff(self):
        c=dict(assigned=[0,0],remaining=[500,500])
        x=self.inputs(161,[[2,2],[2,2]],[[1,0],[0,1]],[[0,1],[161,0]],[[0,1],[161,0]],c)
        q=self.run_batch(161,x);self.assertFalse(q['bad'])
        self.assertEqual(q['counts'][:,:,:,:,1,0].sum(),1)
        self.assertEqual(q['counts'][:,:,:,:,0,0].sum(),1)
        self.assertEqual(q['carry']['assigned'].tolist(),[161,162])
        x=self.inputs(163,[[2],[2]],[[0],[0]],[[2],[1]],[[2],[1]],q['carry'])
        q2=self.run_batch(163,x);self.assertFalse(q2['bad']);self.assertEqual(q2['carry']['assigned'].tolist(),[161,162])
    def test_reject_wrong_clock_or_projection_without_credit(self):
        for field in ('ext_pre_age','sc3_pre_half','old'):
            x,c,q=self.inputs(0,[[2]],[[1]],[[0]],[[0]],dict(assigned=[-1],remaining=[-1]))
            if field=='old':q[62,0]+=1
            else:x[field][0,0]+=1
            z=self.run_batch(0,(x,c,q));self.assertTrue(z['bad']);self.assertEqual(z['counts'].sum(),0)
            self.assertEqual(z['carry']['assigned'].tolist(),[-1])


    def test_closure_retains_assignment_cohort_after_half_boundary(self):
        x,c,q=self.inputs(355,[[2],[2]],[[0],[0]],[[355],[193]],[[355],[193]],dict(assigned=[0,162],remaining=[500,500]))
        x['sc3_post_outcome'][:]=a.SAFE
        q[62,3]=2
        z=self.run_batch(355,(x,c,q));self.assertFalse(z['bad'])
        self.assertEqual(z['counts'][:,:,:,0,1,3].sum(),1)
        self.assertEqual(z['counts'][:,:,:,1,0,3].sum(),1)
        self.assertEqual(z['counts'][:,:,1].sum(),0)
    def test_dynamic_out_of_epoch_rejected(self):
        x=self.inputs(0,[[2]],[[1]],[[0]],[[0]],dict(assigned=[-1],remaining=[-1]))
        for tick in (-1,608):
            q=self.run_batch(tick,x);self.assertTrue(q['bad']);self.assertEqual(q['counts'].sum(),0)




import jax
import jax.numpy as xp

class TestEligiblePartition(unittest.TestCase):
    def test_hist_identity(self):
        ids=xp.array([[0],[12]],xp.int32);idx=xp.array([[249],[251]],xp.int32)
        masks=[xp.ones((2,1),bool)]+[xp.zeros((2,1),bool)]*8
        fn=jax.jit(lambda v:a.partition_histograms(xp,idx,masks,v,xp.asarray(True)))
        q=fn(ids);self.assertEqual(q.shape,(2,24,6,2,2,2,9));np.testing.assert_array_equal(q.sum(axis=(1,2,3,4,5,6)),[1,1])
        self.assertEqual(int(q[0,...,0].sum()),1);self.assertEqual(int(q[1,...,0].sum()),1)
    def edge_fixture(self):
        i=xp.int32
        info=dict(ext_carry=dict(profile=xp.array([2,2],i),motion=xp.array([5,5],i),count=xp.array([0,1],i)),sc3_carry=dict(level=xp.ones(2,i),half=xp.ones(2,i),outcome=xp.zeros(2,i)))
        carry=dict(assigned=xp.zeros(2,i),remaining=xp.full(2,500,i));v=xp.array([0,12],i)
        return info,carry,v
    def test_pending_edges(self):
        info,c,v=self.edge_fixture();fn=jax.jit(lambda info,c,v,t:a.compact_partition_edge(xp,info,c,v,tick=t))
        q=fn(info,c,v,xp.int32(300));self.assertFalse(q['bad']);self.assertEqual(int(q['edge'][0,...,0].sum()),1);self.assertEqual(int(q['edge'][1,...,1].sum()),1)
        self.assertTrue(fn(info,c,v,xp.int32(0))['bad'])
        self.assertTrue(fn(info,c,v.at[1].set(13),xp.int32(300))['bad'])
        self.assertTrue(fn(info,dict(c,remaining=c['remaining'].at[1].set(446)),v,xp.int32(300))['bad'])
    def test_balance_rejects_identity_swap(self):
        info,c,v=self.edge_fixture();edge=a.compact_partition_edge(xp,info,c,v,tick=xp.int32(300))['edge'];counts=xp.zeros((2,)+a.SHAPE+(9,),xp.int32)
        fn=jax.jit(lambda x,y,z:a.partition_balance_bad(xp,x,y,z))
        self.assertFalse(fn(counts,edge,edge));self.assertTrue(fn(counts,edge,edge[::-1]));self.assertTrue(fn(counts.at[0,0,0,0,0,0,7].set(1),edge,edge))
    def test_closed_variant_not_pending(self):
        info,c,v=self.edge_fixture();info['sc3_carry']['outcome']=xp.array([0,1],xp.int32)
        q=a.compact_partition_edge(xp,info,c,v,tick=xp.int32(355));self.assertFalse(q['bad']);self.assertEqual(int(q['edge'].sum()),1)

if __name__=='__main__': unittest.main()
