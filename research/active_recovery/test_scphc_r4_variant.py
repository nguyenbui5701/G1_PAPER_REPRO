import unittest
import numpy as np
try:
    from . import scphc_r4_variant as v
except ImportError:
    import scphc_r4_variant as v


def fixture(*,approved=False):
    a,b,r=v.a,v.b,v.r
    rows=[dict(profile=2,motion=5,active=1,level_draw=.3,variant_draw=0.,left_stage='LEFT_EASY',epoch=1,chunk=1,tick=0,lane=i,episode=1,remaining=500) for i in range(16)]
    qs=(v.approved_boundary_replay(rows) if approved else b.replay_boundaries(rows))['records']; tails={}
    def chunks():
        return [dict(index=i+1,records=[],r3_counts=np.zeros((288,9),np.int64),r3_before=np.zeros((288,2),np.int64),r3_after=np.zeros((288,2),np.int64)) for i in range(4)]
    all_ch,old=chunks(),chunks()
    flags=dict(valid=True,sync=True,terminal=False,timeout=False,refresh=False,changed=False,ext_censored=False)
    for i,q in enumerate(qs):
        name=q['variant'];cmd=tuple(map(r.f32,v.ext.COMMANDS[5])) if name is None else q['hypothetical_command']
        k=dict(lane=i,episode=1,variant=name,command=cmd)
        all_ch[0]['records'].append(dict(k,tick=0,kind='assign',profile=2,motion=5,level=1,remaining=500,first_due=240,gaps=(15,),initial_direction=2))
        for n,t in ((1,240),(2,255)):
            all_ch[1]['records'].append(dict(k,tick=t,kind='expose',ordinal=n,direction=2,magnitude=r.dose(1,n,.5),legacy_magnitude=.5))
        all_ch[2]['records'].append(dict(k,tick=355,kind='close',outcome=a.SAFE,flags=flags.copy()))
        tails[355,i]=[dict(tick=255+age,lane=i,assigned=0,command=cmd,row=dict(age=age,terminal=False,censored=False,valid=True,sync=True,safe=True,left_load=1.,right_load=1.,tilt=0.,track_l=1.,track_a=.75)) for age in range(1,101)]
    for ch in all_ch: ch['records'].sort(key=lambda e:(e['tick'],e['lane']))
    for n,ch in ((16,all_ch),(14,old)):
        j=(5*6+1)*2
        ch[0]['r3_counts'][j,0]=n;ch[1]['r3_counts'][j,1]=n;ch[2]['r3_counts'][j,3]=n
        ch[0]['r3_after'][j,0]=ch[1]['r3_before'][j,0]=n
        ch[1]['r3_after'][j,1]=ch[2]['r3_before'][j,1]=n
    return rows,all_ch,old,dict.fromkeys(a.CELLS,1),tails


class TestVariant(unittest.TestCase):
    def run_fixture(self,f):
        return v.mixed_epoch(np,1,*f)
    def test_partition_and_held(self):
        q=self.run_fixture(fixture())
        self.assertEqual((int(q['original_counts'][...,0].sum()),int(q['variant_counts'][...,0].sum())),(14,2))
        self.assertEqual(q['dose_counts'],dict(original_events=28,variant_events=4,original_legacy_events=0))
        self.assertEqual(q['variant_tail_count'],2)
        self.assertIsNone(q['actual_next']);self.assertFalse(q['production_authorized'])
    def test_cohort_alternative(self):
        q=v.cohort_quota_preview(fixture()[0]);self.assertEqual([p['variant_total'] for p in q['parity_proposal']],[1,1]);self.assertIsNone(q['selected_allocation'])

    def test_approved_parity_reader(self):
        f=fixture(approved=True)
        q=v.approved_boundary_replay(f[0])
        self.assertEqual([i for i,z in enumerate(q['records']) if z['variant'] is not None],[14,15])
        z=v.mixed_epoch(np,1,*f,approved=True)
        self.assertTrue(z['treatment_approved'])
        self.assertEqual(z['dose_counts'],dict(original_events=28,variant_events=4,original_legacy_events=0))
        self.assertIsNone(z['actual_next'])
        with self.assertRaisesRegex(ValueError,'ASSIGN_BIND'):
            v.mixed_epoch(np,1,*fixture(),approved=True)
    def test_approved_stage_fixed(self):
        rows=fixture()[0]
        for row in rows:row['left_stage']='LEFT_MID'
        with self.assertRaisesRegex(ValueError,'APPROVED_STAGE'):
            v.approved_boundary_replay(rows)

    def test_forged_partition(self):
        f=fixture();f[2][0]['r3_counts'][62,0]+=1
        with self.assertRaises(ValueError):self.run_fixture(f)
    def test_alias_and_missing_boundary(self):
        f=fixture();f[1][0]['records'][7]['variant']=None
        with self.assertRaisesRegex(ValueError,'ASSIGN_BIND'):self.run_fixture(f)
        f=fixture();f[0].pop()
        with self.assertRaisesRegex(ValueError,'BOUNDARY'):self.run_fixture(f)
    def test_latched_command(self):
        f=fixture();f[1][1]['records'][7]['command']=(0.,0.,0.)
        with self.assertRaisesRegex(ValueError,'LATCH_OR_HORIZON'):self.run_fixture(f)
    def test_dose_and_schedule(self):
        f=fixture();f[1][1]['records'][7]['magnitude']=.5
        with self.assertRaisesRegex(ValueError,'DOSE'):self.run_fixture(f)
        f=fixture();f[1][0]['records'][7]['first_due']=250
        with self.assertRaisesRegex(ValueError,'EVENT_SCHEDULE'):self.run_fixture(f)
    def test_variant_tail(self):
        f=fixture();f[4][355,7][-1]['row']['safe']=False
        with self.assertRaisesRegex(ValueError,'TAIL_OUTCOME'):self.run_fixture(f)
    def test_active_bind(self):
        f=fixture();f[3][2,5]=2
        with self.assertRaisesRegex(ValueError,'ACTIVE_BIND'):self.run_fixture(f)

    def test_terminal_and_censor_partition(self):
        for outcome,flag,column in ((v.a.TERMINAL,'terminal',6),(v.a.CENSORED,'refresh',8)):
            f=fixture();ch=f[1];j=62
            close=next(e for e in ch[2]['records'] if e['lane']==7)
            ch[2]['records'].remove(close);close.update(tick=241,outcome=outcome)
            close['flags'][flag]=True
            ch[1]['records']=[e for e in ch[1]['records'] if not (e['lane']==7 and e['ordinal']==2)]
            ch[1]['records'].append(close);ch[1]['records'].sort(key=lambda e:(e['tick'],e['lane']))
            ch[1]['r3_counts'][j,column]+=1;ch[2]['r3_counts'][j,3]-=1
            ch[1]['r3_after'][j,1]-=1;ch[2]['r3_before'][j,1]-=1
            f[4].pop((355,7));q=self.run_fixture(f)
            self.assertEqual(int(q['variant_counts'][...,column].sum()),1)
            self.assertEqual(int(q['original_counts'][...,3].sum()),14)
    def test_legacy_dose_protection(self):
        f=fixture();f[1][1]['records'][7]['legacy_magnitude']=.1
        with self.assertRaisesRegex(ValueError,'DOSE'):self.run_fixture(f)
        rows=fixture()[0]
        for row in rows:row['level_draw']=.9
        q=v.cohort_quota_preview(rows)
        self.assertEqual(sum(x['variant_total'] for x in q['parity_proposal']),0)


    def test_pending_missing_expiry(self):
        f=fixture();ch=f[1];j=62
        ch[1]['records']=[e for e in ch[1]['records'] if e['lane']!=7]
        ch[2]['records']=[e for e in ch[2]['records'] if e['lane']!=7]
        ch[1]['r3_counts'][j,1]-=1;ch[2]['r3_counts'][j,3]-=1
        ch[1]['r3_after'][j]=ch[2]['r3_before'][j]=[1,15]
        ch[2]['r3_after'][j]=ch[3]['r3_before'][j]=ch[3]['r3_after'][j]=[1,0]
        f[4].pop((355,7))
        with self.assertRaisesRegex(ValueError,'OVERDUE_PENDING'):self.run_fixture(f)

    def test_deadlines(self):
        s=dict(profile=2,n=0,assigned=10,due=240,gaps=(15,),last=-1,remaining=500)
        self.assertEqual(v.deadline(s),258);v.check_pending({0:s},258)
        with self.assertRaisesRegex(ValueError,'OVERDUE_PENDING'):v.check_pending({0:s},259)
        s.update(n=1,last=250);self.assertEqual(v.deadline(s),273)
        s.update(n=2,last=265);self.assertEqual(v.deadline(s),365)
        s.update(profile=4,gaps=(15,30));self.assertEqual(v.deadline(s),303)
        s.update(n=3,last=295);self.assertEqual(v.deadline(s),395)
        s.update(remaining=100)
        with self.assertRaisesRegex(ValueError,'OVERDUE_PENDING'):v.check_pending({0:s},110)

    def test_compact_pre_policy(self):
        i=np.int32; f=np.float32
        q=dict(h4_boundary=np.array([1,1,0],i),ext_pre_profile=np.array([2,1,3],i),ext_pre_motion=np.array([5,1,7],i),sc3_active=np.array([1,-1,2],i),sc3_draw=np.array([.3,.5,.9],f),sc3_pre_level=np.array([1,-1,5],i),sc3_pre_half=np.array([1,0,1],i),bad=np.zeros(3,bool))
        actual={k:x.copy() for k,x in q.items() if k!='bad'}
        self.assertEqual(int(v.compact_pre_policy_check(np,q,actual)['accepted_hard_boundaries']),1)
        for field in actual:
            z={k:x.copy() for k,x in actual.items()};z[field][0]+=1
            z=v.compact_pre_policy_check(np,q,z)
            self.assertEqual(int(z['bad_count']),1);self.assertEqual(int(z['accepted_hard_boundaries']),0)
        q['bad'][2]=True
        self.assertEqual(int(v.compact_pre_policy_check(np,q,actual)['accepted_hard_boundaries']),0)
        actual['h4_boundary']=actual['h4_boundary'].astype(bool)
        with self.assertRaisesRegex(ValueError,'PRE_ROW_SCHEMA'):v.compact_pre_policy_check(np,q,actual)

    def test_outer_episode_clock_schema(self):
        f=np.float32
        clock=np.array([0,1,500,1000],f);done=np.array([0,0,1,1],f)
        boundary,bad=v.outer_episode_boundary(np,clock,done)
        np.testing.assert_array_equal(boundary,[True,False,True,True])
        self.assertFalse(bool(bad.any()))
        for invalid in (np.nan,np.inf,-1.,.5,1001.):
            _,bad=v.outer_episode_boundary(np,np.array([invalid],f),np.zeros(1,f))
            self.assertTrue(bool(bad[0]))
        for invalid in (np.nan,np.inf,-1.,.5,2.):
            _,bad=v.outer_episode_boundary(np,np.zeros(1,f),np.array([invalid],f))
            self.assertTrue(bool(bad[0]))
        for wrong in (clock.astype(np.int32),clock.astype(np.float64),clock[None,:]):
            with self.assertRaisesRegex(ValueError,'PRE_CLOCK_SCHEMA'):
                v.outer_episode_boundary(np,wrong,done)
        with self.assertRaisesRegex(ValueError,'PRE_CLOCK_SCHEMA'):
            v.outer_episode_boundary(np,clock,done[:1])

    def test_pre_policy_rng_cpu(self):
        import jax
        import jax.numpy as xp
        try:
            from . import scphc_r3_binding as rb
        except ImportError:
            import scphc_r3_binding as rb
        with jax.default_device(jax.devices('cpu')[0]):
            n=32;i=xp.int32;f=xp.float32
            keys=jax.random.split(jax.random.PRNGKey(11),n)
            cdf=xp.broadcast_to(xp.asarray([[(m+1)/6 if m<6 else 1. for m in range(12)] if p!=3 else [0.]*6+[(j+1)/6 for j in range(6)] for p in range(6)],f),(n,6,12))
            prep,_=jax.vmap(lambda k,c:v.ext.prepare_assignment(jax,xp,k,xp.int32(0),c))(keys,cdf)
            hard=prep['profile']>=2
            cmd=xp.where(hard[:,None],v.ext.command(xp,prep['motion']),xp.zeros((n,3),f))
            obs=xp.zeros((n,12),f).at[:,9:12].set(cmd)
            carry={k:xp.full((n,),z,i) for k,z in zip(rb.CARRY,(-1,0,rb.INACTIVE,0,0,0,0))}
            info=dict(steps=xp.zeros(n,f),rng=keys,ext_cdf=cdf,ext_prepared=prep,ext_carry=prep,ext_baseline_command=xp.zeros((n,3),f),command=cmd,sc3_carry=carry,sc3_active_table=xp.ones((n,24),i),sc3_half_now=xp.ones(n,i))
            obs=dict(state=obs,privileged_state=obs)
            def preview(s,o,active=1,half=1,done=None,cdf=None):
                return v.preview_original_pre_policy(jax,xp,s,o,xp.zeros(n,f) if done is None else done,active_table=xp.full((24,),active,i),half_now=half,expected_cdf=info['ext_cdf'][0] if cdf is None else cdf)
            q=preview(info,obs)
            compiled=jax.jit(lambda s,o,d:preview(s,o,done=d))
            compiled_q=compiled(info,obs,xp.zeros(n,f))
            for name in q:
                np.testing.assert_array_equal(compiled_q[name],q[name])
            for invalid in (float('nan'),float('inf'),-.5,.5,1001.):
                invalid_info=dict(info,steps=info['steps'].at[0].set(invalid))
                self.assertTrue(bool(compiled(invalid_info,obs,xp.zeros(n,f))['bad'][0]))
            self.assertFalse(bool(xp.any(q['bad'])));self.assertGreater(int(xp.sum(hard)),0)
            for j,k in enumerate(keys):
                draw=jax.random.uniform(jax.random.fold_in(jax.random.split(k,8)[1],31001),(),dtype=f)
                self.assertEqual(float(draw),float(q['sc3_draw'][j]))
                if hard[j]:self.assertEqual(int(q['sc3_pre_level'][j]),v.r.select_level(v.r.level_cdf(1),float(draw)))
            self.assertTrue(bool(xp.all(preview(info,obs,active=3)['bad'])))
            self.assertTrue(bool(xp.all(preview(info,obs,half=2)['bad'])))
            reset=preview(dict(info,steps=xp.full((n,),500,f)),obs,done=xp.ones(n,f))
            self.assertFalse(bool(xp.any(reset['bad'])))
            np.testing.assert_array_equal(reset['h4_boundary'],q['h4_boundary'])
            np.testing.assert_array_equal(reset['sc3_pre_level'],q['sc3_pre_level'])
            self.assertTrue(bool(xp.all(preview(info,obs,cdf=info['ext_cdf'][0].at[2,0].set(.1))['bad'])))
            self.assertTrue(bool(xp.all(preview(info,obs,done=xp.full((n,),2.,f))['bad'])))
            z=preview(dict(info,sc3_active_table=xp.full((n,24),3,i)),obs,active=3)
            self.assertGreater(int(v.compact_pre_policy_check(xp,z,q)['bad_count']),0)
            self.assertEqual(int(v.compact_pre_policy_check(xp,z,q)['accepted_hard_boundaries']),0)
            j=int(xp.argmax(hard))
            self.assertTrue(bool(preview(info,dict(obs,state=obs['state'].at[j,9].add(.1)))['bad'][j]))
            badp=dict(prep,due=prep['due'].at[j].add(1))
            self.assertTrue(bool(preview(dict(info,ext_prepared=badp),obs)['bad'][j]))
            pre=rb.assignment(xp,carry,xp.ones(n,bool),q['ext_pre_profile'],q['ext_pre_motion'],q['sc3_active'],info['sc3_half_now'],q['sc3_draw'])
            z=preview(dict(info,steps=xp.ones(n,f),sc3_carry=pre,sc3_active_table=xp.full((n,24),4,i)),obs,active=4)
            self.assertFalse(bool(xp.any(z['bad'])))
            np.testing.assert_array_equal(z['sc3_pre_level'],q['sc3_pre_level'])
            np.testing.assert_array_equal(z['sc3_pre_half'],q['sc3_pre_half'])



try:
    from . import scphc_r4_variant as v, scphc_r3_binding as rb
except ImportError:
    import scphc_r4_variant as v
    import scphc_r3_binding as rb


def compact_fixture():
    # Four lanes x three ticks: nonexposed close, exposed close, original
    # legacy event still pending, ordinary lane. Actual masks only.
    i=np.int32;f=np.float32
    x={k:np.zeros((4,3),i) for k in ('ext_pre_profile','ext_pre_motion','ext_pre_count','ext_post_count','sc3_pre_level','sc3_pre_half','sc3_pre_outcome','sc3_post_outcome','h4_boundary','m463_event','m463_direction','ext_row_executed','ext_row_actual_direction','ext_row_outcome','sc3_pre_old_chain','h4_tick_kind','h4_tick_age','h4_tick_survived','ext_pre_age','sc3_post_cal_streak')}
    x['ext_pre_profile'][:3]=2;x['ext_pre_motion'][:3]=5
    x['sc3_pre_level'][:3]=1;x['sc3_pre_level'][2]=5;x['sc3_pre_level'][3]=-1
    x['sc3_pre_half'][:3]=1;x['sc3_pre_outcome'][3]=rb.INACTIVE;x['sc3_post_outcome'][3]=rb.INACTIVE
    x['h4_boundary'][:,0]=1
    x['sc3_post_outcome'][0,1:]=rb.NONEXPOSED;x['sc3_pre_outcome'][0,2]=rb.NONEXPOSED;x['ext_row_outcome'][0,1]=v.ext.CENSORED
    x['sc3_post_outcome'][1,2]=rb.TERMINAL;x['ext_row_outcome'][1,2]=v.ext.FAILED
    x['m463_magnitude']=np.zeros((4,3),f)
    for lane,mag in ((1,.2),(2,.5)):
        x['m463_event'][lane,1]=1;x['ext_row_executed'][lane,1]=1;x['m463_direction'][lane,1]=2;x['ext_row_actual_direction'][lane,1]=2;x['m463_magnitude'][lane,1]=mag
        x['ext_pre_count'][lane,2]=1;x['ext_post_count'][lane,1:]=1
    def edge(p,m,n,l,h,o):
        return dict(ext_carry={k:np.array(z,i) for k,z in zip(('profile','motion','count'),(p,m,n))},sc3_carry={k:np.array(z,i) for k,z in zip(('level','half','outcome'),(l,h,o))})
    before=edge([0]*4,[0]*4,[0]*4,[-1]*4,[0]*4,[rb.INACTIVE]*4)
    after=edge([2,2,2,0],[5,5,5,0],[0,1,1,0],[1,1,5,-1],[1,1,1,0],[rb.NONEXPOSED,rb.TERMINAL,rb.PENDING,rb.INACTIVE])
    return x,before,after

class TestGuard(unittest.TestCase):
    def test_valid(self):
        self.assertFalse(bool(v.original_compact_guard(np,*compact_fixture())))
    def test_edge_mismatch(self):
        x,a,b=compact_fixture();b['ext_carry']['count'][2]=0
        self.assertTrue(bool(v.original_compact_guard(np,x,a,b)))
    def test_e2_outcome_mismatch(self):
        x,a,b=compact_fixture();x['ext_row_outcome'][1,2]=v.ext.SUCCESS
        self.assertTrue(bool(v.original_compact_guard(np,x,a,b)))
    def test_event_mismatch(self):
        x,a,b=compact_fixture();x['ext_row_actual_direction'][1,1]=3
        self.assertTrue(bool(v.original_compact_guard(np,x,a,b)))
    def test_producer_compact_corruption(self):
        def forged(xp,x,valid):
            q=rb.compact_reduce(xp,x,valid);q['sc3_dose'][0,2]+=1;return q
        self.assertTrue(bool(v.original_compact_guard(np,*compact_fixture(),reducer=forged)))
    def test_sentinel_corruption(self):
        def forged(xp,x,valid):
            q=rb.compact_reduce(xp,x,valid);q['sc3_dose'][:,1]=0;return q
        self.assertTrue(bool(v.original_compact_guard(np,*compact_fixture(),reducer=forged)))
    def test_bad_schema(self):
        x,a,b=compact_fixture();x['m463_event']=x['m463_event'].astype(bool)
        with self.assertRaisesRegex(ValueError,'GUARD_ROW_SCHEMA'):v.original_compact_guard(np,x,a,b)
    def test_projection_and_reverse(self):
        base='''def train():
  raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')
  def step():
    from research.active_recovery.scphc_r3_binding import actual_batch,reduce
    r12_bad=actual_batch(jnp,data,{**r12_before,**ptr_before,**iarl_before},state.info,ptr_before_done,state.done)
    r12_valid=~jnp.any(r12_bad)
    r12_valid=jax.lax.pmin(r12_valid.astype(jnp.int32),_PMAP_AXIS_NAME)==1
    def r12_update(_):
      norm=running_statistics.update()
    def r12_reject(_):
      pass
    return jax.lax.cond(r12_valid,r12_update,r12_reject,None)
'''
        q=v.project_original_guard_source(base);self.assertIn('guarded_original_batch as actual_batch',q)
        self.assertIn('SCPHC_R4_ORIGINAL_GENERATED_EXECUTION_HELD',q)
        with self.assertRaisesRegex(ValueError,'GUARD_ORDER'):v.project_original_guard_source(base.replace('    r12_valid=~jnp.any(r12_bad)\n','').replace('    from research','    r12_valid=~jnp.any(r12_bad)\n    from research'))
        with self.assertRaisesRegex(ValueError,'GUARD_UNCONDITIONAL_HOLD'):v.project_original_guard_source(base.replace('  raise RuntimeError','  if False: raise RuntimeError'))
        dummy=base.replace("  raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')\n",'').replace('def train():',"def dummy():\n  raise RuntimeError('SCPHC_R3_GENERATED_EXECUTION_HELD')\ndef train():")
        with self.assertRaisesRegex(ValueError,'GUARD_UNCONDITIONAL_HOLD'):v.project_original_guard_source(dummy)
    def test_bin_relabel_conserves_aggregate(self):
        def forged(xp,x,valid):
            q=rb.compact_reduce(xp,x,valid)
            q['sc3_counts'][62,0]-=1;q['sc3_counts'][63,0]+=1
            q['sc3_counts'][62,2]-=1;q['sc3_counts'][63,2]+=1
            return q
        self.assertTrue(bool(v.original_compact_guard(np,*compact_fixture(),reducer=forged)))
    def test_closed_edge_domain(self):
        x,a,b=compact_fixture();b['sc3_carry']['level'][0]=-1
        self.assertTrue(bool(v.original_compact_guard(np,x,a,b)))
    def test_jax_jit(self):
        import jax
        import jax.numpy as xp
        with jax.default_device(jax.devices('cpu')[0]):
            fn=jax.jit(lambda x,a,b:v.original_compact_guard(xp,x,a,b))
            x,a,b=jax.tree_util.tree_map(xp.asarray,compact_fixture())
            self.assertFalse(bool(fn(x,a,b)))
            self.assertTrue(bool(fn(dict(x,ext_row_actual_direction=x['ext_row_actual_direction'].at[1,1].set(3)),a,b)))



class TestWorkerBind(unittest.TestCase):
    def fixture(self):
        workers={
            'ptr_clear_lat_worker':"def ptr_clear_lat_worker():\n    raise RuntimeError('HARD30_WORKER_EXECUTION_HELD')\n    ptr_clear_lat_guarded_generated_source(None)\n",
            'ptr_clear_lat_runtime_main':"def ptr_clear_lat_runtime_main():\n    raise RuntimeError('HARD30_SUPERVISOR_EXECUTION_HELD')\n"}
        old=lambda raw:raw
        ns={'ptr_clear_lat_guarded_generated_source':old}
        for k,s in workers.items():exec(compile(s,'<held '+k+'>','exec'),ns)
        return ns,workers,old
    def test_bind_stays_held(self):
        ns,workers,old=self.fixture();v.bind_held_original_namespace(ns,workers,old)
        self.assertIs(ns['ptr_clear_lat_guarded_generated_source'],v.generated_original_held_source)
        for k in workers:
            with self.assertRaisesRegex(RuntimeError,'EXECUTION_HELD'):ns[k]()
    def test_reject_live_alias(self):
        ns,workers,old=self.fixture()
        exec('def ptr_clear_lat_worker():\n    return None',ns)
        with self.assertRaisesRegex(ValueError,'WORKER_CODE'):v.bind_held_original_namespace(ns,workers,old)
        self.assertIs(ns['ptr_clear_lat_guarded_generated_source'],old)
    def test_reject_wrong_generator(self):
        ns,workers,old=self.fixture()
        with self.assertRaisesRegex(ValueError,'WORKER_GENERATOR'):v.bind_held_original_namespace(ns,workers,lambda x:x)



class TestPartitionReader(unittest.TestCase):
    def fixture(self):
        i=np.int64;split=np.zeros((2,24,6,2,2,2,9),i);split[0,5,1,0,0,1,0]=1;split[1,5,1,0,1,1,0]=1
        left=np.zeros((2,24,6,2,2,2,2),i);right=left.copy();right[0,5,1,0,0,1,0]=1;right[1,5,1,0,1,1,0]=1
        shapes={'sc3_counts':(288,9),'sc3_dose':(432,3),'sc3_old_tail':(24,),'sc3_cal':(48,2),'sc3_upper':(432,)}
        total={k:np.zeros(sh,i) for k,sh in shapes.items()};counts=split.sum(axis=(4,5)).reshape(2,288,9);total['sc3_counts']=counts.sum(axis=0)
        p=dict(identity_counts=split,all_hard_eligible=split.sum(axis=0),original_counts=counts[0],variant_counts=counts[1],original_events=np.zeros(432,i),variant_events=np.zeros(432,i))
        for k in shapes:
            if k!='sc3_counts':
                for prefix in ('original_','variant_'):p[prefix+k]=np.zeros(shapes[k],i)
        return total,p,left,right
    def test_read(self):
        q=v.read_partition_chunk(np,1,*self.fixture());self.assertEqual(int(q['original_counts'].sum()),1);self.assertEqual(int(q['variant_counts'].sum()),1);self.assertFalse(q['production_authorized'])
    def test_edge_swap(self):
        t,p,l,r=self.fixture()
        with self.assertRaisesRegex(ValueError,'HOST_PARTITION_BALANCE'):v.read_partition_chunk(np,1,t,p,l,r[::-1])
    def test_packed_mutation(self):
        t,p,l,r=self.fixture();p['original_sc3_cal'][0,0]=1
        with self.assertRaisesRegex(ValueError,'HOST_PACKED_SUM'):v.read_partition_chunk(np,1,t,p,l,r)
    def test_bridge_sentinel(self):
        t,p,l,r=self.fixture();p['variant_sc3_dose'][0,0:2]=1;t['sc3_dose'][0,0:2]=1
        with self.assertRaisesRegex(ValueError,'HOST_BRIDGE_SENTINEL'):v.read_partition_chunk(np,1,t,p,l,r)



class TestHost(unittest.TestCase):
    def test_edge(self):
        i=np.int32;z=lambda:np.zeros((1,8192),i);p=z();m=z();n=z();l=z();h=z();o=z();p[0,:2]=2;m[0,:2]=5;l[0,:2]=1;h[0,:2]=1;n[0,1]=1
        vv=z();vv[0,1]=12;assigned=z();rem=z();rem[0,:2]=500
        info=dict(ext_carry=dict(profile=p,motion=m,count=n),sc3_carry=dict(level=l,half=h,outcome=o))
        carry=dict(treatment=dict(cursor=np.array([300],i),counts=np.zeros((1,16,2),i),variant=vv),eligible=dict(assigned=assigned,remaining=rem))
        edge=v.host_partition_edge(np,info,carry,tick=300);self.assertEqual(edge.sum(),2);self.assertEqual(edge[1,5,1,0,1,1,1],1)
        vv[0,1]=13
        with self.assertRaisesRegex(ValueError,'HOST_EDGE_VARIANT'):v.host_partition_edge(np,info,carry,tick=300)
    def test_quota(self):
        s=np.zeros((2,24,6,2,2,2,9),np.int64);s[0,5,1,0,1,1,0]=7;s[1,5,1,0,1,1,0]=1
        a=np.zeros((16,2),np.int32);b=a.copy();b[3]=[8,1]
        np.testing.assert_array_equal(v.host_quota_delta(np,1,1,a,b,s),b)
        with self.assertRaisesRegex(ValueError,'HOST_QUOTA_DELTA'):v.host_quota_delta(np,1,1,a,a,s)
        np.testing.assert_array_equal(v.host_quota_delta(np,4,1,b,b,s),b)
        with self.assertRaisesRegex(ValueError,'HOST_QUOTA_DELTA'):v.host_quota_delta(np,2,1,b,b,s)
    def test_gates_do_not_credit_bridge(self):
        t,p,l,r=TestPartitionReader().fixture();row=dict(payload=p,all_packed=t,second_tail=np.zeros((2,24),np.int64),broad={'m463_h4_class_0_assign_per_rollout':1,'m463_h4_class_1_assign_per_rollout':4})
        p['variant_events'][0]=10
        old,new=v.original_hard_checks(np,[row]*24);self.assertEqual((len(old),len(new)),(56,108));self.assertFalse(new['half_1_profile_2_motion_0_ordinal_1'])
        p['original_events'][0]=1;old,new=v.original_hard_checks(np,[row]*24);self.assertTrue(new['half_1_profile_2_motion_0_ordinal_1'])


class TestGateProjection(unittest.TestCase):
    def patch(self,source,edits):
        old=source
        for a,b in edits:
            if source.count(a)!=1 or b in source:raise ValueError('ANCHOR')
            source=source.replace(a,b,1)
        back=source
        for a,b in reversed(edits):back=back.replace(b,a,1)
        self.assertEqual(back,old);compile(source,'<test>','exec');return source
    def test_metric_domain(self):
        keys=('legacy_ptr_reduce','iarl_reduce','ledger_names','ledger_extra_reduce')
        guards={k:'def f():\n    return tuple(range(12))\n' for k in keys};guards['other']='unchanged'
        out=v.project_mixed_metric_sources(guards,self.patch)
        for k in keys:
            ns={};exec(out[k],ns);self.assertEqual(ns['f'](),tuple(range(13))+(14,))
        self.assertEqual(out['other'],'unchanged');self.assertIn('range(12)',guards[keys[0]])
    def test_generator_projection(self):
        base='''def train(
    r4_collect_fn=None,
):
  raise RuntimeError('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD')
  def step():
    from research.active_recovery.scphc_r3_binding import actual_batch,reduce
    for j in range(12):
        coverage[f'm463_h4_broad_motion_{j}_per_rollout']=1
    for idx in range(12):
        coverage[f'm463_motion_{idx}_per_rollout']=1
    return all(callable(f) for f in (r4_collect_fn,r4_prepare_fn,r4_commit_fn))
'''
        out=v.project_mixed_metric_generator(base,self.patch)
        self.assertIn('reduce=r4_reduce_fn',out);self.assertIn('12, 14)',out);self.assertIn('SCPHC_R4_VARIANT_GENERATED_EXECUTION_HELD',out)
        with self.assertRaises(ValueError):v.project_mixed_metric_generator(base.replace('for idx in range(12):','for idx in range(15):'),self.patch)
    def test_legacy_projection(self):
        base='''def expanded_legacy_ledger(root):
    def bind(z,domain_count):
        z=exact_replace_all(z,'range(6)','range(12)',domain_count)
    x=tuple((m,k) for m in range(6,12) for k in (1,2))
    y="range(12 if k=='motion' else 6)"
    z="sum(counters.get(PREFIX+f'motion_{i}_per_rollout',0) for i in range(12))"
    exec(compile(project_guard_sources(root)['ledger_names'],'<E2 ledger names>','exec'),ln)
    return x,y,z
'''
        out=v.project_mixed_legacy_source(base,self.patch);self.assertIn('(6, 7, 8, 9, 10, 11, 12, 14)',out);self.assertIn('else range(6)',out)


class TestHostReceipt(unittest.TestCase):
    def row(self):
        i=np.int64;t,p,l,r=TestPartitionReader().fixture()
        # Valid prefix quota: seven originals and one bridge in one cohort.
        s=p['identity_counts'];s[:]=0;s[0,5,1,0,1,1,0]=7;s[1,5,1,0,1,1,0]=1
        r[:]=0;r[0,5,1,0,1,1,0]=7;r[1,5,1,0,1,1,0]=1
        z=s.sum(axis=(4,5)).reshape(2,288,9);p.update(all_hard_eligible=s.sum(axis=0),original_counts=z[0],variant_counts=z[1]);t['sc3_counts']=z.sum(axis=0)
        q0=np.zeros((16,2),i);q1=q0.copy();q1[3]=[8,1]
        conv=lambda d:{k:v.tolist() for k,v in d.items()}
        row=dict(index=1,source='TRAIN',committed=True,guarded=True,cursor_before=0,cursor_after=160,previous_sha256=None,quota_before=q0.tolist(),quota_after=q1.tolist(),before=l.tolist(),after=r.tolist(),all_packed=conv(t),payload=conv(p),second_tail=np.zeros((2,24),i).tolist())
        row['sha256']=v.host_receipt_sha(row);return row
    def test_valid_receipt(self):
        row=self.row();r=v.read_host_receipt(np,row,[]);self.assertEqual(r['original_counts'].sum(),7);self.assertEqual(r['variant_counts'].sum(),1)
    def test_mutation(self):
        row=self.row();row['cursor_after']=161
        with self.assertRaisesRegex(ValueError,'HOST_RECEIPT_CURSOR'):v.read_host_receipt(np,row,[])
        row=self.row();row['second_tail'][0][0]=1
        with self.assertRaisesRegex(ValueError,'HOST_RECEIPT_SHA'):v.read_host_receipt(np,row,[])
    def test_rehashed_wrong_quota(self):
        row=self.row();row['quota_after'][3]=[16,1];row['sha256']=v.host_receipt_sha(row)
        with self.assertRaisesRegex(ValueError,'HOST_QUOTA_DELTA'):v.read_host_receipt(np,row,[])


class TestDurableReport(unittest.TestCase):
    def test_sync_readback(self):
        import json,tempfile
        from pathlib import Path
        row=dict(index=1,legacy={'index':1});row['sha256']=v.host_receipt_sha(row)
        report=dict(r4_records=[row],clear_chunks=[row['legacy']],clear_epochs=[])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json';p.write_text(json.dumps(report))
            self.assertEqual(v.verify_persisted_receipt(p,report,row),row['sha256'])
            p.write_text(json.dumps(dict(report,clear_chunks=[])))
            with self.assertRaisesRegex(ValueError,'HOST_REPORT_READBACK'):v.verify_persisted_receipt(p,report,row)
    def test_stale_hash(self):
        import json,tempfile
        from pathlib import Path
        row=dict(index=1,sha256='0'*64);report=dict(r4_records=[row],clear_chunks=[],clear_epochs=[])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json';p.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'HOST_REPORT_RECEIPT'):v.verify_persisted_receipt(p,report,row)

class TestMixedWorkerLink(unittest.TestCase):
    def report(self,n=24):
        rows=[];previous=None
        for j in range(1,n+1):
            row=dict(index=j,source='TRAIN',committed=True,guarded=True,previous_sha256=previous,legacy={'index':j},epoch_record={'index':j//4} if j%4==0 else None,cursor_after=(j//4)*608+(0,160,320,480)[j%4])
            row['sha256']=v.host_receipt_sha(row);previous=row['sha256'];rows.append(row)
        return dict(r4_records=rows,clear_chunks=[x['legacy'] for x in rows],clear_epochs=[x['epoch_record'] for x in rows if x['epoch_record'] is not None],operational_rows=[{'event':'chunk_ledger'} for x in rows])
    def test_checkpoint_link(self):
        r=self.report();b=dict(promotion_authorized=False,h4_resume_forbidden=True,fullstate_sha256='a'*64)
        m=v.mixed_checkpoint_meta(b,r);self.assertEqual(m['r4_receipt']['receipt_sha256'],r['r4_records'][-1]['sha256']);self.assertEqual(m['fullstate_sha256'],b['fullstate_sha256']);self.assertFalse(m['r4_receipt']['production_authorized'])
        with self.assertRaisesRegex(ValueError,'MIXED_REPORT_COMPLETE'):v.mixed_checkpoint_meta(b,self.report(23))
    def test_mirror_and_chain(self):
        import copy
        r=self.report();r['clear_chunks']=copy.deepcopy(r['clear_chunks']);r['clear_chunks'][0]['index']=7
        with self.assertRaisesRegex(ValueError,'MIXED_REPORT_MIRROR'):v.mixed_report_link(r)
        r=self.report();r['r4_records'][0]['cursor_after']=7
        with self.assertRaisesRegex(ValueError,'MIXED_REPORT_CHAIN'):v.mixed_report_link(r)
    def test_unsealed_prefix(self):
        r=self.report(2);r['operational_rows'][-1]={'event':'chunk_after'}
        self.assertEqual(v.mixed_report_link(r)['audited_chunks'],1)
        r['operational_rows'][-1]={'event':'epoch'}
        with self.assertRaisesRegex(ValueError,'MIXED_REPORT_AUDIT_EDGE'):v.mixed_report_link(r)


class TestPhysicalCDF(unittest.TestCase):
    def fixture(self):
        q=np.zeros((2,24,4),np.int64);q[0,5]=[2,1,1,0];q[1,5]=[1,0,0,1]
        split=np.zeros((2,)+v.a.SHAPE+(9,),np.int64);split[0,5,1,0,0,1,0]=2;split[1,5,1,0,1,1,0]=1
        split[0,5,1,0,0,1,4]=1;split[0,5,1,0,0,1,6]=1;split[1,5,1,0,1,1,8]=1
        old={'metrics':{f'ext_cell_{p}_{m}_{k}':int(q[:,j,i].sum()) for j,(p,m) in enumerate(v.a.CELLS) for i,k in enumerate(('assigned_1','success','failed','censored'))}}
        for k in ('before','after'):old[k]={f'{p}_{m}':{'live':0} for p,m in v.a.CELLS}
        return dict(index=1,physical_counts=q,physical_before=np.zeros((2,24),np.int64),physical_after=np.zeros((2,24),np.int64),before=np.zeros((2,)+v.a.SHAPE+(2,),np.int64),after=np.zeros((2,)+v.a.SHAPE+(2,),np.int64),payload={'identity_counts':split},legacy={'extended':old})
    def test_physical_not_strict(self):
        from unittest.mock import patch
        row=self.fixture();q=v.read_physical_partition(np,row,[]);self.assertEqual(q[0,5,2],1)
        with patch.object(v.ext,'epoch_cdf',side_effect=lambda n,f:(n,f)):
            n,f=v.host_epoch_cdf(np,[row]*4,None);self.assertEqual((n[2,5],f[2,5]),(8,4))
            row['payload']['identity_counts'][0,5,1,0,0,1,6]=999
            self.assertEqual(v.host_epoch_cdf(np,[row]*4,None),(n,f))
    def test_mutation(self):
        row=self.fixture();row['physical_counts'][0,5,2]+=1
        with self.assertRaisesRegex(ValueError,'PHYSICAL_BALANCE'):v.read_physical_partition(np,row,[])
        row=self.fixture();row['physical_counts'][0,5,1]-=1;row['physical_counts'][0,5,2]+=1
        with self.assertRaisesRegex(ValueError,'PHYSICAL_STRICT_BIND'):v.read_physical_partition(np,row,[])
        row['payload']['identity_counts'][0,5,1,0,0,1,4]=0;row['payload']['identity_counts'][0,5,1,0,0,1,6]=2
        with self.assertRaisesRegex(ValueError,'PHYSICAL_E2_BIND'):v.read_physical_partition(np,row,[])
    def test_live_independent(self):
        i=np.int32;p=np.zeros(8192,i);m=p.copy();o=p.copy();ids=p.copy();p[:2]=2;m[:2]=5;ids[1]=12
        self.assertEqual(v.physical_live_edges(np,dict(profile=p,motion=m,outcome=o),ids)[:,5].tolist(),[1,1])
        ids[1]=14
        with self.assertRaisesRegex(ValueError,'PHYSICAL_EDGE_ID'):v.physical_live_edges(np,dict(profile=p,motion=m,outcome=o),ids)

class TestContext(unittest.TestCase):
    def fixture(self,held=False):
        calls=[];auth={'id':'TEST'};config=object()
        def authorize(root):
            if held:raise RuntimeError('HELD')
            return auth
        def reserve(*args,**kwargs):calls.append('reserve')
        def factory(*,claim):
            calls.append('factory')
            class Mock:
                def __init__(self,*,config):claim(self,config)
            return Mock
        legacy=lambda:None
        ctx=v.HeldR4ConstructorContext('root','out',authorize,reserve,factory,legacy)
        return ctx,auth,config,calls,legacy
    def test_authorization_before_factory(self):
        c,a,k,calls,_=self.fixture(True)
        with self.assertRaisesRegex(RuntimeError,'HELD'):c.prepare('root','out',a,k)
        self.assertEqual(calls,[]);self.assertTrue(c.failed)
        with self.assertRaises(ValueError):c.make_environment(k)
    def test_private_identity(self):
        c,a,k,calls,l=self.fixture();c.prepare('root','out',a,k);e=c.make_environment(k)
        self.assertIs(c.environment,e);self.assertEqual(calls.count('factory'),1)
        audit=lambda:None;audit.ptr_auth=a
        cb={s:lambda:None for s in ('r4_prepare_fn','r4_collect_fn','r4_reduce_fn','r4_commit_fn','ext_epoch_fn')}
        with self.assertRaisesRegex(ValueError,'CONTEXT_CALLBACK'):c.bind_callbacks(object(),audit,l,l,cb)
        c.bind_callbacks(e,audit,l,l,cb);self.assertIs(c.callbacks[3]['r4_collect_fn'],cb['r4_collect_fn'])
        with self.assertRaisesRegex(ValueError,'CONTEXT_CALLBACK'):c.bind_callbacks(e,audit,l,l,cb)


class TestPhysicalGuard(unittest.TestCase):
    def test_guard(self):
        import jax,jax.numpy as xp
        shape=(2,)+v.a.SHAPE
        s=xp.zeros(shape+(9,),xp.int32).at[0,5,1,0,0,1,0].set(1).at[0,5,1,0,0,1,4].set(1)
        q=xp.zeros((2,24,4),xp.int32).at[0,5,0].set(1).at[0,5,1].set(1)
        edge=xp.zeros(shape+(2,),xp.int32);fn=jax.jit(lambda q,s,l,r:v.physical_partition_bad(xp,q,s,l,r))
        self.assertFalse(bool(fn(q,s,edge,edge)))
        self.assertTrue(bool(fn(q.at[0,5,1].set(0).at[0,5,2].set(1),s,edge,edge)))
        self.assertTrue(bool(fn(q,s,edge,edge.at[0,5,1,0,0,1,0].set(1))))
    def test_reduce(self):
        import jax,jax.numpy as xp
        def hist(xp,idx,mask,n):return xp.zeros(n,xp.int32).at[idx].add(mask.astype(xp.int32))
        x={k:xp.asarray(z,xp.int32) for k,z in {'ext_pre_profile':[2,2,2,0],'h4_boundary':[1,1,0,1],'ext_row_assigned':[0,0,0,0],'ext_row_outcome':[1,2,3,1]}.items()}
        fn=jax.jit(lambda x,ids:v.physical_partition(xp,x,ids,xp.asarray([5,5,5,0]),hist));q=fn(x,xp.asarray([0,12,0,0]));np.testing.assert_array_equal(q[:,5],[[1,1,0,1],[1,0,1,0]])

if __name__=='__main__':unittest.main()
