import unittest
import numpy as np
try:
    from . import scphc_r4_variant as v
except ImportError:
    import scphc_r4_variant as v


def fixture():
    a,b,r=v.a,v.b,v.r
    rows=[dict(profile=2,motion=5,active=1,level_draw=.3,variant_draw=0.,left_stage='LEFT_EASY',epoch=1,chunk=1,tick=0,lane=i,episode=1,remaining=500) for i in range(16)]
    qs=b.replay_boundaries(rows)['records']; tails={}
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
            info=dict(steps=xp.zeros(n,i),rng=keys,ext_cdf=cdf,ext_prepared=prep,ext_carry=prep,ext_baseline_command=xp.zeros((n,3),f),command=cmd,sc3_carry=carry,sc3_active_table=xp.ones((n,24),i),sc3_half_now=xp.ones(n,i))
            obs=dict(state=obs,privileged_state=obs)
            def preview(s,o,active=1,half=1,done=None,cdf=None):
                return v.preview_original_pre_policy(jax,xp,s,o,xp.zeros(n,f) if done is None else done,active_table=xp.full((24,),active,i),half_now=half,expected_cdf=info['ext_cdf'][0] if cdf is None else cdf)
            q=preview(info,obs)
            self.assertFalse(bool(xp.any(q['bad'])));self.assertGreater(int(xp.sum(hard)),0)
            for j,k in enumerate(keys):
                draw=jax.random.uniform(jax.random.fold_in(jax.random.split(k,8)[1],31001),(),dtype=f)
                self.assertEqual(float(draw),float(q['sc3_draw'][j]))
                if hard[j]:self.assertEqual(int(q['sc3_pre_level'][j]),v.r.select_level(v.r.level_cdf(1),float(draw)))
            self.assertTrue(bool(xp.all(preview(info,obs,active=3)['bad'])))
            self.assertTrue(bool(xp.all(preview(info,obs,half=2)['bad'])))
            reset=preview(dict(info,steps=xp.full((n,),500,i)),obs,done=xp.ones(n,f))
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
            z=preview(dict(info,steps=xp.ones(n,i),sc3_carry=pre,sc3_active_table=xp.full((n,24),4,i)),obs,active=4)
            self.assertFalse(bool(xp.any(z['bad'])))
            np.testing.assert_array_equal(z['sc3_pre_level'],q['sc3_pre_level'])
            np.testing.assert_array_equal(z['sc3_pre_half'],q['sc3_pre_half'])

if __name__=='__main__':unittest.main()
