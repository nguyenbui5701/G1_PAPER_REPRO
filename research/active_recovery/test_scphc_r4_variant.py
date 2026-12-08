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

if __name__=='__main__':unittest.main()
