import copy
import math
import unittest
try:
    from .scphc_r4b73 import preview, bridge_descriptor, bridge_window, bridge_budget, reference_level, prepare_reference, bind_reference, progress_preview, replay_boundaries
except ImportError:
    from scphc_r4b73 import preview, bridge_descriptor, bridge_window, bridge_budget, reference_level, prepare_reference, bind_reference, progress_preview, replay_boundaries

def fixture():
    return [[(m+1)/6 if m<6 else 1. for m in range(12)] if p!=3
            else [0.]*6+[(j+1)/6 for j in range(6)] for p in range(6)]

class TestR4B73(unittest.TestCase):
    def test_identity_and_immutability(self):
        c=fixture();before=copy.deepcopy(c)
        q=preview(c,1)
        self.assertEqual(q['old_mass'],q['new_mass'])
        self.assertEqual(c,before)
        self.assertIsNone(q['actual_cdf'])
    def test_only_profile3(self):
        c=fixture();q=preview(c,1.25)
        for p in (0,1,2,4,5):
            self.assertEqual(q['hypothetical_cdf'][p],c[p])
        self.assertGreater(q['new_mass'][1],q['old_mass'][1])
        self.assertGreater(q['new_mass'][3],q['old_mass'][3])
        self.assertTrue(all(v<1 for v in q['peer_ratios'].values()))
        self.assertEqual(math.fsum(q['new_mass']),1.)
        self.assertIsNone(q['selected_alpha'])
        self.assertEqual(q['gate_feasibility'],'UNKNOWN')
    def test_reject_invalid_alpha(self):
        for x in (True,float('nan'),.5,3):
            with self.assertRaises(ValueError):preview(fixture(),x)
    def test_reject_lost_support(self):
        c=fixture();c[3][7]=c[3][6]+1e-12
        with self.assertRaisesRegex(ValueError,'SUPPORT'):preview(c,1.25)
    def test_reject_leakage(self):
        c=fixture();c[3][5]=.001
        with self.assertRaisesRegex(ValueError,'SUPPORT'):preview(c,1.25)



def rows_for(p=2, m=5, l=0, name='LEFT_EASY', velocity=(0.,0.,0.)):
    d=bridge_descriptor(p,m,l,name)
    return [dict(age=i+190,key=d['key'],usable=True,velocity=velocity,
                 **dict.fromkeys(('native','actor','critic','post'),d['command'])) for i in range(10)]


def budget():
    return {(p,m,l):10 for p in (2,3,4,5) for m in (range(6,12) if p==3 else range(6)) for l in range(6)}


class TestBridge(unittest.TestCase):
    def test_identity(self):
        for name,p,m in (('LEFT_EASY',2,5),('LEFT_MID',2,5),('RIGHT_MID',3,7)):
            d=bridge_descriptor(p,m,0,name)
            self.assertIsNone(d['original_gate_key'])
            self.assertIsNone(d['actual_assignment'])
            self.assertEqual(d['original_dose_credit'],0)
    def test_protected(self):
        for l in (4,5,-1,True):
            with self.assertRaises(ValueError): bridge_descriptor(2,5,l,'LEFT_EASY')
        for p,m in ((0,5),(1,5),(4,5),(5,5),(3,9),(3,5),(2,7)):
            with self.assertRaises(ValueError): bridge_descriptor(p,m,0,'LEFT_EASY')
    def test_stationary_not_mastery(self):
        q=bridge_window(2,5,0,'LEFT_EASY',rows_for())
        self.assertLess(q['linear_error_mean'],.20)
        self.assertEqual(q['positive_lateral_ticks'],0)
        self.assertIsNone(q['mastery'])
    def test_wrong_right_direction(self):
        q=bridge_window(3,7,0,'RIGHT_MID',rows_for(3,7,0,'RIGHT_MID',(.15,.1,0.)))
        self.assertAlmostEqual(q['signed_lateral_mean'],-.1)
        self.assertEqual(q['positive_lateral_ticks'],0)
    def test_forward_only_not_lateral(self):
        q=bridge_window(3,7,0,'RIGHT_MID',rows_for(3,7,0,'RIGHT_MID',(.15,0.,0.)))
        self.assertEqual(q['signed_lateral_mean'],0)
        self.assertEqual(q['full_target_credit'],0)
    def test_positive_right_still_held(self):
        q=bridge_window(3,7,0,'RIGHT_MID',rows_for(3,7,0,'RIGHT_MID',(.15,-.2,0.)))
        self.assertEqual(q['positive_lateral_ticks'],10)
        self.assertFalse(q['progression_authorized'])
    def test_command_mutations(self):
        for k in ('native','actor','critic','post'):
            rows=rows_for();rows[5][k]=(0.,.35,0.)
            with self.assertRaisesRegex(ValueError,'COMMAND_WITNESS'): bridge_window(2,5,0,'LEFT_EASY',rows)
    def test_lifecycle_mutations(self):
        for k,v in (('age',199),('key',(2,5,0,'LEFT_MID')),('usable',False),('key',(2,5,False,'LEFT_EASY'))):
            rows=rows_for();rows[5][k]=v
            with self.assertRaisesRegex(ValueError,'WINDOW_LIFECYCLE'): bridge_window(2,5,0,'LEFT_EASY',rows)
        with self.assertRaisesRegex(ValueError,'WINDOW_LENGTH'): bridge_window(2,5,0,'LEFT_EASY',rows_for()[:-1])
    def test_budget_conservation(self):
        a=budget();before=copy.deepcopy(a)
        q=bridge_budget(a,{(2,5,0,'LEFT_EASY'):3,(2,5,0,'LEFT_MID'):2,(3,7,1,'RIGHT_MID'):4})
        self.assertEqual(a,before)
        self.assertEqual(sum(q['original_remaining'].values())+sum(q['variant_assignments'].values()),q['total'])
        self.assertEqual(q['original_remaining'][2,5,0],5)
        self.assertTrue(all(q['original_remaining'][k]==n for k,n in a.items() if k[2]>=4))
        self.assertIsNone(q['actual_exposure'])
        self.assertEqual(q['gate_feasibility'],'UNKNOWN')
    def test_budget_reject_reserve_and_leakage(self):
        for d in ({(2,5,0,'LEFT_EASY'):6,(2,5,0,'LEFT_MID'):4}, {(2,5,4,'LEFT_EASY'):1}, {(3,9,0,'RIGHT_MID'):1}, {(2,5,0,'LEFT_EASY'):-1}):
            with self.assertRaises(ValueError): bridge_budget(budget(),d)
        a=budget();a.pop((2,5,0))
        with self.assertRaisesRegex(ValueError,'BUDGET_INVENTORY'): bridge_budget(a,{})
        a=budget();a[(2,5,False)]=a.pop((2,5,0))
        with self.assertRaisesRegex(ValueError,'BUDGET_INVENTORY'): bridge_budget(a,{})



class TestFinalBridge(unittest.TestCase):
    def prep(self, **kw):
        a=dict(profile=2,motion=5,active=1,level_draw=.3,variant_draw=0.,left_stage='LEFT_EASY',epoch=1,chunk=1,tick=0,lane=0,episode=1,remaining=500,prior_opportunities=7,prior_variants=0)
        a.update(kw);return prepare_reference(**a)
    def test_r3_boundaries(self):
        for active in range(5):
            self.assertEqual(reference_level(active,0.),max(0,active-1))
            self.assertEqual(reference_level(active,.8),5)
        with self.assertRaises(ValueError): reference_level(0,.99999999999)
    def test_quota(self):
        n=v=0
        for j in range(100):
            q=self.prep(prior_opportunities=n,prior_variants=v,episode=j)
            n,v=q['opportunities_after'],q['variants_after']
            self.assertLessEqual(v,n//8)
            self.assertEqual(q['hard_assignment_credit'],1)
            self.assertEqual(q['original_motion_credit'],int(q['variant'] is None))
        self.assertEqual((n,v),(100,12))
    def test_protected_levels(self):
        for kw in (dict(active=4,level_draw=.5),dict(level_draw=.9),dict(profile=4),dict(profile=3,motion=9)):
            q=self.prep(**kw);self.assertIsNone(q['variant']);self.assertEqual(q['opportunities_after'],7)
    def test_temporal_eligibility(self):
        self.assertIsNone(self.prep(tick=2,remaining=446)['variant'])
        self.assertIsNone(self.prep(tick=162,chunk=2)['variant'])
        self.assertEqual(self.prep(tick=161,chunk=2)['variant'],'LEFT_EASY')
        with self.assertRaisesRegex(ValueError,'CHUNK_CLOCK'): self.prep(tick=160)
    def test_choice_and_quota_key(self):
        self.assertEqual(self.prep(left_stage='LEFT_MID')['variant'],'LEFT_MID')
        q=self.prep(profile=3,motion=7,epoch=4);self.assertEqual(q['variant'],'RIGHT_MID');self.assertEqual(q['quota_key'],(2,3,7,1))
        self.assertIsNone(self.prep(variant_draw=.125)['variant'])
        self.assertIsNone(q['actual_assignment'])
    def test_bind(self):
        q=self.prep();cmd=q['hypothetical_command']
        a=dict(native_anchor=q['anchor'],episode=q['episode'],context=q['context'],native_command=cmd,actor_command=cmd,critic_command=cmd,original_command=(0.,.35,0.))
        self.assertFalse(bind_reference(q,**a)['native_verified'])
        for k,v in (('context',(1,2,1)),('native_anchor',(2,5,2)),('episode',(1,1,1)),('critic_command',(0.,0.,0.))):
            with self.assertRaises(ValueError):bind_reference(q,**{**a,k:v})
    def test_progress(self):
        for vy,clear in ((0.,False),(-.1,False),(.01,False),(.1,True)):
            q=progress_preview(2,5,0,'LEFT_EASY',rows_for(velocity=(0.,vy,0.)))
            self.assertIs(q['proposed_directional_clear'],clear);self.assertIsNone(q['actual_progression']);self.assertIsNone(q['mastery'])
    def test_no_one_tick_spike(self):
        a=rows_for();a[0]['velocity']=(0.,1.,0.)
        q=progress_preview(2,5,0,'LEFT_EASY',a);self.assertFalse(q['proposed_directional_clear'])



    def test_independent_quota_replay(self):
        a=[dict(profile=2,motion=5,active=1,level_draw=.3,variant_draw=0.,left_stage='LEFT_EASY',epoch=1,chunk=1,tick=0,lane=i,episode=1,remaining=500) for i in range(16)]
        q=replay_boundaries(a)
        self.assertEqual((q['hard_total'],q['original_total'],q['variant_total']),(16,14,2))
        self.assertEqual(q['counters'][1,2,5,1],(16,2))
        self.assertFalse(q['native_inventory_verified'])
        with self.assertRaisesRegex(ValueError,'REPLAY_ORDER'):replay_boundaries(a+a[:1])
        with self.assertRaisesRegex(ValueError,'REPLAY_SCHEMA'):replay_boundaries([{**a[0],'prior_variants':0}])
        with self.assertRaisesRegex(ValueError,'REPLAY_ORDER'):replay_boundaries([a[0],{**a[0],'tick':1}])



    def test_canonical_command_rejects_colluding_producer(self):
        q=self.prep()
        wrong=(0.,0.,0.)
        a=dict(native_anchor=q['anchor'],episode=q['episode'],context=q['context'],native_command=wrong,actor_command=wrong,critic_command=wrong,original_command=(0.,.35,0.))
        with self.assertRaisesRegex(ValueError,'PREPARED_AUTHORITY_OR_COMMAND'):
            bind_reference(dict(q,hypothetical_command=wrong),**a)
        q=self.prep(variant_draw=.5)
        with self.assertRaisesRegex(ValueError,'ORIGINAL_COMMAND'):
            bind_reference(q,**dict(a,original_command=wrong))
    def test_replay_stage_and_active_invariant(self):
        a=dict(profile=2,motion=5,active=1,level_draw=.3,variant_draw=0.,left_stage='LEFT_EASY',epoch=1,chunk=1,tick=0,lane=0,episode=1,remaining=500)
        for k,v,reason in (('left_stage','LEFT_MID','STAGE_CHANGED'),('active',2,'ACTIVE_CHANGED')):
            with self.assertRaisesRegex(ValueError,reason):
                replay_boundaries([a,dict(a,lane=1,**{k:v})])
    def test_cohort_bias_visible_not_approved(self):
        a=[dict(profile=2,motion=5,active=1,level_draw=.3,variant_draw=0.,left_stage='LEFT_EASY',epoch=1,chunk=1,tick=0,lane=i,episode=1,remaining=500) for i in range(16)]
        q=replay_boundaries(a)
        self.assertEqual(q['cohort_counts'][1,2,5,1,0],(8,0))
        self.assertEqual(q['cohort_counts'][1,2,5,1,1],(8,2))
        self.assertFalse(q['cohort_balance_approved'])


if __name__=='__main__':unittest.main()
