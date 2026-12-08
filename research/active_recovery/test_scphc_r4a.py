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

if __name__=='__main__': unittest.main()
