"""Focused host regressions; no native environment or optimizer invocation."""
import unittest
import numpy as np
from . import hard30 as h
from . import hard30_admission as a


def fixture():
    sh=(2,4)
    fields=('h4_boundary','m463_no_push','h4_class','m463_event','m463_repeat','h4_age','h4_target','m463_direction','h4_repeat_assigned','m463_repeat_gap','h4_first_closed','h4_repeat_closed','h4_motion','h4_tick_kind','h4_tick_age','h4_tick_survived','m463_phase_matched','m463_repeat_side_matched')
    x={k:np.zeros(sh,np.int32) for k in (*fields,*('h4_'+n for n in a.LIFECYCLE))}
    x[h.FIELD]=np.array([[2,2,2,2],[0,0,1,1]],np.int32)
    x['h4_class']=(x[h.FIELD]!=0).astype(np.int32);x['m463_no_push']=(x[h.FIELD]==0).astype(np.int32)
    x['h4_boundary'][1,2]=1
    x['m463_direction'][0]=2
    x['h4_age'][0]=[255,256,272,273];x['h4_target'][0]=[255,272,272,2**30]
    x['m463_event'][0]=[1,0,1,0];x['m463_repeat'][0,2]=1;x['h4_repeat_assigned'][0,0]=1
    x['m463_repeat_gap'][0,2]=17
    x['m463_phase_matched'][0,0]=1;x['m463_repeat_side_matched'][0,2]=1
    x['m463_magnitude']=np.array([[.5,0,.4,0],[0,0,0,0]],np.float32)
    x['h4_tick_kind'][0,1]=1;x['h4_tick_age'][0,1]=10;x['h4_tick_survived'][0,1]=1
    return x,{h.FIELD:np.array([2,0],np.int32)},{h.FIELD:np.array([2,1],np.int32)}


class AdmissionTest(unittest.TestCase):
    def test_full_budget(self):
        b=a.Budget()
        for e in a.schedule():b.advance(e)
        self.assertTrue(b.complete);self.assertEqual(b.recorded,a.CAP);self.assertEqual(b.attempted,a.CAP)
        self.assertEqual(b.events.count('chunk_ledger'),24);self.assertEqual(b.events.count('eval_after'),6)
        with self.assertRaises(RuntimeError):b.advance('finish')

    def test_budget_wrong_sequence(self):
        b=a.Budget()
        with self.assertRaises(RuntimeError):b.advance('chunk_before')
        self.assertEqual(b.events,[])

    def test_valid_batch(self):
        x,b,z=fixture();self.assertFalse(a.stratum_bad(np,x,b,z,(2,4)).any())

    def test_mutations(self):
        edits=[(h.FIELD,(0,1),1),('m463_direction',(0,0),0),('h4_age',(0,0),239),('h4_target',(0,0),246),('m463_magnitude',(0,0),.44),('m463_magnitude',(0,2),.34),('m463_magnitude',(0,0),.60),('h4_repeat_assigned',(0,0),0),('m463_repeat_gap',(0,2),39),('m463_event',(1,0),1),('m463_no_push',(0,0),1),('h4_class',(0,0),0),('h4_class',(0,0),3),('h4_repeat_assigned',(0,1),1),('m463_phase_matched',(0,0),0),('m463_repeat_side_matched',(0,2),0),('m463_repeat_gap',(0,2),31),('h4_target',(0,0),301)]
        for key,idx,value in edits:
            with self.subTest(key=key,idx=idx,value=value):
                x,b,z=fixture();x[key][idx]=value
                self.assertTrue(a.stratum_bad(np,x,b,z,(2,4)).any())
        x,b,z=fixture();z[h.FIELD][0]=1
        self.assertTrue(a.stratum_bad(np,x,b,z,(2,4)).any())
        x,b,z=fixture();x[h.FIELD]=x[h.FIELD].astype(np.float32)
        with self.assertRaises(RuntimeError):a.stratum_bad(np,x,b,z,(2,4))

    def test_committed_reducer(self):
        x,b,z=fixture();r=a.exposure_counts(np,x,np.bool_(True));v=lambda k:int(r[k])
        self.assertEqual([v(f'hard30_{g}_rows') for g in range(3)],[2,2,4])
        self.assertEqual(v('hard30_2_first'),1);self.assertEqual(v('hard30_2_repeat'),1)
        self.assertEqual(v('hard30_2_event_0_2_1'),1);self.assertEqual(v('hard30_2_tail_1_10'),1)
        self.assertTrue(all(v==0 for v in a.exposure_counts(np,x,np.bool_(False)).values()))

    def test_compact_reader(self):
        x,b,z=fixture();r={k:int(v) for k,v in a.exposure_counts(np,x,np.bool_(True)).items()}
        r['hard30_0_rows']+=5*262144-8
        broad={}
        for name,bn in (('rows','steps'),('assign','assign'),('first','first_events'),('repeat','repeat_events'),('repeat_assigned','repeat_assigned'),('first_closed','first_closed'),('repeat_closed','repeat_closed'),('first_due','first_due'),('repeat_due','repeat_due')):
            for j,groups in ((0,(0,)),(1,(1,2))):
                broad[f'm463_h4_class_{j}_{bn}_per_rollout']=sum(r[f'hard30_{g}_{name}'] for g in groups)
        for n in a.LIFECYCLE[2:]:
            broad[f'm463_h4_{n}_per_rollout']=sum(r[f'hard30_{g}_{n}'] for g in range(3))
        for k in (1,2):
            for tick in a.TAIL_WINDOWS:
                broad[f'm463_h4_tail_{k}_{tick}_survived_per_rollout']=sum(r[f'hard30_{g}_tail_{k}_{tick}'] for g in range(3))
        row=dict(index=1,hard30=r,broad=broad);self.assertTrue(a.check_exposure(row))
        r['hard30_2_event_0_2_1']+=1
        with self.assertRaises(RuntimeError):a.check_exposure(row)

    def test_patch_reverse(self):
        self.assertEqual(a.patch('a b c',(('b','D'),)),'a D c')
        with self.assertRaises(RuntimeError):a.patch('a b b',(('b','D'),))

    def test_jax_jit(self):
        import jax
        import jax.numpy as jp
        x,b,z=fixture();x,b,z=jax.tree_util.tree_map(jp.asarray,(x,b,z))
        fn=jax.jit(lambda x,b,z:a.stratum_bad(jp,x,b,z,(2,4)))
        self.assertFalse(bool(fn(x,b,z).any()))
        x['m463_magnitude']=x['m463_magnitude'].at[0,0].set(.1)
        self.assertTrue(bool(fn(x,b,z).any()))


    def test_epoch_lifecycle(self):
        x,_,_=fixture()
        z={k:0 for k in a.exposure_counts(np,x,np.bool_(True))}
        # 1 hard assigned, first+repeat executed, first tail closed by repeat,
        # repeat tail still pending. No synthetic success beyond the witness.
        z.update(hard30_2_assign=1,hard30_2_first=1,hard30_2_repeat=1,
                 hard30_2_repeat_assigned=1,hard30_2_first_due=1,
                 hard30_2_repeat_due=1,hard30_2_close_repeat=1)
        p={f'{g}_{n}':0 for g in range(3) for n in ('first','repeat','tail')}
        p['2_tail']=1
        e=dict(hard30_pending=p,pending=dict(first_pending=0,repeat_pending=0,tail_pending=1))
        self.assertTrue(a.check_epoch_lifecycle(z,e))
        z['hard30_2_repeat_due']=0
        with self.assertRaises(RuntimeError):a.check_epoch_lifecycle(z,e)
        z['hard30_2_repeat_due']=1;p['2_tail']=0;p['1_tail']=1
        with self.assertRaises(RuntimeError):a.check_epoch_lifecycle(z,e)

    def test_hard_exposure_not_assignment_only(self):
        x,_,_=fixture()
        z={k:0 for k in a.exposure_counts(np,x,np.bool_(True))}
        z.update(hard30_0_assign=20,hard30_1_assign=48,hard30_2_assign=32)
        checks=a.hard_exposure_checks([z,z])
        self.assertEqual(len(checks),56)
        self.assertEqual(sum(checks.values()),6)
        for m in range(6):
            for d in (2,3):
                for k in (1,2):
                    z[f'hard30_2_event_{m}_{d}_{k}']=1
        z['hard30_2_tail_2_100']=1
        self.assertTrue(all(a.hard_exposure_checks([z,z]).values()))

if __name__=='__main__':unittest.main()
