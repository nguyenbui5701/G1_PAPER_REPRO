"""Focused source/NumPy tests; no native, fit, actor inference or SGD."""
import unittest
import numpy as np
from . import r6b5_qualification as q
from .core import lane_plan
from ..lc.held import BITS


def nominal_fixture(n=2):
    ids=q.complement_pool()[:n]
    shape=(2,q.WINDOW,n)
    x={k:np.zeros(shape,np.bool_) for k in
       ('boundary','nominal','event','terminal','truncation','timeout','changed')}
    x.update({k:np.full(shape,5,np.int32) for k in ('motion','actor_motion')})
    x.update({k:np.full(shape,.1,np.float32) for k in ('linear_error','yaw_error')})
    x['boundary'][:,0]=True
    x['nominal'][:]=True
    cmd=np.zeros(shape+(3,),np.float32);cmd[...,1]=.35
    return ids,x,cmd


def score_fixture():
    shape=(32,1024)
    tag=np.zeros(shape,np.int32)
    tag[0,0]=BITS['eligible']|BITS['safe']|BITS['net_pos']
    tag[1,0]=BITS['eligible']
    adv=np.zeros(shape,np.float32);adv[0,0]=1;adv[1,0]=-1
    zero=np.zeros(shape,np.float32)
    p=zero.copy();p[0,0]=.1;p[1,0]=-.1
    c=p.copy();c[0,0]=.2;c[1,0]=-.2
    return dict(tag=tag,raw=adv.copy(),advantage=adv,base_raw=zero.copy(),
                base_advantage=zero.copy(),ratio=np.ones(shape,np.float32),
                behavior=zero.copy(),before=zero.copy(),ppo_after=p,cap_after=c)


class Tests(unittest.TestCase):
    def test_fixed_pool_and_preaction_selection(self):
        pool=q.complement_pool();p=lane_plan()
        self.assertEqual(len(pool),256)
        self.assertEqual(len(set(pool)),256)
        self.assertFalse(set(pool)&set(p['online']))
        self.assertTrue(all(p['split'][i]=='train' for i in pool))
        self.assertFalse(set(pool[:128])&set(p['learning']))
        self.assertTrue(set(pool[128:])<=set(p['learning']))
        m=np.full(256,5,np.int32);a=m.copy();nom=np.zeros(256,bool)
        self.assertEqual(q.choose_nominal(pool,m,a,nom)['status'],'NO_SUPPORT_HOLD')
        nom[[0,2,4,6,8,128,130,132,134,136]]=True;a[0]=1
        got=q.choose_nominal(pool,m,a,nom)
        self.assertEqual(got['ids'],tuple(pool[i] for i in (2,4,6,8,128,130,132,134)))
        self.assertEqual(got['eligible_by_role'],[4,5])
        with self.assertRaises(ValueError):q.choose_nominal(pool[::-1],m,a,nom)
        with self.assertRaises(ValueError):q.choose_nominal(pool,m.astype(float),a,nom)

    def test_nominal_success_and_lost(self):
        ids,x,cmd=nominal_fixture()
        got=q.nominal_complement(ids,x,cmd)
        self.assertEqual(got['status'],'MOTION5_WINDOW_ONLY')
        self.assertEqual(got['metrics']['n'],2)
        self.assertFalse(got['production_release_ready'])
        x['terminal'][1,12,0]=True;x['boundary'][1,13,0]=True
        got=q.nominal_complement(ids,x,cmd)
        self.assertEqual(got['status'],'HOLD_LOST_NOMINAL')
        self.assertEqual(got['lost_ids'],[ids[0]])
        self.assertEqual(got['matched_ids'],[ids[1]])

    def test_nominal_censor_tracking_and_mutations(self):
        ids,x,cmd=nominal_fixture()
        x['changed'][1,200,:]=True
        self.assertEqual(q.nominal_complement(ids,x,cmd)['status'],'INCONCLUSIVE_NO_COMMON_WINDOW')
        ids,x,cmd=nominal_fixture()
        x['linear_error'][1]=.2
        self.assertEqual(q.nominal_complement(ids,x,cmd)['status'],'HOLD_TRACKING')
        ids,x,cmd=nominal_fixture()
        cmd[1,100:,0,1]=.4
        got=q.nominal_complement(ids,x,cmd)
        self.assertEqual(got['lost_full_ids'],[ids[0]])
        x['event'][0,10,0]=True
        with self.assertRaises(ValueError):q.nominal_complement(ids,x,cmd)
        ids,x,cmd=nominal_fixture()
        x['boundary'][0,5,0]=True
        with self.assertRaises(ValueError):q.nominal_complement(ids,x,cmd)
        ids,x,cmd=nominal_fixture();cmd[1,0,0,1]=.4
        with self.assertRaises(ValueError):q.nominal_complement(ids,x,cmd)

    def test_transport_metadata_identity(self):
        pose=np.zeros(29,np.float32);scale=np.asarray(.5,np.float32)
        bounds=np.tile(np.array([-2,2],np.float32),(29,1))
        bounds[5]=[-.2618,.2618]
        limited=np.ones(29,np.int32);layout=(pose,scale,bounds,limited)
        rec=q.transport_record(layout)
        self.assertEqual(q.restore_transport(rec,layout).digest,rec['calibration_sha256'])
        with self.assertRaises(ValueError):q.restore_transport(dict(rec,band=.03),layout)
        with self.assertRaises(ValueError):q.restore_transport(dict(rec,transport_blob='0'*40),layout)
        changed=bounds.copy();changed[5,0]=-.25
        with self.assertRaises(ValueError):q.restore_transport(rec,(pose,scale,changed,limited))

    def test_signed_action_score(self):
        a=score_fixture()
        got=q.action_score(**a,epsilon=.3)
        p=got['groups']['safe_beneficial']['positive']
        n=got['groups']['unsafe']['negative']
        self.assertEqual(p['n'],1);self.assertEqual(n['n'],1)
        self.assertGreater(p['incremental_delta'],0)
        self.assertLess(n['incremental_delta'],0)
        self.assertGreater(n['sign_aligned_delta'],0)
        self.assertFalse(got['learned_recovery'])
        self.assertFalse(got['production_release_ready'])
        self.assertIsNone(got['groups']['unsafe']['positive']['incremental_delta'])
        result=dict(a,ok=np.asarray(True))
        self.assertEqual(q.score_disposable(result,.3),got)
        with self.assertRaises(ValueError):q.score_disposable(dict(result,ok=np.asarray(False)),.3)

    def test_score_rejects_unsafe_positive_credit_and_invalid_ratio(self):
        a=score_fixture();a['tag'][1,0]|=BITS['progress_pos']
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)
        a=score_fixture();a['ratio'][1,0]=2
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)
        a=score_fixture();a['cap_after'][1,0]=np.nan
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)
        a=score_fixture();a['before']=a['before'].T
        with self.assertRaises(ValueError):q.action_score(**a,epsilon=.3)

    def test_exact_and_execution_hold(self):
        self.assertTrue(q.exact(np.zeros(2,np.float32),np.zeros(2,np.float32)))
        self.assertFalse(q.exact(np.zeros(2,np.float32),np.zeros(2,np.float64)))
        self.assertFalse(q.exact(np.array([-0.],np.float32),np.array([0.],np.float32)))
        self.assertFalse(q.exact(np.array([np.nan]),np.array([np.nan])))
        with self.assertRaisesRegex(RuntimeError,'EXECUTION_HOLD'):q.runtime()


if __name__=='__main__':
    unittest.main()
