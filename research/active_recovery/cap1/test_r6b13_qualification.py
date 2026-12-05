"""Synthetic host fixtures only: no native/fit/SGD."""
import unittest
import numpy as np
from . import r6b13_qualification as q


def window(off=False,h=250):
    w={k:np.zeros(h,bool) for k in set(q.BAD+q.BREAK+('scheduled',))}
    w.update(frames=np.zeros((h,5),np.float32),command=np.zeros((h,3),np.float32),
             delta=np.zeros((h,2),np.float32),episode=np.zeros(h,np.int32),
             tick=np.arange(h,dtype=np.int32),lc_label='NOT_APPLICABLE' if off else 'UNKNOWN')
    w['frames'][:,3]=.8;w['scheduled'][0]=True
    if not off:w['delta'][0,0]=.2
    return w


def metric(off,on,window_steps,consecutive,dt_s):
    err=np.abs(np.array([[a[k]-b[k] for k in q.KEYS] for a,b in zip(off,on)]))
    good=(err<=q.BANDS).all(1);n=0;when=None
    for i,x in enumerate(good):
        n=n+1 if x else 0
        if n>=consecutive and when is None:when=(i+1)*dt_s
    return dict(n_common_steps=len(good),window_steps=window_steps,recovered=when is not None,recovery_s=when)


def result(delay=0,unsafe=False,h=250):
    a,b=window(True,h),window(False,h)
    b['frames'][:delay,0]=.3;b['ctrl'][0]=unsafe
    return q.paired_window(a,b,metric,horizon=h)


class TestQualification(unittest.TestCase):
    def test_physical_not_lc(self):
        x=result(20);self.assertTrue(x['physical_recovered']);self.assertEqual(x['lc_label'],'UNKNOWN')
        self.assertAlmostEqual(x['recovery_s'],.6);self.assertFalse(x['learning_verified'])

    def test_unsafe_and_short(self):
        for x in (result(0,True),result(0,False,100)):
            self.assertIsNone(q.utility_key(x,linear_limit=1,yaw_limit=1))
        self.assertTrue(result(0,True)['physical_recovered'])

    def test_censor_and_sham(self):
        a,b=window(True),window();b['scheduled'][80]=True
        self.assertFalse(q.paired_window(a,b,metric)['comparable'])
        a['delta'][0,0]=.1
        with self.assertRaisesRegex(ValueError,'OFF_SHAM'):q.paired_window(a,b,metric)

    def test_command_and_schema(self):
        a,b=window(True),window();b['command'][40,0]=1
        self.assertFalse(q.paired_window(a,b,metric)['comparable'])
        b['frames'][0,0]=np.nan
        with self.assertRaises(ValueError):q.paired_window(a,b,metric)

    def test_elites(self):
        mean=np.zeros((8,29),np.float32);std=np.ones_like(mean)*.1
        x=q.offsets(5,mean,std,count=8,radius=.2)
        self.assertTrue(np.array_equal(x,q.offsets(5,mean,std,count=8,radius=.2)))
        r=[result(40),result(20),result(0,True),result(5),*([result(70)]*4)]
        y=q.update_elites(x,r,elites=2,radius=.2,std_floor=.01,linear_limit=1,yaw_limit=1)
        self.assertEqual(y['ids'],[3,1]);self.assertTrue((y['std']>=.01).all())
        self.assertIsNone(q.update_elites(x,[result(0,True)]*8,elites=2,radius=.2,std_floor=.01,linear_limit=1,yaw_limit=1))

    def test_confirmation(self):
        offset=np.ones((8,29),np.float32)*.1;zero=np.zeros_like(offset)
        def rec(key,off,delay):return dict(anchor_sha='a'*64,key_sha=key*64,offset_sha=q.offset_pin(off),result=result(delay))
        d0,d1=rec('b',zero,50),rec('b',offset,0)
        b,s,f=rec('c',zero,50),rec('c',offset,0),rec('c',q.first_action_only(offset),50)
        out=q.confirmation(d0,d1,b,s,f,offset,linear_limit=1,yaw_limit=1)
        self.assertTrue(out['sequence_improved']);self.assertFalse(out['single_action_support'])
        f['result']=result(10)
        self.assertTrue(q.confirmation(d0,d1,b,s,f,offset,linear_limit=1,yaw_limit=1)['single_action_support'])
        f['key_sha']='b'*64
        with self.assertRaisesRegex(ValueError,'CONFIRM_IDENTITY'):q.confirmation(d0,d1,b,s,f,offset,linear_limit=1,yaw_limit=1)

    def test_budget(self):
        kw=dict(prefix_lanes=128,prefix_ticks=608,anchors=12,horizon=250,rounds=2,candidates=8,off_windows=24)
        a=q.planned_charge(**kw,branch_lanes=1,off_lanes=1)
        b=q.planned_charge(**kw,branch_lanes=128,off_lanes=128)
        self.assertEqual(a['guided'],60012);self.assertEqual(b['guided'],a['guided']*128)
        self.assertFalse(a['runtime_authorized'])

    def test_projection_and_holds(self):
        src='def step(self,state,action):\n    updated_qvel = state.data.qvel.at[:2].add(world_delta)\n'
        got=q.project_off_step(src);self.assertEqual(got.replace('    world_delta = jp.zeros_like(world_delta)\n',''),src)
        with self.assertRaises(ValueError):q.project_off_step(got)
        with self.assertRaises(ValueError):q.bind_recovery(b'def matched_off_recovery():pass')
        with self.assertRaises(RuntimeError):q.runtime()


if __name__=='__main__':unittest.main()
