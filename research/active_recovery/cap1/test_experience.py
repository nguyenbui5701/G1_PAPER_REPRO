import unittest
from typing import NamedTuple
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from . import experience as e, experience_store as store
from .core import lane_plan
from .receipt import make_callback
from .test_receipt import fixture


class Data(NamedTuple):
    observation: dict
    action: object
    next_observation: dict
    extras: dict


class Before(NamedTuple):
    info: dict


def inputs():
    shape=(8192,32)
    def zeros():return np.zeros(shape,np.int32)
    x={k:zeros() for k in ('h4_boundary','m463_event','m463_repeat','h4_source_terminal',
        'r12_timeout','h4_changed','h4_refresh','h4_command_mismatch','m463_no_push',
        'truncation','r12_terminal','h4_motion','h4_actor_motion','r12_joint_excess',
        'r12_ctrl_excess','r12_force_excess','r12_foot_foot')}
    x['h4_age']=np.broadcast_to(np.arange(32,dtype=np.int32),shape)
    x['h4_boundary'][:,0]=1;x['m463_event'][:,12]=1
    x['r12_ctrl_excess'][:,13]=1
    k=zeros();k[:,12:]=1
    age=zeros();age[:,12:]=np.arange(20,dtype=np.int32)
    o={k:zeros() for k in ('eligible','attain','close_reason','step_trace')}
    o['eligible'][:,13:]=1
    # Include an unsafe first post-push action, not an outcome-selected sample.
    mask=np.ones(shape,bool);mask[:,0]=False;mask[:,12]=False
    obs=np.zeros((8192,1,103),np.float32);obs[:,0,0]=np.arange(8192)
    obs=np.broadcast_to(obs,shape+(103,))
    next_obs=np.broadcast_to(np.zeros(103,np.float32),shape+(103,))
    action=np.broadcast_to(np.full(29,.25,np.float32),shape+(29,))
    data=Data({'state':obs},action,{'state':next_obs},{'state_extras':x})
    before=Before({'cap1_episode':np.full(8192,-1,np.int32)})
    return data,(o,{'event_kind':k,'event_age':age},{}),before,mask


def batch():
    data,derived,before,mask=inputs()
    seen=np.zeros((2048,2),bool)
    following,payload,ok=e.collect(np,data,derived,before,np.int32(0),mask,seen)
    assert ok
    a={k:np.zeros((5,)+v.shape,v.dtype) for k,v in payload.items()}
    for k,v in payload.items():a[k][0]=v
    row=dict(index=1,committed_rollouts=1,sidecar_rollouts=1,sha256='11'*32)
    return following,a,row


class Tests(unittest.TestCase):
    def test_first_hit_jit(self):
        valid=np.ones((3,32),bool);valid[:,0]=False
        k=np.zeros((3,32),np.int32);k[:,12:]=1
        a=np.zeros_like(k);a[:,12:]=np.arange(20)
        eligible=k.copy();seen=np.zeros((3,2),bool);seen[1,0]=True
        expected=e.first_hits(np,valid,k,a,eligible,seen)
        actual=jax.jit(lambda v,k,a,g,s:e.first_hits(jnp,v,k,a,g,s))(valid,k,a,eligible,seen)
        for x,y in zip(expected,actual):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(actual[0],[[1,13]]*3)
        self.assertFalse(actual[1][1,0]);self.assertTrue(actual[2].all())
    def test_capture_commit(self):
        data,derived,before,mask=inputs();seen=np.zeros((2048,2),bool)
        following,payload,ok=e.collect(np,data,derived,before,np.int32(0),mask,seen)
        self.assertTrue(ok);self.assertTrue(following.all())
        np.testing.assert_array_equal(payload['dense_raw'][:,0,0],lane_plan()['dense'])
        np.testing.assert_array_equal(payload['sparse_raw'][:,0,0],lane_plan()['sparse'])
        self.assertTrue(np.all(payload['sparse_first']==[1,13]))
        self.assertTrue(np.all(store._flag(payload['sparse_meta'][:,1],'ctrl')))
        s,p=e.accept(np,seen,following,payload,False)
        self.assertFalse(s.any());self.assertTrue(all(not v.any() for v in p.values()))
        s,p=e.accept(np,seen,following,payload,True)
        self.assertTrue(s.all());np.testing.assert_array_equal(p['sparse_raw'],payload['sparse_raw'])
        _,p,ok=e.collect(np,data,derived,before,np.int32(0),mask,following)
        self.assertTrue(ok);self.assertFalse(p['sparse_selected'].any());self.assertFalse(p['sparse_raw'].any())
    def test_capture_jit(self):
        data,derived,before,mask=inputs();seen=np.zeros((2048,2),bool)
        expected=e.collect(np,data,derived,before,np.int32(0),mask,seen)
        actual=jax.jit(lambda d,v,b,m,s:e.collect(jnp,d,v,b,jnp.int32(0),m,s))(data,derived,before,mask,seen)
        np.testing.assert_array_equal(actual[0],expected[0]);self.assertTrue(actual[2])
        for k in expected[1]:np.testing.assert_array_equal(actual[1][k],expected[1][k])
    def test_replay_and_mutations(self):
        seen,payload,row=batch();state=store._empty_state()
        arrays=store.compact(payload,row,state[0],seen)
        following,report=store.replay(arrays,row,state)
        self.assertTrue(following[0].all());self.assertEqual(report['dense_rows'],4096)
        self.assertEqual(report['sparse_rows'],4096)
        self.assertEqual(report['payload_bytes'],8192*988+4096)
        for key,index,value in [('dense_meta',(0,0,1,3),9),('sparse_meta',(0,0),-1),
                                ('dense_raw',(0,0,1,141),2.),('sparse_raw',(0,103),2.)]:
            with self.subTest(key=key):
                m=arrays[key];old=m[index].copy();m[index]=value
                try:
                    with self.assertRaises(ValueError):store.replay(arrays,row,state)
                finally:m[index]=old
        payload['dense_meta'][1,0,0,0]=1
        with self.assertRaises(ValueError):store.compact(payload,row,state[0],seen)
    def test_callback_disk(self):
        seen,payload,row=batch()
        class Head(NamedTuple):count:object
        class Side(NamedTuple):rollouts:object;head:object;sparse_seen:object
        side=Side(np.int32(1),Head(np.int32(0)),seen)
        with TemporaryDirectory() as root:
            cb=make_callback(root,include_experience=True)
            with self.assertRaises(ValueError):cb(1,side,None,fixture(1),None,status='STOP')
            receipt=cb(1,side,None,fixture(1),None,status='STOP',experience=payload)
            self.assertEqual(receipt['committed_rollouts'],1)
            result=store.read_all(root)
            self.assertFalse(result['complete']);self.assertFalse(result['D01'])
            self.assertEqual(result['sparse_rows'],4096)
            self.assertEqual(result['support']['train']['ordinary']['episodes'],1024)
            self.assertEqual(result['support']['train']['ordinary']['learning'],64)
            self.assertEqual(result['support']['train']['same_episode_pairs'],1024)
            self.assertEqual(result['files'][0]['receipt_sha256'],receipt['sha256'])
            self.assertEqual(len(result['files'][0]['sha256']),64)
            with self.assertRaises(ValueError):cb(1,side,None,fixture(1),None,status='STOP',experience=payload)
            path=Path(root)/'cap1_experience_01.npz';path.unlink()
            with self.assertRaises(ValueError):store.read_all(root)
    def test_source_reject(self):
        data,derived,before,mask=inputs();seen=np.zeros((2048,2),bool)
        data.extras['state_extras']['m463_event'][:,12]=2
        _,_,ok=e.collect(np,data,derived,before,np.int32(0),mask,seen)
        self.assertFalse(ok)

    def test_r5f_online_layout(self):
        from .core import lane_plan
        plan=lane_plan()
        missing=[l for l in plan['online'] if l not in set(plan['dense'])]
        self.assertEqual(len(missing),118)
        d=np.asarray(plan['dense'],np.int32);m=np.asarray(missing,np.int32)
        arrays=dict(dense_raw=np.broadcast_to(d[None,:,None,None],(1,128,32,235)).astype(np.float32),
            dense_meta=np.broadcast_to(d[None,:,None,None],(1,128,32,12)).copy(),
            online_missing_raw=np.broadcast_to(m[None,:,None,None],(1,118,32,235)).astype(np.float32),
            online_missing_meta=np.broadcast_to(m[None,:,None,None],(1,118,32,12)).copy(),
            online_raw_action=np.zeros((1,128,32,29),np.float32),
            online_source_flags=np.zeros((1,128,32,10),np.int32))
        raw,meta,action,flags=store.online_rows(arrays,0)
        np.testing.assert_array_equal(meta[:,0,0],plan['online'])
        np.testing.assert_array_equal(raw[:,0,0],plan['online'])
        self.assertEqual(raw.shape,(128,32,235))
        self.assertEqual(action.shape,(128,32,29))
        self.assertEqual(flags.shape,(128,32,10))
        arrays.pop('online_source_flags')
        with self.assertRaisesRegex(ValueError,'ONLINE_LAYOUT'):store.online_rows(arrays,0)

if __name__=='__main__':unittest.main()
