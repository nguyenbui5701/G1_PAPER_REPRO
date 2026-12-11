"""Synthetic 38-rollout typed chain, not native or optimizer execution."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from . import lf1_p1_chain as c
from . import lf1_p0 as p
from .fullstate import leaf_packet

class LF1ChainTest(unittest.TestCase):
    def fixture(self,root,mutation=None):
        import jax
        root=Path(root)
        states=root/'states';states.mkdir()
        h=lambda v:p.sha(str(v).encode())
        def state(r,t):
            return dict(params={'p':np.array([r],np.float32)},optimizer={'m':np.array([r],np.float32)},
                        normalizer={'mean':np.array([r],np.float32)},
                        environment={'state':{'info':{'lf0_assignment':{'kind':np.array([0],np.int32),
                            'slot':np.array([0],np.int32),'tick':np.array([t],np.int32)},
                            'command':np.zeros((1,3),np.float32)},'q':np.array([t],np.float32)},
                            'episodes':np.array([7],np.int32)},
                        collector_key=np.array([t,2],np.uint32),sgd_key=np.array([r,4],np.uint32),
                        rollouts=r,env_steps=r*p.ROWS,optimizer_updates=r*p.UPDATES)
        def anchor(t):
            return dict(kind=np.array([0],np.int32),slot=np.array([0],np.int32),
                        tick=np.array([t],np.int32),episode=np.array([7],np.int32),
                        command=np.zeros((1,3),np.float32))
        receipts={}
        b=state(0,0)
        name='boundary_00.leaf'
        receipts[name]=c.write_state(states/name,jax,np,b,0)
        header=p.header(1,h('lineage'),receipts[name]['sha256'],'a'*40,h('contract'),h('seeds'))
        journal=[]
        def add(e):journal.append(p.record(journal[-1] if journal else None,e))
        add(dict(kind='header',value=header))
        for i in range(p.ROLLOUTS):
            col=state(i,i+1);after=state(i+1,i+1)
            w=dict(params=b['params'],normalizer=b['normalizer'])
            start,end=anchor(i),anchor(i+1)
            if i==5 and mutation:mutation(col,after,w,start,end)
            collect='collected_%02d.leaf'%i
            nxt='boundary_%02d.leaf'%(i+1)
            receipts[collect]=c.write_state(states/collect,jax,np,col,i)
            receipts[nxt]=c.write_state(states/nxt,jax,np,after,i+1)
            path=root/('rollout_%02d'%i);path.mkdir()
            a={}
            for k,v in [('weights',w),('start',start),('end',end)]:
                a[k+'.leaf']=c.write_packet(path/(k+'.leaf'),leaf_packet(jax,np,v,65536),65536)
            # These are placeholder behavior/GAE digests, not measurement evidence.
            for k in ('behavior','gae'):a[k+'.leaf']=dict(bytes=1,sha256=h(k+str(i)))
            m=c.write_packet(path/'manifest.json',p.canonical(dict(schema='LF1_P1_PRE_SGD_1',
                    lanes=p.LANES,unroll=p.UNROLL,artifacts=a)),65536)
            add(dict(kind='collect_begin',rollout=i,before=receipts[name]['sha256']))
            add(dict(kind='pre_sgd',rollout=i,controls=p.ROWS,behavior_packet=a['behavior.leaf']['sha256'],
                     physical_packet=m['sha256'],gae_packet=a['gae.leaf']['sha256']))
            for u in range(p.UPDATES):
                add(dict(kind='sgd_begin',rollout=i,update=u))
                add(dict(kind='sgd_end',rollout=i,update=u,metrics=h((i,u))))
            add(dict(kind='rollout_end',rollout=i,after=receipts[nxt]['sha256']))
            b,name=after,nxt
        add(dict(kind='snapshot',sha256=receipts[name]['sha256'],env_steps=p.ROLLOUTS*p.ROWS,
                 optimizer_updates=p.ROLLOUTS*p.UPDATES))
        receipt=c.write_manifest(states/'manifest.json',header,receipts)
        return header,journal,receipt

    def test_full_38_rollout_state_chain_held(self):
        with tempfile.TemporaryDirectory() as d:
            h,j,r=self.fixture(d)
            x=c.read_chain(np,d,h,j,r)
            self.assertEqual(len(x['rollouts']),38)
            self.assertTrue(x['state_chain_verified'])
            self.assertFalse(x['behavior_physical_gae_replayed'])
            self.assertFalse(x['committed'])
            self.assertFalse(x['fullstate_parent_bound'])

    def test_rehashed_collected_state_mutation(self):
        def change(col,after,w,start,end):col['optimizer']['m'][0]+=1
        with tempfile.TemporaryDirectory() as d:
            h,j,r=self.fixture(d,change)
            with self.assertRaises(ValueError):c.read_chain(np,d,h,j,r)

    def test_rehashed_anchor_mutation(self):
        def change(col,after,w,start,end):end['episode'][0]+=1
        with tempfile.TemporaryDirectory() as d:
            h,j,r=self.fixture(d,change)
            with self.assertRaises(ValueError):c.read_chain(np,d,h,j,r)

    def test_rehashed_weight_mutation(self):
        def change(col,after,w,start,end):w['params']={'p':np.array([999],np.float32)}
        with tempfile.TemporaryDirectory() as d:
            h,j,r=self.fixture(d,change)
            with self.assertRaises(ValueError):c.read_chain(np,d,h,j,r)

    def test_missing_corrupt_duplicate_and_partial_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            h,j,r=self.fixture(d)
            with self.assertRaises(ValueError):c.read_chain(np,d,h,j[:-1],r)
            f=Path(d)/'states'/'collected_05.leaf'
            raw=f.read_bytes()
            with self.assertRaises(FileExistsError):c.write_packet(f,raw,c.CAP)
            f.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
            with self.assertRaises(ValueError):c.read_chain(np,d,h,j,r)
            f.unlink()
            with self.assertRaises((OSError,ValueError)):c.read_chain(np,d,h,j,r)
