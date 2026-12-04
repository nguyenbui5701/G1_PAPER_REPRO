import unittest
from collections import namedtuple
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import checkpoint as c

Census=namedtuple('Census',c.CENSUS)
HeadState=namedtuple('HeadState',c.HEAD)
Sidecar=namedtuple('Sidecar',c.SIDE)
ScaleByAdamState=namedtuple('ScaleByAdamState','count mu nu')
EmptyState=namedtuple('EmptyState','')


def fixture(n=5,h=4,j=1):
    a={k:np.zeros(s,d) for k,(s,d) in c.schema().items()}
    for k in ('last_age','event_age','first_motion'):
        for tag in ('census','first_epoch'):a[tag+'_'+k].fill(-1)
    for k,v in dict(rollouts=n,head_count=h,adam_count=h,epoch_started=1+(j-1)//4,tiers=1,scale=1).items():a[k].fill(v)
    row=dict(index=j,status='COMMITTED',sidecar_rollouts=n,sidecar_head=h,committed_rollouts=5,head_updates=h,sha256=f'{j:064x}')
    return a,row


def typed(a):
    get=lambda tag:tuple(a[f'{tag}_{i}'] for i in range(4))
    cs=lambda tag:Census(*(a[tag+'_'+k] for k in c.CENSUS))
    h=HeadState(get('param'),(ScaleByAdamState(a['adam_count'],get('mu'),get('nu')),EmptyState()),a['head_count'])
    return Sidecar(h,a['scale'],a['rollouts'],cs('census'),cs('first_epoch'),a['tiers'],a['epoch_started'],a['sparse_seen'])


class Tests(unittest.TestCase):
    def test_typed_and_schema(self):
        a,r=fixture();got=c.arrays(typed(a));c.validate(got,r,c.digest(a['sparse_seen']))
        self.assertEqual(set(got),set(c.schema()))
        self.assertTrue(all(np.array_equal(v,got[k]) for k,v in a.items()))
        h=typed(a).head._replace(optimizer=(object(),EmptyState()))
        with self.assertRaises(ValueError):c.arrays(typed(a)._replace(head=h))
    def test_mutations(self):
        for k,idx,v in [('adam_count',(),3),('scale',0,0),('nu_0',(0,0),-1),('param_0',(0,0),np.nan),('census_bad',(),True),('census_counts',(0,0,0),1),('first_epoch_first_motion',0,1),('tiers',0,2)]:
            with self.subTest(k=k):
                a,r=fixture();a[k][idx]=v
                with self.assertRaises(ValueError):c.validate(a,r,c.digest(a['sparse_seen']))
        a,r=fixture();a['param_0']=a['param_0'].astype(np.float64)
        with self.assertRaises(ValueError):c.validate(a,r,c.digest(a['sparse_seen']))
    def test_prefix(self):
        a,r=fixture();b,q=fixture(10,4,2);q['head_updates']=0
        c.validate(b,q,c.digest(b['sparse_seen']),a)
        b['param_0'][0,0]=1
        with self.assertRaises(ValueError):c.validate(b,q,c.digest(b['sparse_seen']),a)
        b,q=fixture(10,8,2);q['head_updates']=4;b['scale'][0]=2
        with self.assertRaises(ValueError):c.validate(b,q,c.digest(b['sparse_seen']),a)
    def test_census(self):
        a,r=fixture();a['census_counts'][0,2,0]=1;a['census_phase'][0]=2;a['census_motion'][0]=2
        a['census_counts'][0,2,6]=1;c.validate(a,r,c.digest(a['sparse_seen']))
        a['census_counts'][0,2,1]=1
        with self.assertRaises(ValueError):c.validate(a,r,c.digest(a['sparse_seen']))
    def test_stop(self):
        a,r=fixture();b,q=fixture(5,4,2);q.update(status='STOP',committed_rollouts=0,head_updates=0)
        c.validate(b,q,c.digest(b['sparse_seen']),a)
        b['sparse_seen'][0,0]=True
        with self.assertRaises(ValueError):c.validate(b,q,c.digest(a['sparse_seen']),a)
    def test_disk(self):
        a,r=fixture();seen=c.digest(a['sparse_seen']);exp='a'*64
        with TemporaryDirectory() as root:
            got=c.persist(root,typed(a),r,exp,seen)
            self.assertTrue(all(np.array_equal(v,got[k]) for k,v in a.items()))
            e=dict(files=[dict(index=1,sha256=exp,receipt_sha256=r['sha256'],seen_sha256=seen)])
            result=c.read_prefix(root,[r],e);self.assertFalse(result['complete']);self.assertFalse(result['native_verified'])
            self.assertLess(result['bytes'],c.CAP)
            with self.assertRaises(FileExistsError):c.persist(root,typed(a),r,exp,seen)
            with self.assertRaises(ValueError):c.read(c._path(root,1),r,'b'*64,seen)
            c._path(root,1).unlink()
            with self.assertRaises(ValueError):c.read_prefix(root,[r],e)
    def test_extended_storage_persist_and_reader(self):
        # Size-only sparse fixture; typed sidecar and pins remain real.
        a,r=fixture();seen=c.digest(a['sparse_seen']);exp='a'*64
        with TemporaryDirectory() as root:
            for j in range(1,6):
                with (Path(root)/f'cap1_experience_{j:02d}.npz').open('xb') as f:
                    f.truncate(40*1024**2)
            with self.assertRaisesRegex(ValueError,'CAP1_CHECKPOINT_CAP'):
                c.persist(root,typed(a),r,exp,seen)
            self.assertFalse(c._path(root,1).exists())
            c.persist(root,typed(a),r,exp,seen,extended=True)
            e=dict(files=[dict(index=1,sha256=exp,receipt_sha256=r['sha256'],seen_sha256=seen)])
            with self.assertRaisesRegex(ValueError,'CAP1_CHECKPOINT_TOTAL_CAP'):
                c.read_prefix(root,[r],e)
            got=c.read_prefix(root,[r],dict(e,online_raw=True))
            self.assertGreater(got['bytes'],c.TOTAL_CAP)
            self.assertLess(got['bytes'],c.EXTENDED_CAP)
            self.assertFalse(got['complete'])
            with self.assertRaisesRegex(ValueError,'CAP1_CHECKPOINT_STORAGE_MODE'):
                c.read_prefix(root,[r],dict(e,online_raw=1))

    def test_extended_storage_exact_boundary(self):
        a,r=fixture();seen=c.digest(a['sparse_seen']);exp='a'*64
        with TemporaryDirectory() as root:
            c.persist(root,typed(a),r,exp,seen,extended=True)
            size=c._path(root,1).stat().st_size
        for offset in (0,1):
            with self.subTest(offset=offset), TemporaryDirectory() as root:
                with patch.object(c,'total_bytes',return_value=c.EXTENDED_CAP-size+offset):
                    if offset:
                        with self.assertRaisesRegex(ValueError,'CAP1_CHECKPOINT_CAP'):
                            c.persist(root,typed(a),r,exp,seen,extended=True)
                        self.assertFalse(c._path(root,1).exists())
                    else:
                        c.persist(root,typed(a),r,exp,seen,extended=True)
                        self.assertEqual(c._path(root,1).stat().st_size,size)
                self.assertFalse(list(Path(root).glob('.cap1_sidecar_*')))
        self.assertEqual(c.total_cap(False),160*1024**2)
        self.assertEqual(c.total_cap(True),336*1024**2)
        with self.assertRaisesRegex(ValueError,'CAP1_CHECKPOINT_STORAGE_MODE'):
            c.total_cap(1)

    def test_first_epoch_frozen(self):
        a,r=fixture(19,10,4);b,q=fixture(24,20,5);q['head_updates']=10
        c.validate(b,q,c.digest(b['sparse_seen']),a)
        b['first_epoch_counts'][0,0,8]=1
        with self.assertRaises(ValueError):c.validate(b,q,c.digest(b['sparse_seen']),a)

if __name__=='__main__':unittest.main()
