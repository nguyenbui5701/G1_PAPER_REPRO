import unittest
import numpy as np
from .receipt import read_chunk, SCALARS, VECTORS, INT_VECTORS, make_callback, read_prefix


def fixture(stop=None):
    a = {'cap1_'+k:np.zeros(5,np.int32) for k in SCALARS}
    a.update({'cap1_'+k:np.zeros((5,5,8),np.int32 if k in INT_VECTORS else np.float32) for k in VECTORS})
    for i in range(5 if stop is None else stop+1):
        for k,v in dict(collected_rows=262144, protected_rows=245760,
                        attempted_updates=40, first_failed_minibatch=-1).items():
            a['cap1_'+k][i] = v
        if i == stop:
            a['cap1_attempted_updates'][i] = 13
            a['cap1_first_failed_minibatch'][i] = 12
            break
        for k,v in dict(rollout_committed=1, committed_updates=40, unique_valid_rows=8).items():
            a['cap1_'+k][i] = v
        if i:
            for k in INT_VECTORS:
                a['cap1_'+k][i] = 1
            for k,v in dict(mb_aux_loss=.5,mb_ppo_norm=1,mb_aux_norm=1,mb_alpha=.1,mb_contribution=.1,
                            mb_grad_cosine=-.25,mb_policy_kl=.125).items():
                a['cap1_'+k][i] = v
            for k in ('head_updates','active_updates','valid_visits'):
                a['cap1_'+k][i] = 40
    return a


def read(a, stop=None):
    return read_chunk(a,index=1,previous_rollouts=0,previous_head=0,
                      sidecar_rollouts=5 if stop is None else stop,
                      sidecar_head=160 if stop is None else 40*max(stop-1,0),
                      status='COMMITTED' if stop is None else 'STOP')


class Tests(unittest.TestCase):
    def test_online_v4_support(self):
        from .receipt import ONLINE_KEY,ONLINE_MB,online_masks,_decode_metrics,_encode,RECEIPT_CAP
        a=fixture()
        bits=np.full((5,11,128),-1,np.int32)
        bits[:,0,:]=0;bits[:,0,:8]=1;bits[:,10,:]=bits[:,0,:]
        a[ONLINE_KEY]=bits
        a[ONLINE_MB]=np.broadcast_to(np.arange(128,dtype=np.int32)%8,(5,5,128)).copy()
        self.assertTrue(read(a)['online_witness'])
        encoded={k:dict(dtype=str(v.dtype),values=v.tolist()) for k,v in a.items()}
        self.assertLess(len(_encode(encoded)),RECEIPT_CAP)
        self.assertTrue(read(_decode_metrics(encoded))['online_witness'])
        for index in ((1,0,0),(1,10,0)):
            bad=bits.copy();bad[index]^=1
            with self.assertRaisesRegex(ValueError,'ONLINE_MASK_REPLAY'):read(dict(a,**{ONLINE_KEY:bad}))
        wrong=a[ONLINE_MB].copy();wrong[1,0,0]=1
        with self.assertRaisesRegex(ValueError,'ONLINE_MINIBATCH_REPLAY'):read(dict(a,**{ONLINE_MB:wrong}))
        b=fixture(2);b[ONLINE_KEY]=bits.copy();b[ONLINE_KEY][2:]=0
        b[ONLINE_MB]=a[ONLINE_MB].copy();b[ONLINE_MB][2:]=0
        self.assertTrue(read(b,2)['online_witness'])
        b[ONLINE_KEY][2,0,0]=1
        with self.assertRaisesRegex(ValueError,'ONLINE_REJECT'):read(b,2)

    def test_commit(self):
        r=read(fixture()); self.assertEqual(r['collected_rows'],5*262144)
        self.assertEqual(r['valid_visits'],160); self.assertEqual(r['unique_valid_rows'],40)
    def test_stop(self):
        for i in range(5):
            r=read(fixture(i),i); self.assertEqual(r['collected_rows'],(i+1)*262144)
            self.assertEqual(r['attempted_updates'],i*40+13)
            self.assertEqual(r['committed_rows'],i*262144)
    def test_mutations(self):
        for key,idx,value in [('scheduler_invalid',1,1),('wrapper_invalid',1,1),('protected_rows',1,0),
            ('attempted_updates',1,39),('unique_valid_rows',1,9),('valid_visits',1,41),
            ('mb_contribution',(1,0,0),.2),('mb_alpha',(1,0,0),.2),
            ('mb_valid_rows',(0,0,0),1),('mb_aux_loss',(1,0,0),np.nan),
            ('mb_head_update',(1,0,0),0),('mb_aux_active',(1,0,0),0),
            ('first_failed_minibatch',1,0),('mb_grad_cosine',(1,0,0),1.1),
            ('mb_policy_kl',(1,0,0),-.1),('mb_kl_rows',(1,0,0),0),
            ('mb_kl_rows',(0,0,0),1),('mb_grad_cosine',(0,0,0),.1)]:
            with self.subTest(key=key):
                a=fixture();a['cap1_'+key][idx]=value
                with self.assertRaises(ValueError):read(a)
    def test_stop_mutations(self):
        for key,idx,value in [('collected_rows',3,262144),('first_failed_minibatch',2,13),
                               ('committed_updates',2,40),('mb_valid_rows',(2,0,0),1)]:
            with self.subTest(key=key):
                a=fixture(2);a['cap1_'+key][idx]=value
                with self.assertRaises(ValueError):read(a,2)
    def test_wrapper_stop_before_sgd(self):
        a=fixture(2)
        a['cap1_wrapper_invalid'][2]=1
        with self.assertRaises(ValueError):read(a,2)
        a['cap1_attempted_updates'][2]=0
        a['cap1_first_failed_minibatch'][2]=-1
        self.assertEqual(read(a,2)['attempted_updates'],80)
    def test_schema_and_counters(self):
        a=fixture();a['cap1_head_updates']=a['cap1_head_updates'].astype(np.int64)
        with self.assertRaises(ValueError):read(a)
        a=fixture()
        with self.assertRaises(ValueError):read_chunk(a,index=2,previous_rollouts=0,
            previous_head=0,sidecar_rollouts=5,sidecar_head=160,status='COMMITTED')
        with self.assertRaises(ValueError):read_chunk(a,index=1,previous_rollouts=0,
            previous_head=0,sidecar_rollouts=5,sidecar_head=161,status='COMMITTED')

class DiskTests(unittest.TestCase):
    def test_callback_commit_and_stop(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from pathlib import Path
        for stop in (None,2):
            with TemporaryDirectory() as d:
                cb=make_callback(d)
                side=SimpleNamespace(rollouts=np.int32(5 if stop is None else stop),
                    head=SimpleNamespace(count=np.int32(160 if stop is None else 40)))
                row=cb(1,side,None,fixture(stop),None,status='COMMITTED' if stop is None else 'STOP')
                self.assertEqual(read_prefix(d),[row])
                self.assertEqual(len(row['sha256']),64)
                import json
                raw=json.loads((Path(d)/'cap1_chunk_01.json').read_bytes())
                self.assertEqual(raw['schema'],'CAP1_RECEIPT_V3')
                self.assertEqual(raw['metrics']['cap1_mb_grad_cosine']['values'][1][0][0],-.25)
                self.assertEqual(raw['metrics']['cap1_mb_policy_kl']['values'][1][0][0],.125)
                with self.assertRaises(ValueError):make_callback(d)
                with self.assertRaises(ValueError):cb(1,side,None,fixture(stop),None,status=row['status'])
                p=Path(d)/'cap1_chunk_01.json'
                p.write_bytes(p.read_bytes()+b' ')
                with self.assertRaises(ValueError):read_prefix(d)
    def test_v4_disk_prefix(self):
        """Exercise the production V4 disk reader, not a substitute helper."""
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import hashlib
        from .receipt import ONLINE_KEY,ONLINE_MB,_encode,RECEIPT_CAP
        for stop in (None,2):
            with self.subTest(stop=stop), TemporaryDirectory() as d:
                a=fixture(stop)
                bits=np.full((5,11,128),-1,np.int32)
                bits[:,0,:]=0;bits[:,0,:8]=1;bits[:,10,:]=bits[:,0,:]
                a[ONLINE_KEY]=bits
                a[ONLINE_MB]=np.broadcast_to(np.arange(128,dtype=np.int32)%8,(5,5,128)).copy()
                if stop is not None:
                    for key in (ONLINE_KEY,ONLINE_MB):a[key][stop:]=0
                expected=read(a,stop)
                obj=dict(schema='CAP1_RECEIPT_V4',index=1,status=expected['status'],
                         sidecar_rollouts=expected['sidecar_rollouts'],sidecar_head=expected['sidecar_head'],
                         metrics={k:dict(dtype=str(v.dtype),values=v.tolist()) for k,v in a.items()})
                path=Path(d)/'cap1_chunk_01.json'
                raw=_encode(obj);self.assertLessEqual(len(raw),RECEIPT_CAP)
                path.write_bytes(raw)
                self.assertEqual(read_prefix(d),[dict(expected,sha256=hashlib.sha256(raw).hexdigest())])
                path.write_bytes(raw+b' ')
                with self.assertRaisesRegex(ValueError,'DISK_SCHEMA'):read_prefix(d)
                path.write_bytes(_encode(dict(obj,schema='CAP1_RECEIPT_V3')))
                with self.assertRaisesRegex(ValueError,'ONLINE_DISK_VERSION'):read_prefix(d)
                broken=dict(obj['metrics']);del broken[ONLINE_MB]
                path.write_bytes(_encode(dict(obj,metrics=broken)))
                with self.assertRaises(ValueError):read_prefix(d)
                path.write_bytes(raw)
                if stop is not None:
                    (Path(d)/'cap1_chunk_02.json').write_bytes(raw)
                    with self.assertRaisesRegex(ValueError,'DISK_AFTER_STOP'):read_prefix(d)

    def test_prefix_hole(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as d:
            (Path(d)/'cap1_chunk_02.json').write_text('{}')
            with self.assertRaises(ValueError):read_prefix(d)

if __name__=='__main__': unittest.main()
