import unittest
from copy import deepcopy
from . import gates as g


def fixture():
    rows=[];numeric=[];files=[];n=nh=0
    for j,k in enumerate(g.SCHEDULE,1):
        n+=k;nh+=40*k
        rows.append(dict(index=j,passed=True,rollouts=k,counters=dict(steps=g.START[0]+262144*n,adam=g.START[1]+40*n,normalizer=g.START[2]+262144*n)))
        numeric.append(dict(index=j,status='COMMITTED',committed_rollouts=k,sidecar_rollouts=n,collected_rows=k*262144,committed_rows=k*262144,protected_rows=k*245760,attempted_updates=k*40,committed_updates=k*40,head_updates=k*40,active_updates=k*20,sidecar_head=nh,sha256=f'{j:064x}'))
        files.append(dict(index=j,receipt_sha256=numeric[-1]['sha256']))
    exp=dict(dense_rows=n*4096,files=files,complete=True)
    i=dict(iarl3_eligible=1800000,iarl3_unsafe_eligible=900000,iarl3_cycle_starts=26000,iarl3_confirmed=14000,iarl3_cycle_safe=4,iarl3_positive_transfer=2)
    l=dict(lc_safety_eligible_2=800000,lc_native_first_1_count=19000)
    lc=dict(checks={f'fixture_{k}':True for k in range(90)},iarl3_halves=[dict(i),dict(i)],lc_halves=[dict(l),dict(l)])
    return rows,numeric,exp,lc


class Tests(unittest.TestCase):
    def test_full(self):
        r,n,e,l=fixture();s=g.reconcile(r,n,e)
        self.assertEqual(s['rollouts'],38);self.assertEqual(s['head_updates'],1520)
        q=g._merge(l,n)
        self.assertEqual(len(q['checks']),110);self.assertEqual(sum(q['checks'].values()),108)
        self.assertEqual(q['active_updates'],[380,380]);self.assertEqual(q['decision'],'EXPOSURE_INCONCLUSIVE')
        self.assertEqual(len(q['not_verified']),2);self.assertEqual(len(l['checks']),90)
    def test_thresholds(self):
        r,n,e,l=fixture();n[0]['active_updates']-=1;l['iarl3_halves'][1]['iarl3_cycle_safe']=3
        q=g._merge(l,n);self.assertFalse(q['checks']['cap_aux_active_half_1']);self.assertTrue(q['checks']['cap_aux_active_half_2']);self.assertFalse(q['checks']['rac_safe_half_2'])
    def test_half(self):
        r,n,e,l=fixture();e.update(dense_rows=19*4096,files=e['files'][:4],complete=False)
        self.assertEqual(g.reconcile(r[:4],n[:4],e)['rollouts'],19)
        with self.assertRaises(ValueError):g.reconcile(r[:4],n[:3],e)
    def test_numeric_mutations(self):
        r,n,e,l=fixture()
        for key,value in [('status','STOP'),('committed_rollouts',4),('protected_rows',0),('sidecar_head',0),('attempted_updates',201)]:
            with self.subTest(key=key):
                q=deepcopy(n);q[0][key]=value
                with self.assertRaises(ValueError):g.reconcile(r,q,e)
    def test_join_mutations(self):
        r,n,e,l=fixture()
        r[0]['counters']['adam']+=1
        with self.assertRaises(ValueError):g.reconcile(r,n,e)
        r,n,e,l=fixture();e['files'][0]['receipt_sha256']='0'*64
        with self.assertRaises(ValueError):g.reconcile(r,n,e)
        r,n,e,l=fixture();e['dense_rows']-=1
        with self.assertRaises(ValueError):g.reconcile(r,n,e)
    def test_dense_learning_witness(self):
        import numpy as np
        dense=tuple(range(128));online=tuple(range(126,254))
        raw=np.zeros((2,128,32,235),np.float32)
        meta=np.zeros((2,128,32,12),np.int32)
        meta[...,0]=np.arange(128)[None,:,None];meta[:,126:,:,9]=1
        u=np.array([64,64],np.int32);v=np.zeros((2,5,8),np.int32);k=v.copy()
        v[1,:,0]=64;k[1,:,0]=2
        def run():return g.dense_learning_witness(raw,meta,u,v,k,online,dense,start=0)
        _,q=run()
        self.assertEqual(q['overlap_lanes'],2)
        self.assertEqual(q['known_valid_rows'],128)
        self.assertEqual(q['maximum_valid_rows'],8192)
        for a,i,value,label in ((u,0,63,'ROWS'),(u,0,4097,'ROWS'),
                (v,(1,0,0),63,'VISITS'),(k,(1,0,0),1,'KL'),
                (k,(0,0,0),1,'KL'),(meta,(0,0,0,0),999,'LANE'),
                (raw,(0,0,0,132),1,'STATE_CHAIN'),(raw,(0,0,31,132),1,'ROLLOUT_CHAIN'),
                (raw,(0,0,0,132),-0.0,'STATE_CHAIN')):
            old=a[i].copy();a[i]=value
            with self.assertRaisesRegex(ValueError,label):run()
            a[i]=old
        raw[0,0,31,132]=1;v[0,:,0]=64;k[0,:,0]=2
        _,q=g.dense_learning_witness(raw,meta,u,v,k,online,dense,start=18,
                                      last=np.zeros((128,103),np.float32))
        self.assertEqual(q['known_valid_rows'],128)

    def test_online_dense_overlap(self):
        import numpy as np
        online=tuple(range(128));dense=tuple(range(126,254))
        bits=np.full((1,11,128),-1,np.int32)
        m=np.zeros((1,128,32,12),np.int32);m[0,:2,:,9]=1
        self.assertEqual(g.verify_online_overlap(bits,m,online,dense),2)
        m[0,1,31,9]=0
        with self.assertRaisesRegex(ValueError,'ONLINE_DENSE_MISMATCH'):
            g.verify_online_overlap(bits,m,online,dense)

    def test_census_summary(self):
        import numpy as np
        from .core import lane_plan
        p=lane_plan()
        a={'census_counts':np.zeros((512,6,9),np.int32),
           'census_phase':np.zeros(512,np.int32),
           'census_first_motion':np.full(512,-1,np.int32),
           'census_first_status':np.zeros(512,np.int32),
           'census_first_reached':np.zeros(512,bool)}
        for group in (0,1):
            ids=[i for i,l in enumerate(p['learning']) if p['groups'].get(l)==group][:24]
            a['census_counts'][ids,0,0]=1;a['census_counts'][ids,0,1]=1
            a['census_counts'][ids,0,6]=1;a['census_first_motion'][ids]=0
            a['census_first_status'][ids]=1;a['census_first_reached'][ids]=True
        q=g.census_summary(a,'census')
        self.assertEqual(q['motion']['success'][0],48)
        self.assertEqual(q['eligible_if_protected'],[True]+[False]*5)
        a['census_counts'][0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'CLOSED'):g.census_summary(a,'census')

    def test_predictor_input_pins(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import hashlib
        with TemporaryDirectory() as d:
            root=Path(d);artifacts={}
            for name in ('m463_easy_repeat_support_longtrain_step_035651584.msgpack',
                         'm470_fullstate_step_035651584.msgpack'):
                (root/name).write_bytes(name.encode())
                artifacts[name]=hashlib.sha256(name.encode()).hexdigest()
            side=dict(complete=True,files=[dict(index=i,sha256=f'{i:064x}') for i in range(1,9)])
            learning=dict(chunks=[dict(index=i,head_sha256=['a'*64]*4,scale_sha256='b'*64) for i in range(1,9)])
            q=g.predictor_input_pins(root,dict(artifacts=artifacts),side,learning)
            self.assertEqual(q['artifacts'],artifacts)
            self.assertFalse(q['fit_authorized'])
            self.assertFalse(q['typed_final_model_verified'])
            (root/next(iter(artifacts))).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'MODEL_PIN'):
                g.predictor_input_pins(root,dict(artifacts=artifacts),side,learning)

    def test_inventory(self):
        r,n,e,l=fixture();l['checks'].pop('fixture_0')
        with self.assertRaises(ValueError):g._merge(l,n)
        r,n,e,l=fixture();l['checks']['fixture_0']=1
        with self.assertRaises(ValueError):g._merge(l,n)


    def test_r5f_full_online_raw_replay(self):
        import numpy as np
        from .core import lane_plan
        ids=np.asarray(lane_plan()['online'],np.int32)
        raw=np.zeros((128,32,235),np.float32);meta=np.zeros((128,32,12),np.int32)
        meta[...,0]=ids[:,None];meta[...,1]=1;meta[...,3]=np.arange(32);meta[...,9]=1
        act=np.zeros((128,32,29),np.float32);flags=np.zeros((128,32,10),np.int32);flags[...,0]=1
        bits=np.full((11,128),-1,np.int32)
        m=np.broadcast_to(np.arange(128,dtype=np.int32)%8,(5,128)).copy()
        v=np.zeros((5,8),np.int32);k=v.copy();args=[raw,meta,act,flags,bits,m,4096,v,k]
        last,result=g.r5f_replay_online_raw(*args,rollout=0,postprocess=np.tanh)
        self.assertFalse(result['training_integrity_verified'])
        meta[...,3]+=32;v[:]=512;k[:]=16
        last,result=g.r5f_replay_online_raw(*args,rollout=1,postprocess=np.tanh,last=last)
        self.assertEqual(result['valid_trajectories'],128)
        for i,index,value in [(0,(0,0,132),1),(1,(0,0,0),-1),(2,(0,0,0),1),(3,(0,0,1),1),
                             (4,(0,0),0),(5,(0,0),1),(7,(0,0),511),(8,(0,0),15)]:
            bad=args.copy();bad[i]=bad[i].copy();bad[i][index]=value
            with self.assertRaises(ValueError):
                g.r5f_replay_online_raw(*bad,rollout=1,postprocess=np.tanh,last=last)

if __name__=='__main__':unittest.main()
