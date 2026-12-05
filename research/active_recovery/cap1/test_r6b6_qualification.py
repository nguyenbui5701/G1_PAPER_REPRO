"""R6B6 focused host-only fixtures; no JAX, fit or native dispatch."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from . import r6b6_qualification as q
from . import experience_store as store
from .core import lane_plan
from .experience import FLAGS


def trace(block,assigned=False):
    a=np.zeros((32,512,len(q.TRACE_FIELDS)),np.int32)
    a[...,2]=1
    a[...,12:15]=np.arange(512)[None,:,None]%6
    a[...,15]=np.arange((block-1)*32,block*32)[:,None]
    if block==1:a[0,:,0]=1
    if assigned:
        a[:,:4,2]=0
        if block==1:
            a[0,:4,1]=1;a[30,:4,3]=1;a[31,:4,9]=1
        else:
            a[:,:4,9]=1;a[4,0,10]=1;a[1,1,8]=1;a[2,2,7]=1
    return a


def fixture(block,state):
    plan=lane_plan();dense=plan['dense'];sparse=plan['sparse']
    missing=tuple(i for i in plan['online'] if i not in set(dense))
    ticks=np.arange((block-1)*32,block*32,dtype=np.int32)
    def rows(ids):
        n=len(ids);raw=np.zeros((n,32,235),np.float32)
        # Distinct observations with exact temporal continuity and fixed command.
        raw[:,:,0]=ticks[None,:];raw[:,:,132]=ticks[None,:]+1
        meta=np.zeros((n,32,12),np.int32)
        meta[...,0]=np.asarray(ids)[:,None];meta[...,1]=1
        meta[...,3]=ticks;meta[...,4]=ticks
        meta[...,9]=(1<<FLAGS.index('nominal'))|1
        if block==1:meta[:,0,9]=(1<<FLAGS.index('nominal'))|(1<<FLAGS.index('boundary'))
        return raw,meta
    d,dm=rows(dense);m,mm=rows(missing)
    sr,sm=rows(sparse)
    first=np.full((2048,2),32,np.uint8);first[:,0]=1 if block==1 else 0
    selected=(first<32)&~state[0];seen=state[0]|selected
    sparse_raw=np.zeros((2048,2,235),np.float32);sparse_meta=np.zeros((2048,2,12),np.int32)
    for i,j in zip(*np.nonzero(selected)):
        sparse_raw[i,j]=sr[i,first[i,j]];sparse_meta[i,j]=sm[i,first[i,j]]
    flags=np.zeros((128,32,10),np.int32);flags[...,0]=1
    if block==1:flags[:,0,2]=1
    valid=flags[...,2]==0
    planes=[flags[...,0]==1,np.ones((128,32),bool)]+[flags[...,i]==0 for i in range(1,9)]+[valid]
    bits=np.stack([np.sum(p.astype(np.uint32)*np.left_shift(np.uint32(1),np.arange(32,dtype=np.uint32)),
                         axis=1,dtype=np.uint32) for p in planes]).view(np.int32)
    return dict(payload=dict(dense_raw=d,dense_meta=dm,sparse_raw=sparse_raw,sparse_meta=sparse_meta,
              sparse_selected=selected,sparse_first=first,online_missing_raw=m,online_missing_meta=mm,
              online_raw_action=np.zeros((128,32,29),np.float32),online_source_flags=flags),
              seen=seen,bits=bits,physical=dict(ok=True,trace=trace(block),
              online_tags=np.zeros((128,32),np.int32),ctrl_count=0,unsafe_positive=0)),int(valid.sum())


def witness(block,n,attempt,bindings):
    return dict(status='ACTUAL_PRECHECK_CAPTURE',checks=dict.fromkeys(q.CHECKS,True),
        details={str(i):0 for i in range(181)},counters=dict(q.COUNTERS,rollouts=block-1),
        valid=True,lc_valid=True,wrapper_ok=True,identity_ok=True,protected_rows=245760,learning_rows=16384,
        lc_bad_rows=0,replay_bad_rows=0,optimizer_updates=0,production_committed_rollouts=0,
        training_authorized=False,valid_rows=n,attempt_sha256=attempt,release_head=bindings['release_head'],
        generated_sha256=bindings['generated'],source_projection_sha256=bindings['scan'],
        precheck_sha256=bindings['precheck'])


class Tests(unittest.TestCase):
    def test_census_cross_block(self):
        a=q.census_block(q.initial_census(),trace(1,True))
        self.assertEqual(q.census_summary(a)['open_recovery'],4)
        b=q.census_block(a,trace(2,True));s=q.census_summary(b)
        self.assertEqual([s[k] for k in ('assigned','reached','strict_success','unsafe','censored','open_recovery')],
                         [4,4,1,1,1,1])
        bad=trace(2,True);bad[0,0,15]+=1
        with self.assertRaisesRegex(ValueError,'CENSUS_CHRONOLOGY'):q.census_block(a,bad)
        bad=trace(2,True);bad[0,0,4]=1
        with self.assertRaisesRegex(ValueError,'CENSUS_CHRONOLOGY'):q.census_block(a,bad)

    def test_disk_two_blocks_and_mutations(self):
        attempt='a'*64
        bindings=dict(release_head='b'*40,generated='c'*64,scan='d'*64,precheck='e'*64,transport='f'*64)
        state=store._empty_state();cs=q.initial_census()
        edge=scale=next_key=previous=None
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            for b in (1,2):
                host,n=fixture(b,state);c=q.census_block(cs,host['physical']['trace'])
                host.update(counts=c['counts'],phase=c['phase'])
                new_scale=np.ones(67,np.float32)
                before=np.array([b-1,1],np.uint32);after=np.array([b,1],np.uint32)
                w=witness(b,n,attempt,bindings)
                if b==2:
                    bad=host['payload']['dense_raw'].copy();bad[0,0,0]+=1
                    original=host['payload']['dense_raw'];host['payload']['dense_raw']=bad
                    with self.assertRaisesRegex(ValueError,'CROSS_BLOCK_OBS'):
                        q.write_block(out,b,attempt,previous,bindings,w,host,new_scale,before,after,state,cs,edge)
                    host['payload']['dense_raw']=original
                pin=q.write_block(out,b,attempt,previous,bindings,w,host,new_scale,before,after,state,cs,edge)
                state,cs,edge,scale,next_key,previous,_,_=q.replay_saved_block(
                    out,b,attempt,previous,state,cs,edge,scale,next_key,bindings)
                self.assertEqual(pin,previous)
            result=q.read_prefix(out,attempt,bindings,2)
            self.assertEqual(result['physical_transitions'],524288)
            self.assertEqual(sum(x['ordinary'] for x in result['support']['counts'].values()),2048)
            self.assertFalse(result['support']['support_floors_met'])
            self.assertFalse(result['support']['D01']);self.assertFalse(result['fit_authorized'])
            self.assertFalse(result['diagnostic_collection_complete'])
            self.assertEqual([x['selected_valid'] for x in result['online']],[3968,4096])
            d,e,t,r=q.names(2)
            with (out/t).open('ab') as f:f.write(b'x')
            with self.assertRaisesRegex(ValueError,'TRACE_PIN'):q.read_prefix(out,attempt,bindings,2)

    def test_credit_and_support(self):
        tag=np.zeros((1,32),np.int32);valid=np.ones((1,32),bool);selected=np.ones(1,bool)
        kind=np.ones((1,32),np.int32);age=np.arange(1,33,dtype=np.int32)[None,:]
        tag[0,0]=1|2|8
        self.assertEqual(q.credit_summary(tag,valid,selected,kind,age)['selected_positive'],1)
        tag[0,0]=1|8
        with self.assertRaisesRegex(ValueError,'UNSAFE_POSITIVE_CREDIT'):q.credit_summary(tag,valid,selected,kind,age)
        plan=lane_plan();lane=plan['sparse'][0];item=(plan['split'][lane],0,1,lane,0,0)
        self.assertFalse(q.support_summary([item])['D01'])
        with self.assertRaisesRegex(ValueError,'SUPPORT_DUPLICATE'):q.support_summary([item,item])

    def test_scope_and_projection(self):
        self.assertEqual(q.SCOPE['native_steps_max'],1835008)
        self.assertEqual(q.SCOPE['optimizer_updates'],0)
        old='def sample():\n    result={}\n    return result\n'
        new=q._support_scan(old)
        self.assertIn('diagnostic_next_env',new)
        with self.assertRaisesRegex(ValueError,'SCAN_ANCHORS'):q._support_scan('def sample():\n    pass\n')
        with self.assertRaisesRegex(RuntimeError,'EXECUTION_HOLD'):q.runtime()

    def test_precheck_rejects_drift(self):
        bindings=dict(release_head='b'*40,generated='c'*64,scan='d'*64,precheck='e'*64)
        w=witness(2,4096,'a'*64,bindings)
        q.check_witness(w,2)
        w['counters']['adam']+=1
        with self.assertRaisesRegex(ValueError,'BLOCK_PRECHECK'):q.check_witness(w,2)
        w=witness(2,4096,'a'*64,bindings);w['checks']['wrapper_ok']=False
        with self.assertRaisesRegex(ValueError,'BLOCK_PRECHECK'):q.check_witness(w,2)


if __name__=='__main__':
    unittest.main()
